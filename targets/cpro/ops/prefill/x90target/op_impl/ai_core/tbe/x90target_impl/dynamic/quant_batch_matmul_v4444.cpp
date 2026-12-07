#ifndef X90_QKV8K_MIXED_S8S4_H
#define X90_QKV8K_MIXED_S8S4_H
#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
class Qkv {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ half*)tokenScale);
        panelInput_.SetGlobalBuffer((__gm__ uint32_t*)tokenScale);
        dotsOut_.SetGlobalBuffer((__gm__ int32_t*)y);
        y_.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        pipe.InitBuffer(work_, 24576);
        pipe.InitBuffer(lhs_, k_ * 16);
        pipe.InitBuffer(rhs_, 8192);
        pipe.InitBuffer(relay_, 4096);
        pipe.InitBuffer(a_, 8192);
        pipe.InitBuffer(b_, 8192);
        pipe.InitBuffer(c_, 8192);
        for (uint32_t row = GetBlockIdx() * 16; row < 64; row += GetBlockNum() * 16) {
            PackActivation(row, 16);
            for (uint32_t col = 0; col < n_; col += 64) {
                Tile(0, row, 16, col, 64);
            }
        }
    }
private:
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::A1> lhs_, relay_;
    TBuf<TPosition::B1> rhs_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<half> scale_;
    GlobalTensor<half> tokenScale_, y_;
    GlobalTensor<int32_t> dotsOut_;
    GlobalTensor<uint32_t> panelInput_;
    static constexpr uint32_t k_ = 2048, n_ = 8192, groups_ = 8;
    __aicore__ inline void PackActivation(uint32_t row, uint32_t valid) {
        auto lob = lhs_.Get<int8_t>();
        for (uint32_t k = 0; k < k_; k += 32) {
            DataCopy(lob[k * 16], x_[row * k_ + k],
                     {static_cast<uint16_t>(valid),1,static_cast<uint16_t>((k_-32)/32),0});
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Cube(uint32_t expert, uint32_t col, uint32_t cols,
        uint32_t k0, uint32_t span, bool init) {
        auto high = lhs_.Get<int8_t>();
        
        auto weight = rhs_.Get<uint8_t>();
        uint64_t wOff = static_cast<uint64_t>(expert) * k_ * n_ / 2 +
            (static_cast<uint64_t>(k0 / 64) * (n_ / 16) + col / 16) * 512;
        for (uint32_t f = 0; f < span / 64; ++f) {
            uint32_t bytes = cols * 32;
            DataCopy(weight[f * bytes], w_[wOff + static_cast<uint64_t>(f) * n_ * 32], bytes);
        }
        PipeBarrier<PIPE_ALL>();
        auto a = a_.Get<int8_t>();
        auto b = b_.Get<uint8_t>();
        auto c = c_.Get<int32_t>();
        LoadData(a, high[k0 * 16], {0, static_cast<uint8_t>(span / 32), 1, 0, 0, false, 0});
        LoadData(b, weight, {0, static_cast<uint8_t>((span / 64) * (cols / 16)), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
        mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(),
            (__ca__ int8_t*)a.GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
            0, 16, span, cols, 0, false, false, init);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ExportDot(LocalTensor<int32_t> dst, uint32_t cols) {
        FixpipeParamsV220 param{};
        param.nSize = cols;
        param.mSize = 16;
        param.srcStride = 16;
        param.dstStride = cols;
        param.quantPre = QuantMode_t::NoQuant;
        auto relay = relay_.Get<int32_t>();
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relay, c_.Get<int32_t>(), param);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, relay, 16 * cols);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Tile(uint32_t expert, uint32_t row, uint32_t valid,
                                uint32_t col, uint32_t cols) {
        auto work = work_.Get<float>();
        auto dots = work[0].ReinterpretCast<int32_t>();
        auto dotFloat = work[1024];
        auto acc = work[2048];
        auto scaleFloat = work[3072];
        auto scaleHalf = work[3136].ReinterpretCast<half>();
        auto outputHalf = work[3200].ReinterpretCast<half>();
#ifdef QKV_DUMP_EXACT_DOTS
        uint32_t panel = panelInput_.GetValue(0);
        if (col / 512 != panel) return;
#endif
        for (uint32_t g = 0; g < groups_; ++g) {
            Cube(expert, col, cols, 256*g, 256, true);
            ExportDot(dots, cols);
#ifdef QKV_DUMP_EXACT_DOTS
            for (uint32_t m = 0; m < valid; ++m) {
                DataCopy(dotsOut_[((g * 64 + row + m) * 512) + col % 512], dots[m * cols], cols);
            }
            PipeBarrier<PIPE_ALL>();
#else
            DataCopy(scaleHalf, scale_[g * n_ + col], cols);
            PipeBarrier<PIPE_ALL>();
            Cast(scaleFloat, scaleHalf, RoundMode::CAST_NONE, cols);
            Cast(dotFloat, dots, RoundMode::CAST_RINT, 16 * cols);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t m = 0; m < valid; ++m) {
                Mul(dotFloat[m * cols], dotFloat[m * cols], scaleFloat, cols);
            }
            PipeBarrier<PIPE_ALL>();
            if (g == 0) {
                Muls(acc, dotFloat, 1.0f, 16 * cols);
            } else {
                Add(acc, acc, dotFloat, 16 * cols);
            }
            PipeBarrier<PIPE_ALL>();
#endif
        }
#ifndef QKV_DUMP_EXACT_DOTS
        auto tokenHalf = work[3904].ReinterpretCast<half>();
        auto tokenFloat = work[3968];
        DataCopy(tokenHalf, tokenScale_[row], 16);
        PipeBarrier<PIPE_ALL>();
        Cast(tokenFloat, tokenHalf, RoundMode::CAST_NONE, 16);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < valid; ++m) {
            Muls(acc[m * cols], acc[m * cols], tokenFloat.GetValue(m), cols);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(outputHalf, acc, RoundMode::CAST_RINT, 16 * cols);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < valid; ++m) {
            DataCopy(y_[static_cast<uint64_t>(row + m) * n_ + col], outputHalf[m * cols], cols);
        }
        PipeBarrier<PIPE_ALL>();
#endif
    }
};
}
#endif

#ifndef X90_HEAD_MIXED_S8S4_H
#define X90_HEAD_MIXED_S8S4_H
#include "kernel_operator.h"
namespace HeadX90 {
using namespace AscendC;
class Head {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ half*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        pipe.InitBuffer(work_, 16384);
        pipe.InitBuffer(lhs_, k_ * 32);
        pipe.InitBuffer(rhs_, 8192);
        pipe.InitBuffer(relay_, 2048);
        pipe.InitBuffer(a_, 8192);
        pipe.InitBuffer(b_, 8192);
        pipe.InitBuffer(c_, 8192);
        PackActivation(0, 1);
        uint32_t step = GetBlockNum() * 64;
        for (uint32_t col = GetBlockIdx() * 64; col < n_; col += step) {
            Tile(0, 0, 1, col, 64);
        }
    }
private:
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::A1> lhs_, relay_;
    TBuf<TPosition::B1> rhs_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<half> scale_;
    GlobalTensor<half> tokenScale_, y_;
    static constexpr uint32_t k_ = 2048, n_ = 248320, groups_ = 8;
    __aicore__ inline void PackActivation(uint32_t row, uint32_t valid) {
        auto ub = work_.Get<int8_t>();
        auto raw = ub[2048];
        auto high = lhs_.Get<int8_t>();
        auto low = high[k_ * 16];
        // An M16 x K64 activation tile consists of two M16 x K32 fractals.
        // Padded M rows are zero once, and stay zero across all K tiles.
        Duplicate(ub.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), 1024);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t k = 0; k < k_; k += 64) {
            DataCopy(raw, x_[static_cast<uint64_t>(row) * k_ + k],
                {static_cast<uint16_t>(valid), 2, static_cast<uint16_t>((k_ - 64) / 32), 0});
            PipeBarrier<PIPE_ALL>();
            for (uint32_t halfK = 0; halfK < 2; ++halfK) {
                for (uint32_t m = 0; m < valid; ++m) {
                    for (uint32_t j = 0; j < 32; ++j) {
                        int8_t v = raw.GetValue(m * 64 + halfK * 32 + j);
                        uint32_t i = halfK * 512 + m * 32 + j;
                        ub.SetValue(i, v >> 4);
                        ub.SetValue(1024 + i, -static_cast<int8_t>(v & 15));
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(high[k * 16], ub, 1024);
            DataCopy(low[k * 16], ub[1024], 1024);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Cube(uint32_t expert, uint32_t col, uint32_t cols,
        uint32_t k0, uint32_t span, bool init) {
        auto high = lhs_.Get<int8_t>();
        auto low = high[k_ * 16];
        auto weight = rhs_.Get<uint8_t>();
        uint64_t wOff = static_cast<uint64_t>(expert) * k_ * n_ / 2 +
            (static_cast<uint64_t>(k0 / 64) * (n_ / 16) + col / 16) * 512;
        for (uint32_t f = 0; f < span / 64; ++f) {
            uint32_t bytes = cols * 32;
            DataCopy(weight[f * bytes], w_[wOff + static_cast<uint64_t>(f) * n_ * 32], bytes);
        }
        PipeBarrier<PIPE_ALL>();
        auto a = a_.Get<int8_t>();
        auto b = b_.Get<uint8_t>();
        auto c = c_.Get<int32_t>();
        LoadData(a, high[k0 * 16], {0, static_cast<uint8_t>(span / 32), 1, 0, 0, false, 0});
        LoadData(a[4096], low[k0 * 16], {0, static_cast<uint8_t>(span / 32), 1, 0, 0, false, 0});
        LoadData(b, weight, {0, static_cast<uint8_t>((span / 64) * (cols / 16)), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
        mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(),
            (__ca__ int8_t*)a.GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
            0, 16, span, cols, 0, false, false, init);
        mad_s8s4((__cc__ int32_t*)c[1024].GetPhyAddr(),
            (__ca__ int8_t*)a[4096].GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
            0, 16, span, cols, 0, false, false, init);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Dequant(LocalTensor<half> dst, LocalTensor<int32_t> src,
                                   uint64_t bits, uint32_t cols) {
        FixpipeParamsV220 fp{};
        fp.nSize = cols;
        fp.mSize = 16;
        fp.srcStride = 16;
        fp.dstStride = cols;
        fp.quantPre = QuantMode_t::DEQF16;
        fp.deqScalar = bits;
        auto relay = relay_.Get<half>();
        Fixpipe<half, int32_t, CFG_ROW_MAJOR>(relay, src, fp);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, relay, 16 * cols);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Tile(uint32_t expert, uint32_t row, uint32_t valid, uint32_t col, uint32_t cols) {
        uint32_t width = k_ / groups_;
        auto halfs = work_.Get<half>();
        auto h = halfs[1536];
        auto l = halfs[2560];
        auto sc = halfs[3584];
        auto acc = halfs[3648];
        auto c = c_.Get<int32_t>();
        for (uint32_t q = 0; q < groups_; ++q) {
            for (uint32_t kk = 0; kk < width; kk += 256) {
                uint32_t span = width - kk < 256 ? width - kk : 256;
                Cube(expert, col, cols, q * width + kk, span, kk == 0);
            }
            Dequant(h, c, 0x3d800000ULL, cols);
            Dequant(l, c[1024], 0x3b800000ULL, cols);
            Sub(h, h, l, 16 * cols);
            uint64_t base = (static_cast<uint64_t>(expert) * groups_ + q) * n_ + col;
            DataCopy(sc, scale_[base], cols);
            PipeBarrier<PIPE_ALL>();
            Muls(sc, sc, static_cast<half>(256.0f), cols);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t m = 0; m < valid; ++m) {
                if (q == 0) Mul(acc[m * cols], h[m * cols], sc, cols);
                else MulAddDst(acc[m * cols], h[m * cols], sc, cols);
            }
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t m = 0; m < valid; ++m) {
            Muls(acc[m * cols], acc[m * cols], tokenScale_.GetValue(row + m), cols);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < valid; ++m) {
            DataCopy(y_[static_cast<uint64_t>(row + m) * n_ + col], acc[m * cols], cols);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
}
#endif

#ifndef X90_QBM_RADIX_S8S4_H
#define X90_QBM_RADIX_S8S4_H
#include "kernel_operator.h"
namespace QLinearX90 {
using namespace AscendC;
class QuantLinear {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y, const QBMParams& p) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ half*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        k_ = p.K;
        n_ = p.N;
        groups_ = p.quantGroupNum;
        tokenMode_ = p.hasPertoken;
        maxN_ = p.maxWeightColOneTurn;
        TPipe pipe;
        pipe.InitBuffer(work_, 8192);
        pipe.InitBuffer(lhs_, 3072);
        pipe.InitBuffer(rhs_, 512);
        pipe.InitBuffer(relay_, 512);
        pipe.InitBuffer(a_, 3072);
        pipe.InitBuffer(b_, 512);
        pipe.InitBuffer(c_, 3072);
        uint32_t rowBase = 0;
        uint32_t taskBase = 0;
        uint32_t cores = GetBlockNum();
        for (uint32_t e = 0; e < p.batch; ++e) {
            uint32_t count = p.M;
            uint32_t nTiles = n_ / 16;
            uint32_t total = ((count + 15) / 16) * nTiles;
            uint32_t first = (GetBlockIdx() + cores - taskBase % cores) % cores;
            for (uint32_t task = first; task < total; task += cores) {
                uint32_t row = (task / nTiles) * 16;
                uint32_t valid = count - row < 16 ? count - row : 16;
                Tile(e, rowBase + row, valid, (task % nTiles) * 16);
            }
            rowBase += count;
            taskBase += total;
        }
    }
private:
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::A1> lhs_, relay_;
    TBuf<TPosition::B1> rhs_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<half> scale_;
    GlobalTensor<half> tokenScale_, y_;
    uint32_t k_, n_, groups_, tokenMode_, maxN_;
    bool narrow_;
    __aicore__ inline void LoadInputs(uint32_t expert, uint32_t row, uint32_t valid,
                                      uint32_t col, uint32_t k) {
        auto ub = work_.Get<int8_t>();
        auto rawX = ub[5120];
        auto left = lhs_.Get<int8_t>();
        auto right = rhs_.Get<uint8_t>();
        uint64_t wOff = static_cast<uint64_t>(expert) * k_ * n_ / 2 +
            (static_cast<uint64_t>(k / 64) * (n_ / 16) + col / 16) * 512;
        DataCopy(right, w_[wOff], 512);
        for (uint32_t m = 0; m < valid; ++m) {
            DataCopy(rawX[m * 64], x_[static_cast<uint64_t>(row + m) * k_ + k], 64);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t halfK = 0; halfK < 2; ++halfK) {
            for (uint32_t m = 0; m < 16; ++m) {
                for (uint32_t j = 0; j < 32; ++j) {
                    int8_t val = m < valid ? rawX.GetValue(m * 64 + halfK * 32 + j) : 0;
                    uint32_t dst = halfK * 512 + m * 32 + j;
                    ub.SetValue(dst, val >> 4);
                    ub.SetValue(1024 + dst, static_cast<int8_t>((narrow_ ? 7 : 0) - (val & 15)));
                    if (narrow_) ub.SetValue(2048 + dst, static_cast<int8_t>(-7));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(left, ub, narrow_ ? 3072 : 2048);
        PipeBarrier<PIPE_ALL>();
        LoadData(a_.Get<int8_t>(), left, {0, static_cast<uint8_t>(narrow_ ? 6 : 4), 1, 0, 0, false, 0});
        LoadData(b_.Get<uint8_t>(), right, {0, 1, 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void AccumulateCube(bool init) {
        auto c = c_.Get<int32_t>();
        auto a = a_.Get<int8_t>();
        auto b = b_.Get<uint8_t>();
        // Two separate I32 dots retain main's FP16 rounding for each component.
        mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(),
                  (__ca__ int8_t*)a.GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
                  0, 16, 64, 16, 0, false, false, init);
        mad_s8s4((__cc__ int32_t*)c[256].GetPhyAddr(),
                  (__ca__ int8_t*)a[1024].GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
                  0, 16, 64, 16, 0, false, false, init);
        if (narrow_) {
            mad_s8s4((__cc__ int32_t*)c[512].GetPhyAddr(),
                      (__ca__ int8_t*)a[2048].GetPhyAddr(), (__cb__ void*)b.GetPhyAddr(),
                      0, 16, 64, 16, 0, false, false, init);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Dequant(LocalTensor<half> dst, LocalTensor<int32_t> src,
                                   uint64_t bits) {
        FixpipeParamsV220 fp{};
        fp.nSize = 16;
        fp.mSize = 16;
        fp.srcStride = 16;
        fp.dstStride = 16;
        fp.quantPre = QuantMode_t::DEQF16;
        fp.deqScalar = bits;
        auto relay = relay_.Get<half>();
        Fixpipe<half, int32_t, CFG_ROW_MAJOR>(relay, src, fp);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst, relay, 256);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Tile(uint32_t expert, uint32_t row, uint32_t valid, uint32_t col) {
        uint32_t width = k_ / groups_;
        uint32_t panelStart = col / maxN_ * maxN_;
        narrow_ = maxN_ <= 512 && (maxN_ < 64 || n_ - panelStart < 64);
        auto halfs = work_.Get<half>();
        auto h = halfs[1536];
        auto l = halfs[1792];
        auto sc = halfs[2048];
        auto acc = halfs[2064];
        auto c = c_.Get<int32_t>();
        for (uint32_t q = 0; q < groups_; ++q) {
            for (uint32_t kk = 0; kk < width; kk += 64) {
                LoadInputs(expert, row, valid, col, q * width + kk);
                AccumulateCube(kk == 0);
            }
            Dequant(h, c, 0x3d800000ULL); // exact 1/16
            Dequant(l, c[256], 0x3b800000ULL); // exact 1/256
            if (narrow_) {
                auto correction = halfs[3072];
                Dequant(correction, c[512], 0x3b800000ULL);
                Add(l,l,correction,256);
                PipeBarrier<PIPE_ALL>();
            }
            Sub(h, h, l, 256);
            uint64_t base = (static_cast<uint64_t>(expert) * groups_ + q) * n_ + col;
            DataCopy(sc, scale_[base], 16);
            PipeBarrier<PIPE_ALL>();
            Muls(sc, sc, static_cast<half>(256.0f), 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t m = 0; m < valid; ++m) {
                if (q == 0) Mul(acc[m * 16], h[m * 16], sc, 16);
                else MulAddDst(acc[m * 16], h[m * 16], sc, 16);
            }
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t m = 0; m < valid; ++m) {
            half t = static_cast<half>(1.0f);
            if (tokenMode_ != 0) t = tokenScale_.GetValue(tokenMode_ == 2 ? 0 : row + m);
            Muls(acc[m * 16], acc[m * 16], t, 16);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < valid; ++m) {
            DataCopy(y_[static_cast<uint64_t>(row + m) * n_ + col], acc[m * 16], 16);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
}
#endif

extern "C" __global__ __aicore__ void quant_batch_matmul_v4444(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    if (data.params.M == 1 && data.params.N == 248320 && data.params.K == 2048 &&
        data.params.batch == 1 && data.params.quantGroupNum == 8 && data.params.hasPertoken != 0) {
        HeadX90::Head head;
        head.Run(x, w, scale, tokens, y);
        return;
    }
    if (data.params.M == 64 && data.params.N == 8192 && data.params.K == 2048 &&
        data.params.batch == 1 && data.params.quantGroupNum == 8 && data.params.hasPertoken != 0) {
        QkvX90::Qkv qkv;
        qkv.Run(x, w, scale, tokens, y);
        return;
    }
    QLinearX90::QuantLinear op;
    op.Run(x, w, scale, tokens, y, data.params);
}
