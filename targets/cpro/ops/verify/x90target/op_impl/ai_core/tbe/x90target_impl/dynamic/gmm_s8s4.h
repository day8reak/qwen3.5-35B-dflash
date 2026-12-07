#ifndef X90_GMM_MIXED_S8S4_H
#define X90_GMM_MIXED_S8S4_H
#include "kernel_operator.h"
namespace GmmX90 {
using namespace AscendC;
class GroupedInt8 {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR counts, GM_ADDR tokenScale, GM_ADDR y, const GMMBaseParamsV555& p) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ uint64_t*)scale);
        counts_.SetGlobalBuffer((__gm__ int32_t*)counts);
        tokenScale_.SetGlobalBuffer((__gm__ half*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        k_ = p.k;
        n_ = p.n;
        groups_ = p.quantGroupNum;
        TPipe pipe;
        pipe.InitBuffer(work_, 16384);
        pipe.InitBuffer(lhs_, k_ * 32);
        pipe.InitBuffer(rhs_, 8192);
        pipe.InitBuffer(relay_, 2048);
        pipe.InitBuffer(a_, 8192);
        pipe.InitBuffer(b_, 8192);
        pipe.InitBuffer(c_, 8192);
        uint32_t rowBase = 0;
        uint32_t taskBase = 0;
        uint32_t cores = GetBlockNum();
        for (uint32_t e = 0; e < p.groupNum; ++e) {
            uint32_t count = counts_.GetValue(e);
            uint32_t total = (count + 15) / 16;
            uint32_t first = (GetBlockIdx() + cores - taskBase % cores) % cores;
            for (uint32_t tile = first; tile < total; tile += cores) {
                uint32_t row = tile * 16;
                uint32_t valid = count - row < 16 ? count - row : 16;
                PackActivation(rowBase + row, valid);
                for (uint32_t col = 0; col < n_; col += 64) {
                    uint32_t cols = n_ - col < 64 ? n_ - col : 64;
                    Tile(e, rowBase + row, valid, col, cols);
                }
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
    GlobalTensor<uint64_t> scale_;
    GlobalTensor<int32_t> counts_;
    GlobalTensor<half> tokenScale_, y_;
    uint32_t k_, n_, groups_;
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
        DataCopy(weight, w_[wOff], {static_cast<uint16_t>(span / 64),
            static_cast<uint16_t>(cols), static_cast<uint16_t>(n_ - cols), 0});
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
            auto sf = work_.Get<float>()[2352];
            for (uint32_t j = 0; j < cols; ++j) {
                union { uint32_t bits; float f; } val;
                val.bits = static_cast<uint32_t>(scale_.GetValue(base + j));
                sf.SetValue(j, val.f * 256.0f);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(sc, sf, RoundMode::CAST_NONE, cols);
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
