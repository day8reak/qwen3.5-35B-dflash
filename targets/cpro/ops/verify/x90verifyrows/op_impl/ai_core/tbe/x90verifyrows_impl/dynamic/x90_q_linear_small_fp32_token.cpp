#ifndef X90_QKV8K_MIXED_S8S4_H
#define X90_QKV8K_MIXED_S8S4_H
#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
template<uint32_t K, uint32_t N>
class Qkv {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y, uint32_t rows) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ float*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        pipe.InitBuffer(work_, 24576);
        pipe.InitBuffer(lhs_, k_ * 16);
        pipe.InitBuffer(rhs_, 8192);
        pipe.InitBuffer(relay_, 4096);
        pipe.InitBuffer(a_, 8192);
        pipe.InitBuffer(b_, 8192);
        pipe.InitBuffer(c_, 8192);
        for (uint32_t row = GetBlockIdx() * 16; row < rows; row += GetBlockNum() * 16) {
            PackActivation(row, 16);
            for (uint32_t col = 0; col < n_; col += 64) {
                Tile(0, row, 16, col, N < 64 ? N : 64);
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
    GlobalTensor<float> tokenScale_;
    GlobalTensor<half> y_;
    static constexpr uint32_t k_ = K, n_ = N, groups_ = K / 256;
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
        for (uint32_t g = 0; g < groups_; ++g) {
            Cube(expert, col, cols, 256*g, 256, true);
            ExportDot(dots, cols);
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
        }
        auto tokenFloat = work[3968];
        DataCopy(tokenFloat, tokenScale_[row], 16);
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
    }
};
}
#endif


extern "C" __global__ __aicore__ void x90_q_linear_small_fp32_token(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 256) {
        QkvX90::Qkv<2048,256> op; op.Run(x,w,scale,tokens,y,t.rows);
    } else if (t.k == 2048 && t.n == 32) {
        QkvX90::Qkv<2048,32> op; op.Run(x,w,scale,tokens,y,t.rows);
    } else if (t.k == 2048 && t.n == 512) {
        QkvX90::Qkv<2048,512> op; op.Run(x,w,scale,tokens,y,t.rows);
    } else if (t.k == 512 && t.n == 2048) {
        QkvX90::Qkv<512,2048> op; op.Run(x,w,scale,tokens,y,t.rows);
    }
}
