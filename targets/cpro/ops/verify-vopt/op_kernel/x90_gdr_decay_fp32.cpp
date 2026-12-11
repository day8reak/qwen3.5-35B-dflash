#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void x90_gdr_decay_fp32(
    GM_ADDR ap, GM_ADDR bp, GM_ADDR fp, GM_ADDR op, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    TPipe pipe;
    TBuf<TPosition::VECCALC> b;
    pipe.InitBuffer(b, 16384);
    GlobalTensor<half> a, bias;
    GlobalTensor<float> factor, y;
    a.SetGlobalBuffer((__gm__ half*)ap);
    bias.SetGlobalBuffer((__gm__ half*)bp);
    factor.SetGlobalBuffer((__gm__ float*)fp);
    y.SetGlobalBuffer((__gm__ float*)op);
    auto w = b.Get<float>();
    auto x = w; auto u = w[256]; auto z = w[512]; auto zz = w[768];
    auto poly = w[1024]; auto result = w[1280];
    auto b32 = w[1536]; auto f32 = w[1568];
    auto h = w[1600].ReinterpretCast<half>();
    auto bh = w[1792].ReinterpretCast<half>();
    DataCopy(bh, bias, 32);
    DataCopy(f32, factor, 32);
    PipeBarrier<PIPE_ALL>();
    Cast(b32, bh, RoundMode::CAST_NONE, 32);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t start = 0; start < t.rows; start += 8) {
        uint32_t rows = (t.rows - start < 8) ? (t.rows - start) : 8u;
        uint32_t n = rows * 32;
        DataCopy(h, a[start * 32], n);
        PipeBarrier<PIPE_ALL>();
        Cast(x, h, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < rows; row++) Add(x[row * 32], x[row * 32], b32, 32);
        PipeBarrier<PIPE_V>();
        Abs(u, x, n);
        Muls(u, u, -1.0f, n);
        Exp(u, u, n);
        Adds(z, u, 2.0f, n);
        Div(z, u, z, n);
        Mul(zz, z, z, n);
        Duplicate(poly, 1.0f / 19.0f, n);
        for (int odd = 17; odd >= 1; odd -= 2) {
            Mul(poly, poly, zz, n);
            Adds(poly, poly, 1.0f / static_cast<float>(odd), n);
        }
        Mul(result, poly, z, n);
        Muls(result, result, 2.0f, n);
        Maxs(x, x, 0.0f, n);
        Add(result, result, x, n);
        for (uint32_t row = 0; row < rows; row++) Mul(result[row * 32], result[row * 32], f32, 32);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[start * 32], result, n);
        PipeBarrier<PIPE_ALL>();
    }
}
