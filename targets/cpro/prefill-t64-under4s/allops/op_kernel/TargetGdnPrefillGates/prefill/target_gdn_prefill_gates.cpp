#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Heads = 32;
constexpr uint32_t TileRows = 16;
constexpr uint32_t Elements = Heads * TileRows;

// For u = exp(-abs(x)), z = u/(2+u) is at most 1/3. The odd series for
// log1p(u) converges without subtracting nearly equal FP32 values.
__aicore__ inline void Softplus(LocalTensor<float> x, LocalTensor<float> u,
                                LocalTensor<float> z, LocalTensor<float> square,
                                LocalTensor<float> result) {
    Abs(u, x, Elements);
    PipeBarrier<PIPE_V>();
    Muls(u, u, -1.0f, Elements);
    PipeBarrier<PIPE_V>();
    Exp(u, u, Elements);
    PipeBarrier<PIPE_V>();
    Adds(z, u, 2.0f, Elements);
    PipeBarrier<PIPE_V>();
    Div(z, u, z, Elements);
    PipeBarrier<PIPE_V>();
    Mul(square, z, z, Elements);
    Duplicate(result, 1.0f / 19.0f, Elements);
    PipeBarrier<PIPE_V>();
    for (int degree = 17; degree >= 1; degree -= 2) {
        Mul(result, result, square, Elements);
        PipeBarrier<PIPE_V>();
        Adds(result, result, 1.0f / static_cast<float>(degree), Elements);
        PipeBarrier<PIPE_V>();
    }
    Mul(result, result, z, Elements);
    PipeBarrier<PIPE_V>();
    Muls(result, result, 2.0f, Elements);
    Maxs(x, x, 0.0f, Elements);
    PipeBarrier<PIPE_V>();
    Add(result, result, x, Elements);
    PipeBarrier<PIPE_V>();
}
}

extern "C" __global__ __aicore__ void target_gdn_prefill_gates(
    GM_ADDR aPtr, GM_ADDR bPtr, GM_ADDR biasPtr, GM_ADDR factorPtr,
    GM_ADDR gPtr, GM_ADDR betaPtr, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    GlobalTensor<half> a, b, bias, beta;
    GlobalTensor<float> factor, g;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(aPtr));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bPtr));
    bias.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasPtr));
    factor.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factorPtr));
    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gPtr));
    beta.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(betaPtr));

    TPipe pipe;
    TBuf<TPosition::VECCALC> vectors, halfVectors, perHead, maskBuffer;
    pipe.InitBuffer(vectors, 6 * Elements * sizeof(float));
    pipe.InitBuffer(halfVectors, 3 * Elements * sizeof(half));
    pipe.InitBuffer(perHead, 3 * Heads * sizeof(float));
    pipe.InitBuffer(maskBuffer, Elements / 8);
    auto x = vectors.Get<float>();
    auto u = x[Elements];
    auto z = x[2 * Elements];
    auto square = x[3 * Elements];
    auto result = x[4 * Elements];
    auto ones = x[5 * Elements];
    auto aHalf = halfVectors.Get<half>();
    auto bHalf = aHalf[Elements];
    auto rounded = aHalf[2 * Elements];
    auto biasFloat = perHead.Get<float>();
    auto factorFloat = biasFloat[Heads];
    auto biasHalf = biasFloat[2 * Heads].ReinterpretCast<half>();
    auto mask = maskBuffer.Get<uint8_t>();

    DataCopy(biasHalf, bias, Heads);
    DataCopy(factorFloat, factor, Heads);
    Duplicate(ones, 1.0f, Elements);
    PipeBarrier<PIPE_ALL>();
    Cast(biasFloat, biasHalf, RoundMode::CAST_NONE, Heads);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < config.rows; row += TileRows) {
        const uint32_t offset = row * Heads;
        DataCopy(aHalf, a[offset], Elements);
        DataCopy(bHalf, b[offset], Elements);
        PipeBarrier<PIPE_ALL>();
        Cast(x, aHalf, RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < TileRows; ++r) {
            Add(x[r * Heads], x[r * Heads], biasFloat, Heads);
        }
        PipeBarrier<PIPE_V>();
        Softplus(x, u, z, square, result);
        for (uint32_t r = 0; r < TileRows; ++r) {
            Mul(result[r * Heads], result[r * Heads], factorFloat, Heads);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g[offset], result, Elements);

        // Preserve the existing sigmoid's FP32 evaluation, FP16 rounding and
        // input NaN payload while sharing the gate tile's on-chip storage.
        Compare(mask, bHalf, bHalf, CMPMODE::EQ, Elements);
        Cast(x, bHalf, RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        Muls(x, x, -1.0f, Elements);
        PipeBarrier<PIPE_V>();
        Mins(x, x, 20.0f, Elements);
        PipeBarrier<PIPE_V>();
        Exp(x, x, Elements);
        PipeBarrier<PIPE_V>();
        Adds(x, x, 1.0f, Elements);
        PipeBarrier<PIPE_V>();
        Div(u, ones, x, Elements);
        PipeBarrier<PIPE_V>();
        Cast(rounded, u, RoundMode::CAST_RINT, Elements);
        PipeBarrier<PIPE_V>();
        Select(aHalf, mask, rounded, bHalf, SELMODE::VSEL_TENSOR_TENSOR_MODE, Elements);
        PipeBarrier<PIPE_ALL>();
        DataCopy(beta[offset], aHalf, Elements);
        PipeBarrier<PIPE_ALL>();
    }
}
