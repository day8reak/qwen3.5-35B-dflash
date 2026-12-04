#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void mat_mul_fp16_batched_exact_fp32(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t batchIndex = static_cast<uint32_t>(GetBlockIdx());
    if (batchIndex >= tilingData.batchCount) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> weightHalfBuffer;
    TBuf<TPosition::VECCALC> accumFloatBuffer;
    pipe.InitBuffer(weightHalfBuffer, tilingData.weightHalfUbSize);
    pipe.InitBuffer(accumFloatBuffer, tilingData.accumFloatUbSize);
    auto weightHalf = weightHalfBuffer.Get<half>();
    auto accumFloat = accumFloatBuffer.Get<float>();

    const uint64_t xBatchElements =
        static_cast<uint64_t>(tilingData.m) * tilingData.k;
    const uint64_t weightBatchElements =
        static_cast<uint64_t>(tilingData.k) * tilingData.n;
    const uint64_t yBatchElements =
        static_cast<uint64_t>(tilingData.m) * tilingData.n;
    const uint64_t xBase =
        static_cast<uint64_t>(batchIndex) * xBatchElements;
    const uint64_t weightBase =
        static_cast<uint64_t>(batchIndex) * weightBatchElements;
    const uint64_t yBase =
        static_cast<uint64_t>(batchIndex) * yBatchElements;

    GlobalTensor<half> xGm;
    GlobalTensor<half> weightGm;
    GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x),
        static_cast<uint64_t>(tilingData.batchCount) * xBatchElements);
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight),
        static_cast<uint64_t>(tilingData.batchCount) * weightBatchElements);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y),
        static_cast<uint64_t>(tilingData.batchCount) * yBatchElements);

    for (uint32_t nStart = 0U; nStart < tilingData.n;
         nStart += tilingData.tileN) {
        const uint32_t currentN =
            tilingData.n - nStart < tilingData.tileN ?
            tilingData.n - nStart : tilingData.tileN;
        const uint32_t currentElements = tilingData.m * currentN;
        Duplicate(accumFloat, 0.0f, currentElements);
        pipe_barrier(PIPE_ALL);

        for (uint32_t kIndex = 0U; kIndex < tilingData.k; ++kIndex) {
            DataCopy(weightHalf, weightGm[
                weightBase + static_cast<uint64_t>(kIndex) * tilingData.n +
                nStart], currentN);
            pipe_barrier(PIPE_ALL);
            for (uint32_t row = 0U; row < tilingData.m; ++row) {
                const half scalar = xGm.GetValue(
                    xBase + static_cast<uint64_t>(row) * tilingData.k +
                    kIndex);
                Axpy(accumFloat[static_cast<uint64_t>(row) * currentN],
                    weightHalf, scalar, static_cast<int32_t>(currentN));
            }
            pipe_barrier(PIPE_ALL);
        }

        for (uint32_t row = 0U; row < tilingData.m; ++row) {
            DataCopy(yGm[
                yBase + static_cast<uint64_t>(row) * tilingData.n + nStart],
                accumFloat[static_cast<uint64_t>(row) * currentN], currentN);
        }
        pipe_barrier(PIPE_ALL);
    }
}
