#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"

using namespace AscendC;

namespace {
using AType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using BType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, true>;
using CType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, float, false>;
using BiasType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using MatrixMatmul = matmul_asc::Matmul<
    AType, BType, CType, BiasType, CFG_MDL>;
}  // namespace

extern "C" __global__ __aicore__ void mat_mul_fp16_acc_fp32(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() != 0) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> tmpBuffer;
    TBuf<TPosition::VECCALC> partialFloatBuffer;
    TBuf<TPosition::VECCALC> accumFloatBuffer;
    TBuf<TPosition::VECCALC> outputHalfBuffer;
    pipe.InitBuffer(tmpBuffer, tilingData.tmpUbSize);
    pipe.InitBuffer(partialFloatBuffer, tilingData.partialFloatUbSize);
    pipe.InitBuffer(accumFloatBuffer, tilingData.accumFloatUbSize);
    pipe.InitBuffer(outputHalfBuffer, tilingData.outputHalfUbSize);

    const uint64_t xElements =
        static_cast<uint64_t>(tilingData.m) * tilingData.k;
    const uint64_t weightElements =
        static_cast<uint64_t>(tilingData.n) * tilingData.k;
    const uint64_t yElements =
        static_cast<uint64_t>(tilingData.m) * tilingData.n;
    const uint64_t tileElements =
        static_cast<uint64_t>(tilingData.m) * tilingData.tileN;

    GlobalTensor<half> xGm;
    GlobalTensor<half> weightGm;
    GlobalTensor<half> yGm;
    GlobalTensor<float> partialGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), xElements);
    weightGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ half *>(weight), weightElements);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), yElements);
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
        workspace + tilingData.systemWorkspaceSize), tileElements);

    auto localWorkspace = tmpBuffer.Get<uint8_t>();
    auto partialFloat = partialFloatBuffer.Get<float>();
    auto accumFloat = accumFloatBuffer.Get<float>();
    auto outputHalf = outputHalfBuffer.Get<half>();

    MatrixMatmul mm;
    REGIST_MATMUL_OBJ(
        &pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTiling);
    for (uint32_t nStart = 0U; nStart < tilingData.n;
         nStart += tilingData.tileN) {
        const uint32_t currentN =
            tilingData.n - nStart < tilingData.tileN ?
            tilingData.n - nStart : tilingData.tileN;
        const uint32_t currentElements = tilingData.m * currentN;
        mm.SetOrgShape(tilingData.m, currentN, tilingData.k,
            tilingData.k, currentN);
        for (uint32_t kStart = 0U; kStart < tilingData.k;
             kStart += tilingData.chunkK) {
            const uint32_t currentK =
                tilingData.k - kStart < tilingData.chunkK ?
                tilingData.k - kStart : tilingData.chunkK;
            mm.SetSingleShape(tilingData.m, currentN, currentK);
            mm.SetTensorA(xGm[kStart], false);
            mm.SetTensorB(weightGm[
                static_cast<uint64_t>(nStart) * tilingData.k + kStart], true);
            mm.SetLocalWorkspace(localWorkspace);
            mm.template IterateAll<true>(partialGm);
            pipe_barrier(PIPE_ALL);
            DataCopy(partialFloat, partialGm, currentElements);
            pipe_barrier(PIPE_ALL);
            if (kStart == 0U) {
                DataCopy(accumFloat, partialFloat, currentElements);
            } else {
                Add(accumFloat, accumFloat, partialFloat, currentElements);
            }
            pipe_barrier(PIPE_ALL);
        }
        Cast<half, float>(outputHalf, accumFloat,
            RoundMode::CAST_RINT, currentElements);
        pipe_barrier(PIPE_ALL);
        for (uint32_t row = 0U; row < tilingData.m; ++row) {
            DataCopy(yGm[static_cast<uint64_t>(row) * tilingData.n + nStart],
                outputHalf[static_cast<uint64_t>(row) * currentN], currentN);
        }
        pipe_barrier(PIPE_ALL);
    }
    mm.End();
}
