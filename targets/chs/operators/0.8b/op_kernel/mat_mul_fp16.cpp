#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"

using namespace AscendC;

namespace {
using AType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using BTransposedType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, true>;
using BNormalType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using CType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using BiasType = matmul_asc::MatmulType<
    TPosition::GM, CubeFormat::ND, half, false>;
using MatrixMatmul = matmul_asc::Matmul<
    AType, BTransposedType, CType, BiasType, CFG_MDL>;
using MatrixMatmulNN = matmul_asc::Matmul<
    AType, BNormalType, CType, BiasType, CFG_MDL>;

template <bool kTransposeB, typename MatmulType>
__aicore__ inline void RunMatmul(
    MatmulType &mm, GlobalTensor<half> &xGm,
    GlobalTensor<half> &weightGm, GlobalTensor<half> &yGm,
    LocalTensor<uint8_t> &workspace,
    uint32_t m, uint32_t n, uint32_t k,
    uint64_t xBase, uint64_t weightBase, uint64_t yBase,
    uint32_t mStart, uint32_t nStart,
    uint32_t currentM, uint32_t currentN)
{
    mm.SetOrgShape(m, n, k);
    mm.SetSingleShape(currentM, currentN, k);
    mm.SetTensorA(xGm[xBase + static_cast<uint64_t>(mStart) * k], false);
    const uint64_t weightOffset = kTransposeB ?
        weightBase + static_cast<uint64_t>(nStart) * k :
        weightBase + nStart;
    mm.SetTensorB(weightGm[weightOffset], kTransposeB);
    mm.SetLocalWorkspace(workspace);
    mm.template IterateAll<true>(
        yGm[yBase + static_cast<uint64_t>(mStart) * n + nStart]);
    mm.End();
}
}  // namespace

extern "C" __global__ __aicore__ void mat_mul_fp16(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blocksPerBatch =
        tilingData.mBlocks * tilingData.nBlocks;
    const uint32_t totalBlocks = tilingData.batchCount * blocksPerBatch;
    if (block >= totalBlocks) {
        return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> tmpBuffer;
    TBuf<TPosition::VECCALC> padBuffer;
    pipe.InitBuffer(tmpBuffer, tilingData.tmpUbSize);
    if (tilingData.padUbSize != 0U) {
        pipe.InitBuffer(padBuffer, tilingData.padUbSize);
    }

    const uint32_t batchIndex = block / blocksPerBatch;
    const uint32_t batchBlock = block % blocksPerBatch;
    const uint32_t mBlock = batchBlock / tilingData.nBlocks;
    const uint32_t nBlock = batchBlock % tilingData.nBlocks;
    const uint32_t singleM = tilingData.cubeTiling.singleCoreM;
    const uint32_t singleN = tilingData.cubeTiling.singleCoreN;
    const uint32_t mStart = mBlock * singleM;
    const uint32_t nStart = nBlock * singleN;
    const uint32_t currentM =
        mStart + singleM <= tilingData.computeM ?
        singleM : tilingData.computeM - mStart;
    const uint32_t currentN =
        nStart + singleN <= tilingData.n ? singleN : tilingData.n - nStart;

    GlobalTensor<half> xGm;
    GlobalTensor<half> weightGm;
    GlobalTensor<half> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x),
        static_cast<uint64_t>(tilingData.batchCount) * tilingData.m *
        tilingData.k);
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight),
        static_cast<uint64_t>(tilingData.batchCount) * tilingData.n *
        tilingData.k);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y),
        static_cast<uint64_t>(tilingData.batchCount) * tilingData.m *
        tilingData.n);

    const uint64_t xBase =
        static_cast<uint64_t>(batchIndex) * tilingData.m * tilingData.k;
    const uint64_t weightBase =
        static_cast<uint64_t>(batchIndex) * tilingData.n * tilingData.k;
    const uint64_t yBase =
        static_cast<uint64_t>(batchIndex) * tilingData.m * tilingData.n;

    auto localWorkspace = tmpBuffer.Get<uint8_t>();
    if (tilingData.m < 16U) {
        const uint64_t paddedXElements =
            static_cast<uint64_t>(tilingData.computeM) * tilingData.k;
        const uint64_t paddedYElements =
            static_cast<uint64_t>(tilingData.computeM) * tilingData.n;
        auto *customWorkspace = reinterpret_cast<__gm__ half *>(
            workspace + tilingData.systemWorkspaceSize);
        GlobalTensor<half> paddedXGm;
        GlobalTensor<half> paddedYGm;
        paddedXGm.SetGlobalBuffer(customWorkspace, paddedXElements);
        paddedYGm.SetGlobalBuffer(customWorkspace + paddedXElements,
            paddedYElements);

        auto padLocal = padBuffer.Get<half>();
        const uint64_t validXElements =
            static_cast<uint64_t>(tilingData.m) * tilingData.k;
        DataCopy(padLocal, xGm, validXElements);
        Duplicate(padLocal[validXElements], static_cast<half>(0.0f),
            paddedXElements - validXElements);
        pipe_barrier(PIPE_ALL);
        DataCopy(paddedXGm, padLocal, paddedXElements);
        pipe_barrier(PIPE_ALL);

        MatrixMatmul mm;
        REGIST_MATMUL_OBJ(
            &pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTiling);
        RunMatmul<true>(mm, paddedXGm, weightGm, paddedYGm, localWorkspace,
            tilingData.computeM, tilingData.n, tilingData.k,
            0U, 0U, 0U,
            mStart, nStart, currentM, currentN);
        pipe_barrier(PIPE_ALL);

        constexpr uint32_t kCopyChunk = 16384U;
        for (uint32_t row = 0U; row < tilingData.m; ++row) {
            for (uint32_t offset = 0U; offset < currentN; offset += kCopyChunk) {
                const uint32_t count = currentN - offset < kCopyChunk ?
                    currentN - offset : kCopyChunk;
                const uint64_t outputOffset =
                    static_cast<uint64_t>(row) * tilingData.n + nStart + offset;
                DataCopy(padLocal, paddedYGm[outputOffset], count);
                pipe_barrier(PIPE_ALL);
                DataCopy(yGm[outputOffset], padLocal, count);
                pipe_barrier(PIPE_ALL);
            }
        }
    } else {
        if (tilingData.transposeB != 0U) {
            MatrixMatmul mm;
            REGIST_MATMUL_OBJ(
                &pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTiling);
            RunMatmul<true>(mm, xGm, weightGm, yGm, localWorkspace,
                tilingData.m, tilingData.n, tilingData.k,
                xBase, weightBase, yBase,
                mStart, nStart, currentM, currentN);
        } else {
            MatrixMatmulNN mm;
            REGIST_MATMUL_OBJ(
                &pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTiling);
            RunMatmul<false>(mm, xGm, weightGm, yGm, localWorkspace,
                tilingData.m, tilingData.n, tilingData.k,
                xBase, weightBase, yBase,
                mStart, nStart, currentM, currentN);
        }
    }
}
