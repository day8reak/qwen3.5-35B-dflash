#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "lib/matmul/bmm_tiling.h"
#include "mat_mul_fp16_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
void PrintShape(const char *label, const gert::Shape &shape)
{
    std::fprintf(stderr, "[MatMulFp16] %s=[", label);
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        std::fprintf(stderr, "%s%lld", index == 0U ? "" : ",",
            static_cast<long long>(shape.GetDim(index)));
    }
    std::fprintf(stderr, "]\n");
}

bool IsSupportedShape(uint64_t m, uint64_t k, uint64_t n)
{
    if ((m < 1U || m > 4U) && m != 8U && m != 16U && m != 64U) {
        return false;
    }
    if (k == 5120U) {
        return m == 16U && n == 1024U;
    }
    if (k == 1024U) {
        if (n == 248320U) {
            return m <= 4U;
        }
        return n == 16U || n == 512U || n == 2048U || n == 3584U ||
            n == 4096U || n == 6144U;
    }
    return (k == 2048U || k == 3584U) && n == 1024U;
}

bool ExtractShape(const gert::Shape &xShape, const gert::Shape &weightShape,
                  uint64_t &batchCount, uint64_t &m, uint64_t &k,
                  uint64_t &n, bool &batched, bool &transposeB)
{
    if (xShape.GetDimNum() < 2U) {
        return false;
    }
    const int64_t xK = xShape.GetDim(xShape.GetDimNum() - 1U);
    if (xK <= 0) {
        return false;
    }

    if (weightShape.GetDimNum() == 2U) {
        const int64_t weightN = weightShape.GetDim(0U);
        const int64_t weightK = weightShape.GetDim(1U);
        if (weightN <= 0 || weightK != xK) {
            return false;
        }
        batchCount = 1U;
        m = 1U;
        for (size_t index = 0; index + 1U < xShape.GetDimNum(); ++index) {
            const int64_t dim = xShape.GetDim(index);
            if (dim <= 0) {
                return false;
            }
            m *= static_cast<uint64_t>(dim);
        }
        k = static_cast<uint64_t>(xK);
        n = static_cast<uint64_t>(weightN);
        batched = false;
        transposeB = true;
        return IsSupportedShape(m, k, n);
    }

    if (xShape.GetDimNum() < 3U ||
        weightShape.GetDimNum() != xShape.GetDimNum()) {
        return false;
    }
    const size_t rank = xShape.GetDimNum();
    batchCount = 1U;
    for (size_t index = 0; index + 2U < rank; ++index) {
        const int64_t xDim = xShape.GetDim(index);
        const int64_t weightDim = weightShape.GetDim(index);
        if (xDim <= 0 || weightDim != xDim) {
            return false;
        }
        batchCount *= static_cast<uint64_t>(xDim);
    }
    const int64_t xM = xShape.GetDim(rank - 2U);
    const int64_t weightDim0 = weightShape.GetDim(rank - 2U);
    const int64_t weightDim1 = weightShape.GetDim(rank - 1U);
    if (xM <= 0 || weightDim0 <= 0 || weightDim1 <= 0) {
        return false;
    }
    m = static_cast<uint64_t>(xM);
    k = static_cast<uint64_t>(xK);
    if (weightDim1 == xK && weightDim0 != xK) {
        transposeB = true;
        n = static_cast<uint64_t>(weightDim0);
    } else if (weightDim0 == xK && weightDim1 != xK) {
        transposeB = false;
        n = static_cast<uint64_t>(weightDim1);
    } else {
        return false;
    }
    batched = true;
    return batchCount == 8U && m == 16U &&
        ((k == 256U && n == 2080U) ||
         (!transposeB && k == 2080U && n == 256U));
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFuncImpl(
    gert::TilingContext *context, bool outputFp32)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *xStorage = context->GetInputShape(0);
    const auto *weightStorage = context->GetInputShape(1);
    if (xStorage == nullptr || weightStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t batchCount = 0U;
    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    bool batched = false;
    bool transposeB = true;
    if (!ExtractShape(xStorage->GetOriginShape(),
                      weightStorage->GetOriginShape(), batchCount, m, k, n,
                      batched, transposeB)) {
        std::printf("[MatMulFp16] unsupported x/weight shape\n");
        return ge::GRAPH_FAILED;
    }
    if (outputFp32 && m < 16U) {
        std::fprintf(stderr,
            "[MatMulFp16Fp32] padded decoder shapes are unsupported\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t coreCount = platform.GetCoreNumAic();
    std::fprintf(stderr,
        "[MatMulFp16] input B=%llu M=%llu K=%llu N=%llu transB=%u cores=%u\n",
        static_cast<unsigned long long>(batchCount),
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n), transposeB ? 1U : 0U, coreCount);
    if (coreCount == 0U) {
        return ge::GRAPH_FAILED;
    }

    matmul_tiling::MultiCoreMatmulTiling engine(platform);
    const uint64_t computeM = m < 16U ? 16U : m;
    int32_t status = engine.SetAType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT16, false);
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetAType failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }
    status = engine.SetBType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT16, transposeB);
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetBType failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }
    status = engine.SetCType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        outputFp32 ? matmul_tiling::DataType::DT_FLOAT :
                     matmul_tiling::DataType::DT_FLOAT16);
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetCType failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }
    status = engine.SetShape(static_cast<int32_t>(computeM),
        static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetShape failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }
    status = engine.SetOrgShape(static_cast<int32_t>(computeM),
        static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetOrgShape failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }
    status = engine.SetDim(static_cast<int32_t>(coreCount));
    if (status != 0) {
        std::fprintf(stderr, "[MatMulFp16] SetDim failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }

    MatMulFp16TilingData tiling;
    const int64_t tilingStatus = engine.GetTiling(tiling.cubeTiling);
    if (tilingStatus < 0) {
        std::fprintf(stderr,
            "[MatMulFp16] GetTiling failed: status=%lld M=%llu K=%llu N=%llu\n",
            static_cast<long long>(tilingStatus),
            static_cast<unsigned long long>(m),
            static_cast<unsigned long long>(k),
            static_cast<unsigned long long>(n));
        return ge::GRAPH_FAILED;
    }

    int32_t blockDim = 0;
    int32_t mBlocks = 0;
    int32_t nBlocks = 0;
    status = engine.GetCoreNum(blockDim, mBlocks, nBlocks);
    if (status != 0 || blockDim <= 0 || mBlocks <= 0 || nBlocks <= 0) {
        std::fprintf(stderr,
            "[MatMulFp16] GetCoreNum failed: status=%d dim=%d grid=%dx%d\n",
            status, blockDim, mBlocks, nBlocks);
        return ge::GRAPH_FAILED;
    }
    const uint64_t blocksPerBatch =
        static_cast<uint64_t>(mBlocks) * static_cast<uint64_t>(nBlocks);
    if (static_cast<uint64_t>(blockDim) != blocksPerBatch ||
        batchCount > UINT32_MAX / blocksPerBatch) {
        std::fprintf(stderr,
            "[MatMulFp16] invalid batch grid: dim=%d grid=%dx%d batches=%llu\n",
            blockDim, mBlocks, nBlocks,
            static_cast<unsigned long long>(batchCount));
        return ge::GRAPH_FAILED;
    }
    if (m < 16U && mBlocks != 1) {
        std::fprintf(stderr,
            "[MatMulFp16] padded decoder requires one M block, got %d\n",
            mBlocks);
        return ge::GRAPH_FAILED;
    }
    matmul_tiling::SysTilingTempBufSize tempSizes;
    status = MultiCoreMatmulGetTmpBufSize(tiling.cubeTiling, tempSizes);
    if (status != 0) {
        std::fprintf(stderr,
            "[MatMulFp16] GetTmpBufSize failed: status=%d ub=%d l1=%d l0c=%d\n",
            status, tempSizes.ubSize, tempSizes.l1Size, tempSizes.l0cSize);
        return ge::GRAPH_FAILED;
    }
    const uint64_t localWorkspace =
        static_cast<uint64_t>(tiling.cubeTiling.get_baseM()) *
        static_cast<uint64_t>(tiling.cubeTiling.get_baseN()) *
        (outputFp32 ? sizeof(float) : sizeof(uint16_t)) + 32U;
    const uint64_t padUbSize = m < 16U ? computeM * k * sizeof(uint16_t) : 0U;
    uint64_t ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (localWorkspace + padUbSize > ubSize ||
        localWorkspace > UINT32_MAX || padUbSize > UINT32_MAX) {
        std::fprintf(stderr,
            "[MatMulFp16] local workspace too large: required=%llu ub=%llu\n",
            static_cast<unsigned long long>(localWorkspace + padUbSize),
            static_cast<unsigned long long>(ubSize));
        return ge::GRAPH_FAILED;
    }

    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_computeM(static_cast<uint32_t>(computeM));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_batchCount(static_cast<uint32_t>(batchCount));
    tiling.set_batched(batched ? 1U : 0U);
    tiling.set_transposeB(transposeB ? 1U : 0U);
    tiling.set_mBlocks(static_cast<uint32_t>(mBlocks));
    tiling.set_nBlocks(static_cast<uint32_t>(nBlocks));
    tiling.set_tmpUbSize(static_cast<uint32_t>(localWorkspace));
    tiling.set_padUbSize(static_cast<uint32_t>(padUbSize));
    const uint64_t systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    tiling.set_systemWorkspaceSize(systemWorkspaceSize);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(batchCount * blocksPerBatch));
    const uint64_t paddedWorkspace = m < 16U ?
        (computeM * k + computeM * n) * sizeof(uint16_t) : 0U;
    if (systemWorkspaceSize > UINT64_MAX - paddedWorkspace) {
        return ge::GRAPH_FAILED;
    }
    context->GetWorkspaceSizes(1)[0] = systemWorkspaceSize + paddedWorkspace;
    std::printf("[MatMulFp16] B=%llu M=%llu computeM=%llu K=%llu N=%llu "
                "transB=%u blockDim=%llu grid=%dx%d single=%ux%u "
                "tmpUb=%d padUb=%d workspace=%llu\n",
        static_cast<unsigned long long>(batchCount),
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(computeM),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n), transposeB ? 1U : 0U,
        static_cast<unsigned long long>(batchCount * blocksPerBatch),
        mBlocks, nBlocks,
        tiling.cubeTiling.get_singleCoreM(),
        tiling.cubeTiling.get_singleCoreN(),
        static_cast<int>(localWorkspace), static_cast<int>(padUbSize),
        static_cast<unsigned long long>(systemWorkspaceSize + paddedWorkspace));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    return TilingFuncImpl(context, false);
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *weightShape = context->GetInputShape(1);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || weightShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    uint64_t batchCount = 0U;
    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    bool batched = false;
    bool transposeB = true;
    if (!ExtractShape(*xShape, *weightShape, batchCount, m, k, n, batched,
                      transposeB)) {
        std::fprintf(stderr, "[MatMulFp16] InferShape rejected inputs\n");
        PrintShape("x", *xShape);
        PrintShape("weight", *weightShape);
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    yShape->SetDim(yShape->GetDimNum() - 1U, static_cast<int64_t>(n));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != DT_FLOAT16 ||
        context->GetInputDataType(1) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {
class MatMulFp16 : public OpDef {
public:
    explicit MatMulFp16(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(MatMulFp16);
}  // namespace ops
