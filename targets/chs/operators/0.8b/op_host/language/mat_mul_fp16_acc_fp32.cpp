#include <cstdint>
#include <cstdio>

#include "lib/matmul/bmm_tiling.h"
#include "mat_mul_fp16_acc_fp32_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t kTileN = 256U;
constexpr uint64_t kChunkK = 16U;

bool IsSupportedLinear(uint64_t m, uint64_t k, uint64_t n)
{
    if (m != 16U) {
        return false;
    }
    if (k == 5120U) {
        return n == 1024U;
    }
    if (k == 1024U) {
        return n == 256U || n == 512U || n == 1024U || n == 2048U ||
               n == 3584U;
    }
    return (k == 2048U || k == 3584U) && n == 1024U;
}

bool ExtractLinearShape(const gert::Shape &xShape,
                        const gert::Shape &weightShape,
                        uint64_t &m, uint64_t &k, uint64_t &n)
{
    if (xShape.GetDimNum() < 2U || weightShape.GetDimNum() != 2U) {
        return false;
    }
    const int64_t xK = xShape.GetDim(xShape.GetDimNum() - 1U);
    const int64_t weightN = weightShape.GetDim(0U);
    const int64_t weightK = weightShape.GetDim(1U);
    if (xK <= 0 || weightN <= 0 || weightK != xK) {
        return false;
    }
    m = 1U;
    for (size_t index = 0; index + 1U < xShape.GetDimNum(); ++index) {
        const int64_t dimension = xShape.GetDim(index);
        if (dimension <= 0) {
            return false;
        }
        m *= static_cast<uint64_t>(dimension);
    }
    k = static_cast<uint64_t>(xK);
    n = static_cast<uint64_t>(weightN);
    return IsSupportedLinear(m, k, n) && n % kTileN == 0U &&
        k % kChunkK == 0U;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *xStorage = context->GetInputShape(0);
    const auto *weightStorage = context->GetInputShape(1);
    if (xStorage == nullptr || weightStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    if (!ExtractLinearShape(xStorage->GetOriginShape(),
                            weightStorage->GetOriginShape(), m, k, n)) {
        std::fprintf(stderr, "[MatMulFp16AccFp32] unsupported shape\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t coreCount = platform.GetCoreNumAic();
    if (coreCount == 0U) {
        return ge::GRAPH_FAILED;
    }

    matmul_tiling::MultiCoreMatmulTiling engine(platform);
    int32_t status = engine.SetAType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT16, false);
    if (status == 0) {
        status = engine.SetBType(matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT16, true);
    }
    if (status == 0) {
        status = engine.SetCType(matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT16);
    }
    if (status == 0) {
        status = engine.SetShape(static_cast<int32_t>(m),
            static_cast<int32_t>(kTileN), static_cast<int32_t>(kChunkK));
    }
    if (status == 0) {
        status = engine.SetOrgShape(static_cast<int32_t>(m),
            static_cast<int32_t>(kTileN), static_cast<int32_t>(k),
            static_cast<int32_t>(k));
    }
    if (status == 0) {
        status = engine.SetDim(1);
    }
    if (status != 0) {
        std::fprintf(stderr,
            "[MatMulFp16AccFp32] tiling setup failed: %d\n", status);
        return ge::GRAPH_FAILED;
    }

    MatMulFp16AccFp32TilingData tiling;
    if (engine.GetTiling(tiling.cubeTiling) < 0) {
        std::fprintf(stderr, "[MatMulFp16AccFp32] GetTiling failed\n");
        return ge::GRAPH_FAILED;
    }
    int32_t blockDim = 0;
    int32_t mBlocks = 0;
    int32_t nBlocks = 0;
    status = engine.GetCoreNum(blockDim, mBlocks, nBlocks);
    if (status != 0 || blockDim != 1 || mBlocks != 1 || nBlocks != 1) {
        std::fprintf(stderr,
            "[MatMulFp16AccFp32] unexpected grid: status=%d dim=%d %dx%d\n",
            status, blockDim, mBlocks, nBlocks);
        return ge::GRAPH_FAILED;
    }

    const uint64_t tileElements = m * kTileN;
    const uint64_t tmpUbSize =
        static_cast<uint64_t>(tiling.cubeTiling.get_baseM()) *
        static_cast<uint64_t>(tiling.cubeTiling.get_baseN()) *
        sizeof(uint16_t) + 32U;
    const uint64_t partialHalfUbSize = tileElements * sizeof(uint16_t);
    const uint64_t partialFloatUbSize = tileElements * sizeof(float);
    const uint64_t accumFloatUbSize = tileElements * sizeof(float);
    const uint64_t outputHalfUbSize = tileElements * sizeof(uint16_t);
    const uint64_t requiredUb = tmpUbSize + partialHalfUbSize +
        partialFloatUbSize + accumFloatUbSize + outputHalfUbSize;
    uint64_t ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (requiredUb > ubSize || requiredUb > UINT32_MAX) {
        std::fprintf(stderr,
            "[MatMulFp16AccFp32] UB requirement=%llu exceeds %llu\n",
            static_cast<unsigned long long>(requiredUb),
            static_cast<unsigned long long>(ubSize));
        return ge::GRAPH_FAILED;
    }

    const uint64_t systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    const uint64_t partialGmSize = partialHalfUbSize;
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_tileN(static_cast<uint32_t>(kTileN));
    tiling.set_chunkK(static_cast<uint32_t>(kChunkK));
    tiling.set_tmpUbSize(static_cast<uint32_t>(tmpUbSize));
    tiling.set_partialHalfUbSize(static_cast<uint32_t>(partialHalfUbSize));
    tiling.set_partialFloatUbSize(static_cast<uint32_t>(partialFloatUbSize));
    tiling.set_accumFloatUbSize(static_cast<uint32_t>(accumFloatUbSize));
    tiling.set_outputHalfUbSize(static_cast<uint32_t>(outputHalfUbSize));
    tiling.set_systemWorkspaceSize(systemWorkspaceSize);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(1U);
    context->GetWorkspaceSizes(1)[0] = systemWorkspaceSize + partialGmSize;
    std::printf(
        "[MatMulFp16AccFp32] M=%llu K=%llu N=%llu tileN=%llu "
        "chunkK=%llu chunks=%llu ub=%llu workspace=%llu\n",
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(kTileN),
        static_cast<unsigned long long>(kChunkK),
        static_cast<unsigned long long>(k / kChunkK),
        static_cast<unsigned long long>(requiredUb),
        static_cast<unsigned long long>(systemWorkspaceSize + partialGmSize));
    return ge::GRAPH_SUCCESS;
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
    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    if (!ExtractLinearShape(*xShape, *weightShape, m, k, n)) {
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
class MatMulFp16AccFp32 : public OpDef {
public:
    explicit MatMulFp16AccFp32(const char *name) : OpDef(name)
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

OP_ADD(MatMulFp16AccFp32);
}  // namespace ops
