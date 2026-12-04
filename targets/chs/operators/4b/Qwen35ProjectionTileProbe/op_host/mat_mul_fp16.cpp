#include <cstdint>
#include <cstdio>

#include "lib/matmul/bmm_tiling.h"
#include "mat_mul_fp16_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

bool ExtractShape(const gert::Shape &xShape, const gert::Shape &weightShape,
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
        const int64_t dim = xShape.GetDim(index);
        if (dim <= 0) {
            return false;
        }
        m *= static_cast<uint64_t>(dim);
    }
    k = static_cast<uint64_t>(xK);
    n = static_cast<uint64_t>(weightN);
    // Qwen3.5-4B DFlash Q/K/V projections are K=2560 with output-major
    // Q=4096 or K/V=1024. Keep the candidate bounded to the audited profiles.
    return m == 16U && k == 2560U &&
        (n == 1024U || n == 4096U);
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingMatMulFp16AccFp32(gert::TilingContext *context)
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
    if (!ExtractShape(xStorage->GetOriginShape(),
                      weightStorage->GetOriginShape(), m, k, n)) {
        std::printf("[MatMulFp16AccFp32] unsupported x/weight shape\n");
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
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    status = engine.SetBType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT16, true);
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    status = engine.SetCType(matmul_tiling::TPosition::GM,
        matmul_tiling::CubeFormat::ND,
        matmul_tiling::DataType::DT_FLOAT);
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    status = engine.SetShape(static_cast<int32_t>(m),
        static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    status = engine.SetOrgShape(static_cast<int32_t>(m),
        static_cast<int32_t>(n), static_cast<int32_t>(k));
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    status = engine.SetDim(static_cast<int32_t>(coreCount));
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }

    MatMulFp16AccFp32TilingData tiling;
    const int64_t tilingStatus = engine.GetTiling(tiling.cubeTiling);
    if (tilingStatus < 0) {
        return ge::GRAPH_FAILED;
    }

    matmul_tiling::SysTilingTempBufSize tempSizes;
    status = MultiCoreMatmulGetTmpBufSize(tiling.cubeTiling, tempSizes);
    if (status != 0) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t cubeWorkspace =
        static_cast<uint64_t>(tiling.cubeTiling.get_baseM()) *
        static_cast<uint64_t>(tiling.cubeTiling.get_baseN()) *
        sizeof(float) + 32U;
    constexpr uint32_t tileN = 128U;
    constexpr uint32_t chunkK = 16U;
    const uint64_t elements = m * tileN;
    const uint64_t partialFloatUbSize = elements * sizeof(float);
    const uint64_t accumFloatUbSize = elements * sizeof(float);
    const uint64_t outputHalfUbSize = elements * sizeof(uint16_t);
    const uint64_t totalUb = cubeWorkspace + partialFloatUbSize +
        accumFloatUbSize + outputHalfUbSize;
    uint64_t ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (totalUb > ubSize || totalUb > UINT32_MAX ||
        partialFloatUbSize > UINT32_MAX ||
        accumFloatUbSize > UINT32_MAX || outputHalfUbSize > UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_tmpUbSize(static_cast<uint32_t>(cubeWorkspace));
    tiling.set_partialHalfUbSize(0U);
    tiling.set_partialFloatUbSize(static_cast<uint32_t>(partialFloatUbSize));
    tiling.set_accumFloatUbSize(static_cast<uint32_t>(accumFloatUbSize));
    tiling.set_outputHalfUbSize(static_cast<uint32_t>(outputHalfUbSize));
    tiling.set_tileN(tileN);
    tiling.set_chunkK(chunkK);
    const uint64_t systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    tiling.set_systemWorkspaceSize(systemWorkspaceSize);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(1U);
    context->GetWorkspaceSizes(1)[0] = systemWorkspaceSize +
        elements * sizeof(float);
    std::printf("[MatMulFp16AccFp32] M=%llu K=%llu N=%llu tileN=%u chunkK=%u\n",
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n), tileN, chunkK);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShapeMatMulFp16(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *weightShape = context->GetInputShape(1);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || weightShape == nullptr || yShape == nullptr ||
        xShape->GetDimNum() < 2U || weightShape->GetDimNum() != 2U ||
        xShape->GetDim(xShape->GetDimNum() - 1U) != weightShape->GetDim(1U)) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    yShape->SetDim(yShape->GetDimNum() - 1U, weightShape->GetDim(0U));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeMatMulFp16(gert::InferDataTypeContext *context)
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
        this->SetInferShape(ge::InferShapeMatMulFp16);
        this->SetInferDataType(ge::InferDataTypeMatMulFp16);
        this->AICore().SetTiling(optiling::TilingMatMulFp16AccFp32);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(MatMulFp16AccFp32);

}  // namespace ops
