#include <cstdint>
#include <cstdio>

#include "mat_mul_fp16_batched_hi_lo_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t kBatchCount = 8U;
constexpr uint64_t kRows = 16U;
constexpr uint64_t kTileN = 256U;

bool ExtractShape(const gert::Shape &xShape, const gert::Shape &weightShape,
                  uint64_t &batchCount, uint64_t &m, uint64_t &k,
                  uint64_t &n)
{
    if (xShape.GetDimNum() < 3U ||
        weightShape.GetDimNum() != xShape.GetDimNum()) {
        return false;
    }
    const size_t rank = xShape.GetDimNum();
    batchCount = 1U;
    for (size_t index = 0U; index + 2U < rank; ++index) {
        const int64_t xDim = xShape.GetDim(index);
        const int64_t weightDim = weightShape.GetDim(index);
        if (xDim <= 0 || weightDim != xDim) {
            return false;
        }
        batchCount *= static_cast<uint64_t>(xDim);
    }
    const int64_t xM = xShape.GetDim(rank - 2U);
    const int64_t xK = xShape.GetDim(rank - 1U);
    const int64_t weightK = weightShape.GetDim(rank - 2U);
    const int64_t weightN = weightShape.GetDim(rank - 1U);
    if (xM <= 0 || xK <= 0 || weightK != xK || weightN <= 0) {
        return false;
    }
    m = static_cast<uint64_t>(xM);
    k = static_cast<uint64_t>(xK);
    n = static_cast<uint64_t>(weightN);
    return batchCount == kBatchCount && m == kRows &&
        ((k == 256U && n == 2080U) ||
         (k == 2080U && n == 256U));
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
    uint64_t batchCount = 0U;
    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    if (!ExtractShape(xStorage->GetOriginShape(),
                      weightStorage->GetOriginShape(), batchCount, m, k, n)) {
        std::fprintf(stderr,
            "[MatMulFp16BatchedHiLo] unsupported x/weight shape\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    if (platform.GetCoreNumAic() == 0U) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t weightHalfUbSize = kTileN * sizeof(uint16_t);
    const uint64_t accumFloatUbSize = m * kTileN * sizeof(float);
    const uint64_t componentHalfUbSize = kTileN * sizeof(uint16_t);
    const uint64_t componentFloatUbSize = kTileN * sizeof(float);
    const uint64_t requiredUb = weightHalfUbSize + accumFloatUbSize +
        2U * componentHalfUbSize + 2U * componentFloatUbSize;
    uint64_t ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (requiredUb > ubSize || requiredUb > UINT32_MAX) {
        std::fprintf(stderr,
            "[MatMulFp16BatchedHiLo] UB requirement=%llu exceeds %llu\n",
            static_cast<unsigned long long>(requiredUb),
            static_cast<unsigned long long>(ubSize));
        return ge::GRAPH_FAILED;
    }

    MatMulFp16BatchedHiLoTilingData tiling;
    tiling.set_batchCount(static_cast<uint32_t>(batchCount));
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_tileN(static_cast<uint32_t>(kTileN));
    tiling.set_weightHalfUbSize(static_cast<uint32_t>(weightHalfUbSize));
    tiling.set_accumFloatUbSize(static_cast<uint32_t>(accumFloatUbSize));
    tiling.set_componentHalfUbSize(
        static_cast<uint32_t>(componentHalfUbSize));
    tiling.set_componentFloatUbSize(
        static_cast<uint32_t>(componentFloatUbSize));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(batchCount));
    if (context->SetTilingKey(1ULL) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->GetWorkspaceSizes(1)[0] = 0U;
    std::printf(
        "[MatMulFp16BatchedHiLo] B=%llu M=%llu K=%llu N=%llu "
        "tileN=%llu blocks=%llu ub=%llu\n",
        static_cast<unsigned long long>(batchCount),
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n),
        static_cast<unsigned long long>(kTileN),
        static_cast<unsigned long long>(batchCount),
        static_cast<unsigned long long>(requiredUb));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *weightShape = context->GetInputShape(1);
    gert::Shape *hiShape = context->GetOutputShape(0);
    gert::Shape *loShape = context->GetOutputShape(1);
    if (xShape == nullptr || weightShape == nullptr ||
        hiShape == nullptr || loShape == nullptr) {
        return GRAPH_FAILED;
    }
    uint64_t batchCount = 0U;
    uint64_t m = 0U;
    uint64_t k = 0U;
    uint64_t n = 0U;
    if (!ExtractShape(*xShape, *weightShape, batchCount, m, k, n)) {
        return GRAPH_FAILED;
    }
    *hiShape = *xShape;
    hiShape->SetDim(hiShape->GetDimNum() - 1U, static_cast<int64_t>(n));
    *loShape = *hiShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != DT_FLOAT16 ||
        context->GetInputDataType(1) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    context->SetOutputDataType(1, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class MatMulFp16BatchedHiLo : public OpDef {
public:
    explicit MatMulFp16BatchedHiLo(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("hi").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("lo").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(MatMulFp16BatchedHiLo);
}  // namespace ops
