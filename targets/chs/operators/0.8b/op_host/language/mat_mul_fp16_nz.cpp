#include <cstdint>
#include <cstdio>

#include "mat_mul_fp16_nz_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool ExtractShape(const gert::Shape &xShape, const gert::Shape &weightShape,
                  uint64_t &m, uint64_t &k, uint64_t &n)
{
    if (xShape.GetDimNum() < 2U || weightShape.GetDimNum() != 2U) {
        return false;
    }
    const int64_t weightN = weightShape.GetDim(0U);
    const int64_t weightK = weightShape.GetDim(1U);
    if (xShape.GetDimNum() == 4U && xShape.GetDim(0U) == 1 &&
        xShape.GetDim(1U) == 8 && xShape.GetDim(3U) == 256 &&
        weightK == 2048) {
        const int64_t sequence = xShape.GetDim(2U);
        if (sequence <= 0 || weightN <= 0 || weightN % 16 != 0) {
            return false;
        }
        m = static_cast<uint64_t>(sequence);
        k = 2048U;
        n = static_cast<uint64_t>(weightN);
        return (m >= 1U && m <= 4U) || m == 8U || m == 16U || m == 64U;
    }
    const int64_t xK = xShape.GetDim(xShape.GetDimNum() - 1U);
    if (xK <= 0 || weightN <= 0 || weightK != xK ||
        (xK != 1024 && xK != 2048 && xK != 3584 && xK != 5120) ||
        weightN % 16 != 0 ||
        (weightN != 16 && weightN % 64 != 0)) {
        return false;
    }
    m = 1U;
    for (size_t i = 0; i + 1U < xShape.GetDimNum(); ++i) {
        const int64_t dim = xShape.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        m *= static_cast<uint64_t>(dim);
    }
    k = static_cast<uint64_t>(xK);
    n = static_cast<uint64_t>(weightN);
    if (k == 5120U && (m != 16U || n != 1024U)) {
        return false;
    }
    return (m >= 1U && m <= 4U) || m == 8U || m == 16U || m == 64U;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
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
        std::printf("[MatMulFp16Nz] unsupported x/weight shape\n");
        return ge::GRAPH_FAILED;
    }

    const uint64_t nTile = k == 2048U ? 32U : 64U;
    const uint64_t mPad = (m <= 4U || m == 16U) ? 16U : 64U;
    // K=3584 and the DFlash input projection K=5120 stream two 128-wide K
    // tiles through L1 rather than keeping two complete N tiles resident.
    const uint64_t l1Bytes = (k == 3584U || k == 5120U)
        ? mPad * k * sizeof(uint16_t) +
            2U * 128U * nTile * sizeof(uint16_t)
        : mPad * k * sizeof(uint16_t) +
            2U * k * nTile * sizeof(uint16_t);
    if (l1Bytes > 524288U) {
        std::printf("[MatMulFp16Nz] L1 requirement too large: %llu\n",
            static_cast<unsigned long long>(l1Bytes));
        return ge::GRAPH_FAILED;
    }
    MatMulFp16NzTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    const uint32_t blockDim = 1U;
    context->SetBlockDim(blockDim);
    context->GetWorkspaceSizes(1)[0] = 0U;
    std::printf("[MatMulFp16Nz] M=%llu K=%llu N=%llu cores=%u L1=%llu\n",
        static_cast<unsigned long long>(m),
        static_cast<unsigned long long>(k),
        static_cast<unsigned long long>(n),
        blockDim,
        static_cast<unsigned long long>(l1Bytes));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *weightShape = context->GetInputShape(1);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || weightShape == nullptr || yShape == nullptr ||
        xShape->GetDimNum() < 2U || weightShape->GetDimNum() != 2U ||
        (xShape->GetDim(xShape->GetDimNum() - 1U) != weightShape->GetDim(1U) &&
         !(xShape->GetDimNum() == 4U && xShape->GetDim(0U) == 1 &&
           xShape->GetDim(1U) == 8 && xShape->GetDim(3U) == 256 &&
           weightShape->GetDim(1U) == 2048))) {
        return GRAPH_FAILED;
    }
    if (xShape->GetDimNum() == 4U && xShape->GetDim(1U) == 8 &&
        xShape->GetDim(3U) == 256 && weightShape->GetDim(1U) == 2048) {
        yShape->SetDimNum(3);
        yShape->SetDim(0, 1);
        yShape->SetDim(1, xShape->GetDim(2U));
        yShape->SetDim(2, weightShape->GetDim(0U));
        return GRAPH_SUCCESS;
    }
    *yShape = *xShape;
    yShape->SetDim(yShape->GetDimNum() - 1U, weightShape->GetDim(0U));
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
class MatMulFp16Nz : public OpDef {
public:
    explicit MatMulFp16Nz(const char *name) : OpDef(name)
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

OP_ADD(MatMulFp16Nz);
}  // namespace ops
