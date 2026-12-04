#include "qwen35_dynamic_a8_quant_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kScaleCarrierWidth = 16;

bool IsSupportedRows(int64_t rows)
{
    return rows == 1 || rows == 2 || rows == 4 || rows == 8 ||
        rows == 16 || rows == 32 || rows == 64 || rows == 128 ||
        rows == 256;
}
}  // namespace

namespace optiling {
static ge::graphStatus DynamicA8Tiling(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x = context->GetInputShape(0)->GetOriginShape();
    if (x.GetDimNum() != 2U || !IsSupportedRows(x.GetDim(0)) ||
        (x.GetDim(1) != 2560 && x.GetDim(1) != 4096 &&
         x.GetDim(1) != 9216)) {
        printf("Qwen35DynamicA8Quant requires x=[M,K], "
               "M in {1,2,4,8,16,32,64,128,256}, "
               "K in {2560,4096,9216}; got rank=%zu M=%lld K=%lld\n",
               x.GetDimNum(),
               static_cast<long long>(
                   x.GetDimNum() > 0U ? x.GetDim(0) : -1),
               static_cast<long long>(
                   x.GetDimNum() > 1U ? x.GetDim(1) : -1));
        return ge::GRAPH_FAILED;
    }

    Qwen35DynamicA8QuantTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(x.GetDim(0)));
    tiling.set_k(static_cast<uint32_t>(x.GetDim(1)));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(1);
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus DynamicA8InferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *x = context->GetInputShape(0);
    if (x->GetDimNum() != 2U) {
        return GRAPH_FAILED;
    }
    gert::Shape *q = context->GetOutputShape(0);
    q->SetDimNum(2);
    q->SetDim(0, x->GetDim(0));
    q->SetDim(1, x->GetDim(1));
    gert::Shape *scale = context->GetOutputShape(1);
    scale->SetDimNum(2);
    scale->SetDim(0, x->GetDim(0));
    // A 16-half carrier makes the scalar DMA legal on DAV-L311.  Consumers
    // use lane zero; the remaining lanes are exact copies of the same scale.
    scale->SetDim(1, kScaleCarrierWidth);
    return GRAPH_SUCCESS;
}

static ge::graphStatus DynamicA8InferDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35DynamicA8Quant : public OpDef {
public:
    explicit Qwen35DynamicA8Quant(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::DynamicA8InferShape);
        this->SetInferDataType(ge::DynamicA8InferDataType);
        this->AICore().SetTiling(optiling::DynamicA8Tiling);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("kirin9030", config);
    }
};

OP_ADD(Qwen35DynamicA8Quant);
}  // namespace ops
