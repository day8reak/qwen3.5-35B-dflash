#include "qwen35_dynamic_s16_quant_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kM = 16;
constexpr int64_t kK = 2560;
constexpr int64_t kGroups = 20;

bool HasShape(const gert::Shape &shape, int64_t d0, int64_t d1)
{
    return shape.GetDimNum() == 2U &&
           shape.GetDim(0) == d0 && shape.GetDim(1) == d1;
}
}  // namespace

namespace optiling {
static ge::graphStatus DynamicS16Tiling(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x =
        context->GetInputShape(0)->GetOriginShape();
    if (!HasShape(x, kM, kK)) {
        printf("Qwen35DynamicS16Quant requires x=[16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    Qwen35DynamicS16QuantTilingData tiling;
    tiling.set_contract_tag(0x516516U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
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
static ge::graphStatus DynamicS16InferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape *q = context->GetOutputShape(0);
    q->SetDimNum(2);
    q->SetDim(0, kM);
    q->SetDim(1, kK);
    gert::Shape *scale = context->GetOutputShape(1);
    scale->SetDimNum(2);
    scale->SetDim(0, kM);
    scale->SetDim(1, kGroups);
    return GRAPH_SUCCESS;
}

static ge::graphStatus DynamicS16InferDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    // The public FP16 carrier preserves the signed-INT16 payload bits. The
    // converter rejects a public INT16 Data edge on this firmware.
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35DynamicS16Quant : public OpDef {
public:
    explicit Qwen35DynamicS16Quant(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("q_carrier")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::DynamicS16InferShape);
        this->SetInferDataType(ge::DynamicS16InferDataType);
        this->AICore().SetTiling(optiling::DynamicS16Tiling);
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

OP_ADD(Qwen35DynamicS16Quant);
}  // namespace ops
