#include "qwen35_w8_a16_scale_accumulate_n8192_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kGroups = 20;
constexpr int64_t kM = 16;
constexpr int64_t kN = 8192;

bool HasShape(
    const gert::Shape &shape, int64_t d0, int64_t d1)
{
    return shape.GetDimNum() == 2U &&
           shape.GetDim(0) == d0 && shape.GetDim(1) == d1;
}

bool HasShape(
    const gert::Shape &shape, int64_t d0, int64_t d1, int64_t d2)
{
    return shape.GetDimNum() == 3U &&
           shape.GetDim(0) == d0 && shape.GetDim(1) == d1 &&
           shape.GetDim(2) == d2;
}
}  // namespace

namespace optiling {
static ge::graphStatus ScaleAccumulateN8192Tiling(
    gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &groupDot =
        context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &activationScale =
        context->GetInputShape(1)->GetOriginShape();
    const gert::Shape &weightScale =
        context->GetInputShape(2)->GetOriginShape();
    if (!HasShape(groupDot, kGroups, kM, kN) ||
        !HasShape(activationScale, kM, kGroups) ||
        !HasShape(weightScale, kGroups, kN)) {
        printf(
            "Qwen35W8A16ScaleAccumulateN8192 requires "
            "group_dot=[20,16,8192], activation_scale=[16,20], "
            "weight_scale=[20,8192]\n");
        return ge::GRAPH_FAILED;
    }
    Qwen35W8A16ScaleAccumulateN8192TilingData tiling;
    tiling.set_contract_tag(0x518198U);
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
static ge::graphStatus ScaleAccumulateN8192InferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetOutputShape(1) == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape *partial = context->GetOutputShape(0);
    partial->SetDimNum(3);
    partial->SetDim(0, kGroups);
    partial->SetDim(1, kM);
    partial->SetDim(2, kN);
    gert::Shape *output = context->GetOutputShape(1);
    output->SetDimNum(2);
    output->SetDim(0, kM);
    output->SetDim(1, kN);
    return GRAPH_SUCCESS;
}

static ge::graphStatus ScaleAccumulateN8192InferDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35W8A16ScaleAccumulateN8192 : public OpDef {
public:
    explicit Qwen35W8A16ScaleAccumulateN8192(const char *name)
        : OpDef(name)
    {
        this->Input("group_dot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Input("activation_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("weight_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("group_partial")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::ScaleAccumulateN8192InferShape);
        this->SetInferDataType(ge::ScaleAccumulateN8192InferDataType);
        this->AICore().SetTiling(optiling::ScaleAccumulateN8192Tiling);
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

OP_ADD(Qwen35W8A16ScaleAccumulateN8192);
}  // namespace ops
