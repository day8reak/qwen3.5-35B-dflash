#ifndef QWEN35_W8_A16_SCALE_ACCUMULATE_OUTPUT_ONLY_N8192_HOST_IMPL_H
#define QWEN35_W8_A16_SCALE_ACCUMULATE_OUTPUT_ONLY_N8192_HOST_IMPL_H

#include <cstdint>

#include "register/op_def_registry.h"

#ifndef QWEN35_SCALE_ACCUMULATE_OP_CLASS
#error "QWEN35_SCALE_ACCUMULATE_OP_CLASS must be defined"
#endif

#ifndef QWEN35_SCALE_ACCUMULATE_TILING_DATA
#error "QWEN35_SCALE_ACCUMULATE_TILING_DATA must be defined"
#endif

#ifndef QWEN35_SCALE_ACCUMULATE_CONTRACT_TAG
#error "QWEN35_SCALE_ACCUMULATE_CONTRACT_TAG must be defined"
#endif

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
static ge::graphStatus ScaleAccumulateOutputOnlyTiling(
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
            "W8A16 output-only N8192 requires group_dot=[20,16,8192], "
            "activation_scale=[16,20], weight_scale=[20,8192]\n");
        return ge::GRAPH_FAILED;
    }
    QWEN35_SCALE_ACCUMULATE_TILING_DATA tiling;
    tiling.set_contract_tag(QWEN35_SCALE_ACCUMULATE_CONTRACT_TAG);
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
static ge::graphStatus ScaleAccumulateOutputOnlyInferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, kM);
    output->SetDim(1, kN);
    return GRAPH_SUCCESS;
}

static ge::graphStatus ScaleAccumulateOutputOnlyInferDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class QWEN35_SCALE_ACCUMULATE_OP_CLASS : public OpDef {
public:
    explicit QWEN35_SCALE_ACCUMULATE_OP_CLASS(const char *name)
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
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::ScaleAccumulateOutputOnlyInferShape);
        this->SetInferDataType(
            ge::ScaleAccumulateOutputOnlyInferDataType);
        this->AICore().SetTiling(
            optiling::ScaleAccumulateOutputOnlyTiling);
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

OP_ADD(QWEN35_SCALE_ACCUMULATE_OP_CLASS);
}  // namespace ops

#endif
