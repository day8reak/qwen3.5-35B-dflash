#include "qwen35_eff_s16s8_grouped_dot_n8192_b_resident_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kM = 16;
constexpr int64_t kK = 2560;
constexpr int64_t kGroups = 20;
constexpr int64_t kGroup = 128;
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
static ge::graphStatus GroupedDotN8192BResidentTiling(
    gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &activation =
        context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &weight =
        context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, kM, kK) ||
        !HasShape(weight, kGroups, kN, kGroup)) {
        printf(
            "Qwen35EffS16S8GroupedDotN8192BResident requires "
            "activation=[16,2560], weight=[20,8192,128]\n");
        return ge::GRAPH_FAILED;
    }
    Qwen35EffS16S8GroupedDotN8192BResidentTilingData tiling;
    tiling.set_contract_tag(0x5181B0U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(1);
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus GroupedDotN8192BResidentInferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(3);
    output->SetDim(0, kGroups);
    output->SetDim(1, kM);
    output->SetDim(2, kN);
    return GRAPH_SUCCESS;
}

static ge::graphStatus GroupedDotN8192BResidentInferDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35EffS16S8GroupedDotN8192BResident : public OpDef {
public:
    explicit Qwen35EffS16S8GroupedDotN8192BResident(
        const char *name) : OpDef(name)
    {
        this->Input("activation_carrier")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("group_dot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::GroupedDotN8192BResidentInferShape);
        this->SetInferDataType(
            ge::GroupedDotN8192BResidentInferDataType);
        this->AICore().SetTiling(
            optiling::GroupedDotN8192BResidentTiling);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("kirin9030", config);
        this->AICore().AddConfig("kirin9030Eff", config);
    }
};

OP_ADD(Qwen35EffS16S8GroupedDotN8192BResident);
}  // namespace ops
