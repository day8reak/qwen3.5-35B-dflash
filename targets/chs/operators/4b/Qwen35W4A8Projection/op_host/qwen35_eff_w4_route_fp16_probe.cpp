#include "qwen35_eff_w4_route_fp16_probe_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kM = 16;
constexpr int64_t kK = 256;
constexpr int64_t kN = 128;
constexpr int64_t kPackedWeightBytes = kK * kN / 2;

bool HasShape(const gert::Shape &shape, int64_t d0, int64_t d1)
{
    return shape.GetDimNum() == 2U &&
           shape.GetDim(0) == d0 && shape.GetDim(1) == d1;
}
}  // namespace

namespace optiling {
static ge::graphStatus EffW4RouteFp16Tiling(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &activation =
        context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &packedWeight =
        context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, kM, kK) ||
        !HasShape(packedWeight, 1, kPackedWeightBytes)) {
        printf(
            "Qwen35EffW4RouteFp16Probe requires activation=[16,256] "
            "and packed_weight=[1,16384]\n");
        return ge::GRAPH_FAILED;
    }

    Qwen35EffW4RouteFp16ProbeTilingData tiling;
    tiling.set_route_tag(0xEFF316U);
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
static ge::graphStatus EffW4RouteFp16InferShape(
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

static ge::graphStatus EffW4RouteFp16InferDataType(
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
class Qwen35EffW4RouteFp16Probe : public OpDef {
public:
    explicit Qwen35EffW4RouteFp16Probe(const char *name) : OpDef(name)
    {
        this->Input("activation")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("packed_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::EffW4RouteFp16InferShape);
        this->SetInferDataType(ge::EffW4RouteFp16InferDataType);
        this->AICore().SetTiling(optiling::EffW4RouteFp16Tiling);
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

OP_ADD(Qwen35EffW4RouteFp16Probe);
}  // namespace ops
