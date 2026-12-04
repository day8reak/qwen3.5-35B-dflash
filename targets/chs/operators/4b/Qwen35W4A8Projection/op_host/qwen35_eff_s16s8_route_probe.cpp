#include "qwen35_eff_s16s8_route_probe_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kM = 16;
constexpr int64_t kK = 9216;
constexpr int64_t kN = 128;

bool HasShape(const gert::Shape &shape, int64_t d0, int64_t d1)
{
    return shape.GetDimNum() == 2U &&
           shape.GetDim(0) == d0 && shape.GetDim(1) == d1;
}
}  // namespace

namespace optiling {
static ge::graphStatus EffS16S8RouteTiling(gert::TilingContext *context)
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
        !HasShape(weight, kK, kN)) {
        printf(
            "Qwen35EffS16S8RouteProbe requires activation=[16,9216] "
            "and weight=[9216,128]\n");
        return ge::GRAPH_FAILED;
    }

    Qwen35EffS16S8RouteProbeTilingData tiling;
    tiling.set_route_tag(0x516508U);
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
static ge::graphStatus EffS16S8RouteInferShape(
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

static ge::graphStatus EffS16S8RouteInferDataType(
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
class Qwen35EffS16S8RouteProbe : public OpDef {
public:
    explicit Qwen35EffS16S8RouteProbe(const char *name) : OpDef(name)
    {
        this->Input("activation")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::EffS16S8RouteInferShape);
        this->SetInferDataType(ge::EffS16S8RouteInferDataType);
        this->AICore().SetTiling(optiling::EffS16S8RouteTiling);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        // The ordinary entry keeps the host/op-info definition visible to
        // the managed overlay and mixed-graph converter. The parser's
        // npu_type=1 attribute and kirin9030Eff conversion select the EFF
        // compiler target for the JIT kernel.
        this->AICore().AddConfig("kirin9030", config);
        this->AICore().AddConfig("kirin9030Eff", config);
    }
};

OP_ADD(Qwen35EffS16S8RouteProbe);
}  // namespace ops
