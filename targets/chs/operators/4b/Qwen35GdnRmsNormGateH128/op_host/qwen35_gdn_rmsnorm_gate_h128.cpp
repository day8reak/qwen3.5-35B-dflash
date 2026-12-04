#include "qwen35_gdn_rmsnorm_gate_h128_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kHeads = 32;
constexpr int64_t kHidden = 128;
constexpr int64_t kValueWidth = kHeads * kHidden;
constexpr uint64_t kRequiredUbBytes = 37888;

bool IsSupportedSteps(int64_t steps)
{
    return steps == 1 || steps == 2 || steps == 4 || steps == 8 ||
        steps == 16 || steps == 32 || steps == 64 || steps == 128 ||
        steps == 256;
}

bool HasCoreShape(const gert::Shape &shape)
{
    return shape.GetDimNum() == 4 && shape.GetDim(0) == 1 &&
        IsSupportedSteps(shape.GetDim(1)) && shape.GetDim(2) == kHeads &&
        shape.GetDim(3) == kHidden;
}

bool HasGateShape(const gert::Shape &shape, int64_t steps)
{
    return shape.GetDimNum() == 3 && shape.GetDim(0) == 1 &&
        shape.GetDim(1) == steps && shape.GetDim(2) == kValueWidth;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingQwen35GdnRmsNormGateH128(
    gert::TilingContext *context)
{
    const gert::Shape core = context->GetInputShape(0)->GetOriginShape();
    if (!HasCoreShape(core)) {
        printf(
            "Qwen35GdnRmsNormGateH128: core_attn_out must be "
            "[1,T,32,128] with T in "
            "{1,2,4,8,16,32,64,128,256}\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = core.GetDim(1);
    const gert::Shape gate = context->GetInputShape(1)->GetOriginShape();
    if (!HasGateShape(gate, steps)) {
        printf(
            "Qwen35GdnRmsNormGateH128: gate_z must be [1,%ld,4096]\n",
            steps);
        return ge::GRAPH_FAILED;
    }
    const gert::Shape weight = context->GetInputShape(2)->GetOriginShape();
    if (weight.GetDimNum() != 1 || weight.GetDim(0) != kHidden) {
        printf("Qwen35GdnRmsNormGateH128: norm_weight must be [128]\n");
        return ge::GRAPH_FAILED;
    }

    int64_t coreScaleLog2 = 0;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t *value = attrs->GetInt(0);
        if (value == nullptr) {
            printf(
                "Qwen35GdnRmsNormGateH128: core_scale_log2 attr is invalid\n");
            return ge::GRAPH_FAILED;
        }
        coreScaleLog2 = *value;
    }
    if (coreScaleLog2 != 0 && coreScaleLog2 != 10) {
        printf(
            "Qwen35GdnRmsNormGateH128: core_scale_log2 must be 0 or 10, "
            "got %ld\n",
            coreScaleLog2);
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf(
            "Qwen35GdnRmsNormGateH128: requires at least %lu UB bytes, "
            "platform reports %lu\n",
            kRequiredUbBytes,
            ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35GdnRmsNormGateH128TilingData tiling;
    tiling.set_steps(static_cast<uint32_t>(steps));
    tiling.set_rows(static_cast<uint32_t>(steps * kHeads));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    tiling.set_coreScaleLog2(static_cast<uint32_t>(coreScaleLog2));
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35GdnRmsNormGateH128: T=%ld rows=%ld blockDim=1 UB=%lu "
        "workspace=0 coreScaleLog2=%ld\n",
        steps,
        steps * kHeads,
        ubBytes,
        coreScaleLog2);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *core = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(3);
    output->SetDim(0, 1);
    output->SetDim(1, core->GetDim(1));
    output->SetDim(2, kValueWidth);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35GdnRmsNormGateH128 : public OpDef {
public:
    explicit Qwen35GdnRmsNormGateH128(const char *name) : OpDef(name)
    {
        this->Input("core_attn_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate_z").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("norm_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("gated_output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("core_scale_log2").AttrType(OPTIONAL).Int(0);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingQwen35GdnRmsNormGateH128);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnRmsNormGateH128);
}  // namespace ops
