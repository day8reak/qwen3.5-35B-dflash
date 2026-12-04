#include "qwen35_gdn_decode_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// DDK 6.0.1.0's OPP-v2 loader probes this compatibility symbol after
// dlopen(liboptiling.so).  This DSO carries the OpDef and tiling-data static
// registrars itself, so loading it has already populated the registry; the
// hook only acknowledges that the process-local registry is ready.
extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kConvDim = 8192;
constexpr int64_t kConvWidth = 4;
constexpr int64_t kHeads = 32;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kGdnValueWidth = kHeads * kHeadDim;
constexpr uint64_t kRequiredUbBytes = 118784;
// Mode 3 stages Q/K/V plus the FP32 decay/beta vectors for at most 32 tokens.
// Each of 16 key-head blocks owns a disjoint 40 KiB slot.
constexpr size_t kResidentWorkspaceBytes =
    16U * 32U * (4U * kHeadDim * sizeof(uint16_t) +
                 2U * kHeads * sizeof(float));

bool HasShape(const gert::Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != static_cast<int64_t>(expected.size())) {
        return false;
    }
    int64_t index = 0;
    for (int64_t dim : expected) {
        if (shape.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape mixed = context->GetInputShape(0)->GetOriginShape();
    if (mixed.GetDimNum() != 3 || mixed.GetDim(0) != 1 || mixed.GetDim(2) != kConvDim) {
        printf("Qwen35GdnDecode: mixed_qkv must be [1,T,8192]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = mixed.GetDim(1);
    if (steps < 1 || steps > 32) {
        printf("Qwen35GdnDecode: T must be in [1,32], got %ld\n", steps);
        return ge::GRAPH_FAILED;
    }

    int64_t coreScaleLog2 = 0;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t *value = attrs->GetInt(0);
        if (value == nullptr) {
            printf("Qwen35GdnDecode: core_scale_log2 attr is invalid\n");
            return ge::GRAPH_FAILED;
        }
        coreScaleLog2 = *value;
    }
    if (coreScaleLog2 != 0 && coreScaleLog2 != 10) {
        printf("Qwen35GdnDecode: core_scale_log2 must be 0 or 10, got %ld\n",
               coreScaleLog2);
        return ge::GRAPH_FAILED;
    }
    if (coreScaleLog2 == 10 && steps != 1 && steps != 8 && steps != 16) {
        printf(
            "Qwen35GdnDecode: core_scale_log2=10 is qualified only for T in {1,8,16}\n");
        return ge::GRAPH_FAILED;
    }
    int64_t recurrentMode = 1;
    if (attrs != nullptr && attrs->GetAttrNum() > 1) {
        const int64_t *value = attrs->GetInt(1);
        if (value == nullptr) {
            printf("Qwen35GdnDecode: recurrent_mode attr is invalid\n");
            return ge::GRAPH_FAILED;
        }
        recurrentMode = *value;
    }
    if (recurrentMode < 0 || recurrentMode > 26 ||
        recurrentMode == 23 || recurrentMode == 24) {
        printf("Qwen35GdnDecode: recurrent_mode must be in [0,22] or {25,26}, got %ld\n",
            recurrentMode);
        return ge::GRAPH_FAILED;
    }
    if (recurrentMode == 26 && steps != 1) {
        printf(
            "Qwen35GdnDecode: recurrent_mode=26 requires T=1, got T=%ld\n",
            steps);
        return ge::GRAPH_FAILED;
    }
    if ((recurrentMode == 8 || recurrentMode == 9 ||
         recurrentMode == 10 || recurrentMode == 11 ||
         recurrentMode == 12 || recurrentMode == 13) &&
        steps != 8 && steps != 16) {
        printf("Qwen35GdnDecode: recurrent_mode=%ld requires T in {8,16}, got T=%ld\n",
            recurrentMode,
            steps);
        return ge::GRAPH_FAILED;
    }
    if ((recurrentMode == 14 || recurrentMode == 15 ||
         recurrentMode == 16 || recurrentMode == 17 ||
         recurrentMode == 18 || recurrentMode == 19 ||
         recurrentMode == 20 || recurrentMode == 21 ||
         recurrentMode == 22 || recurrentMode == 25) &&
        steps != 16) {
        printf(
            "Qwen35GdnDecode: recurrent_mode=%ld requires T=16, got T=%ld\n",
            recurrentMode,
            steps);
        return ge::GRAPH_FAILED;
    }
    const gert::Shape aLog = context->GetInputShape(5)->GetOriginShape();
    const gert::Shape recurrent = context->GetInputShape(7)->GetOriginShape();
    const bool directFp32 = HasShape(aLog, {kHeads}) &&
        HasShape(recurrent, {1, kHeads, kHeadDim, kHeadDim});
    const bool omcFp16Carrier = HasShape(aLog, {2 * kHeads}) &&
        HasShape(recurrent, {1, kHeads, kHeadDim, 2 * kHeadDim});
    if (!HasShape(context->GetInputShape(1)->GetOriginShape(), {1, steps, kHeads}) ||
        !HasShape(context->GetInputShape(2)->GetOriginShape(), {1, steps, kHeads}) ||
        !HasShape(context->GetInputShape(3)->GetOriginShape(), {1, kConvWidth, kConvDim}) ||
        !HasShape(context->GetInputShape(4)->GetOriginShape(), {kConvWidth, kConvDim}) ||
        !HasShape(context->GetInputShape(6)->GetOriginShape(), {kHeads}) ||
        (!directFp32 && !omcFp16Carrier)) {
        printf("Qwen35GdnDecode: one or more input shapes violate the frozen E2 ABI\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35GdnDecode: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35GdnDecodeTilingData tiling;
    tiling.set_steps(static_cast<uint32_t>(steps));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    // Mode 1 is the production FP16-Cube schedule. Mode 0 is the full-vector
    // rollback. Mode 2 keeps Cube for every value head except sensitivity-
    // localized head 12, whose recurrence is evaluated by the FP32 vector
    // path. Mode 3 retains each head's FP32 state across all T steps and uses
    // workspace only for the prepared Q/K/V and scalar carriers. Mode 4
    // additionally fuses the K/Q state projections and reconstructs the
    // low-rank output correction algebraically; it is an accuracy-gated
    // verifier-only approximation. Mode 5 keeps the recurrent state in FP16
    // for the complete token block and is also accuracy-gated.
    tiling.set_recurrentMode(static_cast<uint32_t>(recurrentMode));
    tiling.set_coreScaleLog2(static_cast<uint32_t>(coreScaleLog2));
    // Modes through 16 assign one block per key head. Mode 17 serializes the
    // same disjoint ownership inside one logical block.
    const uint32_t blockDim = recurrentMode == 17 ? 1U : 16U;
    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] =
        (recurrentMode >= 3 && recurrentMode <= 26) ?
        kResidentWorkspaceBytes : 0U;
    printf(
        "Qwen35GdnDecode: T=%ld blockDim=%u UB=%lu recurrentMode=%ld "
        "coreScaleLog2=%ld workspace=%zu\n",
        steps,
        blockDim,
        ubBytes,
        recurrentMode,
        coreScaleLog2,
        workspace[0]);
    return ge::GRAPH_SUCCESS;
}

// The padded decode ABI keeps the projection/recurrent physical tile at
// T=16 and carries the logical token count in a replicated FP16 side input.
// Reuse the exact decode tiling contract for the physical tile, then validate
// the extra carrier.  The kernel consumes only the carrier's valid prefix and
// zeroes the remaining core rows, so the stateful recurrence never advances
// through padding.
static ge::graphStatus TilingPaddedFunc(gert::TilingContext *context)
{
    const ge::graphStatus status = TilingFunc(context);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    const gert::Shape valid =
        context->GetInputShape(8)->GetOriginShape();
    if (!HasShape(valid, {16})) {
        printf(
            "Qwen35GdnDecodePadded: valid_steps_carrier must be FP16 [16]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFusedGateFunc(
    gert::TilingContext *context)
{
    const gert::Shape mixed =
        context->GetInputShape(0)->GetOriginShape();
    if (mixed.GetDimNum() != 3 ||
        mixed.GetDim(0) != 1 ||
        mixed.GetDim(2) != kConvDim) {
        printf(
            "Qwen35GdnDecodeRmsNormGateH128: mixed_qkv must be "
            "[1,T,8192]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = mixed.GetDim(1);
    if (!HasShape(
            context->GetInputShape(8)->GetOriginShape(),
            {1, steps, kGdnValueWidth}) ||
        !HasShape(
            context->GetInputShape(9)->GetOriginShape(),
            {kHeadDim})) {
        printf(
            "Qwen35GdnDecodeRmsNormGateH128: gate_z/norm_weight "
            "must be [1,T,4096]/[128]\n");
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *coreScale =
        attrs != nullptr && attrs->GetAttrNum() > 0 ?
        attrs->GetInt(0) : nullptr;
    const int64_t *recurrentMode =
        attrs != nullptr && attrs->GetAttrNum() > 1 ?
        attrs->GetInt(1) : nullptr;
    if (steps != 16 ||
        coreScale == nullptr || *coreScale != 10 ||
        recurrentMode == nullptr || *recurrentMode != 11) {
        printf(
            "Qwen35GdnDecodeRmsNormGateH128: exact fusion requires "
            "T=16 core_scale_log2=10 recurrent_mode=11\n");
        return ge::GRAPH_FAILED;
    }
    return TilingFunc(context);
}

}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *mixed = context->GetInputShape(0);
    gert::Shape *core = context->GetOutputShape(0);
    core->SetDimNum(4);
    core->SetDim(0, 1);
    core->SetDim(1, mixed->GetDim(1));
    core->SetDim(2, kHeads);
    core->SetDim(3, kHeadDim);

    const gert::Shape *convIn = context->GetInputShape(3);
    gert::Shape *convOut = context->GetOutputShape(1);
    convOut->SetDimNum(convIn->GetDimNum());
    for (int64_t i = 0; i < convIn->GetDimNum(); ++i) {
        convOut->SetDim(i, convIn->GetDim(i));
    }

    const gert::Shape *stateIn = context->GetInputShape(7);
    gert::Shape *stateOut = context->GetOutputShape(2);
    stateOut->SetDimNum(stateIn->GetDimNum());
    for (int64_t i = 0; i < stateIn->GetDimNum(); ++i) {
        stateOut->SetDim(i, stateIn->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(3));
    context->SetOutputDataType(2, context->GetInputDataType(7));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferFusedGateShape(
    gert::InferShapeContext *context)
{
    const gert::Shape *mixed = context->GetInputShape(0);
    gert::Shape *gated = context->GetOutputShape(0);
    gated->SetDimNum(3);
    gated->SetDim(0, 1);
    gated->SetDim(1, mixed->GetDim(1));
    gated->SetDim(2, kGdnValueWidth);

    const gert::Shape *convIn = context->GetInputShape(3);
    gert::Shape *convOut = context->GetOutputShape(1);
    convOut->SetDimNum(convIn->GetDimNum());
    for (int64_t i = 0; i < convIn->GetDimNum(); ++i) {
        convOut->SetDim(i, convIn->GetDim(i));
    }

    const gert::Shape *stateIn = context->GetInputShape(7);
    gert::Shape *stateOut = context->GetOutputShape(2);
    stateOut->SetDimNum(stateIn->GetDimNum());
    for (int64_t i = 0; i < stateIn->GetDimNum(); ++i) {
        stateOut->SetDim(i, stateIn->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferFusedGateDataType(
    gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(3));
    context->SetOutputDataType(2, context->GetInputDataType(7));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {
class Qwen35GdnDecode : public OpDef {
public:
    explicit Qwen35GdnDecode(const char *name) : OpDef(name)
    {
        this->Input("mixed_qkv").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("conv_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("conv_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("a_log").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("dt_bias").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("recurrent_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("core_attn_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("conv_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("recurrent_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Attr("core_scale_log2").AttrType(OPTIONAL).Int(0);
        this->Attr("recurrent_mode").AttrType(OPTIONAL).Int(1);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnDecode);

class Qwen35GdnDecodePadded : public OpDef {
public:
    explicit Qwen35GdnDecodePadded(const char *name) : OpDef(name)
    {
        this->Input("mixed_qkv").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a_log").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("dt_bias").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("recurrent_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("valid_steps_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("core_attn_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("conv_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("recurrent_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("core_scale_log2").AttrType(OPTIONAL).Int(0);
        this->Attr("recurrent_mode").AttrType(OPTIONAL).Int(1);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPaddedFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnDecodePadded);

class Qwen35GdnDecodeRmsNormGateH128 : public OpDef {
public:
    explicit Qwen35GdnDecodeRmsNormGateH128(
        const char *name) : OpDef(name)
    {
        this->Input("mixed_qkv").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a_log").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("dt_bias").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("recurrent_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate_z").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("norm_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("gated_output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("conv_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("recurrent_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("core_scale_log2").AttrType(OPTIONAL).Int(10);
        this->Attr("recurrent_mode").AttrType(OPTIONAL).Int(11);
        this->SetInferShape(ge::InferFusedGateShape);
        this->SetInferDataType(ge::InferFusedGateDataType);
        this->AICore().SetTiling(optiling::TilingFusedGateFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnDecodeRmsNormGateH128);
}  // namespace ops
