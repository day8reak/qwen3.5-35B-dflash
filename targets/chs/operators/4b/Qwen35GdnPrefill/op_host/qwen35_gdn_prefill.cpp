#include "qwen35_gdn_prefill_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// ASCEND_CUSTOM_OPP_PATH uses the standard OPP v2 loader contract and looks
// up this C symbol after dlopen(liboptiling.so).  This operator's host DSO
// carries the tiling registrations directly, so dlopen has already run every
// static registrar; the compatibility hook only needs to acknowledge that the
// registry is ready.  Exporting it lets the same self-contained DSO serve OMG,
// OPC, and the local OPP path without installing into the shared DDK tree.
extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kConvDim = 8192;
constexpr int64_t kConvWidth = 4;
constexpr int64_t kHeads = 32;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kCarrierWidth = 2 * kHeadDim;
constexpr uint64_t kRequiredUbBytes = 122880;
constexpr uint32_t kCarrierCopyBlockCount = 16U;
constexpr uint32_t kCarrierCopyElementsPerBlock = 65536U;
constexpr uint32_t kCarrierCopyTileElements = 16384U;
#ifndef QWEN35_GDN_EXPERIMENT_CHUNK_SIZE
#define QWEN35_GDN_EXPERIMENT_CHUNK_SIZE 64
#endif
constexpr uint32_t kTrueChunkSize =
    static_cast<uint32_t>(QWEN35_GDN_EXPERIMENT_CHUNK_SIZE);
static_assert(
    kTrueChunkSize == 16U ||
    kTrueChunkSize == 32U ||
    kTrueChunkSize == 64U,
    "Qwen35GdnPrefill true chunk size must be 16, 32, or 64");
#ifndef QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2
#define QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2 0
#endif
constexpr uint32_t kStateUpdateScaleLog2 =
    static_cast<uint32_t>(
        QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2);
static_assert(
    kStateUpdateScaleLog2 == 0U || kStateUpdateScaleLog2 == 10U,
    "Qwen35GdnPrefill state-update scale log2 must be 0 or 10");
// Mode2 addresses only the first 4 MiB (16 block-owned 256 KiB slots).  The
// Kirin9030 DDK 6.0.1.0 kernel debugger rejects any non-zero workspace below
// its 16 MiB platform minimum, so reserve that minimum in the common OMC and
// CAModel contract while keeping the algorithmic footprint explicit.
constexpr size_t kChunk64WorkspaceUsedBytes = 4U * 1024U * 1024U;
constexpr size_t kChunk64WorkspaceReservedBytes = 16U * 1024U * 1024U;
static_assert(kChunk64WorkspaceUsedBytes <= kChunk64WorkspaceReservedBytes);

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
static ge::graphStatus TilingCommon(
    gert::TilingContext *context, bool padded)
{
    const gert::Shape mixed = context->GetInputShape(0)->GetOriginShape();
    if (mixed.GetDimNum() != 3 || mixed.GetDim(0) != 1 || mixed.GetDim(2) != kConvDim) {
        printf("Qwen35GdnPrefill: mixed_qkv must be [1,T,8192]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = mixed.GetDim(1);
    if ((!padded && (steps < 1 || steps > 128)) ||
        (padded && steps != 64 && steps != 128)) {
        printf(
            "%s: physical T must be %s, got %ld\n",
            padded ? "Qwen35GdnPrefillPadded" : "Qwen35GdnPrefill",
            padded ? "64 or 128" : "in [1,128]",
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
        printf("Qwen35GdnPrefill: one or more input shapes violate the frozen E3 ABI\n");
        return ge::GRAPH_FAILED;
    }
    if (padded) {
        const gert::Shape valid =
            context->GetInputShape(8)->GetOriginShape();
        if (!HasShape(valid, {16})) {
            printf(
                "Qwen35GdnPrefillPadded: valid_steps_carrier must be "
                "FP16 [16]\n");
            return ge::GRAPH_FAILED;
        }
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35GdnPrefill: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    const uint32_t recurrentMode = padded ? 2U :
        ((steps == 32 || steps == 63 || steps == 64 || steps == 128)
            ? 2U
            : 0U);
    // Mode2 uses the build-locked true chunk length (64 in production; 32/16
    // only in explicitly identified comparison artifacts). Each later chunk
    // consumes the previous chunk's actual recurrent/conv outputs before
    // reusing scratch. Every other direct length uses the FP32-vector mode0
    // correctness fallback until that exact shape has a target-qualified fast
    // schedule; accepting a shape must not silently select the lower-precision
    // mode1 Cube recurrence.
    // One block owns one key head, its paired query, two value heads and the
    // corresponding disjoint conv/recurrent/output slices.
    context->SetBlockDim(16);
    if (padded) {
        Qwen35GdnPrefillPaddedTilingData tiling;
        tiling.set_steps(static_cast<uint32_t>(steps));
        tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
        tiling.set_recurrentMode(recurrentMode);
        tiling.SaveToBuffer(
            context->GetRawTilingData()->GetData(),
            context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    } else {
        Qwen35GdnPrefillTilingData tiling;
        tiling.set_steps(static_cast<uint32_t>(steps));
        tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
        tiling.set_recurrentMode(recurrentMode);
        tiling.SaveToBuffer(
            context->GetRawTilingData()->GetData(),
            context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    }
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = recurrentMode == 2U ? kChunk64WorkspaceReservedBytes : 0U;
    printf(
        "Qwen35GdnPrefill: T=%ld blockDim=16 UB=%lu "
        "recurrentMode=%u trueChunk=%u stateUpdateScaleLog2=%u "
        "workspace=%zu\n",
        steps,
        ubBytes,
        recurrentMode,
        kTrueChunkSize,
        kStateUpdateScaleLog2,
        workspace[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    return TilingCommon(context, false);
}

static ge::graphStatus TilingPaddedFunc(gert::TilingContext *context)
{
    return TilingCommon(context, true);
}

static ge::graphStatus TilingCarrierCopyFunc(gert::TilingContext *context)
{
    const gert::Shape input =
        context->GetInputShape(0)->GetOriginShape();
    if (!HasShape(input, {1, kHeads, kHeadDim, kCarrierWidth})) {
        printf(
            "Qwen35RecurrentCarrierCopy: carrier_in must be "
            "FP16 [1,32,128,256]\n");
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(kCarrierCopyBlockCount);
    Qwen35RecurrentCarrierCopyTilingData tiling;
    tiling.set_elementsPerBlock(kCarrierCopyElementsPerBlock);
    tiling.set_tileElements(kCarrierCopyTileElements);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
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

static ge::graphStatus InferCarrierCopyShape(
    gert::InferShapeContext *context)
{
    const gert::Shape *input = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(input->GetDimNum());
    for (int64_t i = 0; i < input->GetDimNum(); ++i) {
        output->SetDim(i, input->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferCarrierCopyDataType(
    gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35GdnPrefill : public OpDef {
public:
    explicit Qwen35GdnPrefill(const char *name) : OpDef(name)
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
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnPrefill);

class Qwen35GdnPrefillPadded : public OpDef {
public:
    explicit Qwen35GdnPrefillPadded(const char *name) : OpDef(name)
    {
        this->Input("mixed_qkv").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("conv_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("conv_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("a_log").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("dt_bias").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("recurrent_state_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Input("valid_steps_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("core_attn_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("conv_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("recurrent_state_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPaddedFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GdnPrefillPadded);

class Qwen35RecurrentCarrierCopy : public OpDef {
public:
    explicit Qwen35RecurrentCarrierCopy(const char *name) : OpDef(name)
    {
        this->Input("carrier_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->Output("carrier_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_NCHW});
        this->SetInferShape(ge::InferCarrierCopyShape);
        this->SetInferDataType(ge::InferCarrierCopyDataType);
        this->AICore().SetTiling(optiling::TilingCarrierCopyFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35RecurrentCarrierCopy);
}  // namespace ops
