#include "qwen35_full_attention_core_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// DDK 6.0.1.0's OPP-v2 loader probes this compatibility symbol before it
// accepts a process-local custom-op library.  Static initialization has
// already registered this file's OpDef and tiling data when the DSO is
// loaded, so no shared installation or secondary registry file is required.
extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kQueryHeads = 16;
constexpr int64_t kKvHeads = 4;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kRotaryDim = 64;
constexpr int64_t kMaxSteps = 128;
constexpr int64_t kMaxPast = 2048;
constexpr uint64_t kRequiredUbBytes = 102400;
constexpr uint64_t kP2WorkspaceHeadElements =
    128U * 256U + 2U * 128U * 8U;
constexpr uint64_t kP2WorkspaceRequiredBytes =
    16U * kP2WorkspaceHeadElements * sizeof(float);
// DDK 6.0.1 ascendebug rejects a nonzero tiling workspace below 16 MiB.
// P2 uses only kP2WorkspaceRequiredBytes at the front; the remainder is an
// explicit tool/runtime carrier rather than hidden kernel state.
constexpr uint64_t kP2WorkspaceBytes = 16U * 1024U * 1024U;
static_assert(kP2WorkspaceRequiredBytes <= kP2WorkspaceBytes,
              "P2 workspace carrier is smaller than the kernel requirement");

bool HasShape(const gert::Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : expected) {
        if (shape.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

void CopyShape(const gert::Shape &source, gert::Shape *destination)
{
    destination->SetDimNum(source.GetDimNum());
    for (size_t index = 0; index < source.GetDimNum(); ++index) {
        destination->SetDim(index, source.GetDim(index));
    }
}

template <typename Context>
bool GetLogicalPastSteps(Context *context, int64_t &past)
{
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        printf("Qwen35FullAttentionCore: required logical_past_steps attr is missing\n");
        return false;
    }
    const int64_t *value = attrs->GetInt(0);
    if (value == nullptr) {
        printf("Qwen35FullAttentionCore: logical_past_steps attr is invalid\n");
        return false;
    }
    past = *value;
    return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape query = context->GetInputShape(0)->GetOriginShape();
    if (query.GetDimNum() != 4 || query.GetDim(0) != kBatch ||
        query.GetDim(2) != kQueryHeads || query.GetDim(3) != kHeadDim) {
        printf("Qwen35FullAttentionCore: query must be [1,T,16,256]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = query.GetDim(1);
    if (steps < 1 || steps > kMaxSteps) {
        printf("Qwen35FullAttentionCore: T must be in [1,%ld], got %ld\n", kMaxSteps, steps);
        return ge::GRAPH_FAILED;
    }
    const gert::Shape pastKey = context->GetInputShape(9)->GetOriginShape();
    if (pastKey.GetDimNum() != 4 || pastKey.GetDim(0) != kBatch ||
        pastKey.GetDim(1) != kKvHeads || pastKey.GetDim(3) != kHeadDim) {
        printf("Qwen35FullAttentionCore: past_key must be [1,4,P,256]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t physicalPast = pastKey.GetDim(2);
    int64_t past = -1;
    if (!GetLogicalPastSteps(context, past)) {
        return ge::GRAPH_FAILED;
    }
    if (past < 0 || past > kMaxPast) {
        printf("Qwen35FullAttentionCore: logical P must be in [0,%ld], got %ld\n", kMaxPast, past);
        return ge::GRAPH_FAILED;
    }
    const int64_t expectedPhysicalPast = past == 0 ? 1 : past;
    if (physicalPast != expectedPhysicalPast) {
        printf("Qwen35FullAttentionCore: physical past storage must be max(P,1)=%ld, got %ld\n",
               expectedPhysicalPast, physicalPast);
        return ge::GRAPH_FAILED;
    }
    const int64_t total = past + steps;
    // Modes 1/2 retain their exact qualified buckets. Mode3 is restricted to
    // two frozen compact-tail profiles; every other profile remains on the
    // explicit mode0 rollback.
    uint32_t attentionMode = 0U;
    // T64 mode1 retains Cube QK/PV and uses the P0-qualified FP32 row-softmax
    // sequence.  The rejected public multi-row SoftMax carrier left periodic
    // physical rows corrupt; the direct ABI and frozen cast boundaries are
    // unchanged.
    if (steps == 64 && past == 0 && total == 64) {
        attentionMode = 1U;
    } else if (steps == 128 && past == 0 && total == 128) {
        attentionMode = 2U;
    } else if ((steps == 13 && past == 24 && total == 37) ||
               (steps == 16 && past == 64 && total == 80) ||
               (steps == 16 && past == 65 && total == 81) ||
               (steps == 65 && past == 63 && total == 128)) {
        attentionMode = 3U;
    }
    if (!HasShape(context->GetInputShape(1)->GetOriginShape(), {kBatch, steps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(2)->GetOriginShape(), {kBatch, steps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(3)->GetOriginShape(), {kBatch, steps, kQueryHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(4)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(5)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(6)->GetOriginShape(), {kBatch, steps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(7)->GetOriginShape(), {kBatch, steps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(8)->GetOriginShape(), {kBatch, 1, steps, total}) ||
        !HasShape(context->GetInputShape(10)->GetOriginShape(),
                  {kBatch, kKvHeads, expectedPhysicalPast, kHeadDim})) {
        printf("Qwen35FullAttentionCore: one or more inputs violate the frozen E4.1 ABI\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35FullAttentionCore: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35FullAttentionCoreTilingData tiling;
    tiling.set_steps(static_cast<uint32_t>(steps));
    tiling.set_pastSteps(static_cast<uint32_t>(past));
    tiling.set_totalKv(static_cast<uint32_t>(total));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    tiling.set_attentionMode(attentionMode);
    // Kirin9030 exposes one physical mixed compute core for this workload.
    // Keep one persistent block and iterate all query heads in-kernel so L1,
    // Cube, FIX and Vector ownership is drained before the next logical head.
    context->SetBlockDim(1U);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] =
        (attentionMode == 2U ||
         (attentionMode == 3U && total > 64))
            ? kP2WorkspaceBytes
            : 0U;
    printf("Qwen35FullAttentionCore: T=%ld logicalP=%ld physicalP=%ld total=%ld blockDim=1 persistentHeads=16 UB=%lu attentionMode=%u workspace=%zu\n",
           steps, past, physicalPast, total, ubBytes, attentionMode,
           workspace[0]);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape &query = *context->GetInputShape(0);
    CopyShape(query, context->GetOutputShape(0));
    int64_t logicalPast = -1;
    if (!GetLogicalPastSteps(context, logicalPast) || logicalPast < 0 || logicalPast > kMaxPast) {
        return GRAPH_FAILED;
    }
    const int64_t total = query.GetDim(1) + logicalPast;
    for (int outputIndex = 1; outputIndex <= 2; ++outputIndex) {
        gert::Shape *output = context->GetOutputShape(outputIndex);
        output->SetDimNum(4);
        output->SetDim(0, kBatch);
        output->SetDim(1, kKvHeads);
        output->SetDim(2, total);
        output->SetDim(3, kHeadDim);
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(9));
    context->SetOutputDataType(2, context->GetInputDataType(10));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35FullAttentionCore : public OpDef {
public:
    explicit Qwen35FullAttentionCore(const char *name) : OpDef(name)
    {
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("q_norm_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("k_norm_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("cos").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("sin").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("attention_mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("past_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("past_value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("gated_context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("present_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("present_value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("logical_past_steps").Int();
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35FullAttentionCore);
}  // namespace ops
