#include "qwen35_full_attention_window_delta_padded_core_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kQueryHeads = 16;
constexpr int64_t kKvHeads = 4;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kRotaryDim = 64;
constexpr int64_t kGroupQueryHeads = 4;
constexpr int64_t kWindowPast = 255;
constexpr int64_t kSecondChunkPast = 319;
constexpr int64_t kThirdChunkPast = 351;
constexpr uint32_t kMode7BlockDim = static_cast<uint32_t>(kQueryHeads);
constexpr uint32_t kMode7GroupBlockDim = 1U;
constexpr uint64_t kRequiredUbBytes = 102400;
// DDK 6.0.1 requires every nonzero AscendC workspace declaration to use at
// least this carrier size. Mode 7 does not publish workspace state. A target
// rerun proved that the carrier is allocated, but also proved that workspace
// alone does not repair the blockDim=1 task exception; retain it unchanged
// while the exact head-block ownership hypothesis is tested.
constexpr uint64_t kWorkspaceCarrierBytes = 16ULL * 1024ULL * 1024ULL;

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

void SetShape(gert::Shape *shape, std::initializer_list<int64_t> dimensions)
{
    shape->SetDimNum(dimensions.size());
    size_t index = 0;
    for (int64_t dimension : dimensions) {
        shape->SetDim(index++, dimension);
    }
}

template <typename Context>
bool GetHeadGroup(
    Context *context,
    int64_t &queryHeadStart,
    int64_t &queryHeadCount)
{
    queryHeadStart = 0;
    queryHeadCount = kQueryHeads;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0U) {
        const int64_t *value = attrs->GetInt(0);
        if (value == nullptr) {
            printf("Qwen35FullAttentionWindowDeltaPaddedCore: query_head_start attr is invalid\n");
            return false;
        }
        queryHeadStart = *value;
    }
    if (attrs != nullptr && attrs->GetAttrNum() > 1U) {
        const int64_t *value = attrs->GetInt(1);
        if (value == nullptr) {
            printf("Qwen35FullAttentionWindowDeltaPaddedCore: query_head_count attr is invalid\n");
            return false;
        }
        queryHeadCount = *value;
    }
    const bool full = queryHeadStart == 0 &&
                      queryHeadCount == kQueryHeads;
    const bool group =
        queryHeadCount == kGroupQueryHeads &&
        queryHeadStart >= 0 &&
        queryHeadStart + queryHeadCount <= kQueryHeads &&
        (queryHeadStart % kGroupQueryHeads) == 0;
    if (!full && !group) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: head group must be default [0,16) or one aligned four-head group, got start=%ld count=%ld\n",
               queryHeadStart, queryHeadCount);
        return false;
    }
    return true;
}

template <typename Context>
bool GetExactScheduleMode(Context *context, int64_t &mode)
{
    mode = 0;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() <= 2U) {
        return true;
    }
    const int64_t *value = attrs->GetInt(2);
    if (value == nullptr || (*value != 0 && *value != 1 && *value != 2)) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: exact_schedule_mode must be 0, 1, or 2\n");
        return false;
    }
    mode = *value;
    return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus WindowDeltaPaddedTilingFunc(
    gert::TilingContext *context)
{
    const gert::Shape query = context->GetInputShape(0)->GetOriginShape();
    if (query.GetDimNum() != 4 || query.GetDim(0) != kBatch ||
        (query.GetDim(1) != 16 && query.GetDim(1) != 32 && query.GetDim(1) != 64 &&
         query.GetDim(1) != 128) ||
        query.GetDim(2) != kQueryHeads || query.GetDim(3) != kHeadDim) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: query must be [1,T,16,256] with physical T in {16,32,64,128}\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = query.GetDim(1);
    int64_t queryHeadStart = 0;
    int64_t queryHeadCount = kQueryHeads;
    if (!GetHeadGroup(context, queryHeadStart, queryHeadCount)) {
        return ge::GRAPH_FAILED;
    }
    int64_t exactScheduleMode = 0;
    if (!GetExactScheduleMode(context, exactScheduleMode)) {
        return ge::GRAPH_FAILED;
    }
    if ((exactScheduleMode == 1 || exactScheduleMode == 2) &&
        (queryHeadStart != 0 || queryHeadCount != kQueryHeads)) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: exact schedules require the full [0,16) head group\n");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape pastKey =
        context->GetInputShape(9)->GetOriginShape();
    if (pastKey.GetDimNum() != 4 || pastKey.GetDim(0) != kBatch ||
        pastKey.GetDim(1) != kKvHeads ||
        pastKey.GetDim(3) != kHeadDim) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: past_key must be [1,4,P,256]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t pastSteps = pastKey.GetDim(2);
    if (!((steps == 16 && pastSteps == kWindowPast) ||
          (steps == 32 &&
           (pastSteps == kWindowPast ||
            pastSteps == 287 ||
            pastSteps == kSecondChunkPast ||
            pastSteps == kThirdChunkPast)) ||
          (steps == 64 &&
           (pastSteps == kWindowPast ||
            pastSteps == kSecondChunkPast)) ||
          (steps == 128 && pastSteps == kWindowPast))) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: supported (T,P) pairs are (16,255), (32,255), (32,287), (32,319), (32,351), (64,255), (64,319), and (128,255)\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t attentionRows = pastSteps + steps;
    if (!HasShape(context->GetInputShape(1)->GetOriginShape(),
                  {kBatch, steps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(2)->GetOriginShape(),
                  {kBatch, steps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(3)->GetOriginShape(),
                  {kBatch, steps, kQueryHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(4)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(5)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(6)->GetOriginShape(),
                  {kBatch, steps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(7)->GetOriginShape(),
                  {kBatch, steps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(8)->GetOriginShape(),
                  {kBatch, 1, steps, attentionRows}) ||
        !HasShape(context->GetInputShape(9)->GetOriginShape(),
                  {kBatch, kKvHeads, pastSteps, kHeadDim}) ||
        !HasShape(context->GetInputShape(10)->GetOriginShape(),
                  {kBatch, kKvHeads, pastSteps, kHeadDim}) ||
        !HasShape(context->GetInputShape(11)->GetOriginShape(), {16})) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: inputs violate the padded-bucket ABI\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35FullAttentionWindowDeltaPaddedCore: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35FullAttentionWindowDeltaPaddedCoreTilingData tiling;
    tiling.set_steps(static_cast<uint32_t>(steps));
    tiling.set_pastSteps(static_cast<uint32_t>(pastSteps));
    tiling.set_totalKv(static_cast<uint32_t>(attentionRows));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    // Mode 7 is the retained per-head/blockDim16 rollback.  The row-zero
    // bridge is encoded with exact_schedule_mode=1 for compatibility with
    // the current OMG/GE attribute ABI (an experimental value 2 is rejected
    // by the graph parser even though the host tiler can represent it).  The
    // kernel maps that encoded value to mode 9: valid_steps=1 uses the
    // already-qualified fixed-W255 T1 grouped arithmetic, while valid_steps>1
    // falls back to the generic physical-T16 path.  Thus one OMC still
    // covers the whole carrier range without adding a new attribute value.
    const uint32_t attentionMode =
        exactScheduleMode == 1 || exactScheduleMode == 2 ? 9U : 7U;
    tiling.set_attentionMode(attentionMode);
    tiling.set_queryHeadStart(static_cast<uint32_t>(queryHeadStart));
    tiling.set_queryHeadCount(static_cast<uint32_t>(queryHeadCount));
    const uint32_t blockDim =
        (exactScheduleMode == 1 || exactScheduleMode == 2)
            ? 1U
            : (queryHeadCount == kGroupQueryHeads
                   ? kMode7GroupBlockDim
                   : kMode7BlockDim);
    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = kWorkspaceCarrierBytes;
    printf("Qwen35FullAttentionWindowDeltaPaddedCore: physicalT=%ld P=%ld physicalTotal=%ld runtimeValidSteps=true present=%ld queryHeadStart=%ld queryHeadCount=%ld blockDim=%u attentionMode=%u exactScheduleMode=%ld UB=%lu workspace=%lu\n",
           steps, pastSteps, attentionRows, steps, queryHeadStart,
           queryHeadCount, blockDim, attentionMode,
           exactScheduleMode, ubBytes, kWorkspaceCarrierBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus WindowDeltaPaddedInferShape(
    gert::InferShapeContext *context)
{
    const int64_t steps = context->GetInputShape(0)->GetDim(1);
    int64_t queryHeadStart = 0;
    int64_t queryHeadCount = kQueryHeads;
    if (!GetHeadGroup(context, queryHeadStart, queryHeadCount)) {
        return GRAPH_FAILED;
    }
    SetShape(context->GetOutputShape(0),
             {kBatch, steps, queryHeadCount, kHeadDim});
    SetShape(context->GetOutputShape(1),
             {kBatch, queryHeadCount / kGroupQueryHeads, steps, kHeadDim});
    SetShape(context->GetOutputShape(2),
             {kBatch, queryHeadCount / kGroupQueryHeads, steps, kHeadDim});
    return GRAPH_SUCCESS;
}

static ge::graphStatus WindowDeltaPaddedInferDataType(
    gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(9));
    context->SetOutputDataType(2, context->GetInputDataType(10));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35FullAttentionWindowDeltaPaddedCore : public OpDef {
public:
    explicit Qwen35FullAttentionWindowDeltaPaddedCore(const char *name)
        : OpDef(name)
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
        this->Input("valid_steps_carrier").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("gated_context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("current_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("current_value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("query_head_start").AttrType(OPTIONAL).Int(0);
        this->Attr("query_head_count").AttrType(OPTIONAL).Int(kQueryHeads);
        this->Attr("exact_schedule_mode").AttrType(OPTIONAL).Int(0);
        this->SetInferShape(ge::WindowDeltaPaddedInferShape);
        this->SetInferDataType(ge::WindowDeltaPaddedInferDataType);
        this->AICore().SetTiling(optiling::WindowDeltaPaddedTilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35FullAttentionWindowDeltaPaddedCore);
}  // namespace ops
