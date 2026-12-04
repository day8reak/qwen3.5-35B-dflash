#include "qwen35_full_attention_window_delta_t16_core_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kQueryHeads = 16;
constexpr int64_t kKvHeads = 4;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kRotaryDim = 64;
constexpr int64_t kWindowPast = 255;
constexpr uint64_t kRequiredUbBytes = 102400;
constexpr size_t kWorkspaceBytes =
    static_cast<size_t>(kQueryHeads) *
    static_cast<size_t>(34816) * sizeof(float);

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
}  // namespace

namespace optiling {
static ge::graphStatus WindowDeltaT16TilingFunc(gert::TilingContext *context)
{
    const gert::Shape query = context->GetInputShape(0)->GetOriginShape();
    if (query.GetDimNum() != 4 || query.GetDim(0) != kBatch ||
        query.GetDim(1) < 1 || query.GetDim(1) > 16 ||
        query.GetDim(2) != kQueryHeads || query.GetDim(3) != kHeadDim) {
        printf("Qwen35FullAttentionWindowDeltaT16Core: query must be [1,T,16,256] with 1 <= T <= 16\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t steps = query.GetDim(1);
    const int64_t attentionRows = kWindowPast + steps;
    if (!HasShape(context->GetInputShape(0)->GetOriginShape(),
                  {kBatch, steps, kQueryHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(1)->GetOriginShape(),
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
                  {kBatch, kKvHeads, kWindowPast, kHeadDim}) ||
        !HasShape(context->GetInputShape(10)->GetOriginShape(),
                  {kBatch, kKvHeads, kWindowPast, kHeadDim})) {
        printf("Qwen35FullAttentionWindowDeltaT16Core: inputs violate the fixed W=255 T16 ABI\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35FullAttentionWindowDeltaT16Core: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35FullAttentionWindowDeltaT16CoreTilingData tiling;
    tiling.set_steps(static_cast<uint32_t>(steps));
    tiling.set_pastSteps(static_cast<uint32_t>(kWindowPast));
    tiling.set_totalKv(static_cast<uint32_t>(attentionRows));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    tiling.set_attentionMode(6U);
    context->SetBlockDim(1U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = kWorkspaceBytes;
    printf("Qwen35FullAttentionWindowDeltaT16Core: T=%ld P=255 total=%ld present=%ld blockDim=1 attentionMode=6 UB=%lu workspace=%zu\n",
           steps, attentionRows, steps, ubBytes, kWorkspaceBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus WindowDeltaT16InferShape(gert::InferShapeContext *context)
{
    const int64_t steps = context->GetInputShape(0)->GetDim(1);
    SetShape(context->GetOutputShape(0),
             {kBatch, steps, kQueryHeads, kHeadDim});
    SetShape(context->GetOutputShape(1),
             {kBatch, kKvHeads, steps, kHeadDim});
    SetShape(context->GetOutputShape(2),
             {kBatch, kKvHeads, steps, kHeadDim});
    return GRAPH_SUCCESS;
}

static ge::graphStatus WindowDeltaT16InferDataType(
    gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(9));
    context->SetOutputDataType(2, context->GetInputDataType(10));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35FullAttentionWindowDeltaT16Core : public OpDef {
public:
    explicit Qwen35FullAttentionWindowDeltaT16Core(const char *name)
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
        this->Output("gated_context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("current_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("current_value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::WindowDeltaT16InferShape);
        this->SetInferDataType(ge::WindowDeltaT16InferDataType);
        this->AICore().SetTiling(optiling::WindowDeltaT16TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35FullAttentionWindowDeltaT16Core);
}  // namespace ops
