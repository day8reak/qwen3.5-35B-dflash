#include "qwen35_full_attention_window_core_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kSteps = 1;
constexpr int64_t kQueryHeads = 16;
constexpr int64_t kKvHeads = 4;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kRotaryDim = 64;
constexpr int64_t kWindowPast = 255;
constexpr int64_t kAttentionRows = 256;
constexpr uint64_t kRequiredUbBytes = 102400;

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
static ge::graphStatus WindowTilingFunc(gert::TilingContext *context)
{
    if (!HasShape(context->GetInputShape(0)->GetOriginShape(),
                  {kBatch, kSteps, kQueryHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(1)->GetOriginShape(),
                  {kBatch, kSteps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(2)->GetOriginShape(),
                  {kBatch, kSteps, kKvHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(3)->GetOriginShape(),
                  {kBatch, kSteps, kQueryHeads, kHeadDim}) ||
        !HasShape(context->GetInputShape(4)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(5)->GetOriginShape(), {kHeadDim}) ||
        !HasShape(context->GetInputShape(6)->GetOriginShape(),
                  {kBatch, kSteps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(7)->GetOriginShape(),
                  {kBatch, kSteps, kRotaryDim}) ||
        !HasShape(context->GetInputShape(8)->GetOriginShape(),
                  {kBatch, 1, kSteps, kAttentionRows}) ||
        !HasShape(context->GetInputShape(9)->GetOriginShape(),
                  {kBatch, kKvHeads, kWindowPast, kHeadDim}) ||
        !HasShape(context->GetInputShape(10)->GetOriginShape(),
                  {kBatch, kKvHeads, kWindowPast, kHeadDim})) {
        printf("Qwen35FullAttentionWindowCore: inputs violate the fixed-capacity W=255 T1 ABI; logical prefixes must be right-aligned and masked at runtime\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf("Qwen35FullAttentionWindowCore: requires at least %lu UB bytes, platform reports %lu\n",
               kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35FullAttentionWindowCoreTilingData tiling;
    tiling.set_steps(1U);
    tiling.set_pastSteps(static_cast<uint32_t>(kWindowPast));
    tiling.set_totalKv(static_cast<uint32_t>(kAttentionRows));
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    tiling.set_attentionMode(4U);
    context->SetBlockDim(1U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0U;
    printf("Qwen35FullAttentionWindowCore: T=1 physicalP=255 total=256 present=255 rightAlignedMaskedPrefix=true blockDim=1 attentionMode=4 UB=%lu\n",
           ubBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus WindowInferShape(gert::InferShapeContext *context)
{
    SetShape(context->GetOutputShape(0),
             {kBatch, kSteps, kQueryHeads, kHeadDim});
    SetShape(context->GetOutputShape(1),
             {kBatch, kKvHeads, kWindowPast, kHeadDim});
    SetShape(context->GetOutputShape(2),
             {kBatch, kKvHeads, kWindowPast, kHeadDim});
    return GRAPH_SUCCESS;
}

static ge::graphStatus WindowInferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(9));
    context->SetOutputDataType(2, context->GetInputDataType(10));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35FullAttentionWindowCore : public OpDef {
public:
    explicit Qwen35FullAttentionWindowCore(const char *name) : OpDef(name)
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
        this->SetInferShape(ge::WindowInferShape);
        this->SetInferDataType(ge::WindowInferDataType);
        this->AICore().SetTiling(optiling::WindowTilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35FullAttentionWindowCore);
}  // namespace ops
