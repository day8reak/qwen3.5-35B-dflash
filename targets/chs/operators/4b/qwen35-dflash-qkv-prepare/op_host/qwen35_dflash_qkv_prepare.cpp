#include "qwen35_dflash_qkv_prepare_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" __attribute__((visibility("default"))) int
TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kQueryRows = 16;
constexpr int64_t kContextRows = 128;
constexpr int64_t kTotalRows = 144;
constexpr int64_t kQueryHeads = 32;
constexpr int64_t kKvHeads = 8;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kQueryWidth = kQueryHeads * kHeadDim;
constexpr int64_t kKvWidth = kKvHeads * kHeadDim;
constexpr uint64_t kRequiredUbBytes = 5632;

bool HasShape(const gert::Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dimension : expected) {
        if (shape.GetDim(index++) != dimension) {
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
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (!HasShape(
            context->GetInputShape(0)->GetOriginShape(),
            {kQueryRows, kQueryWidth}) ||
        !HasShape(
            context->GetInputShape(1)->GetOriginShape(),
            {kTotalRows, kKvWidth}) ||
        !HasShape(
            context->GetInputShape(2)->GetOriginShape(),
            {kTotalRows, kKvWidth}) ||
        !HasShape(
            context->GetInputShape(3)->GetOriginShape(),
            {kHeadDim}) ||
        !HasShape(
            context->GetInputShape(4)->GetOriginShape(),
            {kHeadDim}) ||
        !HasShape(
            context->GetInputShape(5)->GetOriginShape(),
            {kBatch, kTotalRows, kHeadDim}) ||
        !HasShape(
            context->GetInputShape(6)->GetOriginShape(),
            {kBatch, kTotalRows, kHeadDim})) {
        printf(
            "Qwen35DFlashQkvPrepare: expected query[16,4096], "
            "key/value[144,1024], q/k delta[128], "
            "rotary cos/sin[1,144,128]\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf(
            "Qwen35DFlashQkvPrepare: requires at least %lu UB bytes, "
            "platform reports %lu\n",
            kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35DFlashQkvPrepareTilingData tiling;
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    context->SetBlockDim(1U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0U;
    printf(
        "Qwen35DFlashQkvPrepare: static T16/P128 blockDim=1 "
        "Q32/KV8/H128 UB=%lu workspace=0\n",
        ubBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    SetShape(
        context->GetOutputShape(0),
        {kBatch, kQueryHeads, kQueryRows, kHeadDim});
    SetShape(
        context->GetOutputShape(1),
        {kBatch, kKvHeads, kTotalRows, kHeadDim});
    SetShape(
        context->GetOutputShape(2),
        {kBatch, kKvHeads, kTotalRows, kHeadDim});
    SetShape(
        context->GetOutputShape(3),
        {kBatch, kKvHeads, kContextRows, kHeadDim});
    SetShape(
        context->GetOutputShape(4),
        {kBatch, kKvHeads, kContextRows, kHeadDim});
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    for (size_t output = 0; output < 5; ++output) {
        context->SetOutputDataType(output, context->GetInputDataType(0));
    }
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35DFlashQkvPrepare : public OpDef {
public:
    explicit Qwen35DFlashQkvPrepare(const char *name) : OpDef(name)
    {
        this->Input("query_flat").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("key_flat").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("value_flat").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("q_norm_weight_delta").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("k_norm_weight_delta").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("rotary_cos").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("rotary_sin").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("query_rope").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("key_context128_noise16").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("value_context128_noise16").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("key_committable_context128").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("value_committable_context128").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35DFlashQkvPrepare);
}  // namespace ops
