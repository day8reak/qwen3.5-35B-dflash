#include "qwen35_dflash_attention_core_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// DDK 6.0.1.0's process-local OPP loader requires this compatibility symbol.
// Static initialization has already registered the OpDef and tiling data.
extern "C" __attribute__((visibility("default"))) int
TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kQueryHeads = 32;
constexpr int64_t kKvHeads = 8;
constexpr int64_t kQueryRows = 16;
constexpr int64_t kBootstrapKvRows = 144;
constexpr int64_t kMaxKvRows = 272;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kHidden = kQueryHeads * kHeadDim;
constexpr uint64_t kRequiredUbBytes = 87040;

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

bool IsSupportedKvRows(int64_t rows)
{
    return rows == kBootstrapKvRows || rows == kMaxKvRows;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &queryShape =
        context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &keyShape =
        context->GetInputShape(1)->GetOriginShape();
    const gert::Shape &valueShape =
        context->GetInputShape(2)->GetOriginShape();
    const gert::Shape &maskShape =
        context->GetInputShape(3)->GetOriginShape();
    const int64_t kvRows = keyShape.GetDimNum() == 4U
        ? keyShape.GetDim(2) : -1;
    if (!HasShape(queryShape,
                  {kBatch, kQueryHeads, kQueryRows, kHeadDim}) ||
        !IsSupportedKvRows(kvRows) ||
        !HasShape(keyShape,
                  {kBatch, kKvHeads, kvRows, kHeadDim}) ||
        !HasShape(valueShape,
                  {kBatch, kKvHeads, kvRows, kHeadDim}) ||
        !HasShape(maskShape,
                  {kBatch, 1, kQueryRows, kvRows})) {
        printf(
            "Qwen35DFlashAttentionCore: expected query[1,32,16,128], "
            "key/value[1,8,K,128], mask[1,1,16,K], "
            "K in {144,272}\n");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kRequiredUbBytes) {
        printf(
            "Qwen35DFlashAttentionCore: requires at least %lu UB bytes, "
            "platform reports %lu\n",
            kRequiredUbBytes, ubBytes);
        return ge::GRAPH_FAILED;
    }

    Qwen35DFlashAttentionCoreTilingData tiling;
    tiling.set_ubBytes(static_cast<uint32_t>(ubBytes));
    tiling.set_kvRows(static_cast<uint32_t>(kvRows));
    context->SetBlockDim(static_cast<uint32_t>(kKvHeads));
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0U;
    printf(
        "Qwen35DFlashAttentionCore: native-Cube T16/K%ld blockDim=8 "
        "oneKvHeadPerBlock KVLifetimeOverlay fourProbabilityBanks "
        "UB=%lu workspace=0\n",
        kvRows, ubBytes);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, kQueryRows);
    output->SetDim(1, kHidden);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35DFlashAttentionCore : public OpDef {
public:
    explicit Qwen35DFlashAttentionCore(const char *name) : OpDef(name)
    {
        this->Input("query").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("key").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("additive_mask").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("context").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35DFlashAttentionCore);
}  // namespace ops
