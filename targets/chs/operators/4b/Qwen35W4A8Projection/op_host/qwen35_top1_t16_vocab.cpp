#include "qwen35_top1_t16_vocab_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kRows = 16;
constexpr int64_t kVocab = 248320;
constexpr uint32_t kContractTag = 0x3516A001U;
}  // namespace

namespace optiling {
static ge::graphStatus Top1T16VocabTiling(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &logits =
        context->GetInputShape(0)->GetOriginShape();
    if (logits.GetDimNum() != 2U || logits.GetDim(0) != kRows ||
        logits.GetDim(1) != kVocab) {
        printf(
            "Qwen35Top1T16Vocab requires logits=[16,248320]; "
            "got rank=%zu d0=%lld d1=%lld\n",
            logits.GetDimNum(),
            static_cast<long long>(
                logits.GetDimNum() > 0U ? logits.GetDim(0) : -1),
            static_cast<long long>(
                logits.GetDimNum() > 1U ? logits.GetDim(1) : -1));
        return ge::GRAPH_FAILED;
    }

    Qwen35Top1T16VocabTilingData tiling;
    tiling.set_contract_tag(kContractTag);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    // V2 deliberately uses one general core for all rows. It publishes the
    // complete int32[16] result with one aligned 64-byte DMA instead of sixteen
    // disjoint scalar GM stores. The exact comparison contract is unchanged.
    context->SetBlockDim(1U);
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus Top1T16VocabInferShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *logits = context->GetInputShape(0);
    if (logits->GetDimNum() != 2U || logits->GetDim(0) != kRows ||
        logits->GetDim(1) != kVocab) {
        return GRAPH_FAILED;
    }
    gert::Shape *tokenIds = context->GetOutputShape(0);
    tokenIds->SetDimNum(1);
    tokenIds->SetDim(0, kRows);
    return GRAPH_SUCCESS;
}

static ge::graphStatus Top1T16VocabInferDataType(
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
class Qwen35Top1T16Vocab : public OpDef {
public:
    explicit Qwen35Top1T16Vocab(const char *name) : OpDef(name)
    {
        this->Input("logits")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::Top1T16VocabInferShape);
        this->SetInferDataType(ge::Top1T16VocabInferDataType);
        this->AICore().SetTiling(optiling::Top1T16VocabTiling);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("kirin9030", config);
    }
};

OP_ADD(Qwen35Top1T16Vocab);
}  // namespace ops
