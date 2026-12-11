#include "x90_flash_gqa_prefill_tiling.h"
#include "register/op_def_registry.h"

namespace {
using Shape = gert::Shape;

bool validTokens(int64_t t) { return t == 64 || t == 128 || t == 256; }

ge::graphStatus flashGqaShape(gert::InferShapeContext* ctx) {
    const auto* q = ctx->GetInputShape(0);
    const auto* k = ctx->GetInputShape(1);
    const auto* v = ctx->GetInputShape(2);
    const auto* pages = ctx->GetInputShape(3);
    const auto* allQLen = ctx->GetInputShape(4);
    const auto* effLen = ctx->GetInputShape(5);
    if (!q || !k || !v || !pages || !allQLen || !effLen) return ge::GRAPH_FAILED;
    if (q->GetDimNum() != 4 || q->GetDim(0) != 1 || !validTokens(q->GetDim(1)) ||
        q->GetDim(2) != 16 || q->GetDim(3) != 256) return ge::GRAPH_FAILED;
    if (k->GetDimNum() != 4 || v->GetDimNum() != 4) return ge::GRAPH_FAILED;
    const int64_t maxPages = k->GetDim(0);
    if (maxPages <= 0 || maxPages > 4096 ||
        k->GetDim(1) != 32 || k->GetDim(2) != 32 || k->GetDim(3) != 16 ||
        v->GetDim(0) != maxPages || v->GetDim(1) != 32 || v->GetDim(2) != 32 || v->GetDim(3) != 16) {
        return ge::GRAPH_FAILED;
    }
    if (pages->GetDimNum() != 2 || pages->GetDim(0) != 1 || pages->GetDim(1) != maxPages) return ge::GRAPH_FAILED;
    if (allQLen->GetDimNum() != 1 || allQLen->GetDim(0) != 1) return ge::GRAPH_FAILED;
    if (effLen->GetDimNum() != 1 || effLen->GetDim(0) != 1) return ge::GRAPH_FAILED;

    const int64_t t = q->GetDim(1);
    for (int i = 0; i < 2; ++i) {
        auto* out = ctx->GetOutputShape(i);
        out->SetDimNum(2);
        out->SetDim(0, 8 * t);
        out->SetDim(1, 256);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus flashGqaDtype(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    ctx->SetOutputDataType(1, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus flashGqaTiling(gert::TilingContext* ctx) {
    const auto& q = ctx->GetInputShape(0)->GetStorageShape();
    const auto& k = ctx->GetInputShape(1)->GetStorageShape();
    const int64_t tokens = q.GetDim(1);
    const int64_t maxPages = k.GetDim(0);
    if (!validTokens(tokens) || maxPages <= 0 || maxPages > 4096) return ge::GRAPH_FAILED;

    optiling::X90FlashGqaPrefillTilingData cfg;
    cfg.set_tokens(static_cast<uint32_t>(tokens));
    cfg.set_max_pages(static_cast<uint32_t>(maxPages));
    auto* raw = ctx->GetRawTilingData();
    cfg.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(cfg.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class X90FlashGqaPrefill : public OpDef {
public:
    explicit X90FlashGqaPrefill(const char* name) : OpDef(name) {
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("pages").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("effective_length").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        this->Output("first").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("second").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(flashGqaShape).SetInferDataType(flashGqaDtype);
        this->AICore().SetTiling(flashGqaTiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90FlashGqaPrefill);
}  // namespace ops
