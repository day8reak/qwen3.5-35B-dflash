#include "x90_merge_gqa_gate_quant_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool validTokens(int64_t t) { return t == 64 || t == 128 || t == 256; }

ge::graphStatus mergeGateQuantShape(gert::InferShapeContext* ctx) {
    const auto* a = ctx->GetInputShape(0);
    const auto* b = ctx->GetInputShape(1);
    const auto* g = ctx->GetInputShape(2);
    if (!a || !b || !g || a->GetDimNum() != 2 || b->GetDimNum() != 2 || g->GetDimNum() != 3 ||
        a->GetDim(1) != 256 || b->GetDim(1) != 256 || a->GetDim(0) != b->GetDim(0) ||
        g->GetDim(0) != 1 || g->GetDim(2) != 4096) return ge::GRAPH_FAILED;
    const int64_t t = g->GetDim(1);
    if (!validTokens(t) || a->GetDim(0) != 8 * t) return ge::GRAPH_FAILED;
    auto* codes = ctx->GetOutputShape(0);
    codes->SetDimNum(2);
    codes->SetDim(0, t);
    codes->SetDim(1, 4096);
    auto* scales = ctx->GetOutputShape(1);
    scales->SetDimNum(1);
    scales->SetDim(0, t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus mergeGateQuantDtype(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus mergeGateQuantTiling(gert::TilingContext* ctx) {
    const auto& a = ctx->GetInputShape(0)->GetStorageShape();
    const int64_t t = a.GetDim(0) / 8;
    if ((a.GetDim(0) % 8) != 0 || !validTokens(t)) return ge::GRAPH_FAILED;
    optiling::X90MergeGqaGateQuantTilingData cfg;
    cfg.set_tokens(static_cast<uint32_t>(t));
    auto* raw = ctx->GetRawTilingData();
    cfg.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(cfg.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class X90MergeGqaGateQuant : public OpDef {
public:
    explicit X90MergeGqaGateQuant(const char* name) : OpDef(name) {
        this->Input("first").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("second").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(mergeGateQuantShape).SetInferDataType(mergeGateQuantDtype);
        this->AICore().SetTiling(mergeGateQuantTiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90MergeGqaGateQuant);
}  // namespace ops
