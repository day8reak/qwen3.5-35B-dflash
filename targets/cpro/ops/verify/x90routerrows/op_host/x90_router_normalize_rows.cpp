#include "x90_router_normalize_rows_tiling.h"
#include "register/op_def_registry.h"
namespace {
bool ValidShape(const gert::Shape& s) {
    return s.GetDimNum() == 2 && (s.GetDim(0) == 1 || s.GetDim(0) == 64) && s.GetDim(1) == 8;
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    const auto *ids = ctx->GetInputShape(1);
    if (x == nullptr || ids == nullptr || !ValidShape(*x) || !ValidShape(*ids) || x->GetDim(0) != ids->GetDim(0)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *x;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto& s = ctx->GetInputShape(0)->GetStorageShape();
    const auto& ids = ctx->GetInputShape(1)->GetStorageShape();
    if (!ValidShape(s) || !ValidShape(ids) || s.GetDim(0) != ids.GetDim(0)) return ge::GRAPH_FAILED;
    optiling::X90RouterNormalizeRowsTilingData t;
    t.set_rows(s.GetDim(0));
    auto *raw = ctx->GetRawTilingData();
    t.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(t.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90RouterNormalizeRows : public OpDef {
public:
    explicit X90RouterNormalizeRows(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("row_idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90RouterNormalizeRows);
}
