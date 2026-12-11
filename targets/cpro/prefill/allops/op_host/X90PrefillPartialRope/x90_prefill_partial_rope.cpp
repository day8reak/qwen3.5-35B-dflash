#include "x90_prefill_partial_rope_tiling.h"
#include "register/op_def_registry.h"
namespace {
template<class X, class Y> bool Valid(const X& x, const Y& c, const Y& s) {
    if (x.GetDimNum() != 4 || x.GetDim(0) != 1 || x.GetDim(3) != 256) return false;
    const int64_t t = x.GetDim(1);
    const int64_t h = x.GetDim(2);
    return (t == 1 || t == 64 || t == 128 || t == 256) && (h == 2 || h == 16) &&
           c.GetDimNum() == 3 && c.GetDim(0) == 1 && c.GetDim(1) == t && c.GetDim(2) == 64 &&
           s.GetDimNum() == 3 && s.GetDim(0) == 1 && s.GetDim(1) == t && s.GetDim(2) == 64;
}
ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
    const auto* x = ctx->GetInputShape(0);
    const auto* c = ctx->GetInputShape(1);
    const auto* s = ctx->GetInputShape(2);
    if (!x || !c || !s || !Valid(*x,*c,*s)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *x;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext* ctx) {
    const auto& x = ctx->GetInputShape(0)->GetStorageShape();
    const auto& c = ctx->GetInputShape(1)->GetStorageShape();
    const auto& s = ctx->GetInputShape(2)->GetStorageShape();
    if (!Valid(x,c,s)) return ge::GRAPH_FAILED;
    optiling::X90PrefillPartialRopeTilingData tile;
    tile.set_heads(static_cast<uint32_t>(x.GetDim(2)));
    tile.set_tokens(static_cast<uint32_t>(x.GetDim(1)));
    auto* raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90PrefillPartialRope : public OpDef {
public:
    explicit X90PrefillPartialRope(const char* name) : OpDef(name) {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("cos").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("sin").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferType);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
              .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false);
        AICore().SetTiling(Tile).AddConfig("kirinx90",config);
    }
};
OP_ADD(X90PrefillPartialRope);
}
