#include "ops_draft_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <initializer_list>
#include <cstdint>

namespace {
bool eq(const gert::Shape* s, std::initializer_list<int64_t> ds) {
    if (!s || s->GetDimNum() != ds.size()) return false;
    size_t i = 0; for (auto d : ds) if (s->GetDim(i++) != d) return false; return true;
}
void put(gert::Shape* s, std::initializer_list<int64_t> ds) {
    s->SetDimNum(ds.size()); size_t i = 0; for (auto d : ds) s->SetDim(i++, d);
}
template<class T> ge::graphStatus finish(gert::TilingContext* c, T& d, int blocks) {
    auto raw = c->GetRawTilingData();
    if (!raw || raw->GetCapacity() < d.GetDataSize()) return ge::GRAPH_FAILED;
    d.SaveToBuffer(raw->GetData(), raw->GetCapacity()); raw->SetDataSize(d.GetDataSize());
    c->SetBlockDim(blocks); c->SetTilingKey(1); c->GetWorkspaceSizes(1)[0] = 0; return ge::GRAPH_SUCCESS;
}

bool get2d(const gert::Shape& s, uint32_t& r, uint32_t& c) {
    if (s.GetDimNum() != 2) return false;
    int64_t rr = s.GetDim(0), cc = s.GetDim(1);
    if (rr <= 0 || cc <= 0 || rr > 2147483647 || cc > 2147483647) return false;
    r = static_cast<uint32_t>(rr); c = static_cast<uint32_t>(cc); return true;
}

ge::graphStatus infer_cw(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {1,2048,8,128}) || !eq(c->GetInputShape(1), {1,2048,8,128}) ||
        !eq(c->GetInputShape(2), {1,16,8,128}) || !eq(c->GetInputShape(3), {1,16,8,128}) ||
        !eq(c->GetInputShape(4), {1}) || !eq(c->GetInputShape(5), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {1,2048,8,128});
    put(c->GetOutputShape(1), {1,2048,8,128});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_cw(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    c->SetOutputDataType(1, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_cw(gert::TilingContext* c) {
    optiling::X90DraftCacheWriteTilingData d; d.set_unused(0); return finish(c, d, 1);
}

ge::graphStatus infer_att(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {1,16,32,128}) || !eq(c->GetInputShape(1), {1,2048,8,128}) ||
        !eq(c->GetInputShape(2), {1,2048,8,128}) || !eq(c->GetInputShape(3), {1,16,8,128}) ||
        !eq(c->GetInputShape(4), {1,16,8,128}) || !eq(c->GetInputShape(5), {1}) ||
        !eq(c->GetInputShape(6), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {1,16,32,128});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_att(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_att(gert::TilingContext* c) {
    optiling::X90DraftIncAttentionTilingData d; d.set_unused(0); return finish(c, d, 1);
}

ge::graphStatus infer_cmm(gert::InferShapeContext* c) {
    if (!c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetOutputShape(0)) return ge::GRAPH_FAILED;
    uint32_t m = 0, k = 0, n = 0, k2 = 0;
    if (!get2d(*c->GetInputShape(0), m, k) || !get2d(*c->GetInputShape(1), n, k2) || k != k2) {
        return ge::GRAPH_SUCCESS;
    }
    put(c->GetOutputShape(0), {static_cast<int64_t>(m), static_cast<int64_t>(n)});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_cmm(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_cmm(gert::TilingContext* c) {
    uint32_t m = 0, k = 0, n = 0, k2 = 0;
    if (!c->GetInputShape(0) || !c->GetInputShape(1)) return ge::GRAPH_FAILED;
    if (!get2d(c->GetInputShape(0)->GetOriginShape(), m, k) ||
        !get2d(c->GetInputShape(1)->GetOriginShape(), n, k2) || k != k2) return ge::GRAPH_FAILED;
    optiling::CustomMatmulTilingData d;
    d.set_m(m); d.set_k(k); d.set_n(n); d.set_blockDim(1); d.set_kSplit(16);
    return finish(c, d, 1);
}

ge::graphStatus infer_rn(gert::InferShapeContext* c) {
    auto xs = c->GetInputShape(0); auto gs = c->GetInputShape(1);
    if (!xs || !gs || xs->GetDimNum() != 2 || gs->GetDimNum() != 1) return ge::GRAPH_FAILED;
    if (xs->GetDim(1) != gs->GetDim(0)) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {xs->GetDim(0), xs->GetDim(1)});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_rn(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_rn(gert::TilingContext* c) {
    auto xs = c->GetInputShape(0)->GetOriginShape();
    if (xs.GetDimNum() != 2) return ge::GRAPH_FAILED;
    optiling::X90DraftRmsNormTilingData d;
    d.set_rows(static_cast<uint32_t>(xs.GetDim(0)));
    d.set_cols(static_cast<uint32_t>(xs.GetDim(1)));
    return finish(c, d, 1);
}

ge::graphStatus infer_w8(gert::InferShapeContext* c) {
    auto xs = c->GetInputShape(0); auto ws = c->GetInputShape(1); auto ss = c->GetInputShape(2);
    if (!xs || !ws || !ss || xs->GetDimNum() != 2 || ws->GetDimNum() != 2 || ss->GetDimNum() != 2) return ge::GRAPH_FAILED;
    int64_t m = xs->GetDim(0), k = xs->GetDim(1), n = ws->GetDim(0), k2 = ws->GetDim(1);
    if ((m != 16 && m != 32) || k != k2 || (k % 2048) != 0 || (n % 512) != 0) return ge::GRAPH_FAILED;
    if (ss->GetDim(0) != k / 2048 || ss->GetDim(1) != n) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {m, n});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_w8(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_w8(gert::TilingContext* c) {
    auto xs = c->GetInputShape(0)->GetStorageShape();
    auto ws = c->GetInputShape(1)->GetStorageShape();
    optiling::X90DraftW8LinearTilingData d;
    d.set_m(static_cast<uint32_t>(xs.GetDim(0)));
    d.set_k(static_cast<uint32_t>(xs.GetDim(1)));
    d.set_n(static_cast<uint32_t>(ws.GetDim(0)));
    return finish(c, d, 1);
}
} // namespace

namespace ops {
class X90DraftCacheWrite : public OpDef { public: explicit X90DraftCacheWrite(const char* n) : OpDef(n) {
    Input("k_in").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("v_in").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("k_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("v_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("start").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("valid").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("k_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("v_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_cw); SetInferDataType(dtype_cw); AICore().SetTiling(tile_cw); AICore().AddConfig("kirinx90");
}};
OP_ADD(X90DraftCacheWrite);

class X90DraftIncAttention : public OpDef { public: explicit X90DraftIncAttention(const char* n) : OpDef(n) {
    Input("q").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("k_cache").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("v_cache").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("k_noise").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("v_noise").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("total_ctx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("causal").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_att); SetInferDataType(dtype_att); AICore().SetTiling(tile_att); AICore().AddConfig("kirinx90");
}};
OP_ADD(X90DraftIncAttention);

class CustomMatmul : public OpDef { public: explicit CustomMatmul(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_cmm); SetInferDataType(dtype_cmm); AICore().SetTiling(tile_cmm); AICore().AddConfig("kirinx90");
}};
OP_ADD(CustomMatmul);

class X90DraftRmsNorm : public OpDef { public: explicit X90DraftRmsNorm(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_rn); SetInferDataType(dtype_rn); AICore().SetTiling(tile_rn); AICore().AddConfig("kirinx90");
}};
OP_ADD(X90DraftRmsNorm);

class X90DraftW8Linear : public OpDef { public: explicit X90DraftW8Linear(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_w8); SetInferDataType(dtype_w8); AICore().SetTiling(tile_w8); AICore().AddConfig("kirinx90");
}};
OP_ADD(X90DraftW8Linear);
}
