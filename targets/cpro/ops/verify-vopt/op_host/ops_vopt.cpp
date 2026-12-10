#include "ops_vopt_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <initializer_list>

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
ge::graphStatus dtype_half(gert::InferDataTypeContext* c) { c->SetOutputDataType(0, ge::DT_FLOAT16); return ge::GRAPH_SUCCESS; }

// 1. X90MainRouter (8-core vectorized)
ge::graphStatus infer_router(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 256) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 1) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 8});
    put(c->GetOutputShape(1), {rows, 8});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_router(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    c->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_router(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::X90MainRouterTilingData d; d.set_rows(rows);
    return finish(c, d, 1);
}

// 2. TargetGdnGate (8-core vectorized)
ge::graphStatus infer_gdngate(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 4096) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {128}) || !eq(c->GetInputShape(2), {x->GetDim(0), 4096})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {x->GetDim(0), 4096});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_gdngate(gert::TilingContext* c) {
    uint32_t r = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::TargetGdnGateTilingData d; d.set_rows(r * 32u);
    return finish(c, d, 1);
}

// 3. X90VerifyFlatAttention16V2 (8-core SIMD FlashAttention, Transpose-free)
ge::graphStatus infer_attn_v2(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {16, 16, 256}) ||
        !eq(c->GetInputShape(1), {64, 32, 32, 16}) ||
        !eq(c->GetInputShape(2), {64, 32, 32, 16}) ||
        !eq(c->GetInputShape(3), {16, 2048}) ||
        !eq(c->GetInputShape(4), {64}) ||
        !eq(c->GetInputShape(5), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {16, 4096});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_attn_v2(gert::TilingContext* c) {
    optiling::X90VerifyFlatAttention16V2TilingData d; d.set_unused(0);
    return finish(c, d, 1);
}

// 4. X90Chunk16PredictRanks (8-core)
ge::graphStatus infer_pred(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {16,2048}) || !eq(c->GetInputShape(1), {16,2048}) ||
        !eq(c->GetInputShape(2), {16,4096}) || !eq(c->GetInputShape(3), {16,32}) ||
        !eq(c->GetInputShape(4), {16,32}) || !eq(c->GetInputShape(5), {32,128,128}) ||
        !eq(c->GetInputShape(6), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {16,4096}); put(c->GetOutputShape(1), {32,16,128});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_pred(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16); c->SetOutputDataType(1, ge::DT_FLOAT); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_pred(gert::TilingContext* c) {
    optiling::X90Chunk16PredictRanksTilingData d; d.set_headsPerCore(16); return finish(c, d, 1);
}

// 5. X90Chunk16ReplayRanks (8-core)
ge::graphStatus infer_rep(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {16,2048}) || !eq(c->GetInputShape(1), {16,4096}) ||
        !eq(c->GetInputShape(2), {16,32}) || !eq(c->GetInputShape(3), {16,32}) ||
        !eq(c->GetInputShape(4), {32,128,128}) || !eq(c->GetInputShape(5), {1}) ||
        !eq(c->GetInputShape(6), {32,16,128})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {32,128,128}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_rep(gert::TilingContext* c) {
    optiling::X90Chunk16ReplayRanksTilingData d; d.set_headsPerCore(16); return finish(c, d, 1);
}

// 6. X90QLinearSmallFp32Token (TRUE 8-core! KirinX90.ini reports GetCoreNumAic()==1 so set 8 explicitly)
ge::graphStatus infer_small(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(1);
    if (rows != 16) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {k, n/8}) || !eq(s, {k/256, n}) || !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_small(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape();
    auto s = c->GetInputShape(2)->GetStorageShape();
    uint32_t k = static_cast<uint32_t>(x.GetDim(1));
    uint32_t n = static_cast<uint32_t>(s.GetDim(1));
    uint32_t rows = static_cast<uint32_t>(x.GetDim(0));
    optiling::X90QLinearSmallFp32TokenTilingData d; d.set_k(k); d.set_n(n); d.set_rows(rows);
    return finish(c, d, 1);
}

// 7. X90VerifyRoutedTop8 (TRUE 8-core + stack sort + unified W13/W2 double-buffered pipeline!)
ge::graphStatus infer_routed(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 3) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(2);
    if (!((rows==16 && k==2048 && n==1024) || (rows==128 && k==512 && n==2048))) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {256, k/64, n*32}) || !eq(s, {256, k/256, n}) ||
        !eq(c->GetInputShape(3), {16, 8}) || !eq(c->GetInputShape(4), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {128, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_routed(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape(); auto s = c->GetInputShape(2)->GetStorageShape();
    optiling::X90VerifyRoutedTop8TilingData d; d.set_k(x.GetDim(1)); d.set_n(s.GetDim(2));
    return finish(c, d, 1);
}

// 8. X90DflashBlockLinear (TRUE 8-core + direct GM->L0B double-buffered pipeline!)
ge::graphStatus infer_block(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(1);
    if (rows != 16 || !((k==2048 && (n==8192||n==4096||n==256||n==512)) || (k==4096 && n==2048))) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {k, n/8}) || !eq(s, {k/256, n}) || !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_block(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape(); auto s = c->GetInputShape(2)->GetStorageShape();
    uint32_t k = static_cast<uint32_t>(x.GetDim(1));
    uint32_t n = static_cast<uint32_t>(s.GetDim(1));
    uint32_t rows = static_cast<uint32_t>(x.GetDim(0));
    optiling::X90DflashBlockLinearTilingData d; d.set_k(k); d.set_n(n); d.set_rows(rows);
    return finish(c, d, 1);
}

// 9. X90WeightedExpertSum (1-core double-buffered Axpy!)
ge::graphStatus infer_wsum(gert::InferShapeContext* c) {
    auto s = c->GetInputShape(2);
    if (!s || s->GetDimNum() != 2 || s->GetDim(1) != 8) return ge::GRAPH_FAILED;
    int64_t rows = s->GetDim(0);
    if (!eq(c->GetInputShape(0), {rows * 8, 2048}) || !eq(c->GetInputShape(1), {rows, 8})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_wsum(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(2)->GetStorageShape().GetDim(0));
    optiling::X90WeightedExpertSumTilingData d; d.set_rows(rows);
    return finish(c, d, 1);
}

// 10. X90VerifyPagedCommit16 (1-core double-buffered page copy!)
ge::graphStatus infer_paged(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {64, 32, 32, 16}) || !eq(c->GetInputShape(1), {16, 512}) ||
        !eq(c->GetInputShape(2), {1}) || !eq(c->GetInputShape(3), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {64, 32, 32, 16}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_paged(gert::TilingContext* c) {
    optiling::X90VerifyPagedCommit16TilingData d; d.set_unused(0);
    return finish(c, d, 1);
}

// 11. X90VerifyLmHead (1-core 1MB L1 ping-pong + direct GM->L0B + register __VEC_SCOPE__!)
ge::graphStatus infer_head(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {16,2048}) || !eq(c->GetInputShape(1), {2048,31040}) ||
        !eq(c->GetInputShape(2), {8,248320}) || !eq(c->GetInputShape(3), {16})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {16,248320}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_head(gert::TilingContext* c) {
    optiling::X90VerifyLmHeadTilingData d; d.set_unused(0);
    return finish(c, d, 1);
}
} // namespace

namespace ops {
class X90MainRouter : public OpDef { public: explicit X90MainRouter(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    SetInferShape(infer_router); SetInferDataType(dtype_router); AICore().SetTiling(tile_router); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90MainRouter);

class TargetGdnGate : public OpDef { public: explicit TargetGdnGate(const char* n) : OpDef(n) {
    Input("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_gdngate); SetInferDataType(dtype_half); AICore().SetTiling(tile_gdngate); AICore().AddConfig("kirinx90");
}}; OP_ADD(TargetGdnGate);

class X90VerifyFlatAttention16V2 : public OpDef { public: explicit X90VerifyFlatAttention16V2(const char* n) : OpDef(n) {
    Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pages").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
    Output("context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_attn_v2); SetInferDataType(dtype_half); AICore().SetTiling(tile_attn_v2); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyFlatAttention16V2);

class X90Chunk16PredictRanks : public OpDef { public: explicit X90Chunk16PredictRanks(const char* n) : OpDef(n) {
    Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("log_decay").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("initial").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("ranks").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_pred); SetInferDataType(dtype_pred); AICore().SetTiling(tile_pred); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90Chunk16PredictRanks);

class X90Chunk16ReplayRanks : public OpDef { public: explicit X90Chunk16ReplayRanks(const char* n) : OpDef(n) {
    Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("log_decay").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("initial").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("ranks").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_rep); SetInferDataType(dtype_half); AICore().SetTiling(tile_rep); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90Chunk16ReplayRanks);

class X90QLinearSmallFp32Token : public OpDef { public: explicit X90QLinearSmallFp32Token(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_small); SetInferDataType(dtype_half); AICore().SetTiling(tile_small); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90QLinearSmallFp32Token);

class X90VerifyRoutedTop8 : public OpDef { public: explicit X90VerifyRoutedTop8(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
    Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_routed); SetInferDataType(dtype_half); AICore().SetTiling(tile_routed); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRoutedTop8);

class X90DflashBlockLinear : public OpDef { public: explicit X90DflashBlockLinear(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_block); SetInferDataType(dtype_half); AICore().SetTiling(tile_block); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90DflashBlockLinear);

class X90WeightedExpertSum : public OpDef { public: explicit X90WeightedExpertSum(const char* n) : OpDef(n) {
    Input("expanded").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("mapping").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_wsum); SetInferDataType(dtype_half); AICore().SetTiling(tile_wsum); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90WeightedExpertSum);

class X90VerifyPagedCommit16 : public OpDef { public: explicit X90VerifyPagedCommit16(const char* n) : OpDef(n) {
    Input("prior").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("updates").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("start").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_paged); SetInferDataType(dtype_half); AICore().SetTiling(tile_paged); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyPagedCommit16);

class X90VerifyLmHead : public OpDef { public: explicit X90VerifyLmHead(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_head); SetInferDataType(dtype_half); AICore().SetTiling(tile_head); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyLmHead);
}
