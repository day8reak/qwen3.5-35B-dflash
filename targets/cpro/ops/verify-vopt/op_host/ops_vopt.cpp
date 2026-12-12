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
template<class T> ge::graphStatus tile_rows0(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    T d; d.set_rows(rows);
    return finish(c, d, 1);
}
ge::graphStatus dtype_half(gert::InferDataTypeContext* c) { c->SetOutputDataType(0, ge::DT_FLOAT16); return ge::GRAPH_SUCCESS; }
ge::graphStatus dtype_fp32(gert::InferDataTypeContext* c) { c->SetOutputDataType(0, ge::DT_FLOAT); return ge::GRAPH_SUCCESS; }
ge::graphStatus dtype_i32(gert::InferDataTypeContext* c) { c->SetOutputDataType(0, ge::DT_INT32); return ge::GRAPH_SUCCESS; }
ge::graphStatus dtype_i8_f32(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_INT8); c->SetOutputDataType(1, ge::DT_FLOAT); return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_i8_f32_h(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_INT8); c->SetOutputDataType(1, ge::DT_FLOAT); c->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_2half(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16); c->SetOutputDataType(1, ge::DT_FLOAT16); return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_3half(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16); c->SetOutputDataType(1, ge::DT_FLOAT16); c->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_2i32(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_INT32); c->SetOutputDataType(1, ge::DT_INT32); return ge::GRAPH_SUCCESS;
}

// 1. X90MainRouter (rows in {1, 8, 16})
ge::graphStatus infer_router(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 256) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8 && rows != 1) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 8});
    put(c->GetOutputShape(1), {rows, 8});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_router(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    c->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

// 2. TargetGdnGate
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

// 3. X90VerifyFlatAttention16V2 (legacy)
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

// 4. X90VerifyFlatAttentionV3 (in-place L1 KV patch + single-pass L1 superblock, M in {8, 16}, maxPages <= 4096 [up to 128K!])
ge::graphStatus infer_attn_v3(gert::InferShapeContext* c) {
    auto q = c->GetInputShape(0);
    auto kc = c->GetInputShape(1);
    auto mk = c->GetInputShape(5);
    if (!q || q->GetDimNum() != 3 || q->GetDim(1) != 16 || q->GetDim(2) != 256) return ge::GRAPH_FAILED;
    if (!kc || kc->GetDimNum() != 4 || kc->GetDim(1) != 32 || kc->GetDim(2) != 32 || kc->GetDim(3) != 16) return ge::GRAPH_FAILED;
    int64_t rows = q->GetDim(0);
    int64_t num_pages = kc->GetDim(0);
    if ((rows != 16 && rows != 8) || num_pages < 1 || num_pages > 4096) return ge::GRAPH_FAILED;
    if (!mk || mk->GetDimNum() != 2 || mk->GetDim(0) != rows ||
        (mk->GetDim(1) != 2048 && mk->GetDim(1) != 32 && mk->GetDim(1) != 1)) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(2), {num_pages, 32, 32, 16}) ||
        !eq(c->GetInputShape(3), {rows, 512}) ||
        !eq(c->GetInputShape(4), {rows, 512}) ||
        !eq(c->GetInputShape(6), {num_pages}) ||
        !eq(c->GetInputShape(7), {1}) ||
        !eq(c->GetInputShape(8), {1}) ||
        !eq(c->GetInputShape(9), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 4096});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_attn_v3(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    uint32_t max_pages = static_cast<uint32_t>(c->GetInputShape(1)->GetStorageShape().GetDim(0));
    optiling::X90VerifyFlatAttentionV3TilingData d;
    d.set_rows(rows);
    d.set_maxPages(max_pages);
    return finish(c, d, 1);
}

// 5. X90Chunk16PredictRanks (PredictV2, M in {8, 16})
ge::graphStatus infer_pred(gert::InferShapeContext* c) {
    auto q = c->GetInputShape(0);
    if (!q || q->GetDimNum() != 2 || q->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = q->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows, 2048}) || !eq(c->GetInputShape(2), {rows, 4096}) ||
        !eq(c->GetInputShape(3), {rows, 32}) || !eq(c->GetInputShape(4), {rows, 32}) ||
        !eq(c->GetInputShape(5), {32, 128, 128}) || !eq(c->GetInputShape(6), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 4096}); put(c->GetOutputShape(1), {32, rows, 128});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_pred(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16); c->SetOutputDataType(1, ge::DT_FLOAT); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_pred(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::X90Chunk16PredictRanksTilingData d; d.set_headsPerCore(16); d.set_rows(rows);
    return finish(c, d, 1);
}

// 6. X90Chunk16ReplayRanks (ReplayV3, M in {8, 16})
ge::graphStatus infer_rep(gert::InferShapeContext* c) {
    auto k = c->GetInputShape(0);
    if (!k || k->GetDimNum() != 2 || k->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = k->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows, 4096}) || !eq(c->GetInputShape(2), {rows, 32}) ||
        !eq(c->GetInputShape(3), {rows, 32}) || !eq(c->GetInputShape(4), {32, 128, 128}) ||
        !eq(c->GetInputShape(5), {1}) || !eq(c->GetInputShape(6), {32, rows, 128})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {32, 128, 128}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_rep(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::X90Chunk16ReplayRanksTilingData d; d.set_headsPerCore(16); d.set_rows(rows);
    return finish(c, d, 1);
}

// 6b. X90Chunk16ReplayAndPredictRanks (Inline Fused ReplayV3 + PredictV2, M in {8, 16})
ge::graphStatus infer_reppred(gert::InferShapeContext* c) {
    auto q = c->GetInputShape(0);
    if (!q || q->GetDimNum() != 2 || q->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = q->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows, 2048}) || !eq(c->GetInputShape(2), {rows, 4096}) ||
        !eq(c->GetInputShape(3), {rows, 32}) || !eq(c->GetInputShape(4), {rows, 32}) ||
        !eq(c->GetInputShape(5), {32, 128, 128}) || !eq(c->GetInputShape(6), {1}) ||
        !eq(c->GetInputShape(7), {rows, 2048}) || !eq(c->GetInputShape(8), {rows, 32}) ||
        !eq(c->GetInputShape(9), {32, rows, 128}) || !eq(c->GetInputShape(10), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 4096});
    put(c->GetOutputShape(1), {32, rows, 128});
    put(c->GetOutputShape(2), {32, 128, 128});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype_reppred(gert::InferDataTypeContext* c) {
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    c->SetOutputDataType(1, ge::DT_FLOAT);
    c->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_reppred(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::X90Chunk16ReplayAndPredictRanksTilingData d; d.set_headsPerCore(16); d.set_rows(rows);
    return finish(c, d, 1);
}

// 7. X90QLinearSmallFp32Token (M in {8, 16})
ge::graphStatus infer_small(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(1);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {k, n / 8}) || !eq(s, {k / 256, n}) || !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_small(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape();
    auto s = c->GetInputShape(2)->GetStorageShape();
    optiling::X90QLinearSmallFp32TokenTilingData d;
    d.set_k(static_cast<uint32_t>(x.GetDim(1)));
    d.set_n(static_cast<uint32_t>(s.GetDim(1)));
    d.set_rows(static_cast<uint32_t>(x.GetDim(0)));
    return finish(c, d, 1);
}

// 8. X90QLinearSmallFp32Group (FP32 group scale, M in {8, 16})
ge::graphStatus infer_small_grp(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(1);
    if ((rows != 16 && rows != 8) || k != 2048 || (n != 32 && n != 256)) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {k, n / 8}) || !eq(s, {k / 256, n}) || !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_small_grp(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape();
    auto s = c->GetInputShape(2)->GetStorageShape();
    optiling::X90QLinearSmallFp32GroupTilingData d;
    d.set_k(static_cast<uint32_t>(x.GetDim(1)));
    d.set_n(static_cast<uint32_t>(s.GetDim(1)));
    d.set_rows(static_cast<uint32_t>(x.GetDim(0)));
    return finish(c, d, 1);
}

// 9. X90VerifyRoutedTop8 (legacy)
ge::graphStatus infer_routed(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 3) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(2);
    if (!((rows == 16 && k == 2048 && n == 1024) || (rows == 128 && k == 512 && n == 2048))) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {256, k / 64, n * 32}) || !eq(s, {256, k / 256, n}) ||
        !eq(c->GetInputShape(3), {16, 8}) || !eq(c->GetInputShape(4), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {128, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_routed(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape(); auto s = c->GetInputShape(2)->GetStorageShape();
    optiling::X90VerifyRoutedTop8TilingData d; d.set_k(x.GetDim(1)); d.set_n(s.GetDim(2));
    return finish(c, d, 1);
}

// 10. X90VerifyRoutedUpQuant (Fused W13 + SwiGLU + DynamicQuant, compact FP32 scales, M in {8, 16})
ge::graphStatus infer_routed_up(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {256, 32, 32768}) || !eq(c->GetInputShape(2), {256, 8, 1024}) ||
        !eq(c->GetInputShape(3), {rows, 8}) || !eq(c->GetInputShape(4), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows * 8, 512});
    put(c->GetOutputShape(1), {rows * 8});
    return ge::GRAPH_SUCCESS;
}

// 11. X90VerifyRoutedDownSum (Fused W2 + WeightedSum + SharedGatedResidual, compact FP32 scales, M in {8, 16})
ge::graphStatus infer_routed_down(gert::InferShapeContext* c) {
    auto ids = c->GetInputShape(3);
    if (!ids || ids->GetDimNum() != 2 || ids->GetDim(1) != 8) return ge::GRAPH_FAILED;
    int64_t rows = ids->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(0), {rows * 8, 512}) || !eq(c->GetInputShape(1), {256, 8, 65536}) ||
        !eq(c->GetInputShape(2), {256, 2, 2048}) || !eq(c->GetInputShape(4), {rows * 8}) ||
        !eq(c->GetInputShape(5), {rows, 8}) || !eq(c->GetInputShape(6), {rows, 2048}) ||
        !(eq(c->GetInputShape(7), {rows}) || eq(c->GetInputShape(7), {rows, 1})) ||
        !eq(c->GetInputShape(8), {rows, 2048})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_routed_down(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(3)->GetStorageShape().GetDim(0));
    optiling::X90VerifyRoutedDownSumTilingData d; d.set_rows(rows);
    return finish(c, d, 1);
}

// 12. X90DflashBlockLinear (M in {8, 16})
ge::graphStatus infer_block(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0); auto s = c->GetInputShape(2);
    if (!x || !s || x->GetDimNum() != 2 || s->GetDimNum() != 2) return ge::GRAPH_FAILED;
    auto rows = x->GetDim(0), k = x->GetDim(1), n = s->GetDim(1);
    if ((rows != 16 && rows != 8) || !((k == 2048 && (n == 8192 || n == 4096 || n == 256 || n == 512)) || (k == 4096 && n == 2048)))
        return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {k, n / 8}) || !eq(s, {k / 256, n}) || !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, n}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_block(gert::TilingContext* c) {
    auto x = c->GetInputShape(0)->GetStorageShape(); auto s = c->GetInputShape(2)->GetStorageShape();
    optiling::X90DflashBlockLinearTilingData d;
    d.set_k(static_cast<uint32_t>(x.GetDim(1)));
    d.set_n(static_cast<uint32_t>(s.GetDim(1)));
    d.set_rows(static_cast<uint32_t>(x.GetDim(0)));
    return finish(c, d, 1);
}

// 13. X90WeightedExpertSum (legacy)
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

// 14. X90VerifyPagedCommit16 (legacy)
ge::graphStatus infer_paged(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {64, 32, 32, 16}) || !eq(c->GetInputShape(1), {16, 512}) ||
        !eq(c->GetInputShape(2), {1}) || !eq(c->GetInputShape(3), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {64, 32, 32, 16}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_paged(gert::TilingContext* c) {
    optiling::X90VerifyPagedCommit16TilingData d; d.set_unused(0);
    return finish(c, d, 1);
}

// 15. X90VerifyLmHead (legacy)
ge::graphStatus infer_head(gert::InferShapeContext* c) {
    if (!eq(c->GetInputShape(0), {16, 2048}) || !eq(c->GetInputShape(1), {2048, 31040}) ||
        !eq(c->GetInputShape(2), {8, 248320}) || !eq(c->GetInputShape(3), {16})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {16, 248320}); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_head(gert::TilingContext* c) {
    optiling::X90VerifyLmHeadTilingData d; d.set_unused(0);
    return finish(c, d, 1);
}

// 16. X90VerifyLmHeadArgMax (Non-stop MTE2 + fused exact ArgMax, M in {8, 16})
ge::graphStatus infer_head_argmax(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {2048, 31040}) || !eq(c->GetInputShape(2), {8, 248320}) ||
        !eq(c->GetInputShape(3), {rows})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows});
    return ge::GRAPH_SUCCESS;
}

// 17. X90VerifyRmsNormQuant (M in {8, 16})
ge::graphStatus infer_rmsnorm_q(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {2048})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048});
    put(c->GetOutputShape(1), {rows});
    return ge::GRAPH_SUCCESS;
}

// 18. X90VerifyRmsNormQuantGate (M in {8, 16})
ge::graphStatus infer_rmsnorm_qg(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {2048}) ||
        !(eq(c->GetInputShape(2), {2048}) || eq(c->GetInputShape(2), {1, 2048}))) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048});
    put(c->GetOutputShape(1), {rows});
    put(c->GetOutputShape(2), {rows});
    return ge::GRAPH_SUCCESS;
}

// 19. X90VerifyMoeInputProj (M in {8, 16})
ge::graphStatus infer_moe_in(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 2048) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows}) ||
        !eq(c->GetInputShape(2), {2048, 64}) || !eq(c->GetInputShape(3), {8, 512}) ||
        !eq(c->GetInputShape(4), {2048, 64}) || !eq(c->GetInputShape(5), {8, 512}) ||
        !eq(c->GetInputShape(6), {2048, 32}) || !eq(c->GetInputShape(7), {8, 256})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 512});
    put(c->GetOutputShape(1), {rows});
    put(c->GetOutputShape(2), {rows, 256});
    return ge::GRAPH_SUCCESS;
}

// 20. X90VerifyConvSiluQkv (M in {8, 16})
ge::graphStatus infer_conv_silu_qkv(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 8192) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {8192, 4}) || !eq(c->GetInputShape(2), {8192, 4})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048});
    put(c->GetOutputShape(1), {rows, 2048});
    put(c->GetOutputShape(2), {rows, 4096});
    return ge::GRAPH_SUCCESS;
}

// 21. X90VerifyGdnGateQuant (M in {8, 16})
ge::graphStatus infer_gdn_gate_q(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 4096) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {128}) || !eq(c->GetInputShape(2), {rows, 4096})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 4096});
    put(c->GetOutputShape(1), {rows});
    return ge::GRAPH_SUCCESS;
}

// 22. X90VerifyGateMulQuant (M in {8, 16})
ge::graphStatus infer_gate_mul_q(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 4096) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows, 4096})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 4096});
    put(c->GetOutputShape(1), {rows});
    return ge::GRAPH_SUCCESS;
}

// 23. X90VerifyQueryGateNormRope (M in {8, 16}; cos/sin either [M, 64] direct or [maxCtx, 64] indexed)
ge::graphStatus infer_qg_norm_rope(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    auto ct = c->GetInputShape(3);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 8192) return ge::GRAPH_FAILED;
    if (!ct || ct->GetDimNum() != 2 || ct->GetDim(1) != 64) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    int64_t cos_rows = ct->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (cos_rows != rows && cos_rows < 2048) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {256}) || !eq(c->GetInputShape(2), {rows}) ||
        !eq(c->GetInputShape(4), {cos_rows, 64})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 16, 256});
    put(c->GetOutputShape(1), {rows, 4096});
    return ge::GRAPH_SUCCESS;
}
template<class T> ge::graphStatus tile_rope(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    uint32_t cos_rows = static_cast<uint32_t>(c->GetInputShape(3)->GetStorageShape().GetDim(0));
    T d;
    d.set_rows(rows);
    d.set_cosRows(cos_rows);
    return finish(c, d, 1);
}

// 24. X90VerifyHeadNormRope (K, H=2, M in {8, 16}; cos/sin either [M, 64] direct or [maxCtx, 64] indexed)
ge::graphStatus infer_head_norm_rope(gert::InferShapeContext* c) {
    auto x = c->GetInputShape(0);
    auto ct = c->GetInputShape(3);
    if (!x || !ct || ct->GetDimNum() != 2 || ct->GetDim(1) != 64) return ge::GRAPH_FAILED;
    int64_t rows = x->GetDim(0);
    int64_t cos_rows = ct->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (cos_rows != rows && cos_rows < 2048) return ge::GRAPH_FAILED;
    if (!(eq(x, {rows, 512}) || eq(x, {rows, 2, 256}))) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {256}) || !eq(c->GetInputShape(2), {rows}) ||
        !eq(c->GetInputShape(4), {cos_rows, 64})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 512});
    return ge::GRAPH_SUCCESS;
}

// 25. X90EmbedDequant (rows in {1, 8, 16, 64})
ge::graphStatus infer_embed(gert::InferShapeContext* c) {
    auto ids = c->GetInputShape(2);
    if (!ids || ids->GetDimNum() != 1) return ge::GRAPH_FAILED;
    int64_t rows = ids->GetDim(0);
    if (rows != 1 && rows != 8 && rows != 16 && rows != 64) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(0), {248320, 2048}) || !eq(c->GetInputShape(1), {248320})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 2048});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_embed(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(2)->GetStorageShape().GetDim(0));
    optiling::X90EmbedDequantTilingData d; d.set_rows(rows);
    return finish(c, d, 1);
}

// 26. X90GdrDecayFp32 (rows in {1, 8, 16, 64})
ge::graphStatus infer_decay(gert::InferShapeContext* c) {
    auto a = c->GetInputShape(0);
    if (!a || a->GetDimNum() != 2 || a->GetDim(1) != 32) return ge::GRAPH_FAILED;
    int64_t rows = a->GetDim(0);
    if (rows != 1 && rows != 8 && rows != 16 && rows != 64) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {32}) || !eq(c->GetInputShape(2), {32})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {rows, 32});
    return ge::GRAPH_SUCCESS;
}

// 27. X90VerifyAccept16 (rows in {8, 16})
ge::graphStatus infer_accept(gert::InferShapeContext* c) {
    auto t = c->GetInputShape(0);
    if (!t || t->GetDimNum() != 1) return ge::GRAPH_FAILED;
    int64_t rows = t->GetDim(0);
    if (rows != 16 && rows != 8) return ge::GRAPH_FAILED;
    if (!eq(c->GetInputShape(1), {rows}) || !eq(c->GetInputShape(2), {1})) return ge::GRAPH_FAILED;
    put(c->GetOutputShape(0), {1});
    put(c->GetOutputShape(1), {1});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile_accept(gert::TilingContext* c) {
    uint32_t rows = static_cast<uint32_t>(c->GetInputShape(0)->GetStorageShape().GetDim(0));
    optiling::X90VerifyAccept16TilingData d; d.set_rowsPerCore(rows);
    return finish(c, d, 1);
}
} // namespace

namespace ops {
class X90MainRouter : public OpDef { public: explicit X90MainRouter(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    SetInferShape(infer_router); SetInferDataType(dtype_router);
    AICore().SetTiling(tile_rows0<optiling::X90MainRouterTilingData>); AICore().AddConfig("kirinx90");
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

class X90VerifyFlatAttentionV3 : public OpDef { public: explicit X90VerifyFlatAttentionV3(const char* n) : OpDef(n) {
    Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("key_cache").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("val_cache").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("k_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("v_new").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pages").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("start").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("valid").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
    Output("context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_attn_v3); SetInferDataType(dtype_half);
    AICore().SetTiling(tile_attn_v3); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyFlatAttentionV3);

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

class X90QLinearSmallFp32Group : public OpDef { public: explicit X90QLinearSmallFp32Group(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_small_grp); SetInferDataType(dtype_half); AICore().SetTiling(tile_small_grp); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90QLinearSmallFp32Group);

class X90VerifyRoutedTop8 : public OpDef { public: explicit X90VerifyRoutedTop8(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
    Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_routed); SetInferDataType(dtype_half); AICore().SetTiling(tile_routed); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRoutedTop8);

class X90VerifyRoutedUpQuant : public OpDef { public: explicit X90VerifyRoutedUpQuant(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("out_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("out_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_routed_up); SetInferDataType(dtype_i8_f32);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyRoutedUpQuantTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRoutedUpQuant);

class X90VerifyRoutedDownSum : public OpDef { public: explicit X90VerifyRoutedDownSum(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("w").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("router_scores").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("shared_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_routed_down); SetInferDataType(dtype_half); AICore().SetTiling(tile_routed_down); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRoutedDownSum);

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

class X90VerifyLmHeadArgMax : public OpDef { public: explicit X90VerifyLmHeadArgMax(const char* n) : OpDef(n) {
    Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("top1").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    SetInferShape(infer_head_argmax); SetInferDataType(dtype_i32);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyLmHeadArgMaxTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyLmHeadArgMax);

class X90VerifyRmsNormQuant : public OpDef { public: explicit X90VerifyRmsNormQuant(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("delta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_rmsnorm_q); SetInferDataType(dtype_i8_f32);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyRmsNormQuantTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRmsNormQuant);

class X90VerifyRmsNormQuantGate : public OpDef { public: explicit X90VerifyRmsNormQuantGate(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("delta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gate_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_rmsnorm_qg); SetInferDataType(dtype_i8_f32_h);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyRmsNormQuantGateTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyRmsNormQuantGate);

class X90VerifyMoeInputProj : public OpDef { public: explicit X90VerifyMoeInputProj(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("gate_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("gate_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("up_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("up_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("router_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("router_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("shared_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("shared_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("router").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_moe_in); SetInferDataType(dtype_i8_f32_h);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyMoeInputProjTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyMoeInputProj);

class X90VerifyConvSiluQkv : public OpDef { public: explicit X90VerifyConvSiluQkv(const char* n) : OpDef(n) {
    Input("projected").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("prior").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("filter").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_conv_silu_qkv); SetInferDataType(dtype_3half);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyConvSiluQkvTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyConvSiluQkv);

class X90VerifyGdnGateQuant : public OpDef { public: explicit X90VerifyGdnGateQuant(const char* n) : OpDef(n) {
    Input("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_gdn_gate_q); SetInferDataType(dtype_i8_f32);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyGdnGateQuantTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyGdnGateQuant);

class X90VerifyGateMulQuant : public OpDef { public: explicit X90VerifyGateMulQuant(const char* n) : OpDef(n) {
    Input("ctx").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_gate_mul_q); SetInferDataType(dtype_i8_f32);
    AICore().SetTiling(tile_rows0<optiling::X90VerifyGateMulQuantTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyGateMulQuant);

class X90VerifyQueryGateNormRope : public OpDef { public: explicit X90VerifyQueryGateNormRope(const char* n) : OpDef(n) {
    Input("projected").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pos").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("cos_tbl").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("sin_tbl").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_qg_norm_rope); SetInferDataType(dtype_2half);
    AICore().SetTiling(tile_rope<optiling::X90VerifyQueryGateNormRopeTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyQueryGateNormRope);

class X90VerifyHeadNormRope : public OpDef { public: explicit X90VerifyHeadNormRope(const char* n) : OpDef(n) {
    Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("pos").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("cos_tbl").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("sin_tbl").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_head_norm_rope); SetInferDataType(dtype_half);
    AICore().SetTiling(tile_rope<optiling::X90VerifyHeadNormRopeTilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyHeadNormRope);

class X90EmbedDequant : public OpDef { public: explicit X90EmbedDequant(const char* n) : OpDef(n) {
    Input("weight").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
    Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_embed); SetInferDataType(dtype_half); AICore().SetTiling(tile_embed); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90EmbedDequant);

class X90GdrDecayFp32 : public OpDef { public: explicit X90GdrDecayFp32(const char* n) : OpDef(n) {
    Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("factor").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    SetInferShape(infer_decay); SetInferDataType(dtype_fp32);
    AICore().SetTiling(tile_rows0<optiling::X90GdrDecayFp32TilingData>); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90GdrDecayFp32);

class X90VerifyAccept16 : public OpDef { public: explicit X90VerifyAccept16(const char* n) : OpDef(n) {
    Input("target_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("input_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("valid").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("accepted").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("following").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    SetInferShape(infer_accept); SetInferDataType(dtype_2i32); AICore().SetTiling(tile_accept); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90VerifyAccept16);

class X90Chunk16ReplayAndPredictRanks : public OpDef { public: explicit X90Chunk16ReplayAndPredictRanks(const char* n) : OpDef(n) {
    Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("log_decay").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("initial").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Input("prev_key").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Input("prev_log_decay").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("prev_ranks").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Input("prev_count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    Output("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    Output("ranks").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
    Output("state_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    SetInferShape(infer_reppred); SetInferDataType(dtype_reppred); AICore().SetTiling(tile_reppred); AICore().AddConfig("kirinx90");
}}; OP_ADD(X90Chunk16ReplayAndPredictRanks);
}
