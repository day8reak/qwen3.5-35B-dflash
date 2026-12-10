#include "gqa_layout.h"
#include "register/op_def_registry.h"
#include <initializer_list>

namespace {
using Shape = gert::Shape;
bool matches(const Shape* shape, std::initializer_list<int64_t> dims) {
    if (!shape || shape->GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (auto dim : dims) {
        if (shape->GetDim(i++) != dim) return false;
    }
    return true;
}
void matrix(Shape* output, int64_t rows, int64_t columns) {
    output->SetDimNum(2);
    output->SetDim(0, rows);
    output->SetDim(1, columns);
}
bool validTokens(int64_t t) { return t == 64 || t == 128 || t == 256; }
ge::graphStatus packShape(gert::InferShapeContext* ctx) {
    auto* attrs = ctx->GetAttrs();
    const auto* q = ctx->GetInputShape(0);
    if (!q || q->GetDimNum() != 4 || q->GetDim(0) != 1 || !validTokens(q->GetDim(1)) ||
        q->GetDim(2) != 16 || q->GetDim(3) != 256 ||
        !matches(ctx->GetInputShape(1), {64,32,32,16}) ||
        !matches(ctx->GetInputShape(2), {64,32,32,16}) ||
        !matches(ctx->GetInputShape(3), {1,64}) || !matches(ctx->GetInputShape(4), {1}) ||
        !attrs || !attrs->GetInt(0) || !attrs->GetInt(1) ||
        *attrs->GetInt(0)<0 || *attrs->GetInt(0)>1 || *attrs->GetInt(1)!=2048) return ge::GRAPH_FAILED;
    const int64_t t = q->GetDim(1);
    matrix(ctx->GetOutputShape(0), 8 * t, 256);
    matrix(ctx->GetOutputShape(1), 2048, 256);
    matrix(ctx->GetOutputShape(2), 2048, 256);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus softShape(gert::InferShapeContext* ctx) {
    const auto* sc = ctx->GetInputShape(0);
    const auto* mask = ctx->GetInputShape(1);
    if (!sc || !mask || sc->GetDimNum() != 2 || mask->GetDimNum() != 4) return ge::GRAPH_FAILED;
    const int64_t t = mask->GetDim(2);
    if (!validTokens(t) || sc->GetDim(0) != 8 * t || sc->GetDim(1) != 2048 ||
        mask->GetDim(0) != 1 || mask->GetDim(1) != 1 || mask->GetDim(3) != 2048 ||
        !matches(ctx->GetInputShape(2), {1})) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *sc;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus mergeShape(gert::InferShapeContext* ctx) {
    const auto* a = ctx->GetInputShape(0);
    const auto* b = ctx->GetInputShape(1);
    if (!a || !b || a->GetDimNum() != 2 || b->GetDimNum() != 2 ||
        a->GetDim(1) != 256 || b->GetDim(1) != 256 || a->GetDim(0) != b->GetDim(0)) return ge::GRAPH_FAILED;
    const int64_t t = a->GetDim(0) / 8;
    if ((a->GetDim(0) % 8) != 0 || !validTokens(t)) return ge::GRAPH_FAILED;
    auto* y=ctx->GetOutputShape(0);
    y->SetDimNum(3); y->SetDim(0,1); y->SetDim(1,t); y->SetDim(2,4096);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus mergeGateQuantShape(gert::InferShapeContext* ctx) {
    const auto* a = ctx->GetInputShape(0);
    const auto* b = ctx->GetInputShape(1);
    const auto* g = ctx->GetInputShape(2);
    if (!a || !b || !g || a->GetDimNum() != 2 || b->GetDimNum() != 2 || g->GetDimNum() != 3 ||
        a->GetDim(1) != 256 || b->GetDim(1) != 256 || a->GetDim(0) != b->GetDim(0) ||
        g->GetDim(0) != 1 || g->GetDim(2) != 4096) return ge::GRAPH_FAILED;
    const int64_t t = g->GetDim(1);
    if (!validTokens(t) || a->GetDim(0) != 8 * t) return ge::GRAPH_FAILED;
    matrix(ctx->GetOutputShape(0), t, 4096);
    auto* sc = ctx->GetOutputShape(1);
    sc->SetDimNum(1); sc->SetDim(0, t);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus typeOne(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus typePack(gert::InferDataTypeContext* ctx) {
    for (int i=0;i<3;++i) ctx->SetOutputDataType(i,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus typeMergeGateQuant(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus configure(gert::TilingContext* ctx, uint32_t tokens, int head) {
    optiling::X90GqaLayout config;
    config.set_tokens(tokens); config.set_columns(2048); config.set_head(head);
    auto* raw=ctx->GetRawTilingData();
    config.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(config.GetDataSize());
    ctx->SetBlockDim(1); ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tilePack(gert::TilingContext* ctx) {
    const auto& q = ctx->GetInputShape(0)->GetStorageShape();
    return configure(ctx, static_cast<uint32_t>(q.GetDim(1)), *ctx->GetAttrs()->GetInt(0));
}
ge::graphStatus tileSoft(gert::TilingContext* ctx) {
    const auto& mask = ctx->GetInputShape(1)->GetStorageShape();
    return configure(ctx, static_cast<uint32_t>(mask.GetDim(2)), 0);
}
ge::graphStatus tileMerge(gert::TilingContext* ctx) {
    const auto& a = ctx->GetInputShape(0)->GetStorageShape();
    return configure(ctx, static_cast<uint32_t>(a.GetDim(0) / 8), 0);
}
}
namespace ops {
#define IN(name,dt) this->Input(name).ParamType(REQUIRED).DataType({ge::dt}).Format({ge::FORMAT_ND})
#define OUT(name) this->Output(name).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND})
class X90PackGqa: public OpDef {
public:
    explicit X90PackGqa(const char* name):OpDef(name) {
        IN("query",DT_FLOAT16); IN("key",DT_FLOAT16); IN("value",DT_FLOAT16); IN("pages",DT_INT32); IN("length",DT_INT64);
        OUT("q"); OUT("k"); OUT("v");
        this->Attr("head").AttrType(REQUIRED).Int(); this->Attr("columns").AttrType(REQUIRED).Int();
        this->SetInferShape(packShape).SetInferDataType(typePack); this->AICore().SetTiling(tilePack).AddConfig("kirinx90");
    }
}; OP_ADD(X90PackGqa);
class X90WindowSoftmax: public OpDef {
public:
    explicit X90WindowSoftmax(const char* name):OpDef(name) {
        IN("score",DT_FLOAT16); IN("mask",DT_FLOAT16); IN("length",DT_INT64); OUT("y");
        this->SetInferShape(softShape).SetInferDataType(typeOne); this->AICore().SetTiling(tileSoft).AddConfig("kirinx90");
    }
}; OP_ADD(X90WindowSoftmax);
class X90MergeGqa: public OpDef {
public:
    explicit X90MergeGqa(const char* name):OpDef(name) {
        IN("first",DT_FLOAT16); IN("second",DT_FLOAT16); OUT("y");
        this->SetInferShape(mergeShape).SetInferDataType(typeOne); this->AICore().SetTiling(tileMerge).AddConfig("kirinx90");
    }
}; OP_ADD(X90MergeGqa);
class X90MergeGqaGateQuant: public OpDef {
public:
    explicit X90MergeGqaGateQuant(const char* name):OpDef(name) {
        IN("first",DT_FLOAT16); IN("second",DT_FLOAT16); IN("gate",DT_FLOAT16);
        this->Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(mergeGateQuantShape).SetInferDataType(typeMergeGateQuant);
        this->AICore().SetTiling(tileMerge).AddConfig("kirinx90");
    }
}; OP_ADD(X90MergeGqaGateQuant);
}
