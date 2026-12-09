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
ge::graphStatus packShape(gert::InferShapeContext* ctx) {
    auto* attrs = ctx->GetAttrs();
    if (!matches(ctx->GetInputShape(0), {1,64,16,256}) ||
        !matches(ctx->GetInputShape(1), {64,32,32,16}) ||
        !matches(ctx->GetInputShape(2), {64,32,32,16}) ||
        !matches(ctx->GetInputShape(3), {1,64}) || !matches(ctx->GetInputShape(4), {1}) ||
        !attrs || !attrs->GetInt(0) || !attrs->GetInt(1) ||
        *attrs->GetInt(0)<0 || *attrs->GetInt(0)>1 || *attrs->GetInt(1)!=2048) return ge::GRAPH_FAILED;
    matrix(ctx->GetOutputShape(0), 512, 256);
    matrix(ctx->GetOutputShape(1), 2048, 256);
    matrix(ctx->GetOutputShape(2), 2048, 256);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus softShape(gert::InferShapeContext* ctx) {
    if (!matches(ctx->GetInputShape(0), {512,2048}) || !matches(ctx->GetInputShape(1), {1,1,64,2048}) ||
        !matches(ctx->GetInputShape(2), {1})) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus mergeShape(gert::InferShapeContext* ctx) {
    if (!matches(ctx->GetInputShape(0), {512,256}) || !matches(ctx->GetInputShape(1), {512,256})) return ge::GRAPH_FAILED;
    auto* y=ctx->GetOutputShape(0);
    y->SetDimNum(3); y->SetDim(0,1); y->SetDim(1,64); y->SetDim(2,4096);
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
ge::graphStatus configure(gert::TilingContext* ctx, int head) {
    optiling::X90GqaLayout config;
    config.set_tokens(64); config.set_columns(2048); config.set_head(head);
    auto* raw=ctx->GetRawTilingData();
    config.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(config.GetDataSize());
    ctx->SetBlockDim(1); ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tilePack(gert::TilingContext* ctx) {return configure(ctx,*ctx->GetAttrs()->GetInt(0));}
ge::graphStatus tile(gert::TilingContext* ctx) {return configure(ctx,0);}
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
        this->SetInferShape(softShape).SetInferDataType(typeOne); this->AICore().SetTiling(tile).AddConfig("kirinx90");
    }
}; OP_ADD(X90WindowSoftmax);
class X90MergeGqa: public OpDef {
public:
    explicit X90MergeGqa(const char* name):OpDef(name) {
        IN("first",DT_FLOAT16); IN("second",DT_FLOAT16); OUT("y");
        this->SetInferShape(mergeShape).SetInferDataType(typeOne); this->AICore().SetTiling(tile).AddConfig("kirinx90");
    }
}; OP_ADD(X90MergeGqa);
}
