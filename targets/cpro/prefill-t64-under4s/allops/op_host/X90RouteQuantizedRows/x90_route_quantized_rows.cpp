#include "register/op_def_registry.h"
#include <initializer_list>

namespace {
bool Same(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (int64_t dim : dims) if (shape.GetDim(i++) != dim) return false;
    return true;
}
bool Valid(const gert::Shape& codes,const gert::Shape& scales,const gert::Shape& ids) {
    return Same(codes,{64,2048}) && Same(scales,{64}) && Same(ids,{64,8});
}
void SetShape(gert::Shape* shape,std::initializer_list<int64_t> dims) {
    shape->SetDimNum(dims.size());
    size_t i=0;
    for (int64_t dim : dims) shape->SetDim(i++,dim);
}
ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    for (size_t i=0;i<3;++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Valid(*ctx->GetInputShape(0),*ctx->GetInputShape(1),*ctx->GetInputShape(2))) return ge::GRAPH_FAILED;
    SetShape(ctx->GetOutputShape(0),{512,2048});
    SetShape(ctx->GetOutputShape(1),{512});
    SetShape(ctx->GetOutputShape(2),{256});
    SetShape(ctx->GetOutputShape(3),{512});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_INT8);
    ctx->SetOutputDataType(1,ge::DT_INT32);
    ctx->SetOutputDataType(2,ge::DT_INT32);
    ctx->SetOutputDataType(3,ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext* ctx) {
    if (!Valid(ctx->GetInputShape(0)->GetStorageShape(),ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape())) return ge::GRAPH_FAILED;
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0]=0;
    ctx->GetRawTilingData()->SetDataSize(0);
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90RouteQuantizedRows : public OpDef {
public:
    explicit X90RouteQuantizedRows(const char* name):OpDef(name) {
        Input("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("expanded").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("mapping").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("counts").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("expanded_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90RouteQuantizedRows);
}
