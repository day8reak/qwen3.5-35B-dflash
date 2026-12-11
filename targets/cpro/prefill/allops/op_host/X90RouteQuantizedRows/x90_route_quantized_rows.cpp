#include "x90_route_quantized_rows_tiling.h"
#include "register/op_def_registry.h"
#include <initializer_list>

namespace {
bool Valid(const gert::Shape& codes,const gert::Shape& scales,const gert::Shape& ids) {
    if (codes.GetDimNum() != 2 || scales.GetDimNum() != 1 || ids.GetDimNum() != 2) return false;
    const int64_t t = codes.GetDim(0);
    return (t == 64 || t == 128 || t == 256) && codes.GetDim(1) == 2048 &&
           scales.GetDim(0) == t && ids.GetDim(0) == t && ids.GetDim(1) == 8;
}
void SetShape(gert::Shape* shape,std::initializer_list<int64_t> dims) {
    shape->SetDimNum(dims.size());
    size_t i=0;
    for (int64_t dim : dims) shape->SetDim(i++,dim);
}
ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    for (size_t i=0;i<3;++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Valid(*ctx->GetInputShape(0),*ctx->GetInputShape(1),*ctx->GetInputShape(2))) return ge::GRAPH_FAILED;
    const int64_t t = ctx->GetInputShape(0)->GetDim(0);
    const int64_t expanded = t * 8;
    SetShape(ctx->GetOutputShape(0),{expanded,2048});
    SetShape(ctx->GetOutputShape(1),{expanded});
    SetShape(ctx->GetOutputShape(2),{256});
    SetShape(ctx->GetOutputShape(3),{expanded});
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
    const auto& codes = ctx->GetInputShape(0)->GetStorageShape();
    if (!Valid(codes,ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape())) return ge::GRAPH_FAILED;
    optiling::X90RouteQuantizedRowsTilingData tile;
    tile.set_tokens(static_cast<uint32_t>(codes.GetDim(0)));
    auto* raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0]=0;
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
