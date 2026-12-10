#include "register/op_def_registry.h"
#include <initializer_list>
namespace {
bool Same(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (auto length : dims) if (shape.GetDim(i++) != length) return false;
    return true;
}
bool Valid(const gert::Shape& projected, const gert::Shape& history, const gert::Shape& filter,
           const gert::Shape& length) {
    return Same(projected, {1,64,8192}) && Same(history, {1,8192,4}) &&
           Same(filter, {8192,1,4}) && Same(length, {1});
}
ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    for (size_t i=0; i<4; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Valid(*ctx->GetInputShape(0), *ctx->GetInputShape(1),
               *ctx->GetInputShape(2), *ctx->GetInputShape(3))) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(0);
    *ctx->GetOutputShape(1) = *ctx->GetInputShape(1);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    ctx->SetOutputDataType(1,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext* ctx) {
    if (!Valid(ctx->GetInputShape(0)->GetStorageShape(),ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape(),ctx->GetInputShape(3)->GetStorageShape()))
        return ge::GRAPH_FAILED;
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0]=0;
    ctx->GetRawTilingData()->SetDataSize(0);
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90PrefillConvState : public OpDef {
public:
    explicit X90PrefillConvState(const char* name) : OpDef(name) {
        for (auto input : {"projected","history","filter"})
            Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("effective_length").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        for (auto output : {"conv","state"})
            Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90PrefillConvState);
}
