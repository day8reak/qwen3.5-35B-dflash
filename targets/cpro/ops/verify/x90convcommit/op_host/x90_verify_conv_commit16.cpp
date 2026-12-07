#include "register/op_def_registry.h"
#include <initializer_list>

namespace {
bool ShapeIs(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (auto dim : dims) {
        if (shape.GetDim(i++) != dim) return false;
    }
    return true;
}

bool Valid(const gert::Shape& projected, const gert::Shape& history, const gert::Shape& count)
{
    return ShapeIs(projected, {1, 16, 8192}) && ShapeIs(history, {1, 8192, 4}) && ShapeIs(count, {1});
}

ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    if (!ctx || !ctx->GetInputShape(0) || !ctx->GetInputShape(1) ||
        !ctx->GetInputShape(2) || !ctx->GetOutputShape(0) ||
        !Valid(*ctx->GetInputShape(0), *ctx->GetInputShape(1), *ctx->GetInputShape(2))) {
        return ge::GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* ctx)
{
    if (!ctx || ctx->GetInputDataType(0) != ge::DT_FLOAT16 ||
        ctx->GetInputDataType(1) != ge::DT_FLOAT16 ||
        ctx->GetInputDataType(2) != ge::DT_INT32) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetInputShape(0) || !ctx->GetInputShape(1) ||
        !ctx->GetInputShape(2) || !ctx->GetRawTilingData() ||
        !Valid(ctx->GetInputShape(0)->GetStorageShape(), ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape())) return ge::GRAPH_FAILED;
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(1);
    ctx->GetRawTilingData()->SetDataSize(0);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class X90VerifyConvCommit16 : public OpDef {
public:
    explicit X90VerifyConvCommit16(const char* name) : OpDef(name)
    {
        for (auto port : {"projected", "history"}) {
            Input(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        Input("count").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Output("committed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyConvCommit16);
}
