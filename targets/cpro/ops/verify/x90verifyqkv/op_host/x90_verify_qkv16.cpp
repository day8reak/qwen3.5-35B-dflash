#include "register/op_def_registry.h"
#include <initializer_list>

namespace {
bool Valid(const gert::Shape &shape)
{
    return shape.GetDimNum() == 3 && shape.GetDim(0) == 1 && shape.GetDim(1) == 16
        && shape.GetDim(2) == 8192;
}

ge::graphStatus Infer(gert::InferShapeContext *ctx)
{
    if (!ctx || !ctx->GetInputShape(0) || !Valid(*ctx->GetInputShape(0))
        || !ctx->GetOutputShape(0) || !ctx->GetOutputShape(1) || !ctx->GetOutputShape(2)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        auto *out = ctx->GetOutputShape(i);
        *out = *ctx->GetInputShape(0);
        out->SetDim(0, 16);
        out->SetDim(1, i == 2 ? 32 : 16);
        out->SetDim(2, 128);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx)
{
    if (!ctx || ctx->GetInputDataType(0) != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    ctx->SetOutputDataType(1, ge::DT_FLOAT16);
    ctx->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx)
{
    if (!ctx || !ctx->GetInputShape(0) || !Valid(ctx->GetInputShape(0)->GetStorageShape())
        || !ctx->GetRawTilingData()) {
        return ge::GRAPH_FAILED;
    }
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    ctx->SetBlockDim(1);
    ctx->GetRawTilingData()->SetDataSize(0);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class X90VerifyQkv16 : public OpDef {
public:
    explicit X90VerifyQkv16(const char *name) : OpDef(name)
    {
        Input("projected").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        for (const auto *port : {"query", "key", "value"}) {
            Output(port).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        }
        SetInferShape(Infer).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyQkv16);
}
