#include "register/op_def_registry.h"

namespace {
bool IsTileLayout(const gert::Shape &shape)
{
    return shape.GetDimNum() == 4 && shape.GetDim(0) == 16 && shape.GetDim(1) == 16
        && shape.GetDim(2) == 16 && shape.GetDim(3) == 16;
}

ge::graphStatus Infer(gert::InferShapeContext *context)
{
    if (!context || !context->GetInputShape(0) || !context->GetOutputShape(0)
        || !IsTileLayout(*context->GetInputShape(0))) {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *context)
{
    if (!context || context->GetInputDataType(0) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *context)
{
    if (!context || !context->GetInputShape(0) || !context->GetRawTilingData()
        || !IsTileLayout(context->GetInputShape(0)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->SetBlockDim(1);
    context->GetRawTilingData()->SetDataSize(0);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class X90VerifyTileLayout16 : public OpDef {
public:
    explicit X90VerifyTileLayout16(const char *name) : OpDef(name)
    {
        Input("input").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyTileLayout16);
}
