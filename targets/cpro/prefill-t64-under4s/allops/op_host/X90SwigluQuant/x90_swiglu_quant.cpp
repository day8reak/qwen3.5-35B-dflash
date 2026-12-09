#include "x90_swiglu_quant_tiling.h"
#include "register/op_def_registry.h"
namespace {
ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    if (!x || x->GetDimNum() != 2 || x->GetDim(1) != 1024) return ge::GRAPH_FAILED;
    auto *y = ctx->GetOutputShape(0);
    *y = *x;
    y->SetDim(1,512);auto* s=ctx->GetOutputShape(1);s->SetDimNum(1);s->SetDim(0,x->GetDim(0));
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,ge::DT_INT8);ctx->SetOutputDataType(1,ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto &x=ctx->GetInputShape(0)->GetStorageShape();
    if (x.GetDimNum()!=2 || x.GetDim(1)!=1024 || x.GetDim(0)<1) return ge::GRAPH_FAILED;
    optiling::X90SwigluQuantTilingData data;
    data.set_rows(x.GetDim(0));
    auto *raw=ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());ctx->SetBlockDim(1);ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90SwigluQuant : public OpDef {
public:
    explicit X90SwigluQuant(const char *name):OpDef(name) {
        this->Input("gate_up").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("s8").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90SwigluQuant);
}
