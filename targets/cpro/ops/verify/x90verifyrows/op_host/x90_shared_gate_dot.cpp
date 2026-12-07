#include "x90_shared_gate_dot_tiling.h"
#include "register/op_def_registry.h"
namespace {
ge::graphStatus shape(gert::InferShapeContext *ctx) {
    const auto *x=ctx->GetInputShape(0), *w=ctx->GetInputShape(1);
    if (!x || !w || x->GetDimNum()!=2 || x->GetDim(1)!=2048 ||
        (x->GetDim(0)!=1 && x->GetDim(0)!=16 && x->GetDim(0)!=64) ||
        w->GetDimNum()!=2 || w->GetDim(0)!=2048 || w->GetDim(1)!=1) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0)=*x;
    ctx->GetOutputShape(0)->SetDim(1,1);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16); return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile(gert::TilingContext *ctx) {
    const auto rows=ctx->GetInputShape(0)->GetStorageShape().GetShapeSize()/2048;
    if(rows!=1 && rows!=16 && rows!=64) return ge::GRAPH_FAILED;
    optiling::X90SharedGateDotTilingData data;
    data.set_rows(rows);
    auto *raw=ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity()); raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);ctx->GetWorkspaceSizes(1)[0]=0;return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90SharedGateDot:public OpDef {
public:
    explicit X90SharedGateDot(const char *name):OpDef(name) {
        for (const char *arg:{"x","w"}) this->Input(arg).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(shape).SetInferDataType(dtype);
        this->AICore().SetTiling(tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90SharedGateDot);
}
