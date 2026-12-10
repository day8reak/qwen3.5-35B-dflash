#include "x90_main_router_tiling.h"
#include "register/op_def_registry.h"
namespace {
bool ValidShape(const gert::Shape& s) {
    return s.GetDimNum() == 2 && (s.GetDim(0) == 1 || s.GetDim(0) == 64 || s.GetDim(0) == 128 || s.GetDim(0) == 256) && s.GetDim(1) == 256;
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    if(!x || !ValidShape(*x))return ge::GRAPH_FAILED;
    for (int i=0;i<2;++i) { *ctx->GetOutputShape(i)=*x; ctx->GetOutputShape(i)->SetDim(1,8); }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    ctx->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto& s = ctx->GetInputShape(0)->GetStorageShape();
    if(!ValidShape(s))return ge::GRAPH_FAILED;
    optiling::X90MainRouterTilingData t;
    t.set_rows(s.GetDim(0));
    auto *raw = ctx->GetRawTilingData();
    t.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(t.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90MainRouter : public OpDef {
public:
    explicit X90MainRouter(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90MainRouter);
}
