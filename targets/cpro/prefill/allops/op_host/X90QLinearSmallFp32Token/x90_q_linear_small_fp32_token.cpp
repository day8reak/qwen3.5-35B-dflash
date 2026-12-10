#include "x90_q_linear_small_fp32_token_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool Supported(const gert::Shape& x, const gert::Shape& w, const gert::Shape& sc, const gert::Shape& tok) {
    if (x.GetDimNum()!=2 || w.GetDimNum()!=2 || sc.GetDimNum()!=2 ||
        !(tok.GetDimNum()==1 || (tok.GetDimNum()==2 && tok.GetDim(1)==1))) return false;
    const auto m=x.GetDim(0), k=x.GetDim(1), n=sc.GetDim(1);
    return (m==64 || m==128 || m==256) && tok.GetDim(0)==m && w.GetDim(0)==k && w.GetDim(1)==n/8 &&
           sc.GetDim(0)==k/256 && ((k==2048 && (n==32 || n==256 || n==512)) || (k==512 && n==2048));
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    auto x=ctx->GetInputShape(0),w=ctx->GetInputShape(1),s=ctx->GetInputShape(2),t=ctx->GetInputShape(3);
    if (!x || !w || !s || !t || !Supported(*x,*w,*s,*t)) return ge::GRAPH_FAILED;
    auto y=ctx->GetOutputShape(0);
    y->SetDimNum(2);y->SetDim(0,x->GetDim(0));y->SetDim(1,s->GetDim(1));
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto& x=ctx->GetInputShape(0)->GetStorageShape();
    const auto& w=ctx->GetInputShape(1)->GetStorageShape();
    const auto& s=ctx->GetInputShape(2)->GetStorageShape();
    const auto& t=ctx->GetInputShape(3)->GetStorageShape();
    if (!Supported(x,w,s,t)) return ge::GRAPH_FAILED;
    optiling::X90QLinearSmallFp32TokenTilingData v;
    v.set_m(static_cast<uint32_t>(x.GetDim(0)));v.set_k(static_cast<uint32_t>(x.GetDim(1)));v.set_n(static_cast<uint32_t>(s.GetDim(1)));
    auto raw=ctx->GetRawTilingData();v.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(v.GetDataSize());
    ctx->SetBlockDim(1);ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90QLinearSmallFp32Token:public OpDef {
public:
    explicit X90QLinearSmallFp32Token(const char *name):OpDef(name) {
        this->Input("x1").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("pertoken_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90QLinearSmallFp32Token);
}
