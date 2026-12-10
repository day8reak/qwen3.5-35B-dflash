#include "x90_expert_up_quant_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace {
bool Supported(const gert::Shape& x,const gert::Shape& w,const gert::Shape& s,
               const gert::Shape& counts,const gert::Shape& tok) {
    if(x.GetDimNum()!=2 || w.GetDimNum()!=3 || s.GetDimNum()!=3 || counts.GetDimNum()!=1 || tok.GetDimNum()!=1) return false;
    const auto m=x.GetDim(0), k=x.GetDim(1), n=s.GetDim(2);
    return (m==512 || m==1024 || m==2048) && k==2048 && n==1024 && tok.GetDim(0)==m && counts.GetDim(0)==256 &&
           w.GetDim(0)==256 && w.GetDim(1)==k && w.GetDim(2)==n/2 &&
           s.GetDim(0)==256 && s.GetDim(1)==8;
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    const auto x=ctx->GetInputShape(0),w=ctx->GetInputShape(1),s=ctx->GetInputShape(2),
               c=ctx->GetInputShape(3),t=ctx->GetInputShape(4);
    if(!x || !w || !s || !c || !t || !Supported(*x,*w,*s,*c,*t)) return ge::GRAPH_FAILED;
    const auto m=x->GetDim(0);
    auto codes=ctx->GetOutputShape(0), scale=ctx->GetOutputShape(1);
    codes->SetDimNum(2); codes->SetDim(0,m); codes->SetDim(1,512);
    scale->SetDimNum(1); scale->SetDim(0,m);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,ge::DT_INT8);ctx->SetOutputDataType(1,ge::DT_FLOAT);return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto& x=ctx->GetInputShape(0)->GetStorageShape();
    const auto& w=ctx->GetInputShape(1)->GetStorageShape();
    const auto& s=ctx->GetInputShape(2)->GetStorageShape();
    const auto& c=ctx->GetInputShape(3)->GetStorageShape();
    const auto& t=ctx->GetInputShape(4)->GetStorageShape();
    if(!Supported(x,w,s,c,t))return ge::GRAPH_FAILED;
    optiling::X90ExpertUpQuantTilingData v;v.set_k(x.GetDim(1));v.set_n(s.GetDim(2));v.set_m(x.GetDim(0));
    auto raw=ctx->GetRawTilingData();v.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(v.GetDataSize());
    auto platform=platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    ctx->SetBlockDim(platform.GetCoreNumAic());ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90ExpertUpQuant : public OpDef {
public:
    explicit X90ExpertUpQuant(const char *name):OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("group_list").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Output("output_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90ExpertUpQuant);
}
