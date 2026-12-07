#include "x90_verify_routed_top8_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace {
bool Supported(const gert::Shape& x,const gert::Shape& w,const gert::Shape& s,
               const gert::Shape& counts,const gert::Shape& tok) {
    if(x.GetDimNum()!=2 || w.GetDimNum()!=3 || s.GetDimNum()!=3 || counts.GetDimNum()!=2 || tok.GetDimNum()!=1) return false;
    const auto m=x.GetDim(0), k=x.GetDim(1), n=s.GetDim(2);
    return m==(k==2048?16:128) && tok.GetDim(0)==m && counts.GetDim(0)==16 && counts.GetDim(1)==8 &&
           w.GetDim(0)==256 && w.GetDim(1)==k && w.GetDim(2)==n/2 &&
           s.GetDim(0)==256 && s.GetDim(1)==k/256 &&
           ((k==2048 && n==1024) || (k==512 && n==2048));
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    const auto x=ctx->GetInputShape(0),w=ctx->GetInputShape(1),s=ctx->GetInputShape(2),
               c=ctx->GetInputShape(3),t=ctx->GetInputShape(4);
    if(!x || !w || !s || !c || !t || !Supported(*x,*w,*s,*c,*t)) return ge::GRAPH_FAILED;
    auto y=ctx->GetOutputShape(0); y->SetDimNum(2); y->SetDim(0,128);y->SetDim(1,s->GetDim(2));
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto& x=ctx->GetInputShape(0)->GetStorageShape();
    const auto& w=ctx->GetInputShape(1)->GetStorageShape();
    const auto& s=ctx->GetInputShape(2)->GetStorageShape();
    const auto& c=ctx->GetInputShape(3)->GetStorageShape();
    const auto& t=ctx->GetInputShape(4)->GetStorageShape();
    if(!Supported(x,w,s,c,t))return ge::GRAPH_FAILED;
    optiling::X90VerifyRoutedTop8TilingData v;v.set_k(x.GetDim(1));v.set_n(s.GetDim(2));
    constexpr uint32_t owners=8;v.set_owners(owners);
    auto raw=ctx->GetRawTilingData();v.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(v.GetDataSize());
    ctx->SetBlockDim(owners);ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90VerifyRoutedTop8 : public OpDef {
public:
    explicit X90VerifyRoutedTop8(const char *name):OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("expert_ids").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("per_token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyRoutedTop8);
}
