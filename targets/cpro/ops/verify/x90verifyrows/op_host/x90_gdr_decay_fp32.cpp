#include "register/op_def_registry.h"
#include "x90_gdr_decay_fp32_tiling.h"
namespace {
bool Valid(const gert::Shape& a,const gert::Shape& bias,const gert::Shape& factor){
 return a.GetDimNum()==3 && a.GetDim(0)==1 && (a.GetDim(1)==1||a.GetDim(1)==16||a.GetDim(1)==64)&&a.GetDim(2)==32 &&
     bias.GetDimNum()==1 && bias.GetDim(0)==32 && factor.GetDimNum()==1 && factor.GetDim(0)==32;
}
ge::graphStatus Infer(gert::InferShapeContext* ctx){
 auto a=ctx->GetInputShape(0),b=ctx->GetInputShape(1),f=ctx->GetInputShape(2);
 if(!a||!b||!f||!Valid(*a,*b,*f)) return ge::GRAPH_FAILED;
 *ctx->GetOutputShape(0)=*a;return ge::GRAPH_SUCCESS;
}
ge::graphStatus Dtype(gert::InferDataTypeContext* ctx){ctx->SetOutputDataType(0,ge::DT_FLOAT);return ge::GRAPH_SUCCESS;}
ge::graphStatus Tiling(gert::TilingContext* ctx){
 const auto &a=ctx->GetInputShape(0)->GetStorageShape(), &b=ctx->GetInputShape(1)->GetStorageShape(), &f=ctx->GetInputShape(2)->GetStorageShape();
 if(!Valid(a,b,f))return ge::GRAPH_FAILED;
 optiling::X90GdrDecayFp32TilingData t;t.set_rows(a.GetDim(1));auto raw=ctx->GetRawTilingData();
 t.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(t.GetDataSize());ctx->SetBlockDim(1);ctx->GetWorkspaceSizes(1)[0]=0;return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90GdrDecayFp32:public OpDef{
public:explicit X90GdrDecayFp32(const char* name):OpDef(name){
 this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
 this->Input("dt_bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
 this->Input("negative_exp_A").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
 this->Output("g").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
 this->SetInferShape(Infer).SetInferDataType(Dtype);this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
}};
OP_ADD(X90GdrDecayFp32);
}
