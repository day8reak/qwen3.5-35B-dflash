#include "x90_weighted_expert_sum_tiling.h"
#include "register/op_def_registry.h"
namespace {
bool Valid(const gert::Shape& x, const gert::Shape& ids, const gert::Shape& scores) {
    return scores.GetDimNum()==2 && (scores.GetDim(0)==1 || scores.GetDim(0)==64 || scores.GetDim(0)==128 || scores.GetDim(0)==256 || scores.GetDim(0)==512 || scores.GetDim(0)==1024) && scores.GetDim(1)==8 && x.GetDimNum()==2 && x.GetDim(0)==scores.GetDim(0)*8 && x.GetDim(1)==2048 && ids.GetDimNum()==1 && ids.GetDim(0)==x.GetDim(0);
}
ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    auto x=ctx->GetInputShape(0); auto ids=ctx->GetInputShape(1); auto scores=ctx->GetInputShape(2);
    if(!x || !ids || !scores || !Valid(*x,*ids,*scores))return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0)=*x;
    ctx->GetOutputShape(0)->SetDim(0,scores->GetDim(0));
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto& s = ctx->GetInputShape(0)->GetStorageShape();
    const auto& ids = ctx->GetInputShape(1)->GetStorageShape();
    const auto& scores=ctx->GetInputShape(2)->GetStorageShape();
    if(!Valid(s,ids,scores))return ge::GRAPH_FAILED;
    optiling::X90WeightedExpertSumTilingData t;
    t.set_rows(scores.GetDim(0));
    auto *raw = ctx->GetRawTilingData();
    t.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(t.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90WeightedExpertSum : public OpDef {
public:
    explicit X90WeightedExpertSum(const char *name) : OpDef(name) {
        this->Input("expanded").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("mapping").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Input("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90WeightedExpertSum);
}
