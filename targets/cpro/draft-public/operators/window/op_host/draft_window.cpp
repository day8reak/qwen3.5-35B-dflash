#include "draft_window_tiling.h"
#include "register/op_def_registry.h"
namespace {
using ge::DT_FLOAT16;
using ge::DT_INT32;
using ge::FORMAT_ND;
using ge::GRAPH_FAILED;
using ge::GRAPH_SUCCESS;
template<unsigned Blocks>
ge::graphStatus tile(gert::TilingContext *c) {
    const unsigned scalar_count=Blocks==1?2:4, first_scalar=Blocks==1?0:1;
    for(unsigned i=0;i<scalar_count;++i) {
        const auto *arg=c->GetInputShape(first_scalar+i);
        if(!arg || arg->GetOriginShape().GetShapeSize()!=1)return GRAPH_FAILED;
    }
    if(Blocks!=1) {
        const auto *scores=c->GetInputShape(0);
        if(!scores)return GRAPH_FAILED;
        const auto &shape=scores->GetOriginShape();
        const auto rank=shape.GetDimNum();
        if(rank<2 || shape.GetDim(rank-1)!=208 || shape.GetDim(rank-2)!=64 ||
            shape.GetShapeSize()!=8*64*208)return GRAPH_FAILED;
    }
    auto *raw=c->GetRawTilingData();
    auto *workspace=c->GetWorkspaceSizes(1);
    optiling::DraftWindowTiling data;
    data.set_rows(192);
    if(!raw || !raw->GetData() || raw->GetCapacity()<data.GetDataSize() || !workspace)
        return GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0]=0;
    c->SetBlockDim(Blocks);
    c->SetTilingKey(1);
    return GRAPH_SUCCESS;
}
ge::graphStatus cache_shape(gert::InferShapeContext *c) {
    auto *output=c->GetOutputShape(0);
    if(!output)return GRAPH_FAILED;
    output->SetDimNum(1);output->SetDim(0,192);
    return GRAPH_SUCCESS;
}
ge::graphStatus scores_shape(gert::InferShapeContext *c) {
    if(!c->GetInputShape(0) || !c->GetOutputShape(0))return GRAPH_FAILED;
    *c->GetOutputShape(0)=*c->GetInputShape(0);
    return GRAPH_SUCCESS;
}
template<ge::DataType Type>
ge::graphStatus dtype(gert::InferDataTypeContext *c) {
    c->SetOutputDataType(0,Type);
    return GRAPH_SUCCESS;
}
}
namespace ops {
class DraftCacheIndices:public OpDef {
public:
    explicit DraftCacheIndices(const char *n):OpDef(n) {
        for(auto name:{"start","valid"})
            Input(name).ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("indices").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        SetInferShape(cache_shape);SetInferDataType(dtype<DT_INT32>);
        AICore().SetTiling(tile<1>);AICore().AddConfig("kirinx90");
    }
};
OP_ADD(DraftCacheIndices);
class DraftWindowSoftmax:public OpDef {
public:
    explicit DraftWindowSoftmax(const char *n):OpDef(n) {
        Input("scores").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        for(auto name:{"start","valid","count","causal"})
            Input(name).ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("probabilities").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        SetInferShape(scores_shape);SetInferDataType(dtype<DT_FLOAT16>);
        AICore().SetTiling(tile<8>);AICore().AddConfig("kirinx90");
    }
};
OP_ADD(DraftWindowSoftmax);
}
