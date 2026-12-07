#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include <initializer_list>

namespace optiling {
BEGIN_TILING_DATA_DEF(X90VerifyFlatAttention16Tiling)
    TILING_DATA_FIELD_DEF(uint32_t, width);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(X90VerifyFlatAttention16, X90VerifyFlatAttention16Tiling)
}

namespace {
bool matches(const gert::Shape &shape,std::initializer_list<int64_t> dims) {
    if(shape.GetDimNum()!=dims.size())return false;
    size_t j=0;
    for(auto dim:dims)if(shape.GetDim(j++)!=dim)return false;
    return true;
}
constexpr ge::DataType types[]={ge::DT_FLOAT16,ge::DT_FLOAT16,ge::DT_FLOAT16,ge::DT_FLOAT16,ge::DT_INT32,ge::DT_INT64};
// The physical GQA width is the only row-dependent dimension: 16 is the published graph,
// 8 and 4 are the narrow Verify widths. Everything else in the contract is fixed.
bool contract_n(const gert::Shape *const *s,uint32_t width) {
    if(width==16) {
        return matches(*s[0],{1,256,16,16}) && matches(*s[1],{64,32,32,16}) && matches(*s[2],{64,32,32,16})
            && matches(*s[3],{1,1,16,2048}) && matches(*s[4],{1,64}) && matches(*s[5],{1});
    }
    if(width==8) {
        return matches(*s[0],{1,256,8,16}) && matches(*s[1],{64,32,32,16}) && matches(*s[2],{64,32,32,16})
            && matches(*s[3],{1,1,8,2048}) && matches(*s[4],{1,64}) && matches(*s[5],{1});
    }
    if(width==4) {
        return matches(*s[0],{1,256,4,16}) && matches(*s[1],{64,32,32,16}) && matches(*s[2],{64,32,32,16})
            && matches(*s[3],{1,1,4,2048}) && matches(*s[4],{1,64}) && matches(*s[5],{1});
    }
    return false;
}
bool contract(const gert::Shape *const *s,uint32_t &width) {
    for(auto candidate:{16u,8u,4u}) if(contract_n(s,candidate)) {width=candidate;return true;}
    return false;
}
ge::graphStatus infer(gert::InferShapeContext *ctx) {
    if(!ctx || !ctx->GetOutputShape(0))return ge::GRAPH_FAILED;
    // The query carries the physical width. Key/value/mask may still be unresolved at this
    // point (they are produced by an upstream custom op), so they are checked in tiling.
    const gert::Shape *q=ctx->GetInputShape(0);
    if(!q || q->GetDimNum()!=4 || q->GetDim(0)!=1 || q->GetDim(1)!=256 || q->GetDim(3)!=16)return ge::GRAPH_FAILED;
    const int64_t width=q->GetDim(2);
    if(width!=16 && width!=8 && width!=4)return ge::GRAPH_FAILED;
    const gert::Shape *mask=ctx->GetInputShape(3);
    if(mask && mask->GetDimNum()==4 && (mask->GetDim(0)!=1 || mask->GetDim(1)!=1 ||
       mask->GetDim(2)!=width || mask->GetDim(3)!=2048))return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0)=*q;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype(gert::InferDataTypeContext *ctx) {
    if(!ctx)return ge::GRAPH_FAILED;
    for(size_t i=0;i<6;++i)if(ctx->GetInputDataType(i)!=types[i])return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile(gert::TilingContext *ctx) {
    if(!ctx || !ctx->GetRawTilingData() || !ctx->GetWorkspaceSizes(1))return ge::GRAPH_FAILED;
    const gert::Shape *shapes[6];
    for(size_t i=0;i<6;++i) {
        shapes[i]=&ctx->GetInputShape(i)->GetStorageShape();
        if(!shapes[i])return ge::GRAPH_FAILED;
    }
    uint32_t width=0;
    if(!contract(shapes,width))return ge::GRAPH_FAILED;
    optiling::X90VerifyFlatAttention16Tiling data;
    data.set_width(width);
    auto *raw=ctx->GetRawTilingData();
    if(!raw->GetData() || raw->GetCapacity()<data.GetDataSize())return ge::GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(data.GetDataSize());
    ctx->GetWorkspaceSizes(1)[0]=0;
    ctx->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90VerifyFlatAttention16 : public OpDef {
public:
    explicit X90VerifyFlatAttention16(const char *name): OpDef(name) {
        const char *ports[]={"query","key","value","mask","pages","length"};
        for(size_t i=0;i<6;++i)Input(ports[i]).ParamType(REQUIRED).DataType({types[i]}).Format({ge::FORMAT_ND});
        Output("context").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(infer).SetInferDataType(dtype);
        AICore().SetTiling(tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyFlatAttention16);
}
