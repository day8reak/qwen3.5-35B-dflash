#include "target_gdn_gate_table_tiling.h"
#include "register/op_def_registry.h"
namespace {
ge::graphStatus shape(gert::InferShapeContext *ctx) {
    const auto *x=ctx->GetInputShape(0),*g=ctx->GetInputShape(1),*z=ctx->GetInputShape(2);
    const auto *lut=ctx->GetInputShape(3);
    if (!x || !g || !z || !lut || lut->GetDimNum()!=1 || lut->GetDim(0)!=65536 || x->GetDimNum()!=2 || z->GetDimNum()!=2 || g->GetShapeSize()!=128 ||
        x->GetDim(1)!=128 || z->GetDim(1)!=128 || x->GetDim(0)!=z->GetDim(0)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0)=*x;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype(gert::InferDataTypeContext *ctx) {ctx->SetOutputDataType(0,ge::DT_FLOAT16);return ge::GRAPH_SUCCESS;}
ge::graphStatus tile(gert::TilingContext *ctx) {
    const auto &s=ctx->GetInputShape(0)->GetStorageShape();
    if(s.GetShapeSize()%128)return ge::GRAPH_FAILED;
    optiling::TargetGdnGateTableTilingData data;
    data.set_rows(s.GetShapeSize()/128);
    auto *raw=ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);ctx->GetWorkspaceSizes(1)[0]=0;return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class TargetGdnGateTable : public OpDef {
public:
    explicit TargetGdnGateTable(const char *name):OpDef(name) {
        for (const char *arg: {"core","gamma","gate"}) this->Input(arg).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("silu_table").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(shape).SetInferDataType(dtype);
        this->AICore().SetTiling(tile).AddConfig("kirinx90");
    }
};
OP_ADD(TargetGdnGateTable);
}
