#include "register/op_def_registry.h"
#include "x90_gqa_window_pv_tiling.h"

namespace {
bool matrix(const gert::Shape* s, int64_t rows, int64_t cols) {
    return s && s->GetDimNum() == 2 && s->GetDim(0)==rows && s->GetDim(1)==cols;
}
bool SupportedRows(int64_t r) { return r == 512 || r == 1024 || r == 2048; }
ge::graphStatus shape(gert::InferShapeContext* ctx) {
    auto p = ctx->GetInputShape(0);
    auto length=ctx->GetInputShape(2);
    if (!p || p->GetDimNum()!=2 || !SupportedRows(p->GetDim(0)) || p->GetDim(1)!=2048
        || !matrix(ctx->GetInputShape(1),2048,256)
        || !length || length->GetDimNum()!=1 || length->GetDim(0)!=1) return ge::GRAPH_FAILED;
    auto* y=ctx->GetOutputShape(0);
    y->SetDimNum(2); y->SetDim(0,p->GetDim(0)); y->SetDim(1,256);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile(gert::TilingContext* ctx) {
    const auto& p = ctx->GetInputShape(0)->GetStorageShape();
    if (p.GetDimNum()!=2 || !SupportedRows(p.GetDim(0))) return ge::GRAPH_FAILED;
    optiling::X90WindowPvGeometry cfg;
    cfg.set_rows(static_cast<uint32_t>(p.GetDim(0)));
    auto* raw=ctx->GetRawTilingData();
    cfg.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(cfg.GetDataSize());
    ctx->SetBlockDim(1); ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90GqaWindowPv: public OpDef {
public:
    explicit X90GqaWindowPv(const char* name):OpDef(name) {
        this->Input("prob").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("value").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("length").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(shape).SetInferDataType(dtype); this->AICore().SetTiling(tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90GqaWindowPv);
}
