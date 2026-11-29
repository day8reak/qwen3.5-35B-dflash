#include "draft_attention_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool shape(const gert::Shape &s, std::initializer_list<int64_t> dims) {
    if (s.GetDimNum() != dims.size())
        return false;
    size_t i = 0;
    for (auto d : dims)
        if (s.GetDim(i++) != d)
            return false;
    return true;
}
ge::graphStatus infer(gert::InferShapeContext *c) {
    if (!c || !c->GetOutputShape(0))
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 4; ++i)
        if (!c->GetInputShape(i))
            return ge::GRAPH_FAILED;
    if (!shape(*c->GetInputShape(0), {1, 16, 32, 128}) ||
        !shape(*c->GetInputShape(1), {1, 32, 8, 128}) ||
        !shape(*c->GetInputShape(2), {1, 32, 8, 128}) ||
        !shape(*c->GetInputShape(3), {1, 1, 16, 32}))
        return ge::GRAPH_FAILED;
    *c->GetOutputShape(0) = *c->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus dtype(gert::InferDataTypeContext *c) {
    if (!c || c->GetInputDataType(0) != ge::DT_FLOAT16 ||
        c->GetInputDataType(1) != ge::DT_FLOAT16 || c->GetInputDataType(2) != ge::DT_FLOAT16 ||
        c->GetInputDataType(3) != ge::DT_BOOL)
        return ge::GRAPH_FAILED;
    c->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus tile(gert::TilingContext *c) {
    optiling::DraftAttentionTiling data;
    data.set_rows(16);
    auto *raw = c->GetRawTilingData();
    if (!raw || raw->GetCapacity() < data.GetDataSize())
        return ge::GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    c->SetBlockDim(1);
    c->SetTilingKey(1);
    c->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace
namespace ops {
class DraftAttention : public OpDef {
  public:
    explicit DraftAttention(const char *name) : OpDef(name) {
        for (auto arg : {"q", "k", "v"})
            Input(arg).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("blocked").ParamType(REQUIRED).DataType({ge::DT_BOOL}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(infer);
        SetInferDataType(dtype);
        AICore().SetTiling(tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(DraftAttention);
} // namespace ops
