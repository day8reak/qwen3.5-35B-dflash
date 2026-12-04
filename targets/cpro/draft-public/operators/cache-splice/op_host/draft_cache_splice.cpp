#include "draft_cache_splice_tiling.h"
#include "register/op_def_registry.h"
using namespace ge;
namespace {
bool bank(const gert::Shape& shape, int rows) {
    return shape.GetDimNum() == 4 && shape.GetDim(0) == 1 && shape.GetDim(1) == 8 &&
           shape.GetDim(2) == rows && shape.GetDim(3) == 128;
}
graphStatus infer(gert::InferShapeContext* ctx) {
    if (!ctx || !ctx->GetOutputShape(0) || !ctx->GetOutputShape(1)) return GRAPH_FAILED;
    for (unsigned i = 0; i < 2; ++i) {
        auto* shape = ctx->GetOutputShape(i);
        shape->SetDimNum(4);
        shape->SetDim(0, 1); shape->SetDim(1, 8);
        shape->SetDim(2, i == 0 ? 192 : 208); shape->SetDim(3, 128);
    }
    return GRAPH_SUCCESS;
}
graphStatus types(gert::InferDataTypeContext* ctx) {
    if (!ctx || ctx->GetInputDataType(0) != DT_FLOAT16 || ctx->GetInputDataType(1) != DT_FLOAT16 ||
        ctx->GetInputDataType(2) != DT_INT32 || ctx->GetInputDataType(3) != DT_INT32) return GRAPH_FAILED;
    ctx->SetOutputDataType(0, DT_FLOAT16);
    ctx->SetOutputDataType(1, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
graphStatus tile(gert::TilingContext* ctx) {
    if (!ctx || !ctx->GetRawTilingData()) return GRAPH_FAILED;
    for (unsigned i = 0; i < 4; ++i) {
        const auto* s = ctx->GetInputShape(i);
        if (!s) return GRAPH_FAILED;
        const auto& shape = s->GetStorageShape();
        if (i < 2 ? !bank(shape, i == 0 ? 192 : 32) :
            (shape.GetDimNum() != 1 || shape.GetDim(0) != 1)) return GRAPH_FAILED;
    }
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    optiling::DraftCacheSpliceTiling data;
    data.set_capacity(192);
    if (!workspace || !raw->GetData() || raw->GetCapacity() < data.GetDataSize()) return GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(8); ctx->SetTilingKey(1);
    workspace[0] = 0;
    return GRAPH_SUCCESS;
}
}
namespace ops {
class DraftCacheSplice : public OpDef {
public:
    explicit DraftCacheSplice(const char* name) : OpDef(name) {
        for (auto input : {"previous", "rows"})
            Input(input).ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        for (auto input : {"start", "valid"})
            Input(input).ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        for (auto output : {"present", "attention"})
            Output(output).ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        SetInferShape(infer); SetInferDataType(types);
        AICore().SetTiling(tile); AICore().AddConfig("kirinx90");
    }
};
OP_ADD(DraftCacheSplice);
}
