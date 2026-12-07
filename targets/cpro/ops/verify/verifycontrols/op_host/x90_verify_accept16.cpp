#include "x90_verify_accept16_tiling.h"
#include "register/op_def_registry.h"
#include <initializer_list>
using namespace ge;
namespace {
bool matches(const gert::Shape &shape, std::initializer_list<int64_t> dims) {
    if (shape.GetDimNum() != dims.size()) return false;
    size_t idx = 0;
    for (auto dim : dims) if (shape.GetDim(idx++) != dim) return false;
    return true;
}
graphStatus infer(gert::InferShapeContext *ctx) {
    auto *accepted = ctx->GetOutputShape(0);
    if (!accepted) return GRAPH_FAILED;
    accepted->SetDimNum(1);
    accepted->SetDim(0, 1);
    auto *following = ctx->GetOutputShape(1);
    if (!following) return GRAPH_FAILED;
    following->SetDimNum(1);
    following->SetDim(0, 1);
    return GRAPH_SUCCESS;
}
graphStatus types(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, DT_INT32);
    ctx->SetOutputDataType(1, DT_INT32);
    return GRAPH_SUCCESS;
}
graphStatus tile(gert::TilingContext *ctx) {
    auto *target_ids = ctx->GetInputShape(0);
    if (!target_ids || !matches(target_ids->GetOriginShape(), {16}) || !matches(target_ids->GetStorageShape(), {16})) return GRAPH_FAILED;
    auto *input_ids = ctx->GetInputShape(1);
    if (!input_ids || !matches(input_ids->GetOriginShape(), {16}) || !matches(input_ids->GetStorageShape(), {16})) return GRAPH_FAILED;
    auto *valid = ctx->GetInputShape(2);
    if (!valid || !matches(valid->GetOriginShape(), {1}) || !matches(valid->GetStorageShape(), {1})) return GRAPH_FAILED;
    optiling::X90VerifyAccept16Tiling data;
    data.set_rowsPerCore(16);
    auto *raw = ctx->GetRawTilingData();
    auto *work = ctx->GetWorkspaceSizes(1);
    if (!work || !raw || !raw->GetData() || raw->GetCapacity() < data.GetDataSize()) return GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(1);
    work[0] = 0;
    return GRAPH_SUCCESS;
}
}
namespace ops {
class X90VerifyAccept16 : public OpDef {
public:
    explicit X90VerifyAccept16(const char *name) : OpDef(name) {
        Input("target_ids").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Input("input_ids").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Input("valid").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("accepted").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("following").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        SetInferShape(infer);
        SetInferDataType(types);
        AICore().SetTiling(tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyAccept16);
}
