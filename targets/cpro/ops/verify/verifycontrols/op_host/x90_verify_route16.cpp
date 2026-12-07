#include "x90_verify_route16_tiling.h"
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
    auto *counts = ctx->GetOutputShape(0);
    if (!counts) return GRAPH_FAILED;
    counts->SetDimNum(1);
    counts->SetDim(0, 4096);
    auto *ranks = ctx->GetOutputShape(1);
    if (!ranks) return GRAPH_FAILED;
    ranks->SetDimNum(2);
    ranks->SetDim(0, 16);
    ranks->SetDim(1, 8);
    return GRAPH_SUCCESS;
}
graphStatus types(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, DT_INT32);
    ctx->SetOutputDataType(1, DT_INT32);
    return GRAPH_SUCCESS;
}
graphStatus tile(gert::TilingContext *ctx) {
    auto *ids = ctx->GetInputShape(0);
    if (!ids || !matches(ids->GetOriginShape(), {16,8}) || !matches(ids->GetStorageShape(), {16,8})) return GRAPH_FAILED;
    optiling::X90VerifyRoute16Tiling data;
    data.set_rowsPerCore(2);
    auto *raw = ctx->GetRawTilingData();
    auto *work = ctx->GetWorkspaceSizes(1);
    if (!work || !raw || !raw->GetData() || raw->GetCapacity() < data.GetDataSize()) return GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(8);
    ctx->SetTilingKey(1);
    work[0] = 0;
    return GRAPH_SUCCESS;
}
}
namespace ops {
class X90VerifyRoute16 : public OpDef {
public:
    explicit X90VerifyRoute16(const char *name) : OpDef(name) {
        Input("ids").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("counts").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Output("ranks").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        SetInferShape(infer);
        SetInferDataType(types);
        AICore().SetTiling(tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(X90VerifyRoute16);
}
