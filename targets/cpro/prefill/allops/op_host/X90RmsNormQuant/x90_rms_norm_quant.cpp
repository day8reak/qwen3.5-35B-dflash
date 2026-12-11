#include "x90_rms_norm_quant_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr int64_t kChannels = 2048;

bool IsSupported(const gert::Shape &x, const gert::Shape &delta) {
    if (x.GetDimNum() != 2 || delta.GetDimNum() != 1) return false;
    const int64_t r = x.GetDim(0);
    return (r == 64 || r == 128 || r == 256) && x.GetDim(1) == kChannels && delta.GetDim(0) == kChannels;
}

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    const auto *delta = ctx->GetInputShape(1);
    if (!x || !delta || !IsSupported(*x, *delta)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *x;
    auto *scales = ctx->GetOutputShape(1);
    scales->SetDimNum(1);
    scales->SetDim(0, x->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto &x = ctx->GetInputShape(0)->GetStorageShape();
    if (!IsSupported(x, ctx->GetInputShape(1)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    optiling::X90RmsNormQuantTilingData tile;
    tile.set_rows(static_cast<uint32_t>(x.GetDim(0)));
    auto *raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class X90RmsNormQuant : public OpDef {
public:
    explicit X90RmsNormQuant(const char *name) : OpDef(name) {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("delta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90RmsNormQuant);
} // namespace ops
