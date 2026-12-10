#include "x90_add_rms_norm_quant_gate_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr int64_t kChannels = 2048;

bool IsSupported(const gert::Shape &res, const gert::Shape &attn,
                 const gert::Shape &delta, const gert::Shape &gateWeight) {
    if (res.GetDimNum() != 2 || attn.GetDimNum() != 2 || delta.GetDimNum() != 1 || gateWeight.GetDimNum() != 1)
        return false;
    const int64_t r = res.GetDim(0);
    return (r == 64 || r == 128 || r == 256) && res.GetDim(1) == kChannels &&
           attn.GetDim(0) == r && attn.GetDim(1) == kChannels &&
           delta.GetDim(0) == kChannels && gateWeight.GetDim(0) == kChannels;
}

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *res = ctx->GetInputShape(0);
    const auto *attn = ctx->GetInputShape(1);
    const auto *delta = ctx->GetInputShape(2);
    const auto *gw = ctx->GetInputShape(3);
    if (!res || !attn || !delta || !gw || !IsSupported(*res, *attn, *delta, *gw)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *res;
    *ctx->GetOutputShape(1) = *res;
    auto *scales = ctx->GetOutputShape(2);
    scales->SetDimNum(1);
    scales->SetDim(0, res->GetDim(0));
    auto *gate = ctx->GetOutputShape(3);
    gate->SetDimNum(1);
    gate->SetDim(0, res->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    ctx->SetOutputDataType(1, ge::DT_INT8);
    ctx->SetOutputDataType(2, ge::DT_FLOAT);
    ctx->SetOutputDataType(3, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto &res = ctx->GetInputShape(0)->GetStorageShape();
    if (!IsSupported(res, ctx->GetInputShape(1)->GetStorageShape(),
                     ctx->GetInputShape(2)->GetStorageShape(),
                     ctx->GetInputShape(3)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    optiling::X90AddRmsNormQuantGateTilingData tile;
    tile.set_rows(static_cast<uint32_t>(res.GetDim(0)));
    auto *raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class X90AddRmsNormQuantGate : public OpDef {
public:
    explicit X90AddRmsNormQuantGate(const char *name) : OpDef(name) {
        Input("residual").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("attn_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("delta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("hidden_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Output("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90AddRmsNormQuantGate);
} // namespace ops
