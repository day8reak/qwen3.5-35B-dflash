#include "register/op_def_registry.h"

namespace {
constexpr int64_t kRows = 64;
constexpr int64_t kChannels = 2048;

bool IsSupported(const gert::Shape &x, const gert::Shape &delta, const gert::Shape &gateWeight) {
    return x.GetDimNum() == 2 && x.GetDim(0) == kRows && x.GetDim(1) == kChannels &&
           delta.GetDimNum() == 1 && delta.GetDim(0) == kChannels &&
           gateWeight.GetDimNum() == 1 && gateWeight.GetDim(0) == kChannels;
}

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    const auto *delta = ctx->GetInputShape(1);
    const auto *gw = ctx->GetInputShape(2);
    if (!x || !delta || !gw || !IsSupported(*x, *delta, *gw)) return ge::GRAPH_FAILED;
    *ctx->GetOutputShape(0) = *x;
    auto *scales = ctx->GetOutputShape(1);
    scales->SetDimNum(1);
    scales->SetDim(0, kRows);
    auto *gate = ctx->GetOutputShape(2);
    gate->SetDimNum(1);
    gate->SetDim(0, kRows);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    ctx->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    if (!IsSupported(ctx->GetInputShape(0)->GetStorageShape(),
                     ctx->GetInputShape(1)->GetStorageShape(),
                     ctx->GetInputShape(2)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    ctx->GetRawTilingData()->SetDataSize(0);
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class X90RmsNormQuantGate : public OpDef {
public:
    explicit X90RmsNormQuantGate(const char *name) : OpDef(name) {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("delta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate_weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Output("shared_gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90RmsNormQuantGate);
} // namespace ops
