#include "x90_gdn_gate_quant_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool IsSupported(const gert::Shape &core, const gert::Shape &gamma, const gert::Shape &gate) {
    if (core.GetDimNum() != 3 || gate.GetDimNum() != 3 || gamma.GetDimNum() != 1) return false;
    const int64_t t = core.GetDim(0);
    return (t == 64 || t == 128 || t == 256) && core.GetDim(1) == 32 && core.GetDim(2) == 128 &&
           gate.GetDim(0) == t && gate.GetDim(1) == 32 && gate.GetDim(2) == 128 && gamma.GetDim(0) == 128;
}

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *core = ctx->GetInputShape(0);
    const auto *gamma = ctx->GetInputShape(1);
    const auto *gate = ctx->GetInputShape(2);
    if (!core || !gamma || !gate || !IsSupported(*core, *gamma, *gate)) return ge::GRAPH_FAILED;
    const int64_t t = core->GetDim(0);
    auto *codes = ctx->GetOutputShape(0);
    codes->SetDimNum(2);
    codes->SetDim(0, t);
    codes->SetDim(1, 4096);
    auto *scales = ctx->GetOutputShape(1);
    scales->SetDimNum(1);
    scales->SetDim(0, t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto &core = ctx->GetInputShape(0)->GetStorageShape();
    if (!IsSupported(core, ctx->GetInputShape(1)->GetStorageShape(),
                     ctx->GetInputShape(2)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    optiling::X90GdnGateQuantTilingData tile;
    tile.set_tokens(static_cast<uint32_t>(core.GetDim(0)));
    auto *raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class X90GdnGateQuant : public OpDef {
public:
    explicit X90GdnGateQuant(const char *name) : OpDef(name) {
        Input("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gamma").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferType);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90GdnGateQuant);
} // namespace ops
