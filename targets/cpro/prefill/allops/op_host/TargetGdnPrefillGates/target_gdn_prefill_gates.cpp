#include "register/op_def_registry.h"
#include "target_gdn_prefill_gates_tiling.h"

namespace {
bool IsGate(const gert::Shape& shape) {
    return shape.GetDimNum() == 3 && shape.GetDim(0) == 1 &&
           (shape.GetDim(1) == 64 || shape.GetDim(1) == 128 || shape.GetDim(1) == 256) &&
           shape.GetDim(2) == 32;
}

bool IsHeadVector(const gert::Shape& shape) {
    return shape.GetDimNum() == 1 && shape.GetDim(0) == 32;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
    const auto* a = ctx->GetInputShape(0);
    const auto* b = ctx->GetInputShape(1);
    const auto* bias = ctx->GetInputShape(2);
    const auto* factor = ctx->GetInputShape(3);
    if (!a || !b || !bias || !factor || !IsGate(*a) || !IsGate(*b) ||
        !IsHeadVector(*bias) || !IsHeadVector(*factor)) {
        return ge::GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = *a;
    *ctx->GetOutputShape(1) = *b;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    ctx->SetOutputDataType(1, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* ctx) {
    const auto* a = ctx->GetInputShape(0);
    const auto* b = ctx->GetInputShape(1);
    const auto* bias = ctx->GetInputShape(2);
    const auto* factor = ctx->GetInputShape(3);
    if (!a || !b || !bias || !factor || !IsGate(a->GetStorageShape()) ||
        !IsGate(b->GetStorageShape()) || !IsHeadVector(bias->GetStorageShape()) ||
        !IsHeadVector(factor->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    optiling::TargetGdnPrefillGatesTilingData data;
    data.set_rows(a->GetStorageShape().GetDim(1));
    auto* raw = ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class TargetGdnPrefillGates : public OpDef {
public:
    explicit TargetGdnPrefillGates(const char* name) : OpDef(name) {
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("b").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("dt_bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("negative_exp_A").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("g").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("beta").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(TargetGdnPrefillGates);
}
