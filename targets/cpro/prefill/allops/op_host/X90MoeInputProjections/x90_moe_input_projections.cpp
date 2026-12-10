#include "x90_moe_input_projections_tiling.h"
#include "register/op_def_registry.h"

namespace {

bool Matrix(const gert::Shape &shape, int64_t rows, int64_t cols) {
    return shape.GetDimNum() == 2 && shape.GetDim(0) == rows && shape.GetDim(1) == cols;
}

bool ValidRows(int64_t rows) {
    return rows == 64 || rows == 128 || rows == 256;
}

bool TokenScale(const gert::Shape &shape, int64_t rows) {
    return (shape.GetDimNum() == 1 && shape.GetDim(0) == rows) || Matrix(shape, rows, 1);
}

template <typename ShapeAt>
bool Supported(ShapeAt get) {
    const auto &x = get(0);
    if (x.GetDimNum() != 2 || !ValidRows(x.GetDim(0)) || x.GetDim(1) != 2048) return false;
    const int64_t rows = x.GetDim(0);
    if (!TokenScale(get(1), rows)) return false;
    for (int i = 0; i < 3; ++i) {
        const int columns = i == 2 ? 256 : 512;
        if (!Matrix(get(2 + 2 * i), 2048, columns / 8) || !Matrix(get(3 + 2 * i), 8, columns)) return false;
    }
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext *ctx) {
    for (int i = 0; i < 8; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Supported([&](int i) -> const gert::Shape & { return *ctx->GetInputShape(i); })) return ge::GRAPH_FAILED;
    const int64_t rows = ctx->GetInputShape(0)->GetDim(0);
    auto *codes = ctx->GetOutputShape(0);
    codes->SetDimNum(2);
    codes->SetDim(0, rows);
    codes->SetDim(1, 512);
    auto *scales = ctx->GetOutputShape(1);
    scales->SetDimNum(1);
    scales->SetDim(0, rows);
    auto *router = ctx->GetOutputShape(2);
    router->SetDimNum(2);
    router->SetDim(0, rows);
    router->SetDim(1, 256);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Type(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_INT8);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    ctx->SetOutputDataType(2, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext *ctx) {
    if (!Supported([&](int i) -> const gert::Shape & { return ctx->GetInputShape(i)->GetStorageShape(); })) {
        return ge::GRAPH_FAILED;
    }
    optiling::X90MoeInputProjectionsTilingData cfg;
    cfg.set_rows(static_cast<uint32_t>(ctx->GetInputShape(0)->GetStorageShape().GetDim(0)));
    auto *raw = ctx->GetRawTilingData();
    cfg.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(cfg.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {
class X90MoeInputProjections : public OpDef {
public:
    explicit X90MoeInputProjections(const char *name) : OpDef(name) {
        Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("token_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("gate_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("gate_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("up_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("up_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("router_weight").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("router_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("shared_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("shared_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Output("router").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90MoeInputProjections);
} // namespace ops
