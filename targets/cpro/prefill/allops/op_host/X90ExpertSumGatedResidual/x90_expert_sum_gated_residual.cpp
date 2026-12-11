#include "x90_expert_sum_gated_residual_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool Matrix(const gert::Shape& shape, int64_t rows, int64_t columns)
{
    return shape.GetDimNum() == 2 && shape.GetDim(0) == rows && shape.GetDim(1) == columns;
}
bool ValidRows(int64_t rows)
{
    return rows == 64 || rows == 128 || rows == 256;
}
bool Valid(const gert::Shape& x, const gert::Shape& indices, const gert::Shape& scores,
           const gert::Shape& shared, const gert::Shape& sharedGate, const gert::Shape& residual)
{
    if (shared.GetDimNum() != 2 || !ValidRows(shared.GetDim(0)) || shared.GetDim(1) != 2048) return false;
    const int64_t rows = shared.GetDim(0);
    const int64_t expanded = rows * 8;
    return Matrix(x, expanded, 2048) && indices.GetDimNum() == 1 && indices.GetDim(0) == expanded
        && Matrix(scores, rows, 8)
        && ((sharedGate.GetDimNum() == 1 && sharedGate.GetDim(0) == rows) || Matrix(sharedGate, rows, 1))
        && Matrix(residual, rows, 2048);
}
ge::graphStatus Infer(gert::InferShapeContext* ctx)
{
    for (size_t i = 0; i < 6; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Valid(*ctx->GetInputShape(0), *ctx->GetInputShape(1), *ctx->GetInputShape(2),
               *ctx->GetInputShape(3), *ctx->GetInputShape(4), *ctx->GetInputShape(5))) {
        return ge::GRAPH_FAILED;
    }
    *ctx->GetOutputShape(0) = *ctx->GetInputShape(3);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext* ctx)
{
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext* ctx)
{
    const auto& shared = ctx->GetInputShape(3)->GetStorageShape();
    if (!Valid(ctx->GetInputShape(0)->GetStorageShape(), ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape(), shared,
               ctx->GetInputShape(4)->GetStorageShape(), ctx->GetInputShape(5)->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    optiling::X90ExpertSumGatedResidualTilingData cfg;
    cfg.set_rows(static_cast<uint32_t>(shared.GetDim(0)));
    auto* raw = ctx->GetRawTilingData();
    cfg.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(cfg.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class X90ExpertSumGatedResidual : public OpDef {
public:
    explicit X90ExpertSumGatedResidual(const char* name) : OpDef(name) {
        for (auto key : {"expanded", "mapping", "scales", "shared", "shared_gate", "residual"}) {
            const auto dtype = std::string(key) == "mapping" ? ge::DT_INT32 : ge::DT_FLOAT16;
            this->Input(key).ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
        }
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Type);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90ExpertSumGatedResidual);
} // namespace ops
