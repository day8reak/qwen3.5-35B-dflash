#include <cstdint>
#include <limits>
#include "x90_concat_pair_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool Axis(const gert::RuntimeAttrs *attrs, const size_t rank, size_t &axis) {
    if (!attrs || !rank) return false;
    const int64_t *raw = attrs->GetAttrPointer<int64_t>(0);
    if (!raw) return false;
    int64_t n = *raw < 0 ? *raw + static_cast<int64_t>(rank) : *raw;
    if (n < 0 || static_cast<size_t>(n) >= rank) return false;
    axis = static_cast<size_t>(n);
    return true;
}
bool Join(const gert::Shape &a, const gert::Shape &b, size_t axis, gert::Shape &out) {
    if (a.GetDimNum() != b.GetDimNum()) return false;
    out = a;
    for (size_t i = 0; i < a.GetDimNum(); ++i) {
        if (a.GetDim(i) < 1 || b.GetDim(i) < 1) return false;
        if (i != axis && a.GetDim(i) != b.GetDim(i)) return false;
    }
    out.SetDim(axis, a.GetDim(axis) + b.GetDim(axis));
    return true;
}
ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *a = ctx->GetInputShape(0);
    const auto *b = ctx->GetInputShape(1);
    size_t axis;
    if (!a || !b || !Axis(ctx->GetAttrs(), a->GetDimNum(), axis)) return ge::GRAPH_FAILED;
    return Join(*a, *b, axis, *ctx->GetOutputShape(0)) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    auto t = ctx->GetInputDataType(0);
    if ((t != ge::DT_FLOAT16 && t != ge::DT_FLOAT) || t != ctx->GetInputDataType(1)) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, t);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto &a = ctx->GetInputShape(0)->GetStorageShape();
    const auto &b = ctx->GetInputShape(1)->GetStorageShape();
    size_t axis;
    gert::Shape out;
    if (!Axis(ctx->GetAttrs(), a.GetDimNum(), axis) || !Join(a, b, axis, out)) return ge::GRAPH_FAILED;
    uint64_t rows = 1, inner = ctx->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT ? 2U : 1U;
    for (size_t i = 0; i < axis; ++i) rows *= a.GetDim(i);
    for (size_t i = axis + 1; i < a.GetDimNum(); ++i) inner *= a.GetDim(i);
    uint64_t left = inner * a.GetDim(axis), right = inner * b.GetDim(axis);
    if ((left + right) * rows > std::numeric_limits<uint32_t>::max()) return ge::GRAPH_FAILED;
    optiling::X90ConcatPairTilingData tile;
    tile.set_rows(rows);
    tile.set_leftWords(left);
    tile.set_rightWords(right);
    ctx->SetBlockDim(1);
    auto *raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90ConcatPair : public OpDef {
public:
    explicit X90ConcatPair(const char *name) : OpDef(name) {
        this->Input("left").ParamType(REQUIRED).DataType({ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND});
        this->Input("right").ParamType(REQUIRED).DataType({ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16,ge::DT_FLOAT}).Format({ge::FORMAT_ND,ge::FORMAT_ND});
        this->Attr("axis").AttrType(REQUIRED).Int();
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(X90ConcatPair);
}
