#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "x90_slice_last_dim_tiling.h"

namespace {
bool Interval(const gert::Shape& shape, const gert::RuntimeAttrs* attrs, int64_t& start, int64_t& width) {
    if (!attrs || shape.GetDimNum() == 0) return false;
    const auto* first = attrs->GetAttrPointer<int64_t>(0);
    const auto* count = attrs->GetAttrPointer<int64_t>(1);
    if (!first || !count) return false;
    start = *first;
    width = *count;
    const int64_t columns = shape.GetDim(shape.GetDimNum() - 1);
    return start >= 0 && width > 0 && width <= columns && start <= columns - width;
}

ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
    const auto* x = ctx->GetInputShape(0);
    int64_t start, width;
    if (!x || !Interval(*x, ctx->GetAttrs(), start, width)) return ge::GRAPH_FAILED;
    auto* out = ctx->GetOutputShape(0);
    *out = *x;
    out->SetDim(out->GetDimNum() - 1, width);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
    const auto dtype = ctx->GetInputDataType(0);
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) return ge::GRAPH_FAILED;
    ctx->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* ctx) {
    const auto& x = ctx->GetInputShape(0)->GetStorageShape();
    int64_t start, width;
    if (!Interval(x, ctx->GetAttrs(), start, width)) return ge::GRAPH_FAILED;
    const uint32_t words = ctx->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT ? 2 : 1;
    const uint64_t limit = std::numeric_limits<uint32_t>::max();
    uint64_t columns = x.GetDim(x.GetDimNum() - 1);
    // DMA strides are in bytes and the kernel uses 64-bit global offsets.
    if (columns > limit / (words * 2)) return ge::GRAPH_FAILED;
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < x.GetDimNum(); ++i) {
        const int64_t size = x.GetDim(i);
        if (size < 1 || uint64_t(size) > limit / rows) return ge::GRAPH_FAILED;
        rows *= size;
    }
    optiling::X90SliceLastDimTilingData tile;
    tile.set_rows(rows);
    tile.set_inputWords(columns * words);
    tile.set_firstWord(start * words);
    tile.set_outputWords(width * words);
    auto* raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class TypedLastDimSlice : public OpDef {
public:
    TypedLastDimSlice(const char* name, ge::DataType dtype) : OpDef(name) {
        Input("x").ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({dtype}).Format({ge::FORMAT_ND});
        Attr("start").AttrType(REQUIRED).Int();
        Attr("width").AttrType(REQUIRED).Int();
        SetInferShape(InferShape).SetInferDataType(InferType);
        // Slicing copies bytes. Preserve FP32 inputs when the graph allows mixed precision.
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
              .DynamicFormatFlag(true)
              .DynamicRankSupportFlag(true)
              .DynamicShapeSupportFlag(true)
              .NeedCheckSupportFlag(false)
              .PrecisionReduceFlag(false);
        AICore().SetTiling(Tile).AddConfig("kirinx90", config);
    }
};
class X90SliceLastDim : public TypedLastDimSlice {
public:
    explicit X90SliceLastDim(const char* name) : TypedLastDimSlice(name, ge::DT_FLOAT16) {}
};
class X90SliceLastDimFp32 : public TypedLastDimSlice {
public:
    explicit X90SliceLastDimFp32(const char* name) : TypedLastDimSlice(name, ge::DT_FLOAT) {}
};
OP_ADD(X90SliceLastDim);
OP_ADD(X90SliceLastDimFp32);
}
