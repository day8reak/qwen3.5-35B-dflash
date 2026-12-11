#include "x90_prefill_gdn_qkv_tiling.h"
#include "register/op_def_registry.h"
#include <initializer_list>
namespace {
bool Same(const gert::Shape& shape, std::initializer_list<int64_t> dims) {
    if (shape.GetDimNum() != dims.size()) return false;
    size_t i = 0;
    for (auto length : dims) if (shape.GetDim(i++) != length) return false;
    return true;
}
bool Valid(const gert::Shape& projected, const gert::Shape& history, const gert::Shape& filter,
           const gert::Shape& length) {
    if (projected.GetDimNum() != 3 || projected.GetDim(0) != 1 || projected.GetDim(2) != 8192) return false;
    const int64_t t = projected.GetDim(1);
    return (t == 64 || t == 128 || t == 256) && Same(history, {1,8192,4}) &&
           Same(filter, {8192,1,4}) && Same(length, {1});
}
ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    for (size_t i=0; i<4; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    if (!Valid(*ctx->GetInputShape(0), *ctx->GetInputShape(1),
               *ctx->GetInputShape(2), *ctx->GetInputShape(3))) return ge::GRAPH_FAILED;
    for (size_t i=0; i<3; ++i) {
        auto* output=ctx->GetOutputShape(i);
        *output=*ctx->GetInputShape(0);
        output->SetDim(2,i==2 ? 4096 : 2048);
    }
    *ctx->GetOutputShape(3)=*ctx->GetInputShape(1);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Type(gert::InferDataTypeContext* ctx) {
    for (size_t i=0; i<4; ++i) ctx->SetOutputDataType(i,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext* ctx) {
    const auto& proj = ctx->GetInputShape(0)->GetStorageShape();
    if (!Valid(proj,ctx->GetInputShape(1)->GetStorageShape(),
               ctx->GetInputShape(2)->GetStorageShape(),ctx->GetInputShape(3)->GetStorageShape()))
        return ge::GRAPH_FAILED;
    optiling::X90PrefillGdnQkvTilingData tile;
    tile.set_tokens(static_cast<uint32_t>(proj.GetDim(1)));
    auto* raw = ctx->GetRawTilingData();
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0]=0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class X90PrefillGdnQkv : public OpDef {
public:
    explicit X90PrefillGdnQkv(const char* name) : OpDef(name) {
        for (auto input : {"projected","history","filter"})
            Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("effective_length").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        for (auto output : {"query","key","value","state"})
            Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(X90PrefillGdnQkv);
}
