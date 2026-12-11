#include "target_gdn_conv4_tiling.h"
#include "register/op_def_registry.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *x = ctx->GetInputShape(0);
    const auto *w = ctx->GetInputShape(1);
    if (!x || !w || x->GetDimNum() != 4 || w->GetDimNum() != 4 ||
        x->GetDim(0) != 1 || x->GetDim(1) != 8192 || x->GetDim(2) != 1 ||
        w->GetDim(0) != 8192 || w->GetDim(1) != 1 || w->GetDim(2) != 1 || w->GetDim(3) != 4)
        return ge::GRAPH_FAILED;
    const auto tokens = x->GetDim(3) - 3;
    if (tokens < 1 || tokens > 64) return ge::GRAPH_FAILED;
    auto *out = ctx->GetOutputShape(0);
    *out = *x;
    out->SetDim(3, tokens);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    const auto &x = ctx->GetInputShape(0)->GetStorageShape();
    if (x.GetDimNum() != 4 || x.GetDim(3) < 4 || x.GetDim(3) > 67) return ge::GRAPH_FAILED;
    optiling::TargetGdnConv4TilingData group;
    group.set_tokens(x.GetDim(3) - 3);
    ctx->SetBlockDim(1);
    auto *raw = ctx->GetRawTilingData();
    group.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(group.GetDataSize());
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class TargetGdnConv4 : public OpDef {
public:
    explicit TargetGdnConv4(const char *name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("filter").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferType);
        this->AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(TargetGdnConv4);
}
