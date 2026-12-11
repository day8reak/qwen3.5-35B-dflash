#include "conv_state_window_tiling.h"
#include "register/op_def_registry.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    auto joined = ctx->GetInputShape(0);
    auto length = ctx->GetInputShape(1);
    if (!joined || !length || joined->GetDimNum() != 3 || joined->GetDim(0) != 1 ||
        joined->GetDim(1) != 8192 || (joined->GetDim(2) != 68 && joined->GetDim(2) != 5) ||
        length->GetDimNum() != 1 || length->GetDim(0) != 1) return ge::GRAPH_FAILED;
    auto state = ctx->GetOutputShape(0);
    *state = *joined;
    state->SetDim(2, 4);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tiling(gert::TilingContext *ctx) {
    optiling::ConvStateWindowTiling data;
    data.set_stride(ctx->GetInputShape(0)->GetStorageShape().GetDim(2));
    auto raw = ctx->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(1);
    ctx->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class ConvStateWindow : public OpDef {
public:
    explicit ConvStateWindow(const char *name) : OpDef(name) {
        Input("joined").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("effective_length").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        Output("state").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType([](gert::InferDataTypeContext *ctx) {
            ctx->SetOutputDataType(0, ge::DT_FLOAT16);
            return ge::GRAPH_SUCCESS;
        });
        AICore().SetTiling(Tiling).AddConfig("kirinx90");
    }
};
OP_ADD(ConvStateWindow);
}
