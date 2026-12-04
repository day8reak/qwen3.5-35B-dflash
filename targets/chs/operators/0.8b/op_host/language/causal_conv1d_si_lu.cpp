#include <cstdint>
#include <cstdio>

#include "causal_conv1d_si_lu_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kChannels = 6144;
constexpr int64_t kKernel = 4;

bool IsShape(const gert::Shape &shape, const int64_t *dims, size_t rank)
{
    if (shape.GetDimNum() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) != dims[i]) {
            return false;
        }
    }
    return true;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorage = context->GetInputShape(0);
    const gert::StorageShape *stateStorage = context->GetInputShape(1);
    const gert::StorageShape *weightStorage = context->GetInputShape(2);
    if (xStorage == nullptr || stateStorage == nullptr || weightStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &x = xStorage->GetOriginShape();
    const gert::Shape &state = stateStorage->GetOriginShape();
    const gert::Shape &weight = weightStorage->GetOriginShape();
    const int64_t stateDims[] = {kBatch, kChannels, kKernel};
    const int64_t weightDims[] = {kChannels, 1, kKernel};
    if (x.GetDimNum() != 3 || x.GetDim(0) != kBatch ||
        !((x.GetDim(1) >= 1 && x.GetDim(1) <= 4) ||
          x.GetDim(1) == 16 ||
          x.GetDim(1) == 64) ||
        x.GetDim(2) != kChannels ||
        !IsShape(state, stateDims, 3) || !IsShape(weight, weightDims, 3)) {
        std::printf("[CausalConv1dSiLU] expected x=[1,1..4|16|64,6144], "
                    "state=[1,6144,4], weight=[6144,1,4]\n");
        return ge::GRAPH_FAILED;
    }

    const uint32_t sequence = static_cast<uint32_t>(x.GetDim(1));
    constexpr uint32_t blockDim = 4;
    CausalConv1dSiLUTilingData tiling;
    tiling.set_sequence(sequence);
    tiling.set_channels(static_cast<uint32_t>(kChannels));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(sequence == 1U ? 2ULL : 1ULL) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    const gert::Shape *state = context->GetInputShape(1);
    gert::Shape *y = context->GetOutputShape(0);
    gert::Shape *newState = context->GetOutputShape(1);
    if (x == nullptr || state == nullptr || y == nullptr || newState == nullptr) {
        return GRAPH_FAILED;
    }
    *y = *x;
    *newState = *state;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferCheckpointShape(gert::InferShapeContext *context)
{
    if (InferShape(context) != GRAPH_SUCCESS) return GRAPH_FAILED;
    const gert::Shape *state = context->GetInputShape(1);
    gert::Shape *checkpoint = context->GetOutputShape(2);
    if (state == nullptr || checkpoint == nullptr) return GRAPH_FAILED;
    *checkpoint = *state;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferCheckpointDataType(gert::InferDataTypeContext *context)
{
    if (InferDataType(context) != GRAPH_SUCCESS) return GRAPH_FAILED;
    context->SetOutputDataType(2, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class CausalConv1dSiLU : public OpDef {
public:
    explicit CausalConv1dSiLU(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_state").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("new_state").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(CausalConv1dSiLU);

class CausalConv1dSiLUCheckpoint : public OpDef {
public:
    explicit CausalConv1dSiLUCheckpoint(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("conv_state").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("new_state").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("checkpoint_state").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferCheckpointShape);
        this->SetInferDataType(ge::InferCheckpointDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(CausalConv1dSiLUCheckpoint);
}  // namespace ops
