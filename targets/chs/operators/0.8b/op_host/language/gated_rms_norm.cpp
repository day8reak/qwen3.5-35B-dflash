#include <cstdint>
#include <cstdio>

#include "gated_rms_norm_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
bool ShapesEqual(const gert::Shape &a, const gert::Shape &b)
{
    if (a.GetDimNum() != b.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < a.GetDimNum(); ++i) {
        if (a.GetDim(i) != b.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsSupportedInput(const gert::Shape &shape, int64_t &sequence)
{
    if (shape.GetDimNum() == 4 && shape.GetDim(0) == 1 &&
        ((shape.GetDim(1) >= 1 && shape.GetDim(1) <= 4) ||
         shape.GetDim(1) == 16 ||
         shape.GetDim(1) == 64) &&
        shape.GetDim(2) == 16 && shape.GetDim(3) == 128) {
        sequence = shape.GetDim(1);
        return true;
    }
    if (shape.GetDimNum() == 3 && shape.GetDim(0) == 1 &&
        ((shape.GetDim(1) >= 1 && shape.GetDim(1) <= 4) ||
         shape.GetDim(1) == 16 ||
         shape.GetDim(1) == 64) &&
        shape.GetDim(2) == 2048) {
        sequence = shape.GetDim(1);
        return true;
    }
    return false;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorage = context->GetInputShape(0);
    const gert::StorageShape *gateStorage = context->GetInputShape(1);
    const gert::StorageShape *weightStorage = context->GetInputShape(2);
    if (xStorage == nullptr || gateStorage == nullptr || weightStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x = xStorage->GetOriginShape();
    const gert::Shape &gate = gateStorage->GetOriginShape();
    const gert::Shape &weight = weightStorage->GetOriginShape();
    int64_t sequence = 0;
    if (!ShapesEqual(x, gate) || !IsSupportedInput(x, sequence) ||
        weight.GetDimNum() != 1 || weight.GetDim(0) != 128) {
        std::printf("[GatedRMSNorm] expected x/gate=[1,1..4|16|64,16,128] "
                    "or [1,1..4|16|64,2048], weight=[128]\n");
        return ge::GRAPH_FAILED;
    }

    constexpr uint32_t hidden = 128;
    constexpr uint32_t blockDim = 4;
    const uint32_t rows = static_cast<uint32_t>(sequence * 16);
    GatedRMSNormTilingData tiling;
    tiling.set_rows(rows);
    tiling.set_hidden(hidden);
    tiling.set_invHidden(1.0f / static_cast<float>(hidden));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(rows == 16U ? 2ULL : 1ULL) != ge::GRAPH_SUCCESS) {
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
    gert::Shape *y = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr) {
        return GRAPH_FAILED;
    }
    *y = *x;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GatedRMSNorm : public OpDef {
public:
    explicit GatedRMSNorm(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(GatedRMSNorm);
}  // namespace ops
