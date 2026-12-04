#include <cstdint>
#include <cstdio>

#include "register/op_def_registry.h"
#include "swi_glu_tiling.h"

namespace optiling {
namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kHidden = 3584;

bool ShapesEqual(const gert::Shape &left, const gert::Shape &right)
{
    if (left.GetDimNum() != right.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < left.GetDimNum(); ++i) {
        if (left.GetDim(i) != right.GetDim(i)) {
            return false;
        }
    }
    return true;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *gateStorageShape = context->GetInputShape(0);
    const gert::StorageShape *upStorageShape = context->GetInputShape(1);
    if (gateStorageShape == nullptr || upStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &gateShape = gateStorageShape->GetOriginShape();
    const gert::Shape &upShape = upStorageShape->GetOriginShape();
    if (!ShapesEqual(gateShape, upShape) || gateShape.GetDimNum() != 3 ||
        gateShape.GetDim(0) != kBatch || gateShape.GetDim(2) != kHidden ||
        !((gateShape.GetDim(1) >= 1 && gateShape.GetDim(1) <= 4) ||
          gateShape.GetDim(1) == 8 ||
          gateShape.GetDim(1) == 16 ||
          gateShape.GetDim(1) == 64)) {
        std::printf("[SwiGLU] expected gate/up=[1,1..4|8|16|64,3584]\n");
        return ge::GRAPH_FAILED;
    }

    const uint32_t sequence = static_cast<uint32_t>(gateShape.GetDim(1));
    const uint32_t blockDim = sequence == 64U ? 4U : 1U;
    SwiGLUTilingData tiling;
    tiling.set_totalElements(sequence * static_cast<uint32_t>(kHidden));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(sequence == 1U ? 2ULL : 1ULL) !=
        ge::GRAPH_SUCCESS) {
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
    const gert::Shape *gateShape = context->GetInputShape(0);
    const gert::Shape *upShape = context->GetInputShape(1);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (gateShape == nullptr || upShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    *yShape = *gateShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class SwiGLU : public OpDef {
public:
    explicit SwiGLU(const char *name) : OpDef(name)
    {
        this->Input("gate").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("up").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(SwiGLU);
}  // namespace ops
