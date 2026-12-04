#include <cstdint>
#include <cstdio>

#include "mul_fp16_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool ShapesSupported(const gert::Shape &x, const gert::Shape &scale)
{
    if (x.GetDimNum() != 3U || scale.GetDimNum() != 2U ||
        x.GetDim(0) != 1 || x.GetDim(2) != 1024 ||
        scale.GetDim(0) != 1 ||
        x.GetDim(1) != scale.GetDim(1)) {
        return false;
    }
    return (x.GetDim(1) >= 1 && x.GetDim(1) <= 4) ||
        x.GetDim(1) == 16 || x.GetDim(1) == 64;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorage = context->GetInputShape(0);
    const gert::StorageShape *scaleStorage = context->GetInputShape(1);
    if (xStorage == nullptr || scaleStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x = xStorage->GetOriginShape();
    const gert::Shape &scale = scaleStorage->GetOriginShape();
    if (!ShapesSupported(x, scale)) {
        std::printf("[MulFp16] expected x=[1,1..4|16|64,1024], scale=[1,1..4|16|64]\n");
        return ge::GRAPH_FAILED;
    }

    const uint32_t rows = static_cast<uint32_t>(x.GetDim(1));
    const uint32_t blockDim = rows == 64U ? 4U : 1U;
    MulFp16TilingData tiling;
    tiling.set_rows(rows);
    tiling.set_hidden(1024U);
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(rows == 1U ? 1ULL : 2ULL) != ge::GRAPH_SUCCESS) {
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
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    const gert::Shape *scale = context->GetInputShape(1);
    gert::Shape *y = context->GetOutputShape(0);
    if (x == nullptr || scale == nullptr || y == nullptr ||
        !ShapesSupported(*x, *scale)) {
        return GRAPH_FAILED;
    }
    *y = *x;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != DT_FLOAT16 ||
        context->GetInputDataType(1) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class MulFp16 : public OpDef {
public:
    explicit MulFp16(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(MulFp16);
}  // namespace ops
