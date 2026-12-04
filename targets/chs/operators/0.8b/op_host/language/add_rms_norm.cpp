#include <cstdint>
#include <cstdio>

#include "add_rms_norm_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
bool IsSupportedRows(uint64_t rows)
{
    return (rows >= 1 && rows <= 4) || rows == 16 || rows == 64;
}

bool IsSupportedHidden(uint64_t hidden)
{
    return hidden == 1024 || hidden == 2560;
}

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
    const gert::StorageShape *xStorageShape = context->GetInputShape(0);
    const gert::StorageShape *residualStorageShape = context->GetInputShape(1);
    const gert::StorageShape *weightStorageShape = context->GetInputShape(2);
    if (xStorageShape == nullptr || residualStorageShape == nullptr ||
        weightStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xShape = xStorageShape->GetOriginShape();
    const gert::Shape &residualShape = residualStorageShape->GetOriginShape();
    const gert::Shape &weightShape = weightStorageShape->GetOriginShape();
    if (xShape.GetDimNum() < 2 || !ShapesEqual(xShape, residualShape) ||
        weightShape.GetDimNum() != 1 ||
        xShape.GetDim(xShape.GetDimNum() - 1) != weightShape.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }

    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < xShape.GetDimNum(); ++i) {
        if (xShape.GetDim(i) <= 0) {
            return ge::GRAPH_FAILED;
        }
        rows *= static_cast<uint64_t>(xShape.GetDim(i));
    }
    const uint64_t hidden = static_cast<uint64_t>(
        xShape.GetDim(xShape.GetDimNum() - 1));
    if (!IsSupportedRows(rows) || !IsSupportedHidden(hidden)) {
        std::printf("[AddRMSNorm] unsupported shape rows=%llu hidden=%llu\n",
            static_cast<unsigned long long>(rows),
            static_cast<unsigned long long>(hidden));
        return ge::GRAPH_FAILED;
    }

    AddRMSNormTilingData tiling;
    tiling.set_rows(static_cast<uint32_t>(rows));
    tiling.set_hidden(static_cast<uint32_t>(hidden));
    tiling.set_invHidden(1.0f / static_cast<float>(hidden));
    context->SetBlockDim(1);
    if (context->SetTilingKey(2) != ge::GRAPH_SUCCESS) {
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
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    gert::Shape *residualOutShape = context->GetOutputShape(1);
    if (xShape == nullptr || yShape == nullptr || residualOutShape == nullptr) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    *residualOutShape = *xShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddRMSNorm : public OpDef {
public:
    explicit AddRMSNorm(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("residual").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("residual_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(AddRMSNorm);
}  // namespace ops
