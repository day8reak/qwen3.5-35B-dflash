#include <cstdint>
#include <cstdio>

#include "d_flash_rms_norm_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorageShape = context->GetInputShape(0);
    const gert::StorageShape *weightStorageShape = context->GetInputShape(1);
    if (xStorageShape == nullptr || weightStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &xShape = xStorageShape->GetOriginShape();
    const gert::Shape &weightShape = weightStorageShape->GetOriginShape();
    if (xShape.GetDimNum() < 2 || weightShape.GetDimNum() != 1 ||
        xShape.GetDim(xShape.GetDimNum() - 1) != weightShape.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    uint64_t rows = 1;
    for (size_t index = 0; index + 1 < xShape.GetDimNum(); ++index) {
        if (xShape.GetDim(index) <= 0) {
            return ge::GRAPH_FAILED;
        }
        rows *= static_cast<uint64_t>(xShape.GetDim(index));
    }
    const uint64_t hidden = static_cast<uint64_t>(
        xShape.GetDim(xShape.GetDimNum() - 1));
    const bool supported =
        (rows == 16U && hidden == 1024U) ||
        (rows == 64U && hidden == 256U) ||
        (rows == 128U && hidden == 256U);
    if (!supported) {
        std::printf("[DFlashRMSNorm] unsupported rows/hidden=%llu/%llu\n",
            static_cast<unsigned long long>(rows),
            static_cast<unsigned long long>(hidden));
        return ge::GRAPH_FAILED;
    }

    DFlashRMSNormTilingData tiling;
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
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class DFlashRMSNorm : public OpDef {
public:
    explicit DFlashRMSNorm(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(DFlashRMSNorm);
}  // namespace ops
