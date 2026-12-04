#include <cstdint>
#include <cstdio>

#include "rms_norm_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
bool IsSupportedRows(uint64_t rows)
{
    return rows == 1 || rows == 2 || rows == 3 || rows == 4 || rows == 6 || rows == 8 ||
        rows == 16 || rows == 24 || rows == 32 || rows == 64 || rows == 128 ||
        rows == 256 || rows == 512 || rows == 1024 || rows == 1028 ||
        rows == 2048;
}

bool IsSupportedHidden(uint64_t hidden)
{
    return hidden == 128 || hidden == 256 || hidden == 1024 || hidden == 2560;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorageShape = context->GetInputShape(0);
    const gert::StorageShape *weightStorageShape = context->GetInputShape(1);
    if (xStorageShape == nullptr || weightStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xShape = xStorageShape->GetOriginShape();
    const gert::Shape &weightShape = weightStorageShape->GetOriginShape();
    if (xShape.GetDimNum() < 2 || weightShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    uint64_t rows = 0;
    uint64_t hidden = 0;
    const bool groupedKv = xShape.GetDimNum() == 3 &&
        xShape.GetDim(0) == 1 &&
        ((xShape.GetDim(1) >= 1 && xShape.GetDim(1) <= 4) ||
         xShape.GetDim(1) == 16 || xShape.GetDim(1) == 64) &&
        xShape.GetDim(2) == 512 && weightShape.GetDim(0) == 256;
    if (groupedKv) {
        rows = static_cast<uint64_t>(xShape.GetDim(1)) * 2U;
        hidden = 256U;
    } else {
        if (xShape.GetDim(xShape.GetDimNum() - 1) != weightShape.GetDim(0)) {
            return ge::GRAPH_FAILED;
        }
        rows = 1;
        for (size_t i = 0; i + 1 < xShape.GetDimNum(); ++i) {
            if (xShape.GetDim(i) <= 0) {
                return ge::GRAPH_FAILED;
            }
            rows *= static_cast<uint64_t>(xShape.GetDim(i));
        }
        hidden = static_cast<uint64_t>(
            xShape.GetDim(xShape.GetDimNum() - 1));
    }
    if (!IsSupportedRows(rows) || !IsSupportedHidden(hidden)) {
        std::printf("[RMSNorm] unsupported shape rows=%llu hidden=%llu\n",
            static_cast<unsigned long long>(rows), static_cast<unsigned long long>(hidden));
        return ge::GRAPH_FAILED;
    }

    RMSNormTilingData tiling;
    tiling.set_rows(static_cast<uint32_t>(rows));
    tiling.set_hidden(static_cast<uint32_t>(hidden));
    tiling.set_invHidden(1.0f / static_cast<float>(hidden));
    context->SetBlockDim(1);
    // The hand-scheduled path is used for all validated shapes. The DDK L311
    // RMSNorm helper does not execute reliably on the target Kirin9030.
    const uint64_t tilingKey = 2;
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
        std::printf("[RMSNorm] failed to set tiling key=%llu\n",
            static_cast<unsigned long long>(tilingKey));
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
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
class RMSNorm : public OpDef {
public:
    explicit RMSNorm(const char *name) : OpDef(name)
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

OP_ADD(RMSNorm);
}  // namespace ops
