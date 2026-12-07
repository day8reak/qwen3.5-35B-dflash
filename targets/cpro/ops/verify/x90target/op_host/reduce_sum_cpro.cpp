
#include "reduce_sum_cpro_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    ReduceSumCproTilingData tiling;
    const gert::StorageShape *x1_shape = context->GetInputShape(0);
    int32_t dim = x1_shape->GetStorageShape().GetDimNum();
    if (dim != 2) {
        printf("[ERROR] dim != 2\n");
        return ge::GRAPH_FAILED;
    }
    int32_t innerSize = x1_shape->GetStorageShape().GetDim(dim - 1);
    int32_t outerSize = 1;
    for (int i = 0; i < dim - 1; i++) {
        outerSize *= x1_shape->GetStorageShape().GetDim(i);
    }
    if (innerSize > 16) {
        printf("[ERROR] innerSize>16\n");
        return ge::GRAPH_FAILED;
    }
    tiling.set_innerSize(innerSize);
    tiling.set_outerSize(outerSize);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *x1_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    int32_t dim = x1_shape->GetDimNum();
    y_shape->SetDim(dim - 1, 1);
    y_shape->SetDim(dim - 2, x1_shape->GetDim(dim - 2));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class ReduceSumCpro : public OpDef {
public:
    explicit ReduceSumCpro(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("axes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("keep_dims").Int();

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90");

    }
};

OP_ADD(ReduceSumCpro);
} // namespace ops
