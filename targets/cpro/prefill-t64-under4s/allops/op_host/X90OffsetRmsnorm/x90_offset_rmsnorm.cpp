
#include "x90_offset_rmsnorm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

    X90OffsetRmsnormTilingData tiling;
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    int32_t data_sz = 1;
    int32_t last_dim = 1;
    for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++){
        data_sz *= x1_shape->GetStorageShape().GetDim(i);
        if (i == (x1_shape->GetStorageShape().GetDimNum() - 1)){
            last_dim = x1_shape->GetStorageShape().GetDim(i);
        }
    }
    const gert::StorageShape* gamma_shape = context->GetInputShape(1);
    int32_t gamma_dim = gamma_shape->GetStorageShape().GetDim(0);
    if (gamma_dim != last_dim){
        printf("Last dimension of input is not equal to the gamma dimension!!!");
        return ge::GRAPH_FAILED;
    }

    tiling.set_size(data_sz);
    tiling.set_lastDim(last_dim);

    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}


namespace ops {
class X90OffsetRmsnorm : public OpDef {
public:
    explicit X90OffsetRmsnorm(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90");

    }
};

OP_ADD(X90OffsetRmsnorm);
}
