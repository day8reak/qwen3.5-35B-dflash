
#include "x90_paged_cache_update_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"



namespace optiling {
static ge::graphStatus CheckShapeAndUpdate(gert::TilingContext *context, X90PagedCacheUpdateTilingData &tiling) {
    if (context == nullptr) {
        printf("[ERROR] context is null\n");
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        printf("[ERROR] input shape is null\n");
        return ge::GRAPH_FAILED;
    }
    if (input_shape->GetStorageShape().GetDimNum() != 4) {
        printf("[ERROR] input dim num is %lu, expected 4\n",
               input_shape->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }

    uint32_t input_dim0 = input_shape->GetStorageShape().GetDim(0);
    uint32_t input_dim1 = input_shape->GetStorageShape().GetDim(1);
    uint32_t input_dim2 = input_shape->GetStorageShape().GetDim(2);
    uint32_t input_dim3 = input_shape->GetStorageShape().GetDim(3);

    if (input_dim3 % 16 != 0) {
        printf("[ERROR] input dim3=%u is not multiple of 16\n", input_dim3);
        return ge::GRAPH_FAILED;
    }
    if (input_dim2 == 0 || input_dim1 == 0 || input_dim0 == 0) {
        printf("[ERROR] input shape dim is zero\n");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *updates_shape = context->GetInputShape(1);
    if (updates_shape == nullptr) {
        printf("[ERROR] updates shape is null\n");
        return ge::GRAPH_FAILED;
    }
    if (updates_shape->GetStorageShape().GetDimNum() != 3) {
        printf("[ERROR] updates dim num is %lu, expected 3\n",
               updates_shape->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }

    uint32_t updates_dim0 = updates_shape->GetStorageShape().GetDim(0);
    uint32_t updates_dim1 = updates_shape->GetStorageShape().GetDim(1);
    uint32_t updates_dim2 = updates_shape->GetStorageShape().GetDim(2);

    if (updates_dim1 != input_dim1) {
        printf("[ERROR] updates dim1=%u != input dim1=%u\n", updates_dim1, input_dim1);
        return ge::GRAPH_FAILED;
    }
    if (updates_dim2 != input_dim3) {
        printf("[ERROR] updates dim2=%u != input dim3=%u\n", updates_dim2, input_dim3);
        return ge::GRAPH_FAILED;
    }
    if (updates_dim0 == 0) {
        printf("[ERROR] updates dim0 is zero\n");
        return ge::GRAPH_FAILED;
    }

    tiling.set_input_dim0(input_dim0);
    tiling.set_input_dim1(input_dim1);
    tiling.set_input_dim2(input_dim2);
    tiling.set_input_dim3(input_dim3);
    tiling.set_updates_dim0(updates_dim0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTypeAndFormat(gert::TilingContext *context) {
    const gert::Tensor *input_tensor = context->GetInputTensor(0);
    if (input_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[ERROR] input dtype is not float16\n");
        return ge::GRAPH_FAILED;
    }
    // if (input_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
    //     printf("[ERROR] input format is not ND\n");
    //     return ge::GRAPH_FAILED;
    // }

    const gert::Tensor *updates_tensor = context->GetInputTensor(1);
    if (updates_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[ERROR] updates dtype is not float16\n");
        return ge::GRAPH_FAILED;
    }
    // if (updates_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
    //     printf("[ERROR] updates format is not ND\n");
    //     return ge::GRAPH_FAILED;
    // }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckAttrAndUpdate(gert::TilingContext *context, X90PagedCacheUpdateTilingData &tiling) {
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        printf("[ERROR] attrs is null\n");
        return ge::GRAPH_FAILED;
    }

    if (attrs->GetAttrNum() < 4) {
        printf("[ERROR] attrs count=%lu, expected at least 4\n", attrs->GetAttrNum());
        return ge::GRAPH_FAILED;
    }

    int64_t target_block = *(attrs->GetInt(0));
    int64_t offset_in_block = *(attrs->GetInt(1));

    uint32_t input_dim0 = tiling.get_input_dim0();
    uint32_t input_dim2 = tiling.get_input_dim2();

    if (target_block < 0 || (uint32_t)target_block >= input_dim0) {
        printf("[ERROR] target_block=%ld out of range [0, %u)\n",
               target_block, input_dim0);
        return ge::GRAPH_FAILED;
    }
    if (offset_in_block < 0 || (uint32_t)offset_in_block >= input_dim2) {
        printf("[ERROR] offset_in_block=%ld out of range [0, %u)\n",
               offset_in_block, input_dim2);
        return ge::GRAPH_FAILED;
    }

    tiling.set_target_block(static_cast<uint32_t>(target_block));
    tiling.set_offset_in_block(static_cast<uint32_t>(offset_in_block));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    X90PagedCacheUpdateTilingData tiling;

    if (CheckShapeAndUpdate(context, tiling) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTypeAndFormat(context) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    // if (CheckAttrAndUpdate(context, tiling) == ge::GRAPH_FAILED) {
    //     return ge::GRAPH_FAILED;
    // }

    printf("[TILING] input=[%u,%u,%u,%u] updates=%u target_block=%u offset_in_block=%u\n",
           tiling.get_input_dim0(), tiling.get_input_dim1(),
           tiling.get_input_dim2(), tiling.get_input_dim3(),
           tiling.get_updates_dim0(), tiling.get_target_block(),
           tiling.get_offset_in_block());

    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class X90PagedCacheUpdate : public OpDef {
public:
    explicit X90PagedCacheUpdate(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("updates")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("targetBlock")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Input("offsetInBlock")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("cache_after")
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

OP_ADD(X90PagedCacheUpdate);
}
