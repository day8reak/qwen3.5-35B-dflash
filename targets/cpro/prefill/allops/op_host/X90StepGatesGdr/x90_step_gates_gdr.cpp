
#include "x90_step_gates_gdr_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
// #include "utils/log/asc_cpu_log.h"

namespace optiling {
static ge::graphStatus CheckShapeAndUpdate(gert::TilingContext *context, X90StepGatesGdrTilingData &tiling) {
    if (context == nullptr) {
        printf("[%s] context is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *query_shape = context->GetInputShape(0);
    if (query_shape == nullptr) {
        printf("[%s] query is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (query_shape->GetStorageShape().GetDimNum() != 4) {
        printf("[%s] query dim is not 4", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    uint32_t batchSize = query_shape->GetStorageShape().GetDim(0);
    uint32_t seqLen = query_shape->GetStorageShape().GetDim(1);
    uint32_t numHead = query_shape->GetStorageShape().GetDim(2);
    uint32_t headDimQK = query_shape->GetStorageShape().GetDim(3);
    printf("[%s] query shape is (%d, %d, %d, %d)", context->GetNodeName(), batchSize, seqLen, numHead, headDimQK);

    if (numHead % 16 != 0) {
        printf("Number of head must be a multiple of 16.");
        return ge::GRAPH_FAILED;
    }

    // if ((seqLen * numHead * 4) > (64*64*3*4)) {
    //     printf("The product of seqLen and numHead must be less than %d bytes.", 64*64*3*4);
    //     return ge::GRAPH_FAILED;
    // }

    if (headDimQK != 128){
        printf("The head dimension of query and key must be 128. ");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *key_shape = context->GetInputShape(1);
    if (key_shape == nullptr) {
        printf("[%s] key is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (key_shape->GetStorageShape().GetDimNum() != 4) {
        printf("[%s] key dim is not 4", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (batchSize != key_shape->GetStorageShape().GetDim(0) || seqLen != key_shape->GetStorageShape().GetDim(1) || numHead != key_shape->GetStorageShape().GetDim(2) || headDimQK != key_shape->GetStorageShape().GetDim(3)) {
        printf("[%s] key shape is illegal", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *value_shape = context->GetInputShape(2);
    if (value_shape == nullptr) {
        printf("[%s] value is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (value_shape->GetStorageShape().GetDimNum() != 4) {
        printf("[%s] value dim is not 4", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (batchSize != value_shape->GetStorageShape().GetDim(0) || seqLen != value_shape->GetStorageShape().GetDim(1) || numHead != value_shape->GetStorageShape().GetDim(2)) {
        printf("[%s] value shape is illegal", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    uint32_t headDimV = value_shape->GetStorageShape().GetDim(3);
    printf("[%s] value shape is (%d, %d, %d, %d)", context->GetNodeName(), batchSize, seqLen, numHead, headDimV);

    const gert::StorageShape *g_shape = context->GetInputShape(3);
    if (g_shape == nullptr) {
        printf("[%s] g is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (g_shape->GetStorageShape().GetDimNum() != 3) {
        printf("[%s] g dim is not 3", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (batchSize != g_shape->GetStorageShape().GetDim(0) || seqLen != g_shape->GetStorageShape().GetDim(1) || numHead != g_shape->GetStorageShape().GetDim(2)) {
        printf("[%s] g shape is illegal", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *beta_shape = context->GetInputShape(4);
    if (beta_shape == nullptr) {
        printf("[%s] beta is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (beta_shape->GetStorageShape().GetDimNum() != 3) {
        printf("[%s] beta dim is not 3", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (batchSize != beta_shape->GetStorageShape().GetDim(0) || seqLen != beta_shape->GetStorageShape().GetDim(1) || numHead != beta_shape->GetStorageShape().GetDim(2)) {
        printf("[%s] beta shape is illegal", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *init_state_shape = context->GetInputShape(5);
    uint32_t hasInitState = 1;
    if (init_state_shape == nullptr) {
        hasInitState = 0;
    }
    if (hasInitState) {
        if (init_state_shape->GetStorageShape().GetDimNum() != 4) {
            printf("[%s] init state dim is not 4", context->GetNodeName());
            return ge::GRAPH_FAILED;
        }
        if (batchSize != init_state_shape->GetStorageShape().GetDim(0) || numHead != init_state_shape->GetStorageShape().GetDim(1) || headDimQK != init_state_shape->GetStorageShape().GetDim(2) || headDimV != init_state_shape->GetStorageShape().GetDim(3)) {
            printf("[%s] init state shape is illegal", context->GetNodeName());
            return ge::GRAPH_FAILED;
        }
    }
    printf("[%s] hasInitState is %d", context->GetNodeName(), hasInitState);

    tiling.set_batchSize(batchSize);
    tiling.set_seqLen(seqLen);
    tiling.set_numHead(numHead);
    tiling.set_headDimQK(headDimQK);
    tiling.set_headDimV(headDimV);
    // tiling.set_hasInitState(hasInitState);
    tiling.set_hasInitState(0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTypeAndFormat(gert::TilingContext *context) {
    const gert::Tensor *query_tensor = context->GetInputTensor(0);
    if (query_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[%s] query is not fp16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (query_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
        printf("[%s] query is not ND format", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *key_tensor = context->GetInputTensor(1);
    if (key_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[%s] key is not fp16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (key_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
        printf("[%s] key is not ND format", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *value_tensor = context->GetInputTensor(2);
    if (value_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[%s] value is not fp16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (value_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
        printf("[%s] value is not ND format", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *g_tensor = context->GetInputTensor(3);
    if (g_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[%s] a is not fp16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (g_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
        printf("[%s] g is not ND format", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *beta_tensor = context->GetInputTensor(4);
    if (beta_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
        printf("[%s] beta is not fp16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (beta_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
        printf("[%s] beta is not ND format", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *init_state_shape = context->GetInputShape(5);
    const gert::Tensor *init_state_tensor = context->GetInputTensor(5);
    if (init_state_shape != nullptr) {
        if (init_state_tensor->GetDataType() != ge::DataType::DT_FLOAT16) {
            printf("[%s] init state is not fp16", context->GetNodeName());
            return ge::GRAPH_FAILED;
        }
        if (init_state_tensor->GetStorageFormat() != ge::Format::FORMAT_ND) {
            printf("[%s] init state is not ND format", context->GetNodeName());
            return ge::GRAPH_FAILED;
        }
    }

    const gert::Tensor *effective_length_tensor = context->GetInputTensor(6);
    if (effective_length_tensor->GetDataType() != ge::DataType::DT_INT16) {
        printf("[%s] effective_length is not int16", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckAttrAndUpdate(gert::TilingContext *context, X90StepGatesGdrTilingData &tiling) {
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        printf("[%s] attrs is null", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    if (attrs->GetAttrNum() < 3) {
        printf("[%s] attrs num is less than 3", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }
    uint32_t chunkSize = *(attrs->GetAttrPointer<uint32_t>(0));
    if (chunkSize != 64 && chunkSize != 1) {
        printf("[%s] only support chunkSize = 64 and 1 \n", context->GetNodeName());
        return ge::GRAPH_FAILED;
    }

    // Attr 顺序有误, todo
    uint32_t outputFinalState = *(attrs->GetAttrPointer<bool>(1)) ? 1 : 0;
    uint32_t useQKL2normInKernel = *(attrs->GetAttrPointer<bool>(2)) ? 1 : 0;

    printf("[%s] chunkSize is %d, outputFinalState is %d, useQKL2normInKernel is %d \n", context->GetNodeName(), chunkSize, outputFinalState, useQKL2normInKernel);
    tiling.set_chunkSize(chunkSize);
    tiling.set_outputFinalState(outputFinalState);
    tiling.set_useQKL2normInKernel(useQKL2normInKernel);
    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    X90StepGatesGdrTilingData tiling;

    if (CheckShapeAndUpdate(context, tiling) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTypeAndFormat(context) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CheckAttrAndUpdate(context, tiling) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }

    if (tiling.get_batchSize() != 1 || tiling.get_numHead() != 32 ||
        tiling.get_headDimQK() != 128 || tiling.get_headDimV() != 128 ||
        (tiling.get_seqLen() != 64 && tiling.get_seqLen() != 1) ||
        tiling.get_outputFinalState() != 1 || tiling.get_useQKL2normInKernel() != 1) {
        return ge::GRAPH_FAILED;
    }
    if(tiling.get_seqLen()!=1)return ge::GRAPH_FAILED;
    for(unsigned j=7;j<=8;j++){const auto& s=context->GetInputShape(j)->GetStorageShape();if(s.GetDimNum()!=1 || s.GetDim(0)!=32)return ge::GRAPH_FAILED;}
    context->SetBlockDim(1);

    // if (UpdateMatMulTiling(context, tiling) == ge::GRAPH_FAILED) {
    //     return ge::GRAPH_FAILED;
    // }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // size_t usrSize = 128 * 128 * 4 * 10;
    size_t usrSize = 100 * 1024 * 1024;
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *query_shape = context->GetInputShape(0);
    uint32_t batchSize = query_shape->GetDim(0);
    uint32_t seqLen = query_shape->GetDim(1);
    uint32_t numHead = query_shape->GetDim(2);
    uint32_t headDimQK = query_shape->GetDim(3);
    const gert::Shape *value_shape = context->GetInputShape(2);
    uint32_t headDimV = value_shape->GetDim(3);
    gert::Shape *core_attn = context->GetOutputShape(0);
    *core_attn = *value_shape;
    auto attrs = context->GetAttrs();
    uint32_t outputFinalState = *(attrs->GetAttrPointer<bool>(1)) ? 1 : 0;
    if (outputFinalState == 1) {
        gert::Shape *last_recurrent_state = context->GetOutputShape(1);
        last_recurrent_state ->SetDimNum(4);
        last_recurrent_state ->SetDim(0, batchSize);
        last_recurrent_state ->SetDim(1, numHead);
        last_recurrent_state ->SetDim(2, headDimQK);
        last_recurrent_state ->SetDim(3, headDimV);
    }

    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, ge::DataType::DT_FLOAT16);
    // context->SetOutputDataType(0, inputDataType);
    auto attrs = context->GetAttrs();
    uint32_t outputFinalState = *(attrs->GetAttrPointer<bool>(1)) ? 1 : 0;
    if (outputFinalState == 1) {
        context->SetOutputDataType(1, ge::DataType::DT_FLOAT16);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class X90StepGatesGdr : public OpDef {
public:
    explicit X90StepGatesGdr(const char* name) : OpDef(name)
    {
       this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("initial_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("effective_length")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("factor").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("core_attn")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("last_recurrent_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Attr("chunk_size").Int(1);
        this->Attr("output_final_state").Int(1);
        this->Attr("use_qk_l2norm_in_kernel").Int(1);

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90");

    }
};

OP_ADD(X90StepGatesGdr);
}
