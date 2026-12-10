
#include "adn_fused_infer_attention_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/ops_log.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

    // IncreFlashAttentionTilingDataV2 tiling;
    // const gert::StorageShape* x1_shape = context->GetInputShape(0);
    // int32_t data_sz = 1;
    // for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++)
    //     data_sz *= x1_shape->GetStorageShape().GetDim(i);
    // // tiling.set_size(data_sz);
    // context->SetBlockDim(1);
    // tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    // context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    // currentWorkspace[0] = 0;

    // return ge::GRAPH_SUCCESS;


    printf("begin TilingFunc\n");
    IncreFlashAttentionTilingDataV2 tilingData;
    IncreFlashAttentionContext ifaContext{.opName = nullptr,
                                          .platformInfo = nullptr,
                                          .query = {nullptr, nullptr},
                                          .key = {nullptr, nullptr},
                                          .value = {nullptr, nullptr},
                                          .pseShift = {nullptr, nullptr},
                                          .attenMask = {nullptr, nullptr},
                                          .actualSeqLengthsQ = {nullptr, nullptr},
                                          .actualSeqLengths = {nullptr, nullptr},
                                          .deqScale1 = {nullptr, nullptr},
                                          .quantScale1 = {nullptr, nullptr},
                                          .deqScale2 = {nullptr, nullptr},
                                          .quantScale2 = {nullptr, nullptr},
                                          .quantOffset2 = {nullptr, nullptr},
                                          .antiquantScale = {nullptr, nullptr},
                                          .antiquantOffset = {nullptr, nullptr},
                                          .blockTable = {nullptr, nullptr},
                                          .queryPaddingSize = {nullptr, nullptr},
                                          .kvPaddingSize = {nullptr, nullptr},
                                          .keyAntiquantScale = {nullptr, nullptr},
                                          .keyAntiquantOffset = {nullptr, nullptr},
                                          .valueAntiquantScale = {nullptr, nullptr},
                                          .valueAntiquantOffset = {nullptr, nullptr},
                                          .keySharedPrefix = {nullptr, nullptr},
                                          .valueSharedPrefix = {nullptr, nullptr},
                                          .actualSharedPrefixLen = {nullptr, nullptr},
                                          .queryRope = {nullptr, nullptr},
                                          .keyRope = {nullptr, nullptr},
                                          .keyRopeAntiquantScale = {nullptr, nullptr},
                                          .attenOut = {nullptr, nullptr},
                                          .lseOut = {nullptr, nullptr},
                                          .numHeads = nullptr,
                                          .preToken = nullptr,
                                          .nextToken = nullptr,
                                          .scaleValue = nullptr,
                                          .kvHeadNums = nullptr,
                                          .layOut = nullptr,
                                          .blockSize = nullptr,
                                          .innerPrecise = nullptr,
                                          .antiquantMode = nullptr,
                                          .softmaxLseFlag = nullptr,
                                          .keyAntiquantMode = nullptr,
                                          .valueAntiquantMode = nullptr,
                                          .sparseMode = nullptr,
                                          .workSpaces = nullptr,
                                          .kCache = {nullptr},
                                          .vCache = {nullptr},
                                          .tilingKey = 0,
                                          .blockDim = 0};
    if (IFATiling::ConvertContext(*context, ifaContext) != ge::GRAPH_SUCCESS) {
        printf("Error occurred while converting tilingContext to ifa context\n");
        OPS_LOG_E(context->GetNodeName(), "Error occurred while converting tilingContext to ifa context");
        return ge::GRAPH_FAILED;
    }
    if(TilingIncreFlashAttentionAdapter(context, ifaContext, tilingData)!= ge::GRAPH_SUCCESS) {
        printf("Error occurred while TilingIncreFlashAttentionAdapter\n");
        OPS_LOG_E(context->GetNodeName(), "Error occurred while TilingIncreFlashAttentionAdapter");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}


namespace ge {

static constexpr uint32_t IFA_LAYOUT_DIM0 = 0;
static constexpr uint32_t IFA_QUERY_INDEX = 0;
static constexpr int32_t IFA_UNKNOWN_DIMS = -2;
static constexpr uint32_t IFA_DIM_NUMS_1 = 1;
static constexpr uint32_t IFA_LAYOUT_SH_DIMS = 2;
static constexpr uint32_t IFA_LAYOUT_BSH_DIMS = 3;
static constexpr uint32_t IFA_LAYOUT_NSD_DIMS = 3;
static constexpr uint32_t IFA_LAYOUT_BNSD_DIMS = 4;
static constexpr uint32_t IFA_LAYOUT_BSND_DIMS = 4;
static constexpr uint32_t IFA_ATTENTION_OUT_INDEX = 0;
static constexpr uint32_t IFA_ATTR_INPUT_LAYOUT_INDEX = 2;
static constexpr uint32_t IFA_INPUT_ACTUAL_SEQ_LENGTHS_Q_INDEX = 5;
static constexpr uint32_t IFA_INPUT_ACTUAL_SEQ_LENGTHS_KV_INDEX = 6;
static constexpr uint32_t IFA_QUANT_SCALE2_INDEX = 10;

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OPS_LOG_D(context->GetNodeName(), "Enter AdnFusedInferAttention inferShape impl.");
    // query shape
    const gert::Shape *queryShape = context->GetInputShape(IFA_QUERY_INDEX);
    OPS_LOG_E_IF_NULL(context, queryShape, return ge::GRAPH_FAILED)

    // attentionOut
    gert::Shape *attentionOutShape = context->GetOutputShape(IFA_ATTENTION_OUT_INDEX);
    OPS_LOG_E_IF_NULL(context, attentionOutShape, return ge::GRAPH_FAILED)

    // Set output shape
    *attentionOutShape = *queryShape;

    // UNKNOWN DIM
    if ((queryShape->GetDimNum() == IFA_DIM_NUMS_1) && (queryShape->GetDim(IFA_LAYOUT_DIM0) == IFA_UNKNOWN_DIMS)) {
        attentionOutShape->SetDimNum(IFA_DIM_NUMS_1);
        (*attentionOutShape)[IFA_LAYOUT_DIM0] = IFA_UNKNOWN_DIMS;
        return ge::GRAPH_SUCCESS;
    }

    // Get attr
    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED)

    const char *inputLayoutPtr = attrs->GetAttrPointer<char>(IFA_ATTR_INPUT_LAYOUT_INDEX);
    OPS_LOG_E_IF_NULL(context, inputLayoutPtr, return ge::GRAPH_FAILED)

    if (strcmp(inputLayoutPtr, "SH") == 0) {
        if (queryShape->GetDimNum() != IFA_LAYOUT_SH_DIMS) {
            OPS_LOG_E(context->GetNodeName(), "Layout SH, queryDims(%zu) must be 2!", queryShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
    } else if (strcmp(inputLayoutPtr, "BSH") == 0) {
        if (queryShape->GetDimNum() != IFA_LAYOUT_BSH_DIMS) {
            OPS_LOG_E(context->GetNodeName(), "Layout BSH, queryDims(%zu) must be 3!", queryShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
    } else if (strcmp(inputLayoutPtr, "NSD") == 0) {
        if (queryShape->GetDimNum() != IFA_LAYOUT_NSD_DIMS) {
            OPS_LOG_E(context->GetNodeName(), "Layout NSD, queryDims(%zu) must be 3!", queryShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
    } else if (strcmp(inputLayoutPtr, "BNSD") == 0) {
        if (queryShape->GetDimNum() != IFA_LAYOUT_BNSD_DIMS) {
            OPS_LOG_E(context->GetNodeName(), "Layout BNSD, queryDims(%zu) must be 4!", queryShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
    } else if (strcmp(inputLayoutPtr, "BSND") == 0) {
        if (queryShape->GetDimNum() != IFA_LAYOUT_BSND_DIMS) {
            OPS_LOG_E(context->GetNodeName(), "Layout BSND, queryDims(%zu) must be 4!", queryShape->GetDimNum());
            return ge::GRAPH_FAILED;
        }
    } else {
        OPS_LOG_E(context->GetNodeName(), "Invalid input layout: %s, not support!", inputLayoutPtr);
        return ge::GRAPH_FAILED;
    }

    OPS_LOG_D(context->GetNodeName(), "AdnFusedInferAttention inferShape end.");
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OPS_LOG_D(context->GetNodeName(), "Enter AdnFusedInferAttention inferDataType impl.");
    // default set q's dtype as ifa's output type
    ge::DataType outputType = context->GetInputDataType(IFA_QUERY_INDEX);
    if (context->GetOptionalInputDataType(IFA_QUANT_SCALE2_INDEX) != ge::DT_UNDEFINED) { // 9 is quant_scale2's index
        outputType = ge::DT_INT8;
    } else if (context->GetInputDataType(IFA_QUERY_INDEX) == ge::DT_INT8) {
        outputType = ge::DT_FLOAT16;
    }
    // attention_out, outidx:0
    context->SetOutputDataType(IFA_ATTENTION_OUT_INDEX, outputType);
    OPS_LOG_D(context->GetNodeName(), "AdnFusedInferAttention inferDataType end.");
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class AdnFusedInferAttention : public OpDef {
public:
    explicit AdnFusedInferAttention(const char* name) : OpDef(name)
    {
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("key")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("value")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("pse_shift")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("atten_mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_BOOL, ge::DT_BOOL})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("actual_seq_lengths_q")// 1, 64, 256
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("actual_seq_lengths_kv")// 2048 , 8192
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("dequant_scale1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("quant_scale1")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("dequant_scale2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("quant_scale2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("quant_offset2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("antiquant_scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("antiquant_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("block_table")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("kv_padding_size")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("all_seq_lengths_q")// < kv,增长
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("actual_seq_lengths_q_back")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("attention_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("num_heads").Int();
        this->Attr("scale_value").AttrType(OPTIONAL).Float(1.0);
        this->Attr("input_layout").AttrType(OPTIONAL).String("BSH");
        this->Attr("num_key_value_heads").AttrType(OPTIONAL).Int(0);
        this->Attr("block_size").AttrType(OPTIONAL).Int(0);
        this->Attr("inner_precise").AttrType(OPTIONAL).Int(1);

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90");

    }
};

OP_ADD(AdnFusedInferAttention);
}
