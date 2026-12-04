#include <cstdint>
#include <cstdio>

#include "full_attention_tiling.h"
#include "register/op_def_registry.h"

namespace {
bool IsShape(const gert::Shape &shape, const int64_t *dims, size_t rank)
{
    if (shape.GetDimNum() != rank) return false;
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) != dims[i]) return false;
    }
    return true;
}

bool IsValueShape(const gert::Shape &shape, int64_t sequence)
{
    const int64_t headed[] = {1, sequence, 2, 256};
    const int64_t flat[] = {1, sequence, 512};
    return IsShape(shape, headed, 4) || IsShape(shape, flat, 3);
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *qgateStorage = context->GetInputShape(0);
    if (qgateStorage == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape &qgate = qgateStorage->GetOriginShape();
    if (qgate.GetDimNum() != 4 || qgate.GetDim(0) != 1 ||
        qgate.GetDim(1) != 8 ||
        !((qgate.GetDim(2) >= 1 && qgate.GetDim(2) <= 4) ||
          qgate.GetDim(2) == 8 ||
          qgate.GetDim(2) == 16 ||
          qgate.GetDim(2) == 64) ||
        qgate.GetDim(3) != 256) {
        std::printf("[FullAttention] expected q=[1,8,1..4|8|16|64,256]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t sequence = qgate.GetDim(2);
    const int64_t shapes[][4] = {
        {1, 8, sequence, 256}, {1, 2, sequence, 256},
        {1, sequence, 2, 256}, {1, sequence, 8, 256},
        {1, 1, sequence, 2048},
        {1, 2, 2048, 256}, {1, 2, 2048, 256},
    };
    const size_t ranks[] = {4, 4, 4, 4, 4, 4, 4};
    for (size_t i = 0; i < 7; ++i) {
        const gert::StorageShape *storage = context->GetInputShape(i);
        const bool valid = storage != nullptr &&
            (i == 2 ? IsValueShape(storage->GetOriginShape(), sequence) :
                      IsShape(storage->GetOriginShape(), shapes[i], ranks[i]));
        if (!valid) {
            std::printf("[FullAttention] invalid input shape at index %zu\n", i);
            return ge::GRAPH_FAILED;
        }
    }
    const uint32_t blockDim = sequence <= 2 ? 2U : 4U;
    FullAttentionTilingData tiling;
    tiling.set_sequence(static_cast<uint32_t>(sequence));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(sequence == 1 ? 2ULL : 1ULL) != ge::GRAPH_SUCCESS) {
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
    const gert::Shape *qgate = context->GetInputShape(0);
    const gert::Shape *pastKey = context->GetInputShape(5);
    const gert::Shape *pastValue = context->GetInputShape(6);
    gert::Shape *attn = context->GetOutputShape(0);
    gert::Shape *presentKey = context->GetOutputShape(1);
    gert::Shape *presentValue = context->GetOutputShape(2);
    if (qgate == nullptr || pastKey == nullptr || pastValue == nullptr ||
        attn == nullptr || presentKey == nullptr || presentValue == nullptr) {
        return GRAPH_FAILED;
    }
    attn->SetDimNum(3);
    attn->SetDim(0, 1);
    attn->SetDim(1, qgate->GetDim(2));
    attn->SetDim(2, 2048);
    *presentKey = *pastKey;
    *presentValue = *pastValue;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    context->SetOutputDataType(2, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class FullAttention : public OpDef {
public:
    explicit FullAttention(const char *name) : OpDef(name)
    {
        const char *projectionInputs[] = {"q", "k", "v", "gate"};
        for (const char *input : projectionInputs) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
        }
        const char *cacheInputs[] = {"kvcache_mask", "past_key", "past_value"};
        for (const char *input : cacheInputs) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
        }
        const char *outputs[] = {"attn", "present_key", "present_value"};
        for (const char *output : outputs) {
            this->Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND});
        }
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};
OP_ADD(FullAttention);
}  // namespace ops
