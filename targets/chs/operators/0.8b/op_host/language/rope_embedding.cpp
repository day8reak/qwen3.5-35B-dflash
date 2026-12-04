#include <cstdint>
#include <cstdio>

#include "register/op_def_registry.h"
#include "rope_embedding_tiling.h"

namespace optiling {
namespace {
constexpr uint64_t kBatch = 1;
constexpr uint64_t kHeadDim = 256;
constexpr uint64_t kRotaryDim = 64;

bool IsSupportedHeadPair(uint64_t qHeads, uint64_t kHeads)
{
    return (qHeads == 16 && kHeads == 4) ||
        (qHeads == 8 && kHeads == 2);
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

bool IsSequenceMajorShape(
    const gert::Shape &shape, uint64_t heads, uint64_t seqLen)
{
    return shape.GetDimNum() == 4 &&
        shape.GetDim(0) == static_cast<int64_t>(kBatch) &&
        shape.GetDim(1) == static_cast<int64_t>(seqLen) &&
        shape.GetDim(2) == static_cast<int64_t>(heads) &&
        shape.GetDim(3) == static_cast<int64_t>(kHeadDim);
}

bool IsFlatSequenceMajorShape(
    const gert::Shape &shape, uint64_t heads, uint64_t seqLen)
{
    return shape.GetDimNum() == 3 &&
        shape.GetDim(0) == static_cast<int64_t>(kBatch) &&
        shape.GetDim(1) == static_cast<int64_t>(seqLen) &&
        shape.GetDim(2) == static_cast<int64_t>(heads * kHeadDim);
}

bool IsTableShape(const gert::Shape &shape, uint64_t seqLen)
{
    return shape.GetDimNum() == 3 &&
        shape.GetDim(0) == static_cast<int64_t>(kBatch) &&
        shape.GetDim(1) == static_cast<int64_t>(seqLen) &&
        shape.GetDim(2) == static_cast<int64_t>(kRotaryDim);
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *qStorageShape = context->GetInputShape(0);
    const gert::StorageShape *kStorageShape = context->GetInputShape(1);
    const gert::StorageShape *cosStorageShape = context->GetInputShape(2);
    const gert::StorageShape *sinStorageShape = context->GetInputShape(3);
    if (qStorageShape == nullptr || kStorageShape == nullptr ||
        cosStorageShape == nullptr || sinStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &qShape = qStorageShape->GetOriginShape();
    const gert::Shape &kShape = kStorageShape->GetOriginShape();
    const gert::Shape &cosShape = cosStorageShape->GetOriginShape();
    const gert::Shape &sinShape = sinStorageShape->GetOriginShape();
    if (qShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const int64_t seqDim = qShape.GetDim(1);
    const int64_t qHeadsDim = qShape.GetDim(2);
    const int64_t kHeadsDim = kShape.GetDimNum() == 4 ? kShape.GetDim(2) :
        (kShape.GetDimNum() == 3 && kShape.GetDim(2) == 2 * kHeadDim ? 2 : -1);
    if ((seqDim < 1 || seqDim > 4) && seqDim != 8 && seqDim != 16 &&
        seqDim != 64) {
        std::printf("[RopeEmbedding] unsupported sequence length=%lld\n",
            static_cast<long long>(seqDim));
        return ge::GRAPH_FAILED;
    }
    if (qHeadsDim <= 0 || kHeadsDim <= 0 ||
        !IsSupportedHeadPair(
            static_cast<uint64_t>(qHeadsDim),
            static_cast<uint64_t>(kHeadsDim))) {
        std::printf("[RopeEmbedding] unsupported head pair q=%lld k=%lld\n",
            static_cast<long long>(qHeadsDim),
            static_cast<long long>(kHeadsDim));
        return ge::GRAPH_FAILED;
    }
    const uint64_t seqLen = static_cast<uint64_t>(seqDim);
    const uint64_t qHeads = static_cast<uint64_t>(qHeadsDim);
    const uint64_t kHeads = static_cast<uint64_t>(kHeadsDim);
    if (!IsSequenceMajorShape(qShape, qHeads, seqLen) ||
        !(IsSequenceMajorShape(kShape, kHeads, seqLen) ||
          IsFlatSequenceMajorShape(kShape, kHeads, seqLen)) ||
        !IsTableShape(cosShape, seqLen) ||
        !ShapesEqual(cosShape, sinShape)) {
        std::printf("[RopeEmbedding] expected q=[1,S,Q,256], "
            "k=[1,S,KV,256] or [1,S,KV*256], cos/sin=[1,S,64]\n");
        return ge::GRAPH_FAILED;
    }

    RopeEmbeddingTilingData tiling;
    tiling.set_seqLen(static_cast<uint32_t>(seqLen));
    tiling.set_qHeads(static_cast<uint32_t>(qHeads));
    tiling.set_kHeads(static_cast<uint32_t>(kHeads));
    tiling.set_headDim(static_cast<uint32_t>(kHeadDim));
    tiling.set_rotaryDim(static_cast<uint32_t>(kRotaryDim));
    tiling.set_tileRows(static_cast<uint32_t>(seqLen));
    const uint32_t blockDim = seqLen == 1 ? 1U : 4U;
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    const uint64_t tilingKey = seqLen == 1 ? 2ULL : 1ULL;
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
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
    const gert::Shape *qShape = context->GetInputShape(0);
    const gert::Shape *kShape = context->GetInputShape(1);
    gert::Shape *qOutShape = context->GetOutputShape(0);
    gert::Shape *kOutShape = context->GetOutputShape(1);
    if (qShape == nullptr || kShape == nullptr ||
        qOutShape == nullptr || kOutShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (qShape->GetDimNum() != 4 ||
        (kShape->GetDimNum() != 4 && kShape->GetDimNum() != 3)) {
        return GRAPH_FAILED;
    }
    qOutShape->SetDimNum(4);
    qOutShape->SetDim(0, qShape->GetDim(0));
    qOutShape->SetDim(1, qShape->GetDim(2));
    qOutShape->SetDim(2, qShape->GetDim(1));
    qOutShape->SetDim(3, qShape->GetDim(3));
    kOutShape->SetDimNum(4);
    kOutShape->SetDim(0, kShape->GetDim(0));
    kOutShape->SetDim(1, kShape->GetDimNum() == 4 ? kShape->GetDim(2) : 2);
    kOutShape->SetDim(2, kShape->GetDim(1));
    kOutShape->SetDim(3, 256);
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
class RopeEmbedding : public OpDef {
public:
    explicit RopeEmbedding(const char *name) : OpDef(name)
    {
        this->Input("q").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("k").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("cos").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("sin").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("q_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("k_out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(RopeEmbedding);
}  // namespace ops
