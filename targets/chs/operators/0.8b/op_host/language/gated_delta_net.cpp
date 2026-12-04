#include <cstdint>
#include <cstdio>

#include "gated_delta_net_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kHeads = 16;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kQkvWidth = kHeads * kHeadDim;
constexpr int64_t kPackedQkvWidth = 3 * kQkvWidth;

enum class QkvLayout {
    kInvalid,
    kSeparate,
    kPacked,
};

bool IsShape(const gert::Shape &shape, const int64_t *dims, size_t rank)
{
    if (shape.GetDimNum() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) != dims[i]) {
            return false;
        }
    }
    return true;
}

QkvLayout GetQkvLayout(const gert::Shape &shape, int64_t &sequence)
{
    if (shape.GetDimNum() == 4 && shape.GetDim(0) == kBatch &&
        ((shape.GetDim(1) >= 1 && shape.GetDim(1) <= 4) ||
         shape.GetDim(1) == 16 || shape.GetDim(1) == 32 ||
         shape.GetDim(1) == 48 ||
         shape.GetDim(1) == 64) &&
        shape.GetDim(2) == kHeads && shape.GetDim(3) == kHeadDim) {
        sequence = shape.GetDim(1);
        return QkvLayout::kSeparate;
    }
    if (shape.GetDimNum() == 3 && shape.GetDim(0) == kBatch &&
        ((shape.GetDim(1) >= 1 && shape.GetDim(1) <= 4) ||
         shape.GetDim(1) == 16 || shape.GetDim(1) == 32 ||
         shape.GetDim(1) == 48 ||
         shape.GetDim(1) == 64) &&
        (shape.GetDim(2) == kQkvWidth ||
         shape.GetDim(2) == kPackedQkvWidth)) {
        sequence = shape.GetDim(1);
        return shape.GetDim(2) == kPackedQkvWidth ?
            QkvLayout::kPacked : QkvLayout::kSeparate;
    }
    return QkvLayout::kInvalid;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *qStorage = context->GetInputShape(0);
    if (qStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &q = qStorage->GetOriginShape();
    int64_t sequence = 0;
    const QkvLayout layout = GetQkvLayout(q, sequence);
    if (layout == QkvLayout::kInvalid) {
        std::printf("[GatedDeltaNet] expected q/k/v=[1,1..4|16|32|48|64,16,128] "
                    "or [1,1..4|16|32|48|64,2048|6144]\n");
        return ge::GRAPH_FAILED;
    }
    const int64_t gateDims[] = {kBatch, sequence, kHeads};
    const int64_t dtDims[] = {kHeads};
    const int64_t aLogBitsDims[] = {kHeads * 2};
    const int64_t stateBitsDims[] = {kBatch, kHeads, kHeadDim, kHeadDim * 2};
    for (size_t i = 0; i < 8; ++i) {
        const gert::StorageShape *storage = context->GetInputShape(i);
        if (storage == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape &shape = storage->GetOriginShape();
        bool valid = false;
        if (i < 3) {
            int64_t inputSequence = 0;
            valid = GetQkvLayout(shape, inputSequence) == layout &&
                inputSequence == sequence && shape.GetDimNum() == q.GetDimNum();
        }
        else if (i < 5) valid = IsShape(shape, gateDims, 3);
        else if (i == 5) valid = IsShape(shape, dtDims, 1);
        else if (i == 6) valid = IsShape(shape, aLogBitsDims, 1);
        else valid = IsShape(shape, stateBitsDims, 4);
        if (!valid) {
            std::printf("[GatedDeltaNet] invalid input shape at index %zu\n", i);
            return ge::GRAPH_FAILED;
        }
    }

    const uint32_t blockDim = 4U;
    GatedDeltaNetTilingData tiling;
    tiling.set_sequence(static_cast<uint32_t>(sequence));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    // S=64 must preserve the ordered FP32 recurrence for arbitrary incoming
    // state. Key 2 is separate QKV; key 12 is the same exact path with
    // packed-QKV offsets. The old chunk scan narrowed incoming state to FP16
    // and was only correct when that state happened to be zero.
    const bool packed = layout == QkvLayout::kPacked;
    const uint64_t tilingKey = sequence == 64 ?
        (packed ? 12ULL : 2ULL) : (packed ? 11ULL : 1ULL);
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0U;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    constexpr int64_t qkvWidth = 16 * 128;
    constexpr int64_t packedQkvWidth = 3 * qkvWidth;
    const gert::Shape *q = context->GetInputShape(0);
    const gert::Shape *state = context->GetInputShape(7);
    gert::Shape *core = context->GetOutputShape(0);
    gert::Shape *newState = context->GetOutputShape(1);
    if (q == nullptr || state == nullptr || core == nullptr || newState == nullptr) {
        return GRAPH_FAILED;
    }
    *core = *q;
    if (q->GetDimNum() == 3 && q->GetDim(2) == packedQkvWidth) {
        core->SetDim(2, qkvWidth);
    }
    *newState = *state;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferCheckpointShape(gert::InferShapeContext *context)
{
    if (InferShape(context) != GRAPH_SUCCESS) return GRAPH_FAILED;
    const gert::Shape *state = context->GetInputShape(7);
    gert::Shape *checkpoint = context->GetOutputShape(2);
    if (state == nullptr || checkpoint == nullptr) return GRAPH_FAILED;
    *checkpoint = *state;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferCheckpointDataType(gert::InferDataTypeContext *context)
{
    if (InferDataType(context) != GRAPH_SUCCESS) return GRAPH_FAILED;
    context->SetOutputDataType(2, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GatedDeltaNet : public OpDef {
public:
    explicit GatedDeltaNet(const char *name) : OpDef(name)
    {
        this->Input("q_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("k_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("v_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("b").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("dt_bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a_log_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("state_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("new_state_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(GatedDeltaNet);

class GatedDeltaNetCheckpoint : public OpDef {
public:
    explicit GatedDeltaNetCheckpoint(const char *name) : OpDef(name)
    {
        this->Input("q_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("k_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("v_raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("b").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("dt_bias").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("a_log_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Input("state_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Output("core").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Output("new_state_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->Output("checkpoint_state_bits").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NCHW});
        this->SetInferShape(ge::InferCheckpointShape);
        this->SetInferDataType(ge::InferCheckpointDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(GatedDeltaNetCheckpoint);
}  // namespace ops
