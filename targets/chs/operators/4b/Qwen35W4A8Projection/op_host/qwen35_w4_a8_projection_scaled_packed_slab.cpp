#include "qwen35_w4_a8_projection_scaled_packed_slab_tiling.h"

#include <array>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"

namespace {
constexpr int64_t kGroupSize = 128;
constexpr int64_t kMinimumM = 1;
constexpr int64_t kMaximumM = 16;
constexpr int64_t kMaximumK = 9216;
constexpr int64_t kMaximumN = 253952;
constexpr int64_t kKAlignment = 128;
constexpr int64_t kNAlignment = 128;
constexpr uint64_t kSlabAlignmentBytes = 512U;
constexpr uint64_t kInt4PackFactor = 2U;
constexpr uint64_t kBiasBytes = 2U;
constexpr uint64_t kDeqBytes = 8U;

struct ByteInterval {
    uint64_t begin;
    uint64_t end;
};

bool Product(const gert::Shape &shape, uint64_t &result)
{
    result = 1U;
    if (shape.GetDimNum() == 0U) {
        return false;
    }
    for (size_t index = 0U; index < shape.GetDimNum(); ++index) {
        const int64_t dim = shape.GetDim(index);
        if (dim <= 0 ||
            result > std::numeric_limits<uint64_t>::max() /
                         static_cast<uint64_t>(dim)) {
            return false;
        }
        result *= static_cast<uint64_t>(dim);
    }
    return true;
}

template <typename Context>
bool GetRequiredInt(Context *context, size_t index, const char *name,
                    int64_t &value)
{
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() <= index ||
        attrs->GetInt(index) == nullptr) {
        printf("Qwen35W4A8ProjectionScaledPackedSlab: missing/invalid %s attr\n",
               name);
        return false;
    }
    value = *attrs->GetInt(index);
    return true;
}

bool MakeInterval(int64_t offset, uint64_t size, uint64_t slabBytes,
                  ByteInterval &interval)
{
    if (offset < 0) {
        return false;
    }
    const uint64_t begin = static_cast<uint64_t>(offset);
    if (begin % kSlabAlignmentBytes != 0U || begin > slabBytes ||
        size > slabBytes - begin) {
        return false;
    }
    interval = {begin, begin + size};
    return true;
}

bool Overlaps(const ByteInterval &left, const ByteInterval &right)
{
    return left.begin < right.end && right.begin < left.end;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &x = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &slab = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape &activationScale =
        context->GetInputShape(2)->GetOriginShape();
    if (x.GetDimNum() != 2U || slab.GetDimNum() != 1U ||
        activationScale.GetDimNum() != 2U) {
        printf("Qwen35W4A8ProjectionScaledPackedSlab requires "
               "x=[M,K], packed_slab=[S], activation_scale=[M,16]\n");
        return ge::GRAPH_FAILED;
    }

    int64_t declaredK = 0;
    int64_t n = 0;
    int64_t groupSize = 0;
    int64_t weightOffset = 0;
    int64_t biasOffset = 0;
    int64_t deqOffset = 0;
    if (!GetRequiredInt(context, 0U, "k", declaredK) ||
        !GetRequiredInt(context, 1U, "n", n) ||
        !GetRequiredInt(context, 2U, "group_size", groupSize) ||
        !GetRequiredInt(context, 3U, "weight_offset_bytes", weightOffset) ||
        !GetRequiredInt(context, 4U, "bias_offset_bytes", biasOffset) ||
        !GetRequiredInt(context, 5U, "deq_offset_bytes", deqOffset)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t m = x.GetDim(0);
    const int64_t k = x.GetDim(1);
    if (m < kMinimumM || m > kMaximumM || k <= 0 || k > kMaximumK ||
        k != declaredK || k % kKAlignment != 0 || n <= 0 ||
        n > kMaximumN || n % kNAlignment != 0 ||
        groupSize != kGroupSize || k % groupSize != 0 ||
        activationScale.GetDim(0) != m ||
        activationScale.GetDim(1) != 16) {
        printf("Qwen35W4A8ProjectionScaledPackedSlab rejects "
               "M=%lld K=%lld declaredK=%lld N=%lld group=%lld; expected "
               "1<=M<=16, K<=9216 aligned 128, N<=253952 aligned 128, "
               "group=128, activation_scale=[M,16]\n",
               static_cast<long long>(m), static_cast<long long>(k),
               static_cast<long long>(declaredK),
               static_cast<long long>(n),
               static_cast<long long>(groupSize));
        return ge::GRAPH_FAILED;
    }

    uint64_t slabBytes = 0U;
    if (!Product(slab, slabBytes)) {
        printf("Qwen35W4A8ProjectionScaledPackedSlab: slab must have "
               "positive finite storage\n");
        return ge::GRAPH_FAILED;
    }
    const uint64_t kBytes = static_cast<uint64_t>(k);
    const uint64_t nBytes = static_cast<uint64_t>(n);
    const uint64_t weightBytes = kBytes * nBytes / kInt4PackFactor;
    const uint64_t biasBytes = nBytes * kBiasBytes;
    const uint64_t deqBytes =
        static_cast<uint64_t>(k / groupSize) * nBytes * kDeqBytes;
    std::array<ByteInterval, 3U> intervals{};
    if (!MakeInterval(weightOffset, weightBytes, slabBytes, intervals[0]) ||
        !MakeInterval(biasOffset, biasBytes, slabBytes, intervals[1]) ||
        !MakeInterval(deqOffset, deqBytes, slabBytes, intervals[2]) ||
        Overlaps(intervals[0], intervals[1]) ||
        Overlaps(intervals[0], intervals[2]) ||
        Overlaps(intervals[1], intervals[2])) {
        printf("Qwen35W4A8ProjectionScaledPackedSlab: carrier intervals "
               "must be disjoint, 512-byte aligned and contained in "
               "S=%llu bytes\n",
               static_cast<unsigned long long>(slabBytes));
        return ge::GRAPH_FAILED;
    }

    Qwen35W4A8ProjectionScaledPackedSlabTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_groupSize(static_cast<uint32_t>(groupSize));
    tiling.set_weightOffsetBytes(intervals[0].begin);
    tiling.set_biasOffsetBytes(intervals[1].begin);
    tiling.set_deqOffsetBytes(intervals[2].begin);
    context->SetBlockDim(1U);
    if (context->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;
    printf("Qwen35W4A8ProjectionScaledPackedSlab tiling: "
           "M=%lld K=%lld N=%lld slab=%llu offsets=(%llu,%llu,%llu)\n",
           static_cast<long long>(m), static_cast<long long>(k),
           static_cast<long long>(n),
           static_cast<unsigned long long>(slabBytes),
           static_cast<unsigned long long>(intervals[0].begin),
           static_cast<unsigned long long>(intervals[1].begin),
           static_cast<unsigned long long>(intervals[2].begin));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferPackedSlabShape(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *x = context->GetInputShape(0);
    int64_t declaredK = 0;
    int64_t n = 0;
    if (x->GetDimNum() != 2U ||
        !GetRequiredInt(context, 0U, "k", declaredK) ||
        !GetRequiredInt(context, 1U, "n", n) ||
        x->GetDim(1) != declaredK || n <= 0 || n > kMaximumN) {
        return GRAPH_FAILED;
    }
    gert::Shape *y = context->GetOutputShape(0);
    y->SetDimNum(2U);
    y->SetDim(0U, x->GetDim(0));
    y->SetDim(1U, n);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferPackedSlabDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35W4A8ProjectionScaledPackedSlab : public OpDef {
public:
    explicit Qwen35W4A8ProjectionScaledPackedSlab(const char *name)
        : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("packed_slab").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("activation_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("k").AttrType(REQUIRED).Int();
        this->Attr("n").AttrType(REQUIRED).Int();
        this->Attr("group_size").AttrType(OPTIONAL).Int(kGroupSize);
        this->Attr("weight_offset_bytes").AttrType(REQUIRED).Int();
        this->Attr("bias_offset_bytes").AttrType(REQUIRED).Int();
        this->Attr("deq_offset_bytes").AttrType(REQUIRED).Int();
        this->SetInferShape(ge::InferPackedSlabShape);
        this->SetInferDataType(ge::InferPackedSlabDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(false)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false);
        this->AICore().AddConfig("kirin9030", config);
    }
};

OP_ADD(Qwen35W4A8ProjectionScaledPackedSlab);
}  // namespace ops
