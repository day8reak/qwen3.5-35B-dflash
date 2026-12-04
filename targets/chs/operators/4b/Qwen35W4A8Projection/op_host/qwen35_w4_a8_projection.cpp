#include "qwen35_w4_a8_projection_tiling.h"

#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int64_t kDefaultGroupSize = 128;
constexpr int64_t kMaximumExperimentalGroupSize = 512;
constexpr int64_t kMinimumM = 1;
constexpr int64_t kMaximumM = 128;
constexpr int64_t kMaximumK = 9216;
// The same panel-major kernel is also used by the tied LM head.  Its 31
// already-qualified N=8192 packs are byte-concatenated into one N=253952
// input so one graph node can traverse all vocabulary panels without 30
// additional kernel launches.  Local-memory use remains one N=128 panel.
constexpr int64_t kMaximumN = 253952;
constexpr int64_t kCubeAlignment = 16;
constexpr int64_t kOutputPanel = 128;
constexpr int64_t kInt4PackFactor = 2;
constexpr int64_t kDeqBytes = 8;
constexpr uint64_t kDefaultTilingKey = 0;
constexpr uint64_t kStaticRawN512TilingKey = 1;
constexpr uint64_t kAsyncStorePrimaryTilingKey = 2;

bool Product(const gert::Shape &shape, uint64_t &result)
{
    result = 1;
    if (shape.GetDimNum() == 0U) {
        return false;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0) {
            return false;
        }
        if (result > std::numeric_limits<uint64_t>::max() /
                         static_cast<uint64_t>(dim)) {
            return false;
        }
        result *= static_cast<uint64_t>(dim);
    }
    return true;
}

bool SetMatmulParameters(matmul_tiling::MultiCoreMatmulTiling &tiling,
                         int32_t m, int32_t n, int32_t k,
                         int32_t groupSize)
{
    using matmul_tiling::CubeFormat;
    using matmul_tiling::DataType;
    using matmul_tiling::DequantType;
    using matmul_tiling::TPosition;

    return tiling.SetAType(TPosition::GM, CubeFormat::ND,
                           DataType::DT_INT8, false) == 0 &&
        tiling.SetBType(TPosition::GM, CubeFormat::NZ,
                        DataType::DT_INT4, false) == 0 &&
        // Qwen keeps the native DAV-L311 VDEQF16 result and accumulates the
        // K128 group partial sums as FP16, avoiding rerank's S16 round-trip.
        tiling.SetCType(TPosition::GM, CubeFormat::ND,
                        DataType::DT_FLOAT16) == 0 &&
        tiling.SetShape(m, n, k) == 0 &&
        tiling.SetOrgShape(m, n, k) == 0 &&
        tiling.SetBias(false) == 0 &&
        tiling.SetDequantType(DequantType::TENSOR) == 0 &&
        tiling.SetGroupSize(groupSize) == 0 &&
        // Kirin9030's MultiCoreMatmulTiling selects the L1 low-bit tiler,
        // where SetGroupSize owns baseK.  The generic SetFixSplit API must
        // not pin M or K on this target: M is shape-specialized by the
        // low-bit tiler and K follows group_size.  Fix only N so the opaque
        // layouts stay invariant: weight panels are N=128 and deq is
        // [N/128, K/group, 128].
        tiling.SetFixSplit(-1, static_cast<int32_t>(kOutputPanel),
                           -1) == 0 &&
        tiling.SetDim(1) == 0;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetInputShape(3) == nullptr ||
        context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &x = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &weight = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape &bias = context->GetInputShape(2)->GetOriginShape();
    const gert::Shape &deq = context->GetInputShape(3)->GetOriginShape();
    if (x.GetDimNum() != 2U || bias.GetDimNum() != 1U) {
        printf("Qwen35W4A8Projection requires x=[M,K] and bias=[N]\n");
        return ge::GRAPH_FAILED;
    }

    const int64_t m64 = x.GetDim(0);
    const int64_t k64 = x.GetDim(1);
    const int64_t n64 = bias.GetDim(0);
    int64_t group64 = kDefaultGroupSize;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0U &&
        attrs->GetInt(0) != nullptr) {
        group64 = *attrs->GetInt(0);
    }

    if (m64 < kMinimumM || m64 > kMaximumM || k64 <= 0 ||
        k64 > kMaximumK || n64 <= 0 || n64 > kMaximumN ||
        group64 < kDefaultGroupSize ||
        group64 > kMaximumExperimentalGroupSize ||
        group64 % kDefaultGroupSize != 0 || k64 % group64 != 0 ||
        n64 % kOutputPanel != 0 ||
        k64 % 64 != 0 || k64 > std::numeric_limits<int32_t>::max() ||
        n64 > std::numeric_limits<int32_t>::max()) {
        printf("Qwen35W4A8Projection rejects M=%lld K=%lld N=%lld group=%lld; "
               "expected 1<=M<=128, K<=9216 aligned 64, N<=253952 "
               "aligned 128, group in {128,256,384,512} and K%%group==0\n",
               static_cast<long long>(m64), static_cast<long long>(k64),
               static_cast<long long>(n64), static_cast<long long>(group64));
        return ge::GRAPH_FAILED;
    }

    uint64_t weightBytes = 0;
    uint64_t deqBytes = 0;
    if (!Product(weight, weightBytes) || !Product(deq, deqBytes)) {
        printf("Qwen35W4A8Projection weight/deq shapes must be non-empty and positive\n");
        return ge::GRAPH_FAILED;
    }
    const uint64_t expectedWeightBytes =
        static_cast<uint64_t>(k64) * static_cast<uint64_t>(n64) /
        kInt4PackFactor;
    const uint64_t expectedDeqBytes =
        static_cast<uint64_t>(k64 / group64) *
        static_cast<uint64_t>(n64) * kDeqBytes;
    if (weightBytes != expectedWeightBytes || deqBytes != expectedDeqBytes) {
        printf("Qwen35W4A8Projection raw storage mismatch: weight=%llu expected=%llu, "
               "deq=%llu expected=%llu\n",
               static_cast<unsigned long long>(weightBytes),
               static_cast<unsigned long long>(expectedWeightBytes),
               static_cast<unsigned long long>(deqBytes),
               static_cast<unsigned long long>(expectedDeqBytes));
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    // MatmulApiTiling uses the legacy generic search even on Kirin9030 and
    // does not consume SetGroupSize.  MultiCoreMatmulTiling dispatches to
    // the Kirin L1 low-bit/per-group search; blockDim remains one because
    // this SoC exposes one general AICore.
    matmul_tiling::MultiCoreMatmulTiling mmTiling(platform);
    const int32_t m = static_cast<int32_t>(m64);
    const int32_t k = static_cast<int32_t>(k64);
    const int32_t n = static_cast<int32_t>(n64);
    const int32_t groupSize = static_cast<int32_t>(group64);
    if (!SetMatmulParameters(mmTiling, m, n, k, groupSize)) {
        printf("Qwen35W4A8Projection failed to configure MatmulApiTiling\n");
        return ge::GRAPH_FAILED;
    }

    Qwen35W4A8ProjectionTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(m));
    tiling.set_k(static_cast<uint32_t>(k));
    tiling.set_n(static_cast<uint32_t>(n));
    tiling.set_groupSize(static_cast<uint32_t>(groupSize));
    if (mmTiling.GetTiling(tiling.cubeTiling) == -1) {
        printf("Qwen35W4A8Projection could not derive cube tiling for M=%d K=%d N=%d\n",
               m, k, n);
        return ge::GRAPH_FAILED;
    }
    // The selected raw instruction kernel consumes only the scalar M/K/N/
    // groupSize fields below; cubeTiling remains an ABI carrier for the
    // retained Matmul rollback.  Kirin's low-bit tiler may reduce baseK as
    // far as 16 when group_size is 256/512, so keep any aligned divisor as
    // a legal carrier while the raw kernel performs one native MMAD across
    // the full group.
    // The N=128 panel and single-step constraints remain locked.
    tiling.cubeTiling.set_stepKa(1);
    tiling.cubeTiling.set_stepKb(1);
    tiling.cubeTiling.set_depthA1(2);
    tiling.cubeTiling.set_depthB1(2);
    const int32_t selectedBaseM = tiling.cubeTiling.get_baseM();
    const int32_t selectedBaseK = tiling.cubeTiling.get_baseK();
    if (selectedBaseM < 16 || selectedBaseM > kMaximumM ||
        selectedBaseM % 16 != 0 ||
        selectedBaseK < 16 || selectedBaseK % 16 != 0 ||
        groupSize % selectedBaseK != 0 ||
        tiling.cubeTiling.get_baseN() != kOutputPanel ||
        tiling.cubeTiling.get_stepKa() <= 0 ||
        tiling.cubeTiling.get_stepKb() <= 0 ||
        tiling.cubeTiling.get_stepN() != 1) {
        printf("Qwen35W4A8Projection requires fixed deq-compatible tiling but got "
               "base=(%d,%d,%d), stepKa=%d stepKb=%d stepN=%d\n",
               tiling.cubeTiling.get_baseM(),
               tiling.cubeTiling.get_baseK(),
               tiling.cubeTiling.get_baseN(),
               tiling.cubeTiling.get_stepKa(),
               tiling.cubeTiling.get_stepKb(),
               tiling.cubeTiling.get_stepN());
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(1);
    const uint64_t tilingKey =
        (m == 1 && k == 2048 && n == 512)
            ? kStaticRawN512TilingKey
            : (m == 1 && k == 2048 && n == 8192)
                  ? kAsyncStorePrimaryTilingKey
                  : kDefaultTilingKey;
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
        printf("Qwen35W4A8Projection failed to set tiling key %llu\n",
               static_cast<unsigned long long>(tilingKey));
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
    printf("Qwen35W4A8Projection baseline tiling: M=%d K=%d N=%d group=%d "
           "baseM=%d baseK=%d baseN=%d tilingKey=%llu workspace=%zu\n",
           m, k, n, groupSize, tiling.cubeTiling.get_baseM(),
           tiling.cubeTiling.get_baseK(), tiling.cubeTiling.get_baseN(),
           static_cast<unsigned long long>(tilingKey), workspace[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScaledTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(4) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x =
        context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &scale =
        context->GetInputShape(4)->GetOriginShape();
    if (x.GetDimNum() != 2U || x.GetDim(0) < 1 ||
        x.GetDim(0) > kMaximumM ||
        scale.GetDimNum() != 2U ||
        scale.GetDim(0) != x.GetDim(0) ||
        scale.GetDim(1) != 16) {
        printf("Qwen35W4A8ProjectionScaled requires "
               "x=[M,K], activation_scale=[M,16], 1<=M<=128\n");
        return ge::GRAPH_FAILED;
    }
    return TilingFunc(context);
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *x = context->GetInputShape(0);
    const gert::Shape *bias = context->GetInputShape(2);
    if (x->GetDimNum() != 2U || bias->GetDimNum() != 1U) {
        return GRAPH_FAILED;
    }
    gert::Shape *y = context->GetOutputShape(0);
    y->SetDimNum(2);
    y->SetDim(0, x->GetDim(0));
    y->SetDim(1, bias->GetDim(0));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35W4A8Projection : public OpDef {
public:
    explicit Qwen35W4A8Projection(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("bias").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        this->Input("deq").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("group_size").AttrType(OPTIONAL).Int(kDefaultGroupSize);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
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

OP_ADD(Qwen35W4A8Projection);

class Qwen35W4A8ProjectionScaled : public OpDef {
public:
    explicit Qwen35W4A8ProjectionScaled(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("bias").ParamType(REQUIRED).DataType({ge::DT_INT16}).Format({ge::FORMAT_ND});
        this->Input("deq").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("activation_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Attr("group_size").AttrType(OPTIONAL).Int(kDefaultGroupSize);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::ScaledTilingFunc);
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

OP_ADD(Qwen35W4A8ProjectionScaled);
}  // namespace ops
