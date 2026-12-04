#include "qwen35_projection_tiles_tiling.h"

#include "register/op_def_registry.h"

extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kM16 = 16;
constexpr int64_t kM64 = 64;
constexpr int64_t kM128 = 128;
constexpr int64_t kK = 2560;
constexpr int64_t kK4096 = 4096;
constexpr int64_t kK5120 = 5120;
constexpr int64_t kK9216 = 9216;
constexpr int64_t kK20480 = 20480;
constexpr int64_t kN = 64;
constexpr int64_t kN1024 = 1024;
constexpr int64_t kN2560 = 2560;
constexpr int64_t kN4096 = 4096;
constexpr int64_t kN8192 = 8192;
constexpr int64_t kN16384 = 16384;
constexpr int64_t kN9216 = 9216;
constexpr int64_t kW4ResidualK = 416;
constexpr int64_t kW4Group128BaselineResidualK = 1280;
constexpr int64_t kW4Group128ConservativeResidualK = 1664;

bool HasShape(const gert::Shape &shape, std::initializer_list<int64_t> expected)
{
    if (shape.GetDimNum() != static_cast<int64_t>(expected.size())) {
        return false;
    }
    int64_t index = 0;
    for (int64_t dim : expected) {
        if (shape.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

ge::graphStatus ValidateShapes(
    gert::TilingContext *context,
    int64_t expectedM,
    bool outputMajor)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {expectedM, kK})) {
        printf(
            "Qwen35ProjectionTile: activation M must match the static profile and K must be 2560\n");
        return ge::GRAPH_FAILED;
    }
    const bool weightValid = outputMajor
        ? HasShape(weight, {kN, kK})
        : HasShape(weight, {kK, kN});
    if (!weightValid) {
        printf(
            "Qwen35ProjectionTile: weight must be %s\n",
            outputMajor ? "[64,2560]" : "[2560,64]");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN32PairShapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weightA = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape weightB = context->GetInputShape(2)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN32Pair: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weightA, {kK, kN}) || !HasShape(weightB, {kK, kN})) {
        printf(
            "Qwen35ProjectionTilePackedN32Pair: both physical weights must be [2560,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN32PairPreparedShapes(
    gert::TilingContext *context)
{
    if (ValidatePackedN32PairShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape aLog = context->GetInputShape(3)->GetOriginShape();
    const gert::Shape dtBias = context->GetInputShape(4)->GetOriginShape();
    if (!HasShape(aLog, {2 * 32}) || !HasShape(dtBias, {32})) {
        printf(
            "Qwen35ProjectionTilePackedN32PairPrepared: "
            "a_log carrier must be [64] and dt_bias must be [32]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedW8Group128Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128: weight_quant must be [2560,64]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {2, 20, 128})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128: scale_template must be [2,20,128]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedW8Group128CarrierShapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128Carrier: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(carrier, {kK, kN / 2})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128Carrier: weight_quant_carrier must be FP16 [2560,32]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {2, 20, 128})) {
        printf(
            "Qwen35ProjectionTilePackedW8Group128Carrier: scale_template must be [2,20,128]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool IsSupportedWideW8Profile(int64_t k, int64_t n)
{
    if (k == kK) {
        return n == kN || n == kN1024 || n == kN8192 || n == kN9216;
    }
    if (k == kK4096 || k == kK5120 || k == kK9216) {
        return n == kN2560;
    }
    return false;
}

bool IsSupportedWideW4A16Profile(int64_t k, int64_t n)
{
    if (k == kK) {
        return n == 32 || n == kN || n == kN1024 || n == kN4096
            || n == kN8192 || n == kN9216;
    }
    if (k == kK4096 || k == kK5120 || k == kK9216) {
        return n == kN2560;
    }
    return false;
}

ge::graphStatus ValidateWideW4A16Group128CarrierShapes(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4A16Group128Carrier";
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    if (activation.GetDimNum() != 2
        || (activation.GetDim(0) != kM16 && activation.GetDim(0) != kM64)) {
        printf("%s: activation must be FP16 [16|64,K]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    const int64_t k = activation.GetDim(1);
    if (carrier.GetDimNum() != 3 || carrier.GetDim(1) != k
        || carrier.GetDim(2) != 8 || carrier.GetDim(0) <= 0) {
        printf("%s: carrier must be FP16 [N/32,K,8]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    const int64_t panels = carrier.GetDim(0);
    const int64_t n = panels * 32;
    if (!IsSupportedWideW4A16Profile(k, n)) {
        printf(
            "%s: unsupported K/N profile K=%ld N=%ld\n",
            kOpName, static_cast<long>(k), static_cast<long>(n));
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {panels, k / 128, 128})) {
        printf("%s: scale_template must be FP16 [N/32,K/128,128]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW4A16Group128CompactScaleCarrierShapes(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4A16Group128CompactScaleCarrier";
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    if (activation.GetDimNum() != 2
        || (activation.GetDim(0) != kM16 && activation.GetDim(0) != kM64)) {
        printf("%s: activation must be FP16 [16|64,K]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    const int64_t k = activation.GetDim(1);
    if (carrier.GetDimNum() != 3 || carrier.GetDim(1) != k
        || carrier.GetDim(2) != 8 || carrier.GetDim(0) <= 0) {
        printf("%s: carrier must be FP16 [N/32,K,8]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    const int64_t panels = carrier.GetDim(0);
    const int64_t n = panels * 32;
    if (!IsSupportedWideW4A16Profile(k, n)) {
        printf(
            "%s: unsupported K/N profile K=%ld N=%ld\n",
            kOpName, static_cast<long>(k), static_cast<long>(n));
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {panels, k / 128, 32})) {
        printf("%s: scale_compact must be FP16 [N/32,K/128,32]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW4Group32ResidualCarrierShapes(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4Group32ResidualCarrier";
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    const gert::Shape indices = context->GetInputShape(3)->GetOriginShape();
    const gert::Shape residual = context->GetInputShape(4)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK4096})) {
        printf("%s: activation must be FP16 [16,4096]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    // Panel-major raw bytes: [N/32,K,16B], represented as eight FP16 carriers.
    if (!HasShape(carrier, {kN2560 / 32, kK4096, 8})) {
        printf(
            "%s: weight_quant_carrier must be FP16 [80,4096,8]\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {kN2560 / 32, kK4096 / 32, 128})) {
        printf(
            "%s: scale_template must be FP16 [80,128,128]\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(indices, {kW4ResidualK})) {
        printf(
            "%s: selected_indices_carrier must be FP16 [416] carrying raw uint16 indices\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(residual, {kW4ResidualK, kN2560})) {
        printf(
            "%s: residual_weight must be FP16 [416,2560]\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW4Group128ResidualCarrierShapes(
    gert::TilingContext *context,
    const char *kOpName = "Qwen35ProjectionWideW4Group128ResidualCarrier")
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    const gert::Shape indices = context->GetInputShape(3)->GetOriginShape();
    const gert::Shape residual = context->GetInputShape(4)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK4096})) {
        printf("%s: activation must be FP16 [16,4096]\n", kOpName);
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(carrier, {kN2560 / 32, kK4096, 8})) {
        printf(
            "%s: weight_quant_carrier must be FP16 [80,4096,8]\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {kN2560 / 32, kK4096 / 128, 128})) {
        printf(
            "%s: scale_template must be FP16 [80,32,128]\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    const bool baselineResidual =
        HasShape(indices, {kW4Group128BaselineResidualK})
        && HasShape(
            residual, {kW4Group128BaselineResidualK, kN2560});
    const bool conservativeResidual =
        HasShape(indices, {kW4Group128ConservativeResidualK})
        && HasShape(
            residual, {kW4Group128ConservativeResidualK, kN2560});
    if (!baselineResidual && !conservativeResidual) {
        printf(
            "%s: selected_indices_carrier/residual_weight must use matching residual K1280 or K1664 shapes\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW8Group128CarrierShapes(
    gert::TilingContext *context,
    int64_t expectedM,
    const char *opName)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape scales = context->GetInputShape(2)->GetOriginShape();
    if (activation.GetDimNum() != 2 || activation.GetDim(0) != expectedM) {
        printf(
            "%s: activation must be rank-2 with M=%ld\n",
            opName, static_cast<long>(expectedM));
        return ge::GRAPH_FAILED;
    }
    const int64_t k = activation.GetDim(1);
    if (carrier.GetDimNum() != 2 || carrier.GetDim(0) != k) {
        printf(
            "%s: carrier must be [K,N/2]\n", opName);
        return ge::GRAPH_FAILED;
    }
    const int64_t n = carrier.GetDim(1) * 2;
    if (!IsSupportedWideW8Profile(k, n)) {
        printf(
            "%s: unsupported K/N profile K=%ld N=%ld\n",
            opName, static_cast<long>(k), static_cast<long>(n));
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(scales, {n / 32, k / 128, 128})) {
        printf(
            "%s: scales must be [N/32,K/128,128]\n", opName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW8N8192L1ResidentShapes(
    gert::TilingContext *context,
    const char *opName =
        "Qwen35ProjectionWideW8Group128CarrierN8192L1Resident")
{
    if (ValidateWideW8Group128CarrierShapes(context, kM16, opName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    if (activation.GetDim(1) != kK || carrier.GetDim(1) * 2 != kN8192) {
        printf(
            "%s: the L1-resident specialization requires K=2560 N=8192\n",
            opName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW8K2560L1ResidentShapes(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW8Group128CarrierK2560L1Resident";
    if (ValidateWideW8Group128CarrierShapes(context, kM16, kOpName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const int64_t n = carrier.GetDim(1) * 2;
    if (activation.GetDim(1) != kK
        || (n != kN1024 && n != kN8192 && n != kN9216)) {
        printf(
            "%s: the L1-resident specialization requires K=2560 and "
            "N in {1024,8192,9216}\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW8K2560L1MCompletionEventShapes(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent";
    if (ValidateWideW8Group128CarrierShapes(context, kM16, kOpName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const int64_t n = carrier.GetDim(1) * 2;
    if (activation.GetDim(1) != kK
        || (n != kN1024 && n != kN8192 && n != kN9216)) {
        printf(
            "%s: the post-MAD completion specialization requires K=2560 and "
            "N in {1024,8192,9216}\n",
            kOpName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateWideW8N2560L1ResidentShapes(
    gert::TilingContext *context,
    const char *opName =
        "Qwen35ProjectionWideW8Group128CarrierN2560L1Resident")
{
    if (ValidateWideW8Group128CarrierShapes(context, kM16, opName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const int64_t k = activation.GetDim(1);
    const int64_t n = carrier.GetDim(1) * 2;
    if ((k != kK4096 && k != kK5120 && k != kK9216)
        || n != kN2560) {
        printf(
            "%s: the L1-resident specialization requires "
            "K in {4096,5120,9216} and N=2560\n",
            opName);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedK4096Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK4096})) {
        printf(
            "Qwen35ProjectionTilePackedK4096: activation must be [16,4096]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK4096, kN})) {
        printf(
            "Qwen35ProjectionTilePackedK4096: weight must be [4096,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64K4096Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK4096})) {
        printf(
            "Qwen35ProjectionTilePackedM64K4096: activation must be [64,4096]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK4096, kN})) {
        printf(
            "Qwen35ProjectionTilePackedM64K4096: weight must be [4096,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedK9216Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK9216})) {
        printf(
            "Qwen35ProjectionTilePackedK9216: activation must be [16,9216]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK9216, kN})) {
        printf(
            "Qwen35ProjectionTilePackedK9216: weight must be [9216,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64K9216Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK9216})) {
        printf(
            "Qwen35ProjectionTilePackedM64K9216: activation must be [64,9216]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK9216, kN})) {
        printf(
            "Qwen35ProjectionTilePackedM64K9216: weight must be [9216,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN1024Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN1024: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN1024})) {
        printf(
            "Qwen35ProjectionTilePackedN1024: weight must be [2560,1024]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64N1024Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK})) {
        printf(
            "Qwen35ProjectionTilePackedM64N1024: activation must be [64,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN1024})) {
        printf(
            "Qwen35ProjectionTilePackedM64N1024: weight must be [2560,1024]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64N32Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK})) {
        printf(
            "Qwen35ProjectionTilePackedM64N32: activation must be [64,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN})) {
        printf(
            "Qwen35ProjectionTilePackedM64N32: physical_weight must be [2560,64]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedK4096N2560Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK4096})) {
        printf(
            "Qwen35ProjectionTilePackedK4096N2560: activation must be [16,4096]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK4096, kN2560})) {
        printf(
            "Qwen35ProjectionTilePackedK4096N2560: weight must be [4096,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64K4096N2560Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK4096})) {
        printf(
            "Qwen35ProjectionTilePackedM64K4096N2560: activation must be [64,4096]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK4096, kN2560})) {
        printf(
            "Qwen35ProjectionTilePackedM64K4096N2560: weight must be [4096,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedK9216N2560Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK9216})) {
        printf(
            "Qwen35ProjectionTilePackedK9216N2560: activation must be [16,9216]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK9216, kN2560})) {
        printf(
            "Qwen35ProjectionTilePackedK9216N2560: weight must be [9216,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64K9216N2560Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK9216})) {
        printf(
            "Qwen35ProjectionTilePackedM64K9216N2560: activation must be [64,9216]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK9216, kN2560})) {
        printf(
            "Qwen35ProjectionTilePackedM64K9216N2560: weight must be [9216,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM128K20480N2560Shapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM128, kK20480})) {
        printf(
            "Qwen35ProjectionTilePackedM128K20480N2560: "
            "activation must be [128,20480]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK20480, kN2560})) {
        printf(
            "Qwen35ProjectionTilePackedM128K20480N2560: "
            "weight must be [20480,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateDFlashNativeCubeK20480N2560Shapes(
    gert::TilingContext *context,
    int64_t expectedM,
    const char *opType)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {expectedM, kK20480})) {
        printf(
            "%s: activation must be [%ld,20480]\n",
            opType, static_cast<long>(expectedM));
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK20480, kN2560})) {
        printf("%s: weight must be [20480,2560]\n", opType);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN4096Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN4096: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN4096})) {
        printf(
            "Qwen35ProjectionTilePackedN4096: weight must be [2560,4096]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateSourceFp16N1024Shapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionSourceFp16N1024: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kN1024, kK})) {
        printf(
            "Qwen35ProjectionSourceFp16N1024: source weight must be [1024,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateSourceFp16N4096Shapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionSourceFp16N4096: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kN4096, kK})) {
        printf(
            "Qwen35ProjectionSourceFp16N4096: source weight must be [4096,2560]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN4096L1ResidentShapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN4096L1Resident: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN4096})) {
        printf(
            "Qwen35ProjectionTilePackedN4096L1Resident: weight must be [2560,4096]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64N4096Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK})) {
        printf(
            "Qwen35ProjectionTilePackedM64N4096: activation must be [64,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN4096})) {
        printf(
            "Qwen35ProjectionTilePackedM64N4096: weight must be [2560,4096]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN8192Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN8192: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN8192})) {
        printf(
            "Qwen35ProjectionTilePackedN8192: weight must be [2560,8192]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN8192L1ResidentShapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN8192L1Resident: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN8192})) {
        printf(
            "Qwen35ProjectionTilePackedN8192L1Resident: weight must be [2560,8192]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN8192PairL1ResidentShapes(
    gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weightA = context->GetInputShape(1)->GetOriginShape();
    const gert::Shape weightB = context->GetInputShape(2)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN8192PairL1Resident: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weightA, {kK, kN8192}) ||
        !HasShape(weightB, {kK, kN8192})) {
        printf(
            "Qwen35ProjectionTilePackedN8192PairL1Resident: both weights must be [2560,8192]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64N8192Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK})) {
        printf(
            "Qwen35ProjectionTilePackedM64N8192: activation must be [64,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN8192})) {
        printf(
            "Qwen35ProjectionTilePackedM64N8192: weight must be [2560,8192]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedN9216Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM16, kK})) {
        printf(
            "Qwen35ProjectionTilePackedN9216: activation must be [16,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN9216})) {
        printf(
            "Qwen35ProjectionTilePackedN9216: weight must be [2560,9216]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidatePackedM64N9216Shapes(gert::TilingContext *context)
{
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape weight = context->GetInputShape(1)->GetOriginShape();
    if (!HasShape(activation, {kM64, kK})) {
        printf(
            "Qwen35ProjectionTilePackedM64N9216: activation must be [64,2560]\n");
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(weight, {kK, kN9216})) {
        printf(
            "Qwen35ProjectionTilePackedM64N9216: weight must be [2560,9216]\n");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingWideW4Group32ResidualCarrier(
    gert::TilingContext *context)
{
    if (ValidateWideW4Group32ResidualCarrierShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionWideW4Group32ResidualCarrierTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_residualK(static_cast<uint32_t>(kW4ResidualK));
    tiling.set_layout(9U);
    context->SetBlockDim(static_cast<uint32_t>(kN2560 / 64));
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW4Group32ResidualCarrier: "
        "M=16 K=4096 N=2560 groupK=32 residualK=416 "
        "packedLayout=N32-panel-major blockDim=40\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW4Group128ResidualCarrier(
    gert::TilingContext *context)
{
    if (ValidateWideW4Group128ResidualCarrierShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionWideW4Group128ResidualCarrierTilingData tiling;
    const uint32_t residualK = static_cast<uint32_t>(
        context->GetInputShape(3)->GetOriginShape().GetDim(0));
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_residualK(residualK);
    tiling.set_layout(10U);
    context->SetBlockDim(static_cast<uint32_t>(kN2560 / 64));
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW4Group128ResidualCarrier: "
        "M=16 K=4096 N=2560 groupK=128 residualK=%u "
        "residualTileK=256 packedLayout=N32-panel-major blockDim=40\n",
        residualK);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW4Group128ResidualCarrierL1Resident(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident";
    if (ValidateWideW4Group128ResidualCarrierShapes(context, kOpName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionWideW4Group128ResidualCarrierL1ResidentTilingData tiling;
    const uint32_t residualK = static_cast<uint32_t>(
        context->GetInputShape(3)->GetOriginShape().GetDim(0));
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_residualK(residualK);
    tiling.set_layout(11U);
    context->SetBlockDim(static_cast<uint32_t>(kN2560 / 64));
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "%s: M=16 K=4096 N=2560 groupK=128 residualK=%u "
        "residualATiles=L1-resident packedLayout=N32-panel-major blockDim=40\n",
        kOpName,
        residualK);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW4A16Group128Carrier(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4A16Group128Carrier";
    if (ValidateWideW4A16Group128CarrierShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t m = static_cast<uint32_t>(activation.GetDim(0));
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(0) * 32);
    Qwen35ProjectionWideW4A16Group128CarrierTilingData tiling;
    tiling.set_m(m);
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_layout(12U);
    context->SetBlockDim((n + 63U) / 64U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "%s: M=%u K=%u N=%u groupK=128 packedLayout=N32-panel-major blockDim=%u\n",
        kOpName, m, k, n, (n + 63U) / 64U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW4A16Group128CompactScaleCarrier(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW4A16Group128CompactScaleCarrier";
    if (ValidateWideW4A16Group128CompactScaleCarrierShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t m = static_cast<uint32_t>(activation.GetDim(0));
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(0) * 32);
    Qwen35ProjectionWideW4A16Group128CompactScaleCarrierTilingData tiling;
    tiling.set_m(m);
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_layout(13U);
    context->SetBlockDim((n + 63U) / 64U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "%s: M=%u K=%u N=%u groupK=128 "
        "scaleLayout=N32-single-copy packedLayout=N32-panel-major "
        "blockDim=%u\n",
        kOpName, m, k, n, (n + 63U) / 64U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128Carrier(
    gert::TilingContext *context)
{
    if (ValidateWideW8Group128CarrierShapes(
            context, kM16, "Qwen35ProjectionWideW8Group128Carrier")
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(1) * 2);
    Qwen35ProjectionWideW8Group128CarrierTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_layout(4U);
    context->SetBlockDim(n / 64U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128Carrier: M=16 K=%u N=%u groupK=128 blockDim=%u\n",
        k, n, n / 64U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128CarrierRow0(
    gert::TilingContext *context)
{
    if (ValidateWideW8Group128CarrierShapes(
            context, kM16, "Qwen35ProjectionWideW8Group128CarrierRow0")
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(1) * 2);
    Qwen35ProjectionWideW8Group128CarrierRow0TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_layout(10U);
    context->SetBlockDim(n / 64U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128CarrierRow0: "
        "M=16 K=%u N=%u logicalM=1 groupK=128 blockDim=%u\n",
        k, n, n / 64U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128CarrierN8192L1Resident(
    gert::TilingContext *context)
{
    if (ValidateWideW8N8192L1ResidentShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionWideW8Group128CarrierN8192L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(6U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128CarrierN8192L1Resident: "
        "M=16 K=2560 N=8192 groupK=128 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus
TilingWideW8Group128CarrierN8192PanelPackedL1Resident(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident";
    if (ValidateWideW8N8192L1ResidentShapes(context, kOpName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1ResidentTilingData
        tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(11U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "%s: M=16 K=2560 N=8192 groupK=128 "
        "carrier=[N/32,K/256,256,32] blockDim=1\n",
        kOpName);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128CarrierK2560L1Resident(
    gert::TilingContext *context)
{
    if (ValidateWideW8K2560L1ResidentShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(1) * 2);
    Qwen35ProjectionWideW8Group128CarrierK2560L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(n);
    tiling.set_layout(7U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128CarrierK2560L1Resident: "
        "M=16 K=2560 N=%u groupK=128 blockDim=1\n",
        n);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128CarrierK2560L1MCompletionEvent(
    gert::TilingContext *context)
{
    if (ValidateWideW8K2560L1MCompletionEventShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(1) * 2);
    Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEventTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(n);
    tiling.set_layout(9U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent: "
        "M=16 K=2560 N=%u groupK=128 blockDim=1\n",
        n);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideW8Group128CarrierN2560L1Resident(
    gert::TilingContext *context)
{
    if (ValidateWideW8N2560L1ResidentShapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    Qwen35ProjectionWideW8Group128CarrierN2560L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(k);
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(8U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideW8Group128CarrierN2560L1Resident: "
        "M=16 K=%u N=2560 groupK=128 blockDim=1\n",
        k);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus
TilingWideW8Group128CarrierN2560PanelPackedL1Resident(
    gert::TilingContext *context)
{
    constexpr const char *kOpName =
        "Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident";
    if (ValidateWideW8N2560L1ResidentShapes(context, kOpName)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1ResidentTilingData
        tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(k);
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(12U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "%s: M=16 K=%u N=2560 groupK=128 "
        "carrier=[N/32,K/256,256,32] blockDim=1\n",
        kOpName, k);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingWideM64W8Group128Carrier(
    gert::TilingContext *context)
{
    if (ValidateWideW8Group128CarrierShapes(
            context, kM64, "Qwen35ProjectionWideM64W8Group128Carrier")
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape activation = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape carrier = context->GetInputShape(1)->GetOriginShape();
    const uint32_t k = static_cast<uint32_t>(activation.GetDim(1));
    const uint32_t n = static_cast<uint32_t>(carrier.GetDim(1) * 2);
    Qwen35ProjectionWideM64W8Group128CarrierTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(k);
    tiling.set_n(n);
    tiling.set_layout(5U);
    context->SetBlockDim(n / 64U);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionWideM64W8Group128Carrier: M=64 K=%u N=%u groupK=128 blockDim=%u\n",
        k, n, n / 64U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedW8Group128Carrier(
    gert::TilingContext *context)
{
    if (ValidatePackedW8Group128CarrierShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedW8Group128CarrierTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(3U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedW8Group128Carrier: M=16 K=2560 N=64 groupK=128 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedW8Group128(gert::TilingContext *context)
{
    if (ValidatePackedW8Group128Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedW8Group128TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(2U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedW8Group128: M=16 K=2560 N=64 groupK=128 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPacked(gert::TilingContext *context)
{
    if (ValidateShapes(context, kM16, false) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePacked: M=16 K=2560 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingOutIn(gert::TilingContext *context)
{
    if (ValidateShapes(context, kM16, true) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTileOutInTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(1U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTileOutIn: M=16 K=2560 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64(gert::TilingContext *context)
{
    if (ValidateShapes(context, kM64, false) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64: M=64 K=2560 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedK4096(gert::TilingContext *context)
{
    if (ValidatePackedK4096Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedK4096TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedK4096: M=16 K=4096 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64K4096(gert::TilingContext *context)
{
    if (ValidatePackedM64K4096Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64K4096TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64K4096: M=64 K=4096 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedK9216(gert::TilingContext *context)
{
    if (ValidatePackedK9216Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedK9216TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK9216));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedK9216: M=16 K=9216 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64K9216(gert::TilingContext *context)
{
    if (ValidatePackedM64K9216Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64K9216TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK9216));
    tiling.set_n(static_cast<uint32_t>(kN));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64K9216: M=64 K=9216 N=64 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN32(gert::TilingContext *context)
{
    if (ValidateShapes(context, kM16, false) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN32TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(32U);
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedN32: M=16 K=2560 physicalN=64 logicalN=32 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN32Pair(gert::TilingContext *context)
{
    if (ValidatePackedN32PairShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN32PairTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(64U);
    tiling.set_layout(10U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN32Pair: M=16 K=2560 "
        "two physicalN=64/logicalN=32 outputs blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN32PairPrepared(
    gert::TilingContext *context)
{
    if (ValidatePackedN32PairPreparedShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN32PairPreparedTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(64U);
    tiling.set_layout(11U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN32PairPrepared: M=16 K=2560 "
        "paired N32 projection plus decay/beta epilogue blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN1024(gert::TilingContext *context)
{
    if (ValidatePackedN1024Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN1024TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN1024));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedN1024: M=16 K=2560 N=1024 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64N1024(gert::TilingContext *context)
{
    if (ValidatePackedM64N1024Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64N1024TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN1024));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64N1024: M=64 K=2560 N=1024 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64N32(gert::TilingContext *context)
{
    if (ValidatePackedM64N32Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64N32TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(32U);
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64N32: M=64 K=2560 physicalN=64 logicalN=32 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedK4096N2560(gert::TilingContext *context)
{
    if (ValidatePackedK4096N2560Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedK4096N2560TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedK4096N2560: M=16 K=4096 N=2560 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedK4096N2560L1Resident(
    gert::TilingContext *context)
{
    if (ValidatePackedK4096N2560Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedK4096N2560L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(11U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedK4096N2560L1Resident: "
        "M=16 K=4096 N=2560 activationL1=131072B blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64K4096N2560(gert::TilingContext *context)
{
    if (ValidatePackedM64K4096N2560Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64K4096N2560TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK4096));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64K4096N2560: M=64 K=4096 N=2560 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedK9216N2560(gert::TilingContext *context)
{
    if (ValidatePackedK9216N2560Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedK9216N2560TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK9216));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedK9216N2560: M=16 K=9216 N=2560 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64K9216N2560(gert::TilingContext *context)
{
    if (ValidatePackedM64K9216N2560Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64K9216N2560TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK9216));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64K9216N2560: M=64 K=9216 N=2560 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM128K20480N2560(
    gert::TilingContext *context)
{
    if (ValidatePackedM128K20480N2560Shapes(context)
        != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM128K20480N2560TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM128));
    tiling.set_k(static_cast<uint32_t>(kK20480));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(13U);
    context->SetBlockDim(static_cast<uint32_t>(kN2560 / 64));
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedM128K20480N2560: "
        "M=128 K=20480 N=2560 exactFp32VectorKOrder=1 blockDim=40\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingDFlashNativeCubeM128K20480N2560(
    gert::TilingContext *context)
{
    constexpr const char *kOpType =
        "Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube";
    if (ValidateDFlashNativeCubeK20480N2560Shapes(
            context, kM128, kOpType) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCubeTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM128));
    tiling.set_k(static_cast<uint32_t>(kK20480));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(71U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("%s: M=128 K=20480 N=2560 nativeCubeFp16 layout=71 blockDim=1\n",
           kOpType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingDFlashNativeCubeM16K20480N2560(
    gert::TilingContext *context)
{
    constexpr const char *kOpType =
        "Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube";
    if (ValidateDFlashNativeCubeK20480N2560Shapes(
            context, kM16, kOpType) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCubeTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK20480));
    tiling.set_n(static_cast<uint32_t>(kN2560));
    tiling.set_layout(72U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("%s: M=16 K=20480 N=2560 nativeCubeFp16 layout=72 blockDim=1\n",
           kOpType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN4096(gert::TilingContext *context)
{
    if (ValidatePackedN4096Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN4096TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN4096));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedN4096: M=16 K=2560 N=4096 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingSourceFp16N1024(
    gert::TilingContext *context)
{
    if (ValidateSourceFp16N1024Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionSourceFp16N1024TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN1024));
    tiling.set_layout(20U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionSourceFp16N1024: M=16 K=2560 N=1024 source-NxK blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingSourceFp16N4096(
    gert::TilingContext *context)
{
    if (ValidateSourceFp16N4096Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionSourceFp16N4096TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN4096));
    tiling.set_layout(21U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionSourceFp16N4096: M=16 K=2560 N=4096 source-NxK blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN4096L1Resident(
    gert::TilingContext *context)
{
    if (ValidatePackedN4096L1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN4096L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN4096));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN4096L1Resident: M=16 K=2560 N=4096 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN4096L1ResidentRow0(
    gert::TilingContext *context)
{
    if (ValidatePackedN4096L1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN4096L1ResidentRow0TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN4096));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN4096L1ResidentRow0: "
        "M=16 K=2560 N=4096 logicalM=1 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64N4096(gert::TilingContext *context)
{
    if (ValidatePackedM64N4096Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64N4096TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN4096));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64N4096: M=64 K=2560 N=4096 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN8192(gert::TilingContext *context)
{
    if (ValidatePackedN8192Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN8192TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedN8192: M=16 K=2560 N=8192 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN8192L1Resident(
    gert::TilingContext *context)
{
    if (ValidatePackedN8192L1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN8192L1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN8192L1Resident: M=16 K=2560 N=8192 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN8192PanelPackedL1Resident(
    gert::TilingContext *context)
{
    if (ValidatePackedN8192L1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN8192PanelPackedL1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(1U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN8192PanelPackedL1Resident: "
        "M=16 K=2560 N=8192 layout=panel-packed blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN8192PairL1Resident(
    gert::TilingContext *context)
{
    if (ValidatePackedN8192PairL1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN8192PairL1ResidentTilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN16384));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN8192PairL1Resident: M=16 K=2560 N=2x8192 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN8192L1ResidentRow0(
    gert::TilingContext *context)
{
    if (ValidatePackedN8192L1ResidentShapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN8192L1ResidentRow0TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35ProjectionTilePackedN8192L1ResidentRow0: "
        "M=16 K=2560 N=8192 logicalM=1 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64N8192(gert::TilingContext *context)
{
    if (ValidatePackedM64N8192Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64N8192TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN8192));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64N8192: M=64 K=2560 N=8192 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedN9216(gert::TilingContext *context)
{
    if (ValidatePackedN9216Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedN9216TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM16));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN9216));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedN9216: M=16 K=2560 N=9216 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPackedM64N9216(gert::TilingContext *context)
{
    if (ValidatePackedM64N9216Shapes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    Qwen35ProjectionTilePackedM64N9216TilingData tiling;
    tiling.set_m(static_cast<uint32_t>(kM64));
    tiling.set_k(static_cast<uint32_t>(kK));
    tiling.set_n(static_cast<uint32_t>(kN9216));
    tiling.set_layout(0U);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf("Qwen35ProjectionTilePackedM64N9216: M=64 K=2560 N=9216 blockDim=1\n");
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShapeWideW4A16Carrier(
    gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    const gert::Shape *carrier = context->GetInputShape(1);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, carrier->GetDim(0) * 32);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeWideW8Carrier(
    gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    const gert::Shape *carrier = context->GetInputShape(1);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, carrier->GetDim(1) * 2);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeWideW8CarrierRow0(
    gert::InferShapeContext *context)
{
    const gert::Shape *carrier = context->GetInputShape(1);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, 1);
    output->SetDim(1, carrier->GetDim(1) * 2);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN32(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, 32);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN32Pair(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    for (int outputIndex = 0; outputIndex < 2; ++outputIndex) {
        gert::Shape *output = context->GetOutputShape(outputIndex);
        output->SetDimNum(2);
        output->SetDim(0, activation->GetDim(0));
        output->SetDim(1, 32);
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypePair(gert::InferDataTypeContext *context)
{
    const ge::DataType activationType = context->GetInputDataType(0);
    context->SetOutputDataType(0, activationType);
    context->SetOutputDataType(1, activationType);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN1024(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN1024);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN2560(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN2560);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN4096(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN4096);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeRow0N4096(
    gert::InferShapeContext *context)
{
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, 1);
    output->SetDim(1, kN4096);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN8192(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN8192);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN16384(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN16384);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeRow0N8192(
    gert::InferShapeContext *context)
{
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, 1);
    output->SetDim(1, kN8192);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeN9216(gert::InferShapeContext *context)
{
    const gert::Shape *activation = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, activation->GetDim(0));
    output->SetDim(1, kN9216);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35ProjectionWideW4A16Group128Carrier : public OpDef {
public:
    explicit Qwen35ProjectionWideW4A16Group128Carrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW4A16Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW4A16Group128Carrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW4A16Group128CompactScaleCarrier : public OpDef {
public:
    explicit Qwen35ProjectionWideW4A16Group128CompactScaleCarrier(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_compact").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW4A16Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW4A16Group128CompactScaleCarrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW4Group32ResidualCarrier : public OpDef {
public:
    explicit Qwen35ProjectionWideW4Group32ResidualCarrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("selected_indices_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("residual_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW4Group32ResidualCarrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW4Group128ResidualCarrier : public OpDef {
public:
    explicit Qwen35ProjectionWideW4Group128ResidualCarrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("selected_indices_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("residual_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW4Group128ResidualCarrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident : public OpDef {
public:
    explicit Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("selected_indices_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("residual_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW4Group128ResidualCarrierL1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128Carrier : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128Carrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingWideW8Group128Carrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierRow0 : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128CarrierRow0(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8CarrierRow0);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW8Group128CarrierRow0);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierN8192L1Resident
    : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128CarrierN8192L1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW8Group128CarrierN8192L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident
    : public OpDef {
public:
    explicit
    Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::
                TilingWideW8Group128CarrierN8192PanelPackedL1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierK2560L1Resident
    : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128CarrierK2560L1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW8Group128CarrierK2560L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent
    : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW8Group128CarrierK2560L1MCompletionEvent);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierN2560L1Resident
    : public OpDef {
public:
    explicit Qwen35ProjectionWideW8Group128CarrierN2560L1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingWideW8Group128CarrierN2560L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident
    : public OpDef {
public:
    explicit
    Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::
                TilingWideW8Group128CarrierN2560PanelPackedL1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionWideM64W8Group128Carrier : public OpDef {
public:
    explicit Qwen35ProjectionWideM64W8Group128Carrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeWideW8Carrier);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingWideM64W8Group128Carrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedW8Group128Carrier : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedW8Group128Carrier(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedW8Group128Carrier);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedW8Group128 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedW8Group128(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_quant").ParamType(REQUIRED)
            .DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        this->Input("scale_template").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedW8Group128);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePacked : public OpDef {
public:
    explicit Qwen35ProjectionTilePacked(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPacked);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTileOutIn : public OpDef {
public:
    explicit Qwen35ProjectionTileOutIn(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_out_in").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingOutIn);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedK4096 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedK4096(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedK4096);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64K4096 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64K4096(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64K4096);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedK9216 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedK9216(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedK9216);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64K9216 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64K9216(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64K9216);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN32 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN32(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN32);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN32);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN32Pair : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN32Pair(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight_a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight_b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output_a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output_b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN32Pair);
        this->SetInferDataType(ge::InferDataTypePair);
        this->AICore().SetTiling(optiling::TilingPackedN32Pair);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN32PairPrepared : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN32PairPrepared(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight_a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight_b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("a_log_carrier").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("dt_bias").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("decay").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("beta").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN32Pair);
        this->SetInferDataType(ge::InferDataTypePair);
        this->AICore().SetTiling(
            optiling::TilingPackedN32PairPrepared);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN1024 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN1024(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN1024);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN1024);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64N1024 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64N1024(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN1024);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64N1024);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64N32 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64N32(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("physical_weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN32);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64N32);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedK4096N2560 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedK4096N2560(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedK4096N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedK4096N2560L1Resident : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedK4096N2560L1Resident(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedK4096N2560L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64K4096N2560 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64K4096N2560(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64K4096N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedK9216N2560 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedK9216N2560(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedK9216N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64K9216N2560 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64K9216N2560(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64K9216N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM128K20480N2560 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM128K20480N2560(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedM128K20480N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube
    : public OpDef {
public:
    explicit Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube(
        const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingDFlashNativeCubeM128K20480N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube
    : public OpDef {
public:
    explicit Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube(
        const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN2560);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingDFlashNativeCubeM16K20480N2560);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN4096 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN4096(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN4096);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN4096);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionSourceFp16N1024 : public OpDef {
public:
    explicit Qwen35ProjectionSourceFp16N1024(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN1024);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingSourceFp16N1024);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionSourceFp16N4096 : public OpDef {
public:
    explicit Qwen35ProjectionSourceFp16N4096(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN4096);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingSourceFp16N4096);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN4096L1Resident : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN4096L1Resident(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN4096);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN4096L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN4096L1ResidentRow0 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN4096L1ResidentRow0(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeRow0N4096);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedN4096L1ResidentRow0);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64N4096 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64N4096(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN4096);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64N4096);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN8192 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN8192(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN8192);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN8192);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN8192L1Resident : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN8192L1Resident(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN8192);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN8192L1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN8192PanelPackedL1Resident : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN8192PanelPackedL1Resident(
        const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN8192);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedN8192PanelPackedL1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN8192PairL1Resident : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN8192PairL1Resident(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_a").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight_b").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN16384);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedN8192PairL1Resident);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN8192L1ResidentRow0 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN8192L1ResidentRow0(const char *name)
        : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeRow0N8192);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(
            optiling::TilingPackedN8192L1ResidentRow0);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64N8192 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64N8192(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN8192);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64N8192);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedN9216 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedN9216(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN9216);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedN9216);
        this->AICore().AddConfig("kirin9030");
    }
};

class Qwen35ProjectionTilePackedM64N9216 : public OpDef {
public:
    explicit Qwen35ProjectionTilePackedM64N9216(const char *name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeN9216);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingPackedM64N9216);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35ProjectionWideW4Group32ResidualCarrier);
OP_ADD(Qwen35ProjectionWideW4Group128ResidualCarrier);
OP_ADD(Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident);
OP_ADD(Qwen35ProjectionWideW4A16Group128Carrier);
OP_ADD(Qwen35ProjectionWideW4A16Group128CompactScaleCarrier);
OP_ADD(Qwen35ProjectionWideW8Group128Carrier);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierRow0);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierN8192L1Resident);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierK2560L1Resident);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierN2560L1Resident);
OP_ADD(Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident);
OP_ADD(Qwen35ProjectionWideM64W8Group128Carrier);
OP_ADD(Qwen35ProjectionTilePackedW8Group128Carrier);
OP_ADD(Qwen35ProjectionTilePackedW8Group128);
OP_ADD(Qwen35ProjectionTilePacked);
OP_ADD(Qwen35ProjectionTileOutIn);
OP_ADD(Qwen35ProjectionTilePackedM64);
OP_ADD(Qwen35ProjectionTilePackedK4096);
OP_ADD(Qwen35ProjectionTilePackedM64K4096);
OP_ADD(Qwen35ProjectionTilePackedK9216);
OP_ADD(Qwen35ProjectionTilePackedM64K9216);
OP_ADD(Qwen35ProjectionTilePackedN32);
OP_ADD(Qwen35ProjectionTilePackedN32Pair);
OP_ADD(Qwen35ProjectionTilePackedN32PairPrepared);
OP_ADD(Qwen35ProjectionTilePackedN1024);
OP_ADD(Qwen35ProjectionSourceFp16N1024);
OP_ADD(Qwen35ProjectionTilePackedM64N1024);
OP_ADD(Qwen35ProjectionTilePackedM64N32);
OP_ADD(Qwen35ProjectionTilePackedK4096N2560);
OP_ADD(Qwen35ProjectionTilePackedK4096N2560L1Resident);
OP_ADD(Qwen35ProjectionTilePackedM64K4096N2560);
OP_ADD(Qwen35ProjectionTilePackedK9216N2560);
OP_ADD(Qwen35ProjectionTilePackedM64K9216N2560);
OP_ADD(Qwen35ProjectionTilePackedM128K20480N2560);
OP_ADD(Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube);
OP_ADD(Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube);
OP_ADD(Qwen35ProjectionTilePackedN4096);
OP_ADD(Qwen35ProjectionSourceFp16N4096);
OP_ADD(Qwen35ProjectionTilePackedN4096L1Resident);
OP_ADD(Qwen35ProjectionTilePackedN4096L1ResidentRow0);
OP_ADD(Qwen35ProjectionTilePackedM64N4096);
OP_ADD(Qwen35ProjectionTilePackedN8192);
OP_ADD(Qwen35ProjectionTilePackedN8192L1Resident);
OP_ADD(Qwen35ProjectionTilePackedN8192PanelPackedL1Resident);
OP_ADD(Qwen35ProjectionTilePackedN8192PairL1Resident);
OP_ADD(Qwen35ProjectionTilePackedN8192L1ResidentRow0);
OP_ADD(Qwen35ProjectionTilePackedM64N8192);
OP_ADD(Qwen35ProjectionTilePackedN9216);
OP_ADD(Qwen35ProjectionTilePackedM64N9216);
}  // namespace ops
