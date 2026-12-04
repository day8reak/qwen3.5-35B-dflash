#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kRowTileM = 16;
constexpr uint16_t kTileN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kAccumulatorRows = 8;
constexpr uint16_t kFp32VectorLanes = 64;
constexpr uint16_t kScaleTemplateElements = 4 * kPanelN;
constexpr uint16_t kCompactScaleElements = kPanelN;
constexpr uint16_t kPackedPanelBytes = kPanelN / 2;

constexpr uint32_t kQuantBytes = kTileK * kPackedPanelBytes;
constexpr uint32_t kDequantHalfElements = kTileK * kPanelN;
// DIST_UNPACK_B16 reads one N64 register.  The final N32 row therefore needs
// one harmless padded half-row so no vector load can cross the owned UB range.
constexpr uint32_t kDequantPaddedHalfElements =
    kDequantHalfElements + kPanelN;
constexpr uint32_t kScaleHalfElements =
    kGroupsPerSplit * kScaleTemplateElements;
constexpr uint32_t kCompactScaleHalfElements =
    kGroupsPerSplit * kCompactScaleElements;
constexpr uint32_t kActivationHalfElements = kRowTileM * kTileK;
constexpr uint32_t kActivationFloatElements = kRowTileM * kTileK;
// Each logical N32 accumulator row owns one physical N64 FP32 register.  Only
// the first 32 lanes participate; padding makes every full-register load safe.
constexpr uint32_t kAccumulatorFloatElements =
    kRowTileM * kFp32VectorLanes;
constexpr uint32_t kResultHalfElements = kRowTileM * kPanelN;

constexpr uint32_t kQuantOffset = 0;
constexpr uint32_t kDequantOffset = kQuantOffset + kQuantBytes;
constexpr uint32_t kCompactScaleOffset =
    kDequantOffset + kDequantPaddedHalfElements * sizeof(half);
constexpr uint32_t kScaleOffset =
    kCompactScaleOffset + kCompactScaleHalfElements * sizeof(half);
constexpr uint32_t kActivationHalfOffset =
    kScaleOffset + kScaleHalfElements * sizeof(half);
constexpr uint32_t kActivationFloatOffset =
    kActivationHalfOffset + kActivationHalfElements * sizeof(half);
constexpr uint32_t kAccumulatorOffset =
    kActivationFloatOffset + kActivationFloatElements * sizeof(float);
constexpr uint32_t kResultOffset =
    kAccumulatorOffset + kAccumulatorFloatElements * sizeof(float);
constexpr uint32_t kUbBytes =
    kResultOffset + kResultHalfElements * sizeof(half);

constexpr MicroAPI::CastTrait kW4Part0 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part1 = {
    MicroAPI::RegLayout::ONE,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part2 = {
    MicroAPI::RegLayout::TWO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part3 = {
    MicroAPI::RegLayout::THREE,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kF16ToF32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kF32ToF16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

static_assert(kGroupsPerSplit == 2,
              "one K256 split must contain two K128 groups");
static_assert(kScaleTemplateElements == 128,
              "one N32 scale template must fill one FP16 register");
static_assert(kCompactScaleElements == 32,
              "compact ABI must store one N32 scale vector");
static_assert(kPanelN * 2 == kFp32VectorLanes,
              "one N32 panel must occupy half one FP32 register");
static_assert(kRowTileM == 2 * kAccumulatorRows,
              "the register schedule must cover both eight-row groups");
static_assert(kUbBytes == 50880 && kUbBytes <= 112 * 1024,
              "compact-scale W4A16 scratch must fit DAV-L311 usable UB");

__aicore__ inline void ExpandCompactScaleTemplates(
    __ubuf__ half *scaleTemplates,
    __ubuf__ half *compactScales)
{
    // One compact N32 vector is exactly 64 bytes, or two 32-byte UB copy
    // blocks.  Byte-copy it into the four register quadrants consumed by the
    // rollback dequantization loop; no arithmetic or cast is introduced.
    constexpr uint64_t kCopyOneN32 =
        (static_cast<uint64_t>(2) << 16)
        + (static_cast<uint64_t>(1) << 4);
    for (uint16_t group = 0; group < kGroupsPerSplit; ++group) {
        for (uint16_t repeat = 0; repeat < 4; ++repeat) {
            copy_ubuf_to_ubuf(
                reinterpret_cast<__ubuf__ void *>(
                    scaleTemplates
                        + group * kScaleTemplateElements
                        + repeat * kCompactScaleElements),
                reinterpret_cast<__ubuf__ void *>(
                    compactScales + group * kCompactScaleElements),
                kCopyOneN32);
        }
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void DequantizeGroup128(
    __ubuf__ half *dequant,
    __ubuf__ int8_t *packed,
    __ubuf__ half *scaleTemplates)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg inputMask =
            MicroAPI::CreateMask<int8_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg outputMask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        for (uint16_t group = 0; group < kGroupsPerSplit; ++group) {
            MicroAPI::RegTensor<half> scale;
            MicroAPI::DataCopy<half>(
                scale, scaleTemplates + group * kScaleTemplateElements);
            for (uint16_t vector = 0; vector < 8; ++vector) {
                const uint32_t inputOffset =
                    group * kGroupK * kPackedPanelBytes + vector * 256;
                const uint32_t outputOffset =
                    group * kGroupK * kPanelN + vector * 512;
                MicroAPI::RegTensor<int8_t> input;
                MicroAPI::RegTensor<half> value0;
                MicroAPI::RegTensor<half> value1;
                MicroAPI::RegTensor<half> value2;
                MicroAPI::RegTensor<half> value3;
                MicroAPI::DataCopy<int8_t>(input, packed + inputOffset);
                MicroAPI::Cast<half, int4x2_t, kW4Part0>(
                    value0,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part1>(
                    value1,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part2>(
                    value2,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part3>(
                    value3,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Mul(value0, value0, scale, outputMask);
                MicroAPI::Mul(value1, value1, scale, outputMask);
                MicroAPI::Mul(value2, value2, scale, outputMask);
                MicroAPI::Mul(value3, value3, scale, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset, value0, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 128, value1, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 256, value2, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 384, value3, outputMask);
            }
        }
    }
}

__aicore__ inline void InitializeAccumulator(
    __ubuf__ float *accumulator)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> zero;
        MicroAPI::Duplicate(zero, 0.0f, mask);
        for (uint16_t row = 0; row < kRowTileM; ++row) {
            MicroAPI::DataCopy(
                accumulator + row * kFp32VectorLanes, zero, mask);
        }
    }
}

__aicore__ inline void ConvertActivationToFloat(
    __ubuf__ float *activationFloat,
    __ubuf__ half *activationHalf)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t vector = 0;
             vector < kActivationFloatElements / kFp32VectorLanes;
             ++vector) {
            MicroAPI::RegTensor<half> packed;
            MicroAPI::RegTensor<float> value;
            const uint32_t offset = vector * kFp32VectorLanes;
            MicroAPI::DataCopy<
                half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    packed, activationHalf + offset);
            MicroAPI::Cast<float, half, kF16ToF32>(
                value, packed, mask);
            MicroAPI::DataCopy(activationFloat + offset, value, mask);
        }
    }
}

template <uint16_t RowBase>
__aicore__ inline void AccumulateEightRows(
    __ubuf__ float *accumulator,
    __ubuf__ float *activationFloat,
    __ubuf__ half *dequant)
{
    static_assert(RowBase == 0 || RowBase == kAccumulatorRows,
                  "only lower or upper eight-row groups are valid");
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL32>();
        MicroAPI::RegTensor<float> acc0;
        MicroAPI::RegTensor<float> acc1;
        MicroAPI::RegTensor<float> acc2;
        MicroAPI::RegTensor<float> acc3;
        MicroAPI::RegTensor<float> acc4;
        MicroAPI::RegTensor<float> acc5;
        MicroAPI::RegTensor<float> acc6;
        MicroAPI::RegTensor<float> acc7;
        MicroAPI::DataCopy(
            acc0, accumulator + (RowBase + 0) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc1, accumulator + (RowBase + 1) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc2, accumulator + (RowBase + 2) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc3, accumulator + (RowBase + 3) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc4, accumulator + (RowBase + 4) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc5, accumulator + (RowBase + 5) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc6, accumulator + (RowBase + 6) * kFp32VectorLanes);
        MicroAPI::DataCopy(
            acc7, accumulator + (RowBase + 7) * kFp32VectorLanes);

        // Preserve the exact increasing-K dependency chain.  The dequantized
        // N32 row is read through a physical N64 register, but mask VL32 makes
        // the padded upper half non-semantic.
        for (uint16_t k = 0; k < kTileK; ++k) {
            MicroAPI::RegTensor<half> packedWeight;
            MicroAPI::RegTensor<float> weightFloat;
            MicroAPI::RegTensor<float> factor;
            MicroAPI::RegTensor<float> product;
            MicroAPI::DataCopy<
                half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    packedWeight, dequant + k * kPanelN);
            MicroAPI::Cast<float, half, kF16ToF32>(
                weightFloat, packedWeight, mask);

#define ACCUMULATE_ROW(ACC, ROW)                                      \
            MicroAPI::DataCopy<                                       \
                float, MicroAPI::LoadDist::DIST_BRC_B32>(             \
                    factor,                                           \
                    activationFloat + (RowBase + ROW) * kTileK + k);  \
            MicroAPI::Mul(product, weightFloat, factor, mask);        \
            MicroAPI::Add(ACC, ACC, product, mask)

            ACCUMULATE_ROW(acc0, 0);
            ACCUMULATE_ROW(acc1, 1);
            ACCUMULATE_ROW(acc2, 2);
            ACCUMULATE_ROW(acc3, 3);
            ACCUMULATE_ROW(acc4, 4);
            ACCUMULATE_ROW(acc5, 5);
            ACCUMULATE_ROW(acc6, 6);
            ACCUMULATE_ROW(acc7, 7);
#undef ACCUMULATE_ROW
        }

        MicroAPI::DataCopy(
            accumulator + (RowBase + 0) * kFp32VectorLanes, acc0, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 1) * kFp32VectorLanes, acc1, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 2) * kFp32VectorLanes, acc2, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 3) * kFp32VectorLanes, acc3, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 4) * kFp32VectorLanes, acc4, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 5) * kFp32VectorLanes, acc5, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 6) * kFp32VectorLanes, acc6, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 7) * kFp32VectorLanes, acc7, mask);
    }
}

__aicore__ inline void StageAndAccumulateSplit(
    __gm__ half *activation,
    __gm__ int8_t *packedWeight,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *compactScales,
    __ubuf__ half *scales,
    __ubuf__ half *activationHalf,
    __ubuf__ float *activationFloat,
    __ubuf__ float *accumulator,
    uint32_t k,
    uint32_t panelIndex,
    uint32_t rowBase,
    uint32_t split)
{
    const uint32_t activationOffset =
        rowBase * k + split * kTileK;
    const uint32_t packedOffset =
        (panelIndex * k + split * kTileK) * kPackedPanelBytes;
    const uint32_t scaleOffset =
        (panelIndex * (k / kGroupK) + split * kGroupsPerSplit)
        * kCompactScaleElements;
    copy_gm_to_ubuf_align_v2(
        activationHalf, activation + activationOffset,
        static_cast<uint8_t>(0),
        kRowTileM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(k * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    copy_gm_to_ubuf_align_v2(
        quant, packedWeight + packedOffset, static_cast<uint8_t>(0),
        1, kQuantBytes,
        0, 0, false,
        static_cast<uint64_t>(kQuantBytes),
        static_cast<uint32_t>(kQuantBytes));
    copy_gm_to_ubuf_align_v2(
        compactScales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kCompactScaleHalfElements * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kCompactScaleHalfElements * sizeof(half)),
        static_cast<uint32_t>(kCompactScaleHalfElements * sizeof(half)));
    pipe_barrier(PIPE_ALL);

    ExpandCompactScaleTemplates(scales, compactScales);
    DequantizeGroup128(dequant, quant, scales);
    ConvertActivationToFloat(activationFloat, activationHalf);
    AccumulateEightRows<0>(accumulator, activationFloat, dequant);
    AccumulateEightRows<kAccumulatorRows>(
        accumulator, activationFloat, dequant);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void CastAndStorePanel(
    __gm__ half *output,
    __ubuf__ float *accumulator,
    __ubuf__ half *result,
    uint32_t n,
    uint32_t panelIndex,
    uint32_t rowBase)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL32>();
        for (uint16_t row = 0; row < kRowTileM; ++row) {
            MicroAPI::RegTensor<float> value;
            MicroAPI::RegTensor<half> packed;
            MicroAPI::DataCopy(
                value, accumulator + row * kFp32VectorLanes);
            MicroAPI::Cast<half, float, kF32ToF16>(
                packed, value, mask);
            MicroAPI::DataCopy<
                half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    result + row * kPanelN, packed, mask);
        }
    }
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(
            output + rowBase * n + panelIndex * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kRowTileM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(n * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// User-approved compact-scale successor to the exact FP32-vector rollback.
// The external scale input stores one N32 FP16 vector per K128 group.  Each
// K256 split byte-copies its two compact vectors into the same four UB
// quadrants consumed by the rollback dequantization loop, then preserves the
// explicit increasing-K FP32 dependency chain and one final RNE FP16 cast.
// M64 remains four serialized M16 row tiles.  This schedule carries no
// latency, full-model-load, memory, or end-to-end speed claim.
extern "C" __global__ __aicore__ void
qwen35_projection_wide_w4_a16_group128_compact_scale_carrier(
    GM_ADDR activation,
    GM_ADDR weightQuantCarrier,
    GM_ADDR scaleTemplate,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    const uint32_t m = tilingData.m;
    const uint32_t k = tilingData.k;
    const uint32_t n = tilingData.n;
    const uint32_t tile = AscendC::GetBlockIdx();
    if ((m != 16U && m != 64U)
        || k == 0U || k % kTileK != 0U
        || n == 0U || n % kPanelN != 0U
        || tilingData.layout != 13U
        || tile * kTileN >= n) {
        return;
    }

    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ int8_t *packedWeightGm =
        reinterpret_cast<__gm__ int8_t *>(weightQuantCarrier);
    __gm__ half *scaleTemplateGm =
        reinterpret_cast<__gm__ half *>(scaleTemplate);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ int8_t *quant =
        reinterpret_cast<__ubuf__ int8_t *>(ub + kQuantOffset);
    __ubuf__ half *dequant =
        reinterpret_cast<__ubuf__ half *>(ub + kDequantOffset);
    __ubuf__ half *compactScales =
        reinterpret_cast<__ubuf__ half *>(ub + kCompactScaleOffset);
    __ubuf__ half *scales =
        reinterpret_cast<__ubuf__ half *>(ub + kScaleOffset);
    __ubuf__ half *activationHalf =
        reinterpret_cast<__ubuf__ half *>(ub + kActivationHalfOffset);
    __ubuf__ float *activationFloat =
        reinterpret_cast<__ubuf__ float *>(ub + kActivationFloatOffset);
    __ubuf__ float *accumulator =
        reinterpret_cast<__ubuf__ float *>(ub + kAccumulatorOffset);
    __ubuf__ half *result =
        reinterpret_cast<__ubuf__ half *>(ub + kResultOffset);

    const uint32_t remainingN = n - tile * kTileN;
    const uint32_t panelCount = remainingN >= kTileN ? 2U : 1U;
    const uint32_t splitCount = k / kTileK;
    for (uint32_t panel = 0; panel < panelCount; ++panel) {
        const uint32_t panelIndex = tile * 2U + panel;
        for (uint32_t rowBase = 0; rowBase < m; rowBase += kRowTileM) {
            InitializeAccumulator(accumulator);
            pipe_barrier(PIPE_ALL);
            for (uint32_t split = 0; split < splitCount; ++split) {
                StageAndAccumulateSplit(
                    activationGm, packedWeightGm, scaleTemplateGm,
                    quant, dequant, compactScales, scales,
                    activationHalf, activationFloat, accumulator,
                    k, panelIndex, rowBase, split);
            }
            CastAndStorePanel(
                outputGm, accumulator, result,
                n, panelIndex, rowBase);
        }
    }
    pipe_barrier(PIPE_ALL);
}
