#ifndef QWEN35_PROJECTION_WIDE_W8_N8192_L1_RESIDENT_IMPL_H
#define QWEN35_PROJECTION_WIDE_W8_N8192_L1_RESIDENT_IMPL_H

#include "kernel_operator.h"

using namespace AscendC;

#ifndef QWEN35_WIDE_W8_N8192_KERNEL
#define QWEN35_WIDE_W8_N8192_KERNEL \
    qwen35_projection_wide_w8_group128_carrier_n8192_l1_resident
#endif

#ifndef QWEN35_WIDE_W8_N8192_PANEL_PACKED
#define QWEN35_WIDE_W8_N8192_PANEL_PACKED 0
#endif

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kN = 8192;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kGroupsPerRow = kK / kGroupK;
constexpr uint16_t kCubeBlock = 16;

// The scale carrier repeats the 32 per-output scales four times so that one
// FP16 vector register restores four adjacent K rows without changing the
// approved per-output-channel group-128 W8 arithmetic.
constexpr uint32_t kScaleTemplateElements = 4 * kPanelN;
constexpr uint32_t kQuantBytes = kTileK * kPanelN * sizeof(int8_t);
constexpr uint32_t kDequantBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kScaleBytes =
    kGroupsPerSplit * kScaleTemplateElements * sizeof(half);
constexpr uint32_t kCompactABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kUbQuantOffset = 0;
constexpr uint32_t kUbDequantOffset = kUbQuantOffset + kQuantBytes;
constexpr uint32_t kUbScaleOffset = kUbDequantOffset + kDequantBytes;
constexpr uint32_t kUbCompactAOffset = kUbScaleOffset + kScaleBytes;
constexpr uint32_t kUbBytes = kUbCompactAOffset + kCompactABytes;

constexpr uint32_t kActivationL1Elements = kM * kK;
constexpr uint32_t kL1BOffset = kActivationL1Elements;
constexpr uint32_t kL1Bytes =
    (kActivationL1Elements + kTileK * kPanelN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPanelN * sizeof(float);

constexpr MicroAPI::CastTrait kS8ToF16Even = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kS8ToF16Odd = {
    MicroAPI::RegLayout::ONE,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};

static_assert(kSplitCount == 10,
              "K2560 must retain the qualified ten-K256 split order");
static_assert(kPanelCount == 256,
              "N8192 must contain 256 independent N32 panels");
static_assert(kGroupsPerSplit == 2 && kGroupsPerRow == 20,
              "the W8 carrier is fixed to group-128 scales");
static_assert(kScaleTemplateElements == 128,
              "one scale template must fill one FP16 vector register");
static_assert(kUbBytes == 33280 && kUbBytes <= 120 * 1024,
              "W8 dequant and compact-activation scratch must fit usable UB");
static_assert(kActivationL1Elements * sizeof(half) == 81920,
              "the immutable activation occupies exactly 80 KiB of L1");
static_assert(kL1Bytes == 98304 && kL1Bytes <= 512 * 1024,
              "resident activation and one dequantized panel must fit L1");
static_assert(kL0ABytes == 8192 && kL0ABytes <= 32 * 1024,
              "L0A tile footprint must fit DAV-L311");
static_assert(kL0BBytes == 16384 && kL0BBytes <= 32 * 1024,
              "L0B tile footprint must fit DAV-L311");
static_assert(kL0CBytes == 2048 && kL0CBytes <= 64 * 1024,
              "L0C FP32 accumulation footprint must fit DAV-L311");

__aicore__ inline void StageActivationToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source)
{
    for (uint32_t columnBlock = 0;
         columnBlock < kTileK / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * kM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kM, 1,
            static_cast<uint16_t>((kTileK / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void PrestageActivation(
    __gm__ half *activation,
    __ubuf__ half *compactA,
    __cbuf__ half *activationL1)
{
    for (uint32_t split = 0; split < kSplitCount; ++split) {
        const uint32_t aOffset = split * kTileK;
        copy_gm_to_ubuf_align_v2(
            compactA, activation + aOffset, static_cast<uint8_t>(0),
            kM, static_cast<uint32_t>(kTileK * sizeof(half)),
            0, 0, false,
            static_cast<uint64_t>(kK * sizeof(half)),
            static_cast<uint32_t>(kTileK * sizeof(half)));
        pipe_barrier(PIPE_ALL);
        StageActivationToNzL1(
            activationL1 + split * kM * kTileK, compactA);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void StageWeightToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source)
{
    for (uint32_t columnBlock = 0;
         columnBlock < kPanelN / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * kTileK * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kTileK, 1,
            static_cast<uint16_t>((kPanelN / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void DequantizeGroup128(
    __ubuf__ half *dequant,
    __ubuf__ int8_t *quant,
    __ubuf__ half *scaleTemplates)
{
    __VEC_SCOPE__
    {
        for (uint16_t group = 0; group < kGroupsPerSplit; ++group) {
            MicroAPI::RegTensor<half> scale;
            MicroAPI::DataCopy<half>(
                scale, scaleTemplates + group * kScaleTemplateElements);
            constexpr uint16_t kVectorsPerGroup = kGroupK / 8;
            for (uint16_t vector = 0; vector < kVectorsPerGroup; ++vector) {
                constexpr uint32_t kInputValues = 256;
                constexpr uint32_t kOutputValues = 128;
                const uint32_t offset =
                    group * kGroupK * kPanelN + vector * kInputValues;
                uint32_t remaining = kInputValues;
                MicroAPI::MaskReg inputMask =
                    MicroAPI::UpdateMask<int8_t>(remaining);
                MicroAPI::MaskReg lowMask;
                MicroAPI::MaskReg highMask;
                MicroAPI::RegTensor<int8_t> input;
                MicroAPI::RegTensor<half> even;
                MicroAPI::RegTensor<half> odd;
                MicroAPI::RegTensor<half> restored0;
                MicroAPI::RegTensor<half> restored1;
                MicroAPI::DataCopy(input, quant + offset);
                MicroAPI::Cast<half, int8_t, kS8ToF16Even>(
                    even, input, inputMask);
                MicroAPI::Cast<half, int8_t, kS8ToF16Odd>(
                    odd, input, inputMask);
                MicroAPI::Interleave(restored0, restored1, even, odd);
                MicroAPI::MaskUnPack<MicroAPI::HighLowPart::LOWEST>(
                    lowMask, inputMask);
                MicroAPI::MaskUnPack<MicroAPI::HighLowPart::HIGHEST>(
                    highMask, inputMask);
                MicroAPI::Mul(restored0, restored0, scale, lowMask);
                MicroAPI::Mul(restored1, restored1, scale, highMask);
                MicroAPI::DataCopy<half>(
                    dequant + offset, restored0, lowMask);
                MicroAPI::DataCopy<half>(
                    dequant + offset + kOutputValues, restored1, highMask);
            }
        }
    }
}

__aicore__ inline void LoadDequantAndMad(
    __gm__ int8_t *weightQuant,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales,
    __cbuf__ half *activationL1,
    __cbuf__ half *l1B,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
#if QWEN35_WIDE_W8_N8192_PANEL_PACKED
    // Exact offline carrier permutation:
    // [K,N] -> [N/32,K/256,256,32].  Each K256xN32 panel is one
    // contiguous 8 KiB MTE2 transfer instead of 256 independent 32 B
    // strided segments.  Element values and per-output group scales are
    // unchanged.
    const uint32_t bOffset =
        (panel * kSplitCount + split) * kTileK * kPanelN;
#else
    const uint32_t bOffset =
        split * kTileK * kN + panel * kPanelN;
#endif
    const uint32_t scaleOffset =
        (panel * kGroupsPerRow + split * kGroupsPerSplit)
        * kScaleTemplateElements;
#if QWEN35_WIDE_W8_N8192_PANEL_PACKED
    copy_gm_to_ubuf_align_v2(
        quant, weightQuant + bOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kQuantBytes),
        0, 0, false,
        static_cast<uint64_t>(kQuantBytes),
        static_cast<uint32_t>(kQuantBytes));
#else
    copy_gm_to_ubuf_align_v2(
        quant, weightQuant + bOffset, static_cast<uint8_t>(0),
        kTileK, static_cast<uint32_t>(kPanelN * sizeof(int8_t)),
        0, 0, false,
        static_cast<uint64_t>(kN * sizeof(int8_t)),
        static_cast<uint32_t>(kPanelN * sizeof(int8_t)));
#endif
    copy_gm_to_ubuf_align_v2(
        scales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kScaleBytes),
        0, 0, false,
        static_cast<uint64_t>(kScaleBytes),
        static_cast<uint32_t>(kScaleBytes));
    pipe_barrier(PIPE_ALL);

    DequantizeGroup128(dequant, quant, scales);
    pipe_barrier(PIPE_ALL);
    StageWeightToNzL1(l1B, dequant);
    pipe_barrier(PIPE_ALL);

    __cbuf__ half *l1A = activationL1 + split * kM * kTileK;
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kM / kCubeBlock),
        static_cast<uint16_t>(kM / kCubeBlock), false);
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<uint8_t>(kPanelN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kPanelN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kPanelN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *result,
    uint32_t panel)
{
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Exact-schedule W8 candidate for one-token M16/K2560/N8192 decode. The
// approved carrier, FP16 dequantization, ten ordered K256 MADs, FP32 L0C
// accumulation, and FP16 output are unchanged. Only execution ownership and
// activation movement change: one logical block traverses all 256 N32 panels
// after staging the immutable activation into L1 once.
extern "C" __global__ __aicore__
void QWEN35_WIDE_W8_N8192_KERNEL(
    GM_ADDR activation,
    GM_ADDR weightQuantCarrier,
    GM_ADDR scaleTemplate,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ int8_t *weightQuantGm =
        reinterpret_cast<__gm__ int8_t *>(weightQuantCarrier);
    __gm__ half *scaleTemplateGm =
        reinterpret_cast<__gm__ half *>(scaleTemplate);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ int8_t *quant =
        reinterpret_cast<__ubuf__ int8_t *>(ub + kUbQuantOffset);
    __ubuf__ half *dequant =
        reinterpret_cast<__ubuf__ half *>(ub + kUbDequantOffset);
    __ubuf__ half *scales =
        reinterpret_cast<__ubuf__ half *>(ub + kUbScaleOffset);
    __ubuf__ half *compactA =
        reinterpret_cast<__ubuf__ half *>(ub + kUbCompactAOffset);
    __cbuf__ half *activationL1 = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = activationL1 + kL1BOffset;

    PrestageActivation(activationGm, compactA, activationL1);
    for (uint32_t panel = 0; panel < kPanelCount; ++panel) {
        LoadDequantAndMad(
            weightQuantGm, scaleTemplateGm, quant, dequant, scales,
            activationL1, l1B, panel, 0, true);
        for (uint32_t split = 1; split < kSplitCount; ++split) {
            LoadDequantAndMad(
                weightQuantGm, scaleTemplateGm, quant, dequant, scales,
                activationL1, l1B, panel, split, false);
        }
        StorePanel(outputGm, compactA, panel);
    }
    pipe_barrier(PIPE_ALL);
}

#endif  // QWEN35_PROJECTION_WIDE_W8_N8192_L1_RESIDENT_IMPL_H
