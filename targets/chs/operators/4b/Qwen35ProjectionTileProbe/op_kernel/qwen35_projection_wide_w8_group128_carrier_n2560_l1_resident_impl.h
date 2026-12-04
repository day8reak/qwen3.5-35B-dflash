#include "kernel_operator.h"

using namespace AscendC;

#ifndef QWEN35_WIDE_W8_N2560_KERNEL
#define QWEN35_WIDE_W8_N2560_KERNEL \
    qwen35_projection_wide_w8_group128_carrier_n2560_l1_resident
#endif

#ifndef QWEN35_WIDE_W8_N2560_PANEL_PACKED
#define QWEN35_WIDE_W8_N2560_PANEL_PACKED 0
#endif

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kMaxK = 9216;
constexpr uint16_t kN = 2560;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kCubeBlock = 16;

// Every N32 panel stores its 32 per-output scales four times.  This retains
// the approved per-output-channel group-128 W8 dequantization arithmetic.
constexpr uint32_t kScaleTemplateElements = 4 * kPanelN;
constexpr uint32_t kQuantBytes = kTileK * kPanelN * sizeof(int8_t);
constexpr uint32_t kDequantBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kScaleBytes =
    kGroupsPerSplit * kScaleTemplateElements * sizeof(half);
constexpr uint32_t kCompactABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kUbQuantOffset = 0;
constexpr uint32_t kUbDequantOffset = kUbQuantOffset + 2 * kQuantBytes;
constexpr uint32_t kUbScaleOffset = kUbDequantOffset + kDequantBytes;
constexpr uint32_t kUbCompactAOffset = kUbScaleOffset + 2 * kScaleBytes;
constexpr uint32_t kUbBytes = kUbCompactAOffset + kCompactABytes;

// M16/K9216 is the largest qualified activation.  The fixed B offset keeps
// one common binary valid for both K4096 and K9216.
constexpr uint32_t kActivationL1Elements = kM * kMaxK;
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

static_assert(kPanelCount == 80,
              "N2560 must contain eighty independent N32 panels");
static_assert(kGroupsPerSplit == 2,
              "each K256 split must contain two group-128 scales");
static_assert(kScaleTemplateElements == 128,
              "one scale template must fill one FP16 vector register");
static_assert(kUbBytes == 41984 && kUbBytes <= 120 * 1024,
              "two raw W8 slots, dequant, and activation must fit usable UB");
static_assert(kActivationL1Elements * sizeof(half) == 294912,
              "the largest immutable activation occupies 288 KiB of L1");
static_assert(kL1Bytes == 311296 && kL1Bytes <= 512 * 1024,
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
    __cbuf__ half *activationL1,
    uint32_t k,
    uint32_t splitCount)
{
    for (uint32_t split = 0; split < splitCount; ++split) {
        const uint32_t aOffset = split * kTileK;
        copy_gm_to_ubuf_align_v2(
            compactA, activation + aOffset, static_cast<uint8_t>(0),
            kM, static_cast<uint32_t>(kTileK * sizeof(half)),
            0, 0, false,
            static_cast<uint64_t>(k * sizeof(half)),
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

__aicore__ inline void LoadRawWeightAndScale(
    __gm__ int8_t *weightQuant,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *scales,
    uint32_t k,
    uint32_t groupsPerRow,
    uint32_t panel,
    uint32_t split)
{
#if QWEN35_WIDE_W8_N2560_PANEL_PACKED
    const uint32_t splitCount = k / kTileK;
    const uint32_t bOffset =
        (panel * splitCount + split) * kQuantBytes;
#else
    const uint32_t bOffset =
        split * kTileK * kN + panel * kPanelN;
#endif
    const uint32_t scaleOffset =
        (panel * groupsPerRow + split * kGroupsPerSplit)
        * kScaleTemplateElements;
#if QWEN35_WIDE_W8_N2560_PANEL_PACKED
    copy_gm_to_ubuf_align_v2(
        quant, weightQuant + bOffset, static_cast<uint8_t>(0),
        1, kQuantBytes,
        0, 0, false,
        static_cast<uint64_t>(kQuantBytes),
        kQuantBytes);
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
}

__aicore__ inline void DequantRawSlot(
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales)
{
    DequantizeGroup128(dequant, quant, scales);
}

__aicore__ inline void StageAndMad(
    __ubuf__ half *dequant,
    __cbuf__ half *activationL1,
    __cbuf__ half *l1B,
    uint32_t split,
    bool initializeC)
{
    StageWeightToNzL1(l1B, dequant);
    set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));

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
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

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

// Exact-pipeline M16 W8A16 specialization for K4096/K5120/K9216 and N2560. It
// preserves the approved carrier, FP16 group-128 dequantization, ordered K256
// MADs, FP32 L0C accumulation, activation movement, and FP16 output. While
// split s advances through V/MTE3/MTE1/M, MTE2 fetches split s+1 into a
// disjoint quant/scale slot. The post-MAD PIPE_ALL joins all pipelines before
// raw-slot reuse. One logical block stages the immutable activation into L1
// once and traverses all eighty N32 panels.
extern "C" __global__ __aicore__
void QWEN35_WIDE_W8_N2560_KERNEL(
    GM_ADDR activation,
    GM_ADDR weightQuantCarrier,
    GM_ADDR scaleTemplate,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    const uint32_t k = tilingData.k;
    const uint32_t splitCount = k / kTileK;
    const uint32_t groupsPerRow = k / kGroupK;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ int8_t *weightQuantGm =
        reinterpret_cast<__gm__ int8_t *>(weightQuantCarrier);
    __gm__ half *scaleTemplateGm =
        reinterpret_cast<__gm__ half *>(scaleTemplate);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ int8_t *quant0 =
        reinterpret_cast<__ubuf__ int8_t *>(ub + kUbQuantOffset);
    __ubuf__ int8_t *quant1 = reinterpret_cast<__ubuf__ int8_t *>(
        ub + kUbQuantOffset + kQuantBytes);
    __ubuf__ half *dequant =
        reinterpret_cast<__ubuf__ half *>(ub + kUbDequantOffset);
    __ubuf__ half *scales0 =
        reinterpret_cast<__ubuf__ half *>(ub + kUbScaleOffset);
    __ubuf__ half *scales1 = reinterpret_cast<__ubuf__ half *>(
        ub + kUbScaleOffset + kScaleBytes);
    __ubuf__ half *compactA =
        reinterpret_cast<__ubuf__ half *>(ub + kUbCompactAOffset);
    __cbuf__ half *activationL1 = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = activationL1 + kL1BOffset;

    PrestageActivation(
        activationGm, compactA, activationL1, k, splitCount);
    for (uint32_t panel = 0; panel < kPanelCount; ++panel) {
        LoadRawWeightAndScale(
            weightQuantGm, scaleTemplateGm, quant0, scales0,
            k, groupsPerRow, panel, 0);
        pipe_barrier(PIPE_ALL);

        for (uint32_t split = 0; split < splitCount; ++split) {
            const bool oddSlot = (split & 1U) != 0;
            if (oddSlot) {
                DequantRawSlot(quant1, dequant, scales1);
            } else {
                DequantRawSlot(quant0, dequant, scales0);
            }
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));

            if (split + 1 < splitCount) {
                if (oddSlot) {
                    LoadRawWeightAndScale(
                        weightQuantGm, scaleTemplateGm, quant0, scales0,
                        k, groupsPerRow, panel, split + 1);
                } else {
                    LoadRawWeightAndScale(
                        weightQuantGm, scaleTemplateGm, quant1, scales1,
                        k, groupsPerRow, panel, split + 1);
                }
            }
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
            StageAndMad(
                dequant, activationL1, l1B, split, split == 0);
        }
        StorePanel(outputGm, compactA, panel);
    }
    pipe_barrier(PIPE_ALL);
}
