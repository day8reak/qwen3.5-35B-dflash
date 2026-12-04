#include "kernel_operator.h"

using namespace AscendC;

#ifndef QWEN35_WIDE_W8_M
#define QWEN35_WIDE_W8_M 16
#endif

#ifndef QWEN35_WIDE_W8_KERNEL
#define QWEN35_WIDE_W8_KERNEL qwen35_projection_wide_w8_group128_carrier
#endif

#ifndef QWEN35_WIDE_W8_ROW0
#define QWEN35_WIDE_W8_ROW0 0
#endif

namespace {
constexpr uint16_t kM = QWEN35_WIDE_W8_M;
constexpr uint16_t kTileN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kScalePanelsPerTile = kTileN / kPanelN;
#if QWEN35_WIDE_W8_M == 64
constexpr uint16_t kCubeN = kTileN;
#else
constexpr uint16_t kCubeN = kPanelN;
#endif
constexpr uint16_t kTileK = 256;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kCubeBlock = 16;

// Each N32 panel stores its 32 per-output scales four times.  This lets one
// FP16 vector register scale four adjacent K rows without changing the
// approved per-output-channel, group-128 dequantization arithmetic.
constexpr uint32_t kScaleTemplateElements = 4 * kPanelN;
constexpr uint32_t kQuantBytes = kTileK * kPanelN * sizeof(int8_t);
constexpr uint32_t kDequantBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kScaleBytes =
    kGroupsPerSplit * kScaleTemplateElements * sizeof(half);
constexpr uint32_t kActivationBytes = kM * kTileK * sizeof(half);
constexpr uint32_t kUbQuantOffset = 0;
constexpr uint32_t kUbDequantOffset = kUbQuantOffset + kQuantBytes;
constexpr uint32_t kUbScaleOffset = kUbDequantOffset + kDequantBytes;
constexpr uint32_t kUbActivationOffset = kUbScaleOffset + kScaleBytes;
constexpr uint32_t kUbBytes = kUbActivationOffset + kActivationBytes;

constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kTileK * kCubeN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kCubeN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kCubeN * sizeof(float);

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

static_assert(kGroupsPerSplit == 2,
              "each K256 slice must contain two group-128 scales");
static_assert(kScaleTemplateElements == 128,
              "one scale template must fill one FP16 vector register");
static_assert(kScalePanelsPerTile == 2,
              "one N64 output tile must contain two N32 scale panels");
static_assert((kM == 16 || kM == 64),
              "wide W8 row count must be the qualified M16 or M64 profile");
static_assert(kUbBytes <= 120 * 1024,
              "W8 dequant scratch must fit DAV-L311 usable UB");
static_assert(kL1Bytes <= 512 * 1024,
              "L1 tile footprint must fit DAV-L311");
static_assert(kL0ABytes <= 32 * 1024,
              "L0A tile footprint must fit DAV-L311");
static_assert(kL0BBytes <= 32 * 1024,
              "L0B tile footprint must fit DAV-L311");
static_assert(kL0CBytes <= 64 * 1024,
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

__aicore__ inline void StageLoadDequantAndMad(
    __gm__ half *activation,
    __gm__ int8_t *weightQuant,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t k,
    uint32_t n,
    uint32_t tile,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t groupsPerRow = k / kGroupK;
    const uint32_t aOffset = split * kTileK;
    const uint32_t nOffset = tile * kTileN + panel * kPanelN;
    const uint32_t bOffset = split * kTileK * n + nOffset;
    const uint32_t scaleOffset =
        ((tile * kScalePanelsPerTile + panel) * groupsPerRow
         + split * kGroupsPerSplit) * kScaleTemplateElements;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(k * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    copy_gm_to_ubuf_align_v2(
        quant, weightQuant + bOffset, static_cast<uint8_t>(0),
        kTileK, static_cast<uint32_t>(kPanelN * sizeof(int8_t)),
        0, 0, false,
        static_cast<uint64_t>(n * sizeof(int8_t)),
        static_cast<uint32_t>(kPanelN * sizeof(int8_t)));
    copy_gm_to_ubuf_align_v2(
        scales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kScaleBytes),
        0, 0, false,
        static_cast<uint64_t>(kScaleBytes),
        static_cast<uint32_t>(kScaleBytes));
    pipe_barrier(PIPE_ALL);

    DequantizeGroup128(dequant, quant, scales);
    pipe_barrier(PIPE_ALL);

    StageActivationToNzL1(l1A, compactA);
    StageWeightToNzL1(l1B, dequant);
    pipe_barrier(PIPE_ALL);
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

#if QWEN35_WIDE_W8_M == 64
__aicore__ inline void StageLoadDequantAndMadN64(
    __gm__ half *activation,
    __gm__ int8_t *weightQuant,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t k,
    uint32_t n,
    uint32_t tile,
    uint32_t split,
    bool initializeC)
{
    const uint32_t groupsPerRow = k / kGroupK;
    const uint32_t aOffset = split * kTileK;
    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(k * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));

    for (uint32_t panel = 0; panel < kScalePanelsPerTile; ++panel) {
        const uint32_t nOffset = tile * kTileN + panel * kPanelN;
        const uint32_t bOffset = split * kTileK * n + nOffset;
        const uint32_t scaleOffset =
            ((tile * kScalePanelsPerTile + panel) * groupsPerRow
             + split * kGroupsPerSplit) * kScaleTemplateElements;
        copy_gm_to_ubuf_align_v2(
            quant, weightQuant + bOffset, static_cast<uint8_t>(0),
            kTileK, static_cast<uint32_t>(kPanelN * sizeof(int8_t)),
            0, 0, false,
            static_cast<uint64_t>(n * sizeof(int8_t)),
            static_cast<uint32_t>(kPanelN * sizeof(int8_t)));
        copy_gm_to_ubuf_align_v2(
            scales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
            1, static_cast<uint32_t>(kScaleBytes),
            0, 0, false,
            static_cast<uint64_t>(kScaleBytes),
            static_cast<uint32_t>(kScaleBytes));
        pipe_barrier(PIPE_ALL);

        DequantizeGroup128(dequant, quant, scales);
        pipe_barrier(PIPE_ALL);
        StageWeightToNzL1(
            l1B + panel * kTileK * kPanelN, dequant);
        pipe_barrier(PIPE_ALL);
    }

    StageActivationToNzL1(l1A, compactA);
    pipe_barrier(PIPE_ALL);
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
        static_cast<uint8_t>(kTileN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kTileN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kTileN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StoreTileN64(
    __gm__ half *output,
    __ubuf__ half *result,
    uint32_t n,
    uint32_t tile)
{
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kTileN, kM, kTileN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + tile * kTileN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kTileN * sizeof(half)),
        static_cast<uint64_t>(n * sizeof(half)),
        static_cast<uint32_t>(kTileN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
#endif

__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *result,
    uint32_t n,
    uint32_t tile,
    uint32_t panel)
{
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(
            output + tile * kTileN + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0,
#if QWEN35_WIDE_W8_ROW0
        1,
#else
        kM,
#endif
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(n * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Wide W8A16 projection for the selected first-16-layer policy:
//   activation            FP16 [M,K], where M is compile-time 16 or 64
//   weight_quant_carrier  FP16 [K,N/2], raw bytes are signed INT8 [K,N]
//   scale_template        FP16 [N/32,K/128,128]
//   output                FP16 [M,N], or [1,N] when ROW0 is selected
// K is 2560, 4096, 5120, or 9216. N is a supported multiple of 64. Each logical
// block computes one N64 output tile using the already-qualified K256 schedule.
extern "C" __global__ __aicore__ void QWEN35_WIDE_W8_KERNEL(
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
    const uint32_t n = tilingData.n;
    const uint32_t splitCount = k / kTileK;
    const uint32_t tile = AscendC::GetBlockIdx();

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
        reinterpret_cast<__ubuf__ half *>(ub + kUbActivationOffset);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;

#if QWEN35_WIDE_W8_M == 64
    StageLoadDequantAndMadN64(
        activationGm, weightQuantGm, scaleTemplateGm,
        quant, dequant, scales, compactA, l1A, l1B,
        k, n, tile, 0, true);
    for (uint32_t split = 1; split < splitCount; ++split) {
        StageLoadDequantAndMadN64(
            activationGm, weightQuantGm, scaleTemplateGm,
            quant, dequant, scales, compactA, l1A, l1B,
            k, n, tile, split, false);
    }
    StoreTileN64(outputGm, compactA, n, tile);
#else
    for (uint32_t panel = 0; panel < kScalePanelsPerTile; ++panel) {
        StageLoadDequantAndMad(
            activationGm, weightQuantGm, scaleTemplateGm,
            quant, dequant, scales, compactA, l1A, l1B,
            k, n, tile, panel, 0, true);
        for (uint32_t split = 1; split < splitCount; ++split) {
            StageLoadDequantAndMad(
                activationGm, weightQuantGm, scaleTemplateGm,
                quant, dequant, scales, compactA, l1A, l1B,
                k, n, tile, panel, split, false);
        }
        StorePanel(outputGm, compactA, n, tile, panel);
    }
#endif
    pipe_barrier(PIPE_ALL);
}
