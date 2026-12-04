#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kGroupK = 128;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kGroupsPerRow = kK / kGroupK;
constexpr uint16_t kCubeBlock = 16;

// A scale template repeats one panel's 32 per-output scales four times.  One
// 128-lane FP16 vector can therefore dequantize four adjacent K rows without
// changing the approved per-output-row, group-128 W8A16 arithmetic.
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

constexpr uint32_t kL1BOffset = kM * kTileK;  // half elements.
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kTileK * kPanelN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPanelN * sizeof(float);

constexpr MicroAPI::CastTrait kS8ToF16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the H=2560 profile uses ten K256 slices");
static_assert(kTileK % kGroupK == 0 && kGroupsPerSplit == 2,
              "each K256 slice must contain two group-128 scales");
static_assert(kGroupsPerRow == 20,
              "the frozen H=2560 profile has twenty scale groups");
static_assert(kScaleTemplateElements == 128,
              "one scale template must fill one FP16 vector register");
static_assert(kUbBytes == 33280 && kUbBytes <= 120 * 1024,
              "W8 dequant scratch must fit DAV-L311 usable UB");
static_assert(kL1Bytes == 24576 && kL1Bytes <= 512 * 1024,
              "L1 tile footprint must fit DAV-L311");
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
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        for (uint16_t group = 0; group < kGroupsPerSplit; ++group) {
            MicroAPI::RegTensor<half> scale;
            MicroAPI::DataCopy<half>(
                scale, scaleTemplates + group * kScaleTemplateElements);
            // DIST_UNPACK_B8 places 128 compact S8 values in the even byte
            // lanes consumed by RegLayout::ZERO, preserving their order.
            for (uint16_t vector = 0; vector < kGroupK / 4; ++vector) {
                constexpr uint32_t kValuesPerVector = 128;
                const uint32_t offset =
                    (group * (kGroupK / 4) + vector) * kValuesPerVector;
                MicroAPI::RegTensor<int8_t> quantized;
                MicroAPI::RegTensor<half> restored;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_UNPACK_B8>(
                    quantized, quant + offset);
                MicroAPI::Cast<half, int8_t, kS8ToF16>(
                    restored, quantized, mask);
                MicroAPI::Mul(restored, restored, scale, mask);
                MicroAPI::DataCopy<half>(dequant + offset, restored, mask);
            }
        }
    }
}

template <uint32_t panel, uint32_t split>
__aicore__ inline void StageLoadDequantAndMad(
    __gm__ half *activation,
    __gm__ int8_t *weightQuant,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B)
{
    static_assert(panel < kPanelCount, "panel index outside N64");
    static_assert(split < kSplitCount, "split index outside H=2560");
    constexpr uint32_t aOffset = split * kTileK;
    constexpr uint32_t bOffset =
        split * kTileK * kN + panel * kPanelN;
    constexpr uint32_t scaleOffset =
        (panel * kGroupsPerRow + split * kGroupsPerSplit) *
        kScaleTemplateElements;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    copy_gm_to_ubuf_align_v2(
        quant, weightQuant + bOffset, static_cast<uint8_t>(0),
        kTileK, static_cast<uint32_t>(kPanelN * sizeof(int8_t)),
        0, 0, false,
        static_cast<uint64_t>(kN * sizeof(int8_t)),
        static_cast<uint32_t>(kPanelN * sizeof(int8_t)));
    copy_gm_to_ubuf_align_v2(
        scales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kScaleBytes),
        0, 0, false,
        static_cast<uint64_t>(kScaleBytes),
        static_cast<uint32_t>(kScaleBytes));
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    DequantizeGroup128(dequant, quant, scales);
    // DAV-L311's qualified Vector->UB->L1 schedule routes the completion
    // token through MTE3.  No GM write is issued: this is only the supported
    // cross-pipe ordering edge used by the integrated attention kernels.
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));

    StageActivationToNzL1(l1A, compactA);
    StageWeightToNzL1(l1B, dequant);
    set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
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
        kM, kTileK, kPanelN, 0, false, false, split == 0);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
}

template <uint32_t panel>
__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *result)
{
    static_assert(panel < kPanelCount, "panel index outside N64");
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    set_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}
}  // namespace

// Direct numerical probe for the approved group-128 W8A16 projection:
//   activation      FP16 [16,2560]
//   weight_quant    INT8 [2560,64], target-packed KxN
//   scale_template  FP16 [2,20,128], panel/group order; each 32-value scale
//                   row is repeated four times without changing its value
//   output          FP16 [16,64]
extern "C" __global__ __aicore__ void
qwen35_projection_tile_packed_w8_group128_probe(
    GM_ADDR activation,
    GM_ADDR weightQuant,
    GM_ADDR scaleTemplate,
    GM_ADDR output)
{
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ int8_t *weightQuantGm =
        reinterpret_cast<__gm__ int8_t *>(weightQuant);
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

#define RUN_SPLIT(PANEL, SPLIT)                                             \
    StageLoadDequantAndMad<PANEL, SPLIT>(                                  \
        activationGm, weightQuantGm, scaleTemplateGm,                      \
        quant, dequant, scales, compactA, l1A, l1B)

    RUN_SPLIT(0, 0);
    RUN_SPLIT(0, 1);
    RUN_SPLIT(0, 2);
    RUN_SPLIT(0, 3);
    RUN_SPLIT(0, 4);
    RUN_SPLIT(0, 5);
    RUN_SPLIT(0, 6);
    RUN_SPLIT(0, 7);
    RUN_SPLIT(0, 8);
    RUN_SPLIT(0, 9);
    StorePanel<0>(outputGm, compactA);

    RUN_SPLIT(1, 0);
    RUN_SPLIT(1, 1);
    RUN_SPLIT(1, 2);
    RUN_SPLIT(1, 3);
    RUN_SPLIT(1, 4);
    RUN_SPLIT(1, 5);
    RUN_SPLIT(1, 6);
    RUN_SPLIT(1, 7);
    RUN_SPLIT(1, 8);
    RUN_SPLIT(1, 9);
    StorePanel<1>(outputGm, compactA);

#undef RUN_SPLIT
}
