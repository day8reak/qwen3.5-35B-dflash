#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kWeightN = 8192;
constexpr uint16_t kOutputN = 16384;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelsPerWeight = kWeightN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kActivationL1Elements = kM * kK;
constexpr uint32_t kL1BOffset = kActivationL1Elements;
constexpr uint32_t kUbBytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL1Bytes =
    (kActivationL1Elements + kTileK * kPanelN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPanelN * sizeof(float);

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the K2560 profile must split into ten K256 slices");
static_assert(kWeightN % kPanelN == 0 && kPanelsPerWeight == 256,
              "each N8192 input must contain 256 N32 panels");
static_assert(kOutputN == 2 * kWeightN,
              "the paired output must concatenate two N8192 projections");
static_assert(kUbBytes == 8192,
              "compact activation must occupy exactly 8 KiB of UB");
static_assert(kActivationL1Elements * sizeof(half) == 81920,
              "resident activation must occupy exactly 80 KiB of L1");
static_assert(kL1Bytes == 98304 && kL1Bytes <= 512 * 1024,
              "resident activation and weight tile must fit DAV-L311 L1");
static_assert(kL0ABytes == 8192 && kL0ABytes <= 32 * 1024,
              "L0A tile footprint must fit DAV-L311");
static_assert(kL0BBytes == 16384 && kL0BBytes <= 32 * 1024,
              "L0B tile footprint must fit DAV-L311");
static_assert(kL0CBytes == 2048 && kL0CBytes <= 64 * 1024,
              "L0C FP32 accumulation footprint must fit DAV-L311");

__aicore__ inline void StageCompactUbToNzL1(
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
        StageCompactUbToNzL1(
            activationL1 + split * kM * kTileK, compactA);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void StageWeightLoadAndMad(
    __gm__ half *weight,
    __cbuf__ half *activationL1,
    __cbuf__ half *l1B,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t bOffset =
        split * kTileK * kWeightN + panel * kPanelN;
    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weight + bOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kWeightN * sizeof(half)),
        kTileK, kPanelN, static_cast<uint64_t>(0), false, false);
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
    uint32_t outputPanel)
{
    pipe_barrier(PIPE_ALL);
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + outputPanel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kOutputN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunWeight(
    __gm__ half *weight,
    __gm__ half *output,
    __cbuf__ half *activationL1,
    __cbuf__ half *l1B,
    __ubuf__ half *result,
    uint32_t outputPanelBase)
{
    for (uint32_t panel = 0; panel < kPanelsPerWeight; ++panel) {
        StageWeightLoadAndMad(
            weight, activationL1, l1B, panel, 0, true);
        for (uint32_t split = 1; split < kSplitCount; ++split) {
            StageWeightLoadAndMad(
                weight, activationL1, l1B, panel, split, false);
        }
        StorePanel(output, result, outputPanelBase + panel);
    }
}
}  // namespace

// Exact paired LM-head candidate.  It retains the qualified N8192 panel and
// split-K arithmetic for each weight independently, while prestaging the
// shared activation once and returning the two ordered outputs concatenated.
// Qwen35ProjectionTilePackedN8192L1Resident remains the rollback path.
extern "C" __global__ __aicore__
void qwen35_projection_tile_packed_n8192_pair_l1_resident(
    GM_ADDR activation,
    GM_ADDR weightA,
    GM_ADDR weightB,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightAGm = reinterpret_cast<__gm__ half *>(weightA);
    __gm__ half *weightBGm = reinterpret_cast<__gm__ half *>(weightB);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);
    __cbuf__ half *activationL1 = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = activationL1 + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);

    PrestageActivation(activationGm, compactA, activationL1);
    RunWeight(
        weightAGm, outputGm, activationL1, l1B, compactA, 0);
    RunWeight(
        weightBGm, outputGm, activationL1, l1B, compactA,
        kPanelsPerWeight);
}
