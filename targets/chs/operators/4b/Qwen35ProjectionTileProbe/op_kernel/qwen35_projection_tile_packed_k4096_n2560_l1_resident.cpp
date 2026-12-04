#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 4096;
constexpr uint16_t kN = 2560;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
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

static_assert(kSplitCount == 16 && kPanelCount == 80,
              "the exact K4096/N2560 profile is static");
static_assert(kUbBytes == 8192 && kUbBytes <= 120 * 1024,
              "one activation slice must fit usable UB");
static_assert(kActivationL1Elements * sizeof(half) == 131072,
              "the resident activation must occupy exactly 128 KiB");
static_assert(kL1Bytes == 147456 && kL1Bytes <= 512 * 1024,
              "resident activation and one weight tile must fit L1");
static_assert(kL0ABytes <= 32 * 1024 && kL0BBytes <= 32 * 1024,
              "the qualified K256/N32 Cube operands must fit L0A/L0B");
static_assert(kL0CBytes <= 64 * 1024,
              "the FP32 accumulation tile must fit L0C");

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
        copy_gm_to_ubuf_align_v2(
            compactA, activation + split * kTileK, static_cast<uint8_t>(0),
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

__aicore__ inline void StageWeightAndMad(
    __gm__ half *weight,
    __cbuf__ half *activationL1,
    __cbuf__ half *l1B,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t bOffset = split * kTileK * kN + panel * kPanelN;
    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weight + bOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kN * sizeof(half)),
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

// Exact M16/K4096/N2560 schedule with the activation staged into L1 once.
// The K256 split order, FP32 L0C accumulation, and FP16 FIX output match the
// qualified control kernel byte for byte; only repeated GM activation loads
// across the 80 output panels are removed.
extern "C" __global__ __aicore__
void qwen35_projection_tile_packed_k4096_n2560_l1_resident(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);
    __cbuf__ half *activationL1 = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = activationL1 + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);

    PrestageActivation(activationGm, compactA, activationL1);
    for (uint32_t panel = 0; panel < kPanelCount; ++panel) {
        StageWeightAndMad(weightGm, activationL1, l1B, panel, 0, true);
        for (uint32_t split = 1; split < kSplitCount; ++split) {
            StageWeightAndMad(
                weightGm, activationL1, l1B, panel, split, false);
        }
        StorePanel(outputGm, compactA, panel);
    }
}
