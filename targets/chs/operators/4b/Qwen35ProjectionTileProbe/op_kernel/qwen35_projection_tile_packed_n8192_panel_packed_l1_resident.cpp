#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kN = 8192;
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
constexpr uint32_t kCarrierElements =
    kPanelCount * kSplitCount * kTileK * kPanelN;

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the K2560 profile must split into ten K256 slices");
static_assert(kN % kPanelN == 0 && kPanelCount == 256,
              "the N8192 profile must contain 256 N32 panels");
static_assert(kCarrierElements == static_cast<uint32_t>(kK) * kN,
              "panel carrier must preserve every FP16 weight element");
static_assert(kCarrierElements * sizeof(half) == 41943040,
              "panel carrier must preserve the public weight byte count");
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
    // Offline carrier: Wp[p,s,i,j] = W[s*256+i,p*32+j].
    // Each K256xN32 split is contiguous while panel and split order remain
    // identical to the KxN rollback kernel.
    const uint32_t bOffset =
        (panel * kSplitCount + split) * kTileK * kPanelN;
    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weight + bOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kPanelN * sizeof(half)),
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
    pipe_barrier(PIPE_ALL);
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

// Exact carrier-only variant of Qwen35ProjectionTilePackedN8192L1Resident.
// The operator type is distinct so the panel carrier can never be passed to
// the KxN rollback path. Arithmetic, MAD order, FP32 L0C accumulation and
// NoQuant FP16 output are unchanged.
extern "C" __global__ __aicore__
void qwen35_projection_tile_packed_n8192_panel_packed_l1_resident(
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
        StageWeightLoadAndMad(
            weightGm, activationL1, l1B, panel, 0, true);
        for (uint32_t split = 1; split < kSplitCount; ++split) {
            StageWeightLoadAndMad(
                weightGm, activationL1, l1B, panel, split, false);
        }
        StorePanel(outputGm, compactA, panel);
    }
}
