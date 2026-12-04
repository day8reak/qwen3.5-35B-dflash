#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kExternalM = 64;
constexpr uint16_t kTileM = 16;
constexpr uint16_t kRowPanelCount = kExternalM / kTileM;
constexpr uint16_t kK = 9216;
constexpr uint16_t kN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kTileM * kTileK;
constexpr uint32_t kUbBytes = kTileM * kTileK * sizeof(half);
constexpr uint32_t kL1Bytes =
    (kTileM * kTileK + kTileK * kPanelN) * sizeof(half);
constexpr uint32_t kL0ABytes = kTileM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kTileM * kPanelN * sizeof(float);

static_assert(kExternalM % kTileM == 0 && kRowPanelCount == 4,
              "the M64 profile must split into four M16 row panels");
static_assert(kK % kTileK == 0 && kSplitCount == 36,
              "the K9216 profile must split into thirty-six K256 slices");
static_assert(kN % kPanelN == 0 && kPanelCount == 2,
              "the N64 profile must split into two N32 panels");
static_assert(kUbBytes == 8192,
              "compact activation must occupy exactly 8 KiB of UB");
static_assert(kL1Bytes == 24576 && kL1Bytes <= 512 * 1024,
              "L1 tile footprint must fit DAV-L311");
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
            destination + columnBlock * kTileM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kTileM, 1,
            static_cast<uint16_t>((kTileK / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void StageLoadAndMad(
    __gm__ half *activation,
    __gm__ half *weight,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t aOffset = split * kTileK;
    const uint32_t bOffset = split * kTileK * kN + panel * kPanelN;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kTileM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    pipe_barrier(PIPE_ALL);

    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weight + bOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kN * sizeof(half)), kTileK, kPanelN,
        static_cast<uint64_t>(0), false, false);
    pipe_barrier(PIPE_ALL);

    StageCompactUbToNzL1(l1A, compactA);
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kTileM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kTileM / kCubeBlock),
        static_cast<uint16_t>(kTileM / kCubeBlock), false);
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
        kTileM, kTileK, kPanelN, 0, false, false, initializeC);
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
        kPanelN, kTileM, kPanelN, kTileM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kTileM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ComputePanel(
    __gm__ half *activation,
    __gm__ half *weight,
    __gm__ half *output,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t panel)
{
    StageLoadAndMad(
        activation, weight, compactA, l1A, l1B, panel, 0, true);
    for (uint32_t split = 1; split < kSplitCount; ++split) {
        StageLoadAndMad(
            activation, weight, compactA, l1A, l1B,
            panel, split, false);
    }
    StorePanel(output, compactA, panel);
}

__aicore__ inline void ComputeRowPanel(
    __gm__ half *activation,
    __gm__ half *weight,
    __gm__ half *output,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B)
{
    ComputePanel(activation, weight, output, compactA, l1A, l1B, 0);
    ComputePanel(activation, weight, output, compactA, l1A, l1B, 1);
}
}  // namespace

// Aligned-prefill K9216 profile:
//   activation [64,9216] @ weight [9216,64] -> output [64,64].
// Four serialized M16 row panels reuse the qualified runtime-36-split inner
// path, with full barriers before every local-memory reuse.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_m64_k9216(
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
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);

    for (uint32_t rowPanel = 0; rowPanel < kRowPanelCount; ++rowPanel) {
        ComputeRowPanel(
            activationGm + rowPanel * kTileM * kK,
            weightGm,
            outputGm + rowPanel * kTileM * kN,
            compactA, l1A, l1B);
        pipe_barrier(PIPE_ALL);
    }
}
