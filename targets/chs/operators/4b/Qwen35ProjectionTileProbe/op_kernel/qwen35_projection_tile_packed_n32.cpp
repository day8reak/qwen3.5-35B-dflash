#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kPhysicalN = 64;
constexpr uint16_t kLogicalN = 32;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kUbBytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kTileK * kLogicalN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kLogicalN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kLogicalN * sizeof(float);

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the K2560 profile must split into ten K256 slices");
static_assert(kPhysicalN == 2 * kLogicalN,
              "the logical N32 profile requires one valid half of physical N64");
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
            destination + columnBlock * kM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kM, 1,
            static_cast<uint16_t>((kTileK / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void StageLoadAndMad(
    __gm__ half *activation,
    __gm__ half *physicalWeight,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t split,
    bool initializeC)
{
    const uint32_t aOffset = split * kTileK;
    const uint32_t bOffset = split * kTileK * kPhysicalN;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    pipe_barrier(PIPE_ALL);

    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, physicalWeight + bOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kPhysicalN * sizeof(half)),
        kTileK, kLogicalN, static_cast<uint64_t>(0), false, false);
    pipe_barrier(PIPE_ALL);

    StageCompactUbToNzL1(l1A, compactA);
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
        static_cast<uint8_t>(kLogicalN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kLogicalN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kLogicalN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StoreLogicalOutput(
    __gm__ half *output,
    __ubuf__ half *result)
{
    pipe_barrier(PIPE_ALL);
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kLogicalN, kM, kLogicalN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kLogicalN * sizeof(half)),
        static_cast<uint64_t>(kLogicalN * sizeof(half)),
        static_cast<uint32_t>(kLogicalN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// GDN a/b logical tail profile:
//   activation [16,2560] @ physical padded weight [2560,64]
//   -> logical output [16,32].
// Only columns 0..31 are staged and written; columns 32..63 are deliberately
// outside the computation and may contain nonzero padding sentinels.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_n32(
    GM_ADDR activation,
    GM_ADDR physicalWeight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(physicalWeight);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);

    StageLoadAndMad(
        activationGm, weightGm, compactA, l1A, l1B, 0, true);
    for (uint32_t split = 1; split < kSplitCount; ++split) {
        StageLoadAndMad(
            activationGm, weightGm, compactA, l1A, l1B, split, false);
    }
    StoreLogicalOutput(outputGm, compactA);
}
