#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kPhysicalN = 64;
constexpr uint16_t kLogicalN = 32;
constexpr uint16_t kPairN = 2 * kLogicalN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kL1BPanelElements = kTileK * kLogicalN;
constexpr uint32_t kUbBytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kTileK * kPairN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPairN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPairN * sizeof(float);

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the K2560 profile must split into ten K256 slices");
static_assert(kPhysicalN == 2 * kLogicalN && kPairN == 64,
              "two logical N32 projections form one N64 Cube tile");
static_assert(kUbBytes == 8192,
              "compact activation must occupy exactly 8 KiB of UB");
static_assert(kL1Bytes == 40960 && kL1Bytes <= 512 * 1024,
              "paired L1 tile footprint must fit DAV-L311");
static_assert(kL0ABytes == 8192 && kL0ABytes <= 32 * 1024,
              "L0A tile footprint must fit DAV-L311");
static_assert(kL0BBytes == 32768 && kL0BBytes <= 32 * 1024,
              "paired L0B tile must exactly fit DAV-L311");
static_assert(kL0CBytes == 4096 && kL0CBytes <= 64 * 1024,
              "paired FP32 accumulation must fit DAV-L311 L0C");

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

__aicore__ inline void StagePhysicalWeightLogicalN32(
    __cbuf__ half *destination,
    __gm__ half *physicalWeight,
    uint32_t split)
{
    const uint32_t offset = split * kTileK * kPhysicalN;
    const uint64_t nzParameter =
        (static_cast<uint64_t>(kTileK) << 32)
        | (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(nzParameter);
    copy_gm_to_cbuf_multi_nd2nz(
        destination, physicalWeight + offset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kPhysicalN * sizeof(half)),
        kTileK, kLogicalN, static_cast<uint64_t>(0), false, false);
}

__aicore__ inline void StageLoadAndMadPair(
    __gm__ half *activation,
    __gm__ half *physicalWeightA,
    __gm__ half *physicalWeightB,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t split,
    bool initializeC)
{
    const uint32_t activationOffset = split * kTileK;
    copy_gm_to_ubuf_align_v2(
        compactA, activation + activationOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));

    // Keep both checkpoint weights in their existing physical Kx64 layout.
    // Only each tensor's valid columns 0..31 are staged.  In L1B those two
    // independent N32 panels become one contiguous N64 Cube tile.
    StagePhysicalWeightLogicalN32(l1B, physicalWeightA, split);
    StagePhysicalWeightLogicalN32(
        l1B + kL1BPanelElements, physicalWeightB, split);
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
        static_cast<uint8_t>(kPairN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kPairN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kPairN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StorePair(
    __gm__ half *outputA,
    __gm__ half *outputB,
    __ubuf__ half *result)
{
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPairN, kM, kPairN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);

    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(outputA),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kLogicalN * sizeof(half)),
        static_cast<uint64_t>(kLogicalN * sizeof(half)),
        static_cast<uint32_t>(kPairN * sizeof(half)));
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(outputB),
        reinterpret_cast<__ubuf__ uint16_t *>(result + kLogicalN),
        0, kM,
        static_cast<uint16_t>(kLogicalN * sizeof(half)),
        static_cast<uint64_t>(kLogicalN * sizeof(half)),
        static_cast<uint32_t>(kPairN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Strictly equivalent decode GDN a/b projection pair:
//   activation [16,2560]
//   physical_weight_a/b [2560,64], valid columns 0..31
//   -> output_a/b [16,32].
// The operator changes scheduling only: it reuses each activation slice and
// one N64 Cube MAD across the two independent output projections.  It neither
// concatenates nor repacks the externally visible weights.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_n32_pair(
    GM_ADDR activation,
    GM_ADDR physicalWeightA,
    GM_ADDR physicalWeightB,
    GM_ADDR outputA,
    GM_ADDR outputB,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightAGm = reinterpret_cast<__gm__ half *>(physicalWeightA);
    __gm__ half *weightBGm = reinterpret_cast<__gm__ half *>(physicalWeightB);
    __gm__ half *outputAGm = reinterpret_cast<__gm__ half *>(outputA);
    __gm__ half *outputBGm = reinterpret_cast<__gm__ half *>(outputB);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);

    StageLoadAndMadPair(
        activationGm, weightAGm, weightBGm,
        compactA, l1A, l1B, 0, true);
    for (uint32_t split = 1; split < kSplitCount; ++split) {
        StageLoadAndMadPair(
            activationGm, weightAGm, weightBGm,
            compactA, l1A, l1B, split, false);
    }
    StorePair(outputAGm, outputBGm, compactA);
    pipe_barrier(PIPE_ALL);
}
