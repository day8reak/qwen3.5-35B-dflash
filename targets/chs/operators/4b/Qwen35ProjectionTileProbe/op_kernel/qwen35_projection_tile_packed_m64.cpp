#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kExternalM = 64;
constexpr uint16_t kTileM = 16;
constexpr uint16_t kRowPanelCount = kExternalM / kTileM;
constexpr uint16_t kK = 2560;
constexpr uint16_t kN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kTileM * kTileK;  // half elements; 8 KiB.
constexpr uint32_t kUbBytes = kTileM * kTileK * sizeof(half);
constexpr uint32_t kL1Bytes =
    (kTileM * kTileK + kTileK * kPanelN) * sizeof(half);
constexpr uint32_t kL0ABytes = kTileM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kTileM * kPanelN * sizeof(float);

static_assert(kK % kTileK == 0, "the H=2560 profile must split exactly");
static_assert(kSplitCount == 10, "the frozen profile uses ten K256 slices");
static_assert(kN % kPanelN == 0 && kPanelCount == 2,
              "the N64 profile must split into exactly two N32 panels");
static_assert(kExternalM % kTileM == 0 && kRowPanelCount == 4,
              "the M64 profile must split into four M16 row panels");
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

template <uint32_t panel, uint32_t split>
__aicore__ inline void StageLoadAndMad(
    __gm__ half *activation,
    __gm__ half *weight,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B)
{
    static_assert(panel < kPanelCount, "panel index outside N64");
    static_assert(split < kSplitCount, "split index outside H=2560");
    constexpr uint32_t aOffset = split * kTileK;
    constexpr uint32_t bOffset =
        split * kTileK * kN + panel * kPanelN;

    // DAV-L311 align_v2 takes byte lengths and absolute row strides.  Gather
    // sixteen K256 row slices into compact row-major UB without legacy gap
    // semantics.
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

    // Convert compact UB to the L1 NZ layout with the same pattern used by
    // the qualified attention/GDN paths, avoiding the 5120-byte GM row stride.
    StageCompactUbToNzL1(l1A, compactA);
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kTileM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kTileM / kCubeBlock),
        static_cast<uint16_t>(kTileM / kCubeBlock), false);
    // The DAV-L311 low-level API uses true for an ordinary KxN L0B load.
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<uint8_t>(kPanelN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kPanelN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    // DDK contract: cmatrixInitVal=true treats C as zero.  Only the first
    // K slice initializes L0C; the remaining nine calls accumulate in place.
    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kTileM, kTileK, kPanelN, 0, false, false, split == 0);
    pipe_barrier(PIPE_ALL);
}

template <uint32_t panel>
__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *result)
{
    static_assert(panel < kPanelCount, "panel index outside N64");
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

__aicore__ inline void ComputeRowPanel(
    __gm__ half *activation,
    __gm__ half *weight,
    __gm__ half *output,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B)
{
    StageLoadAndMad<0, 0>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 1>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 2>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 3>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 4>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 5>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 6>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 7>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 8>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<0, 9>(activation, weight, compactA, l1A, l1B);
    StorePanel<0>(output, compactA);

    StageLoadAndMad<1, 0>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 1>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 2>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 3>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 4>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 5>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 6>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 7>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 8>(activation, weight, compactA, l1A, l1B);
    StageLoadAndMad<1, 9>(activation, weight, compactA, l1A, l1B);
    StorePanel<1>(output, compactA);
}
}  // namespace

// Checkpoint-free Qwen3.5 projection primitive:
//   activation [64,2560] @ weight [2560,64] -> output [64,64]
// It preserves the external aligned-prefill M64 contract while computing four
// serialized M16 row panels with the qualified packed split-K/N32 geometry.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_m64(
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

    // Keep one qualified-size M16 instruction body in a runtime outer loop.
    // Row-local base pointers make the inner loads/stores source-equivalent to
    // the qualified M16 kernel; the full barrier drains all pipelines before
    // the next row reuses local memory and event tokens.
    for (uint32_t rowPanel = 0; rowPanel < kRowPanelCount; ++rowPanel) {
        ComputeRowPanel(
            activationGm + rowPanel * kTileM * kK,
            weightGm,
            outputGm + rowPanel * kTileM * kN,
            compactA, l1A, l1B);
        pipe_barrier(PIPE_ALL);
    }
}
