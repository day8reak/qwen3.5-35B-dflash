#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kN = 64;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kN * kTileK) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kN * sizeof(float);

static_assert(kSplitCount == 10, "H=2560 must use ten K256 slices");
static_assert(kL1Bytes == 40960 && kL1Bytes <= 512 * 1024,
              "L1 footprint must fit DAV-L311");
static_assert(kL0ABytes == 8192 && kL0ABytes <= 32 * 1024,
              "L0A footprint must fit DAV-L311");
static_assert(kL0BBytes == 32768 && kL0BBytes <= 32 * 1024,
              "L0B footprint must fit DAV-L311");
static_assert(kL0CBytes == 4096 && kL0CBytes <= 64 * 1024,
              "FP32 L0C footprint must fit DAV-L311");

template <uint32_t split>
__aicore__ inline void StageLoadAndMad(
    __gm__ half *activation,
    __gm__ half *weightOutIn,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B)
{
    static_assert(split < kSplitCount, "split outside H=2560");
    constexpr uint32_t kOffset = split * kTileK;

    const uint64_t aNzPara = (static_cast<uint64_t>(kM) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(aNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1A, activation + kOffset, 0,
        static_cast<uint64_t>(kK * sizeof(half)), kM, kTileK,
        static_cast<uint64_t>(0), false, false);

    // The checkpoint tensor is [N,K].  Each split stages 64 rows and a
    // K256 column window while retaining the full K=2560 GM row stride.
    const uint64_t bNzPara = (static_cast<uint64_t>(kN) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weightOutIn + kOffset, 0,
        static_cast<uint64_t>(kK * sizeof(half)), kN, kTileK,
        static_cast<uint64_t>(0), false, false);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));

    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kM / kCubeBlock),
        static_cast<uint16_t>(kM / kCubeBlock), false);
    // Consuming an [N,K] source as B^T uses the opposite hardware bit from
    // the packed [K,N] probe.  This mode was independently qualified by the
    // E3 transpose probe and must remain a compile-time literal.
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(kN / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kN / kCubeBlock),
        static_cast<uint16_t>(kN / kCubeBlock), false);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kN, 0, false, false, split == 0);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
}
}  // namespace

extern "C" __global__ __aicore__ void qwen35_projection_tile_out_in(
    GM_ADDR activation,
    GM_ADDR weightOutIn,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weightOutIn);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;
    __ubuf__ half *result = reinterpret_cast<__ubuf__ half *>(0);

    StageLoadAndMad<0>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<1>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<2>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<3>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<4>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<5>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<6>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<7>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<8>(activationGm, weightGm, l1A, l1B);
    StageLoadAndMad<9>(activationGm, weightGm, l1A, l1B);

    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kN, kM, kN, kM,
        0, 0, NoQuant, 0, false, true, false);
    set_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(outputGm),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kN * sizeof(half)));
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    pipe_barrier(PIPE_ALL);
}
