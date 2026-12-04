#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kMBlock = 4;
constexpr uint16_t kK = 9216;
constexpr uint16_t kKTile = 128;
constexpr uint16_t kKPanelCount = kK / kKTile;
constexpr uint16_t kN = 128;
constexpr uint16_t kANzC0Stride = 16;
constexpr uint16_t kL0BBlockBytes = 512;
constexpr uint16_t kL0BRepeat =
    kKTile * kN * sizeof(int8_t) / kL0BBlockBytes;
// C1 loop4 strides use 32-byte units. One N16 INT32 row is 64 bytes.
constexpr uint16_t kC1Int32Loop4DstStride = 2 * kMBlock;
constexpr uint32_t kL1BByteOffset = 16 * 1024;
constexpr uint32_t kL1CByteOffset = 32 * 1024;
constexpr uint32_t kBTileBytes = kKTile * kN * sizeof(int8_t);
static_assert(kK % kKTile == 0,
              "exact real-K probe requires complete K128 panels");
static_assert(kBTileBytes % kL0BBlockBytes == 0,
              "EFF flat L0B carrier must contain complete 512-byte blocks");
}  // namespace

// Exact isolated hardware probe:
//   activation [16,9216] FP16 ND reversible bit carrier
//   weight     [9216,128] INT8 ND
//   output     [16,128] INT32 ND
// Formula: output[m,n] = sum_k activation[m,k] * weight[k,n].
// The graph-level FP16 carrier is never interpreted numerically. Its unchanged
// 16-bit payload is reinterpreted here as signed INT16 because this OMG
// frontend rejects a public INT16 Data node before custom-kernel compilation.
// No scale, quantization, dequantization, saturation, or floating-point cast
// is present. The raw DAV-L311-EFF S16xS8 MATMUL_TO_L1 result is scattered
// from physical C1 [M/4,N/16,4,16] to logical ND before the graph boundary.
extern "C" __global__ __aicore__ void qwen35_eff_s16_s8_route_probe(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    __gm__ int16_t *aGm =
        reinterpret_cast<__gm__ int16_t *>(activation);
    __gm__ int8_t *bGm =
        reinterpret_cast<__gm__ int8_t *>(weight);
    __gm__ int32_t *outputGm =
        reinterpret_cast<__gm__ int32_t *>(output);

    __cbuf__ int16_t *aL1 =
        reinterpret_cast<__cbuf__ int16_t *>(0);
    __cbuf__ int8_t *bL1 =
        reinterpret_cast<__cbuf__ int8_t *>(kL1BByteOffset);
    __cbuf__ int32_t *cL1 =
        reinterpret_cast<__cbuf__ int32_t *>(kL1CByteOffset);
    __cb__ int8_t *bL0 = reinterpret_cast<__cb__ int8_t *>(0);

    for (uint32_t mBlock = 0; mBlock < kM / kMBlock; ++mBlock) {
        for (uint32_t panel = 0; panel < kKPanelCount; ++panel) {
            if (panel != 0) {
                // The next MTE2/MTE1 stage reuses the same A-L1 and B-L0
                // storage, so both producers wait for the preceding matrix
                // operation to finish consuming those buffers.
                set_flag(PIPE_M, PIPE_MTE2, static_cast<event_t>(0));
                wait_flag(PIPE_M, PIPE_MTE2, static_cast<event_t>(0));
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
            }

            const uint64_t aNzPara =
                (static_cast<uint64_t>(kANzC0Stride) << 32) |
                (static_cast<uint64_t>(1) << 16) | 1;
            set_mte2_nz_para(aNzPara);
            copy_gm_to_cbuf_multi_nd2nz(
                aL1,
                aGm + mBlock * kMBlock * kK + panel * kKTile,
                static_cast<uint8_t>(0),
                static_cast<uint64_t>(kK * sizeof(int16_t)),
                kMBlock, kKTile, static_cast<uint64_t>(0),
                false, false);

            // Convert each K128 weight panel independently. A whole-K ND2NZ
            // carrier interleaves panels across N16 blocks and cannot be
            // sliced into flat per-panel byte ranges.
            const uint64_t bNzPara =
                (static_cast<uint64_t>(kKTile) << 32) |
                (static_cast<uint64_t>(1) << 16) | 1;
            set_mte2_nz_para(bNzPara);
            copy_gm_to_cbuf_multi_nd2nz(
                bL1, bGm + panel * kKTile * kN,
                static_cast<uint8_t>(0),
                static_cast<uint64_t>(kN * sizeof(int8_t)),
                kKTile, kN, static_cast<uint64_t>(0),
                false, false);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));

            load_cbuf_to_cb(
                bL0, bL1,
                static_cast<uint16_t>(0), static_cast<uint16_t>(0),
                static_cast<uint8_t>(kL0BRepeat), static_cast<uint8_t>(1),
                static_cast<int16_t>(0), static_cast<uint16_t>(0), false);
            set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

            set_matrix_para(
                static_cast<uint64_t>(kMBlock) |
                (static_cast<uint64_t>(kKTile) << 16));
            set_cube_stride_para(
                static_cast<uint64_t>(kANzC0Stride) |
                (static_cast<uint64_t>(kC1Int32Loop4DstStride) << 16));
            const uint64_t config =
                (panel == 0 ? static_cast<uint64_t>(1) : 0) |
                (static_cast<uint64_t>(kN) << 48);
            if (panel == 0) {
                matmul_to_cbuf(
                    reinterpret_cast<__cbuf__ void *>(cL1),
                    aL1, bL0,
                    reinterpret_cast<__cbuf__ int32_t *>(0),
                    0, config);
            } else {
                matmul_to_cbuf(
                    reinterpret_cast<__cbuf__ void *>(cL1),
                    aL1, bL0, cL1, 0, config);
            }
        }

        set_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
        for (uint32_t nBlock = 0; nBlock < kN / 16; ++nBlock) {
            for (uint32_t mInner = 0; mInner < kMBlock; ++mInner) {
                const uint32_t sourceOffset =
                    (nBlock * kMBlock + mInner) * 16;
                const uint32_t destinationOffset =
                    (mBlock * kMBlock + mInner) * kN + nBlock * 16;
                copy_cbuf_to_gm_align_v2(
                    outputGm + destinationOffset,
                    cL1 + sourceOffset,
                    static_cast<uint8_t>(0), 1, 64, 64, 64);
            }
        }
        set_flag(PIPE_MTE3, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_M, static_cast<event_t>(0));
    }
    pipe_barrier(PIPE_ALL);
}
