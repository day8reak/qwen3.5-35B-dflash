#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kMBlock = 4;
constexpr uint16_t kK = 2560;
constexpr uint16_t kKTile = 128;
constexpr uint16_t kGroups = kK / kKTile;
constexpr uint16_t kN = 8192;
constexpr uint16_t kNTile = 128;
constexpr uint16_t kNPanels = kN / kNTile;
constexpr uint16_t kANzC0Stride = 16;
constexpr uint16_t kL0BBlockBytes = 512;
constexpr uint16_t kL0BRepeat =
    kKTile * kNTile * sizeof(int8_t) / kL0BBlockBytes;
constexpr uint16_t kC1Int32Loop4DstStride = 2 * kMBlock;
constexpr uint32_t kL1BByteOffset = 16 * 1024;
constexpr uint32_t kL1CByteOffset = 32 * 1024;
static_assert(kGroups == 20);
static_assert(kNPanels == 64);
}  // namespace

// Full-width exact EFF group-dot stage:
// activation carrier [16,2560] FP16 payload bits interpreted as signed INT16
// weight             [group,N,Kgroup]=[20,8192,128] physical EFF B carrier
// group_dot          [20,16,8192] signed INT32
//
// Each 128x128 B panel remains contiguous. The panel base and output scatter
// both carry the full logical-N stride explicitly; no K==N square-tile
// coincidence participates in cross-panel addressing.
extern "C" __global__ __aicore__
void qwen35_eff_s16_s8_grouped_dot_n8192(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR groupDot,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    __gm__ int16_t *aGm =
        reinterpret_cast<__gm__ int16_t *>(activation);
    __gm__ int8_t *bGm =
        reinterpret_cast<__gm__ int8_t *>(weight);
    __gm__ int32_t *outputGm =
        reinterpret_cast<__gm__ int32_t *>(groupDot);

    __cbuf__ int16_t *aL1 =
        reinterpret_cast<__cbuf__ int16_t *>(0);
    __cbuf__ int8_t *bL1 =
        reinterpret_cast<__cbuf__ int8_t *>(kL1BByteOffset);
    __cbuf__ int32_t *cL1 =
        reinterpret_cast<__cbuf__ int32_t *>(kL1CByteOffset);
    __cb__ int8_t *bL0 = reinterpret_cast<__cb__ int8_t *>(0);

    for (uint32_t mBlock = 0; mBlock < kM / kMBlock; ++mBlock) {
        for (uint32_t group = 0; group < kGroups; ++group) {
            if (group != 0U) {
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
                aGm + mBlock * kMBlock * kK + group * kKTile,
                static_cast<uint8_t>(0),
                static_cast<uint64_t>(kK * sizeof(int16_t)),
                kMBlock, kKTile, static_cast<uint64_t>(0),
                false, false);

            for (uint32_t panel = 0; panel < kNPanels; ++panel) {
                if (panel != 0U) {
                    set_flag(PIPE_M, PIPE_MTE2, static_cast<event_t>(0));
                    wait_flag(PIPE_M, PIPE_MTE2, static_cast<event_t>(0));
                    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                }

                const uint64_t bNzPara =
                    (static_cast<uint64_t>(kKTile) << 32) |
                    (static_cast<uint64_t>(1) << 16) | 1;
                set_mte2_nz_para(bNzPara);
                const uint32_t bPanelOffset =
                    (group * kN + panel * kNTile) * kKTile;
                copy_gm_to_cbuf_multi_nd2nz(
                    bL1, bGm + bPanelOffset,
                    static_cast<uint8_t>(0),
                    static_cast<uint64_t>(kKTile * sizeof(int8_t)),
                    kKTile, kNTile, static_cast<uint64_t>(0),
                    false, false);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));

                load_cbuf_to_cb(
                    bL0, bL1,
                    static_cast<uint16_t>(0), static_cast<uint16_t>(0),
                    static_cast<uint8_t>(kL0BRepeat),
                    static_cast<uint8_t>(1),
                    static_cast<int16_t>(0), static_cast<uint16_t>(0),
                    false);
                set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
                wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

                set_matrix_para(
                    static_cast<uint64_t>(kMBlock) |
                    (static_cast<uint64_t>(kKTile) << 16));
                set_cube_stride_para(
                    static_cast<uint64_t>(kANzC0Stride) |
                    (static_cast<uint64_t>(
                        kC1Int32Loop4DstStride) << 16));
                const uint64_t config =
                    static_cast<uint64_t>(1) |
                    (static_cast<uint64_t>(kNTile) << 48);
                matmul_to_cbuf(
                    reinterpret_cast<__cbuf__ void *>(cL1),
                    aL1, bL0,
                    reinterpret_cast<__cbuf__ int32_t *>(0),
                    0, config);

                set_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
                wait_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
                for (uint32_t nBlock = 0;
                     nBlock < kNTile / 16; ++nBlock) {
                    for (uint32_t mInner = 0;
                         mInner < kMBlock; ++mInner) {
                        const uint32_t sourceOffset =
                            (nBlock * kMBlock + mInner) * 16;
                        const uint32_t row =
                            mBlock * kMBlock + mInner;
                        const uint32_t destinationOffset =
                            (group * kM + row) * kN +
                            panel * kNTile + nBlock * 16;
                        copy_cbuf_to_gm_align_v2(
                            outputGm + destinationOffset,
                            cL1 + sourceOffset,
                            static_cast<uint8_t>(0),
                            1, 64, 64, 64);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_M, static_cast<event_t>(0));
                wait_flag(PIPE_MTE3, PIPE_M, static_cast<event_t>(0));
            }
        }
    }
    pipe_barrier(PIPE_ALL);
}
