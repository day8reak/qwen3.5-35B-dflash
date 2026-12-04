#pragma once

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kMBlock = 4;
constexpr uint16_t kK = 256;
constexpr uint16_t kKTile = 128;
constexpr uint16_t kN = 128;
constexpr uint16_t kANzC0Stride = 16;
// C1 loop4 strides use 32-byte units. An N16 row is 64 bytes before
// pre-quantization (INT32) and 32 bytes after DEQF16 (FP16).
constexpr uint16_t kC1Int32Loop4DstStride = 2 * kMBlock;
constexpr uint16_t kC1Fp16Loop4DstStride = kMBlock;
constexpr uint32_t kL1ASecondByteOffset = 16 * 1024;
constexpr uint32_t kL1AThirdByteOffset = 32 * 1024;
constexpr uint32_t kL1AFourthByteOffset = 48 * 1024;
constexpr uint32_t kL1AFifthByteOffset = 64 * 1024;
constexpr uint32_t kL1ASixthByteOffset = 80 * 1024;
constexpr uint32_t kL1ASeventhByteOffset = 96 * 1024;
constexpr uint32_t kL1AEighthByteOffset = 112 * 1024;
constexpr uint32_t kL1BByteOffset = 128 * 1024;
constexpr uint32_t kL1CByteOffset = 160 * 1024;
constexpr uint32_t kPackedBBytes = kK * kN / 2;
constexpr uint32_t kPackedBTileBytes = kKTile * kN / 2;
constexpr uint32_t kOutputBytes = kM * kN * sizeof(half);
constexpr uint32_t kCBlockElements = kMBlock * kN;
constexpr uint64_t kDeqF16ScalarMode = 5;
}  // namespace

#ifndef QWEN35_EFF_FP16_KERNEL_ENTRY
#define QWEN35_EFF_FP16_KERNEL_ENTRY qwen35_eff_w4_route_fp16_probe
#endif

#ifndef QWEN35_EFF_FP16_OUTPUT_ND
#define QWEN35_EFF_FP16_OUTPUT_ND 0
#endif

extern "C" __global__ __aicore__ void QWEN35_EFF_FP16_KERNEL_ENTRY(
    GM_ADDR activation, GM_ADDR packedWeight, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    __gm__ int8_t *aGm =
        reinterpret_cast<__gm__ int8_t *>(activation);
    __gm__ uint8_t *bGm =
        reinterpret_cast<__gm__ uint8_t *>(packedWeight);
    __gm__ half *outputGm =
        reinterpret_cast<__gm__ half *>(output);

    __cbuf__ int8_t *aL1First = reinterpret_cast<__cbuf__ int8_t *>(0);
    __cbuf__ int8_t *aL1Second =
        reinterpret_cast<__cbuf__ int8_t *>(kL1ASecondByteOffset);
    __cbuf__ int8_t *aL1Third =
        reinterpret_cast<__cbuf__ int8_t *>(kL1AThirdByteOffset);
    __cbuf__ int8_t *aL1Fourth =
        reinterpret_cast<__cbuf__ int8_t *>(kL1AFourthByteOffset);
    __cbuf__ int8_t *aL1Fifth =
        reinterpret_cast<__cbuf__ int8_t *>(kL1AFifthByteOffset);
    __cbuf__ int8_t *aL1Sixth =
        reinterpret_cast<__cbuf__ int8_t *>(kL1ASixthByteOffset);
    __cbuf__ int8_t *aL1Seventh =
        reinterpret_cast<__cbuf__ int8_t *>(kL1ASeventhByteOffset);
    __cbuf__ int8_t *aL1Eighth =
        reinterpret_cast<__cbuf__ int8_t *>(kL1AEighthByteOffset);
    __cbuf__ uint8_t *bL1 =
        reinterpret_cast<__cbuf__ uint8_t *>(kL1BByteOffset);
    __cbuf__ int32_t *cL1 =
        reinterpret_cast<__cbuf__ int32_t *>(kL1CByteOffset);
    __cbuf__ half *cL1Fp16 =
        reinterpret_cast<__cbuf__ half *>(kL1CByteOffset);
    __cb__ uint8_t *bL0First = reinterpret_cast<__cb__ uint8_t *>(0);
    __cb__ uint8_t *bL0Second =
        reinterpret_cast<__cb__ uint8_t *>(kPackedBTileBytes);

    const uint64_t nzPara =
        (static_cast<uint64_t>(kANzC0Stride) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(nzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1First, aGm, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kK), kMBlock, kKTile,
        static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Second, aGm + kKTile, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kK), kMBlock, kKTile,
        static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Third, aGm + kMBlock * kK, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kK), kMBlock, kKTile,
        static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Fourth, aGm + kMBlock * kK + kKTile,
        static_cast<uint8_t>(0), static_cast<uint64_t>(kK),
        kMBlock, kKTile, static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Fifth, aGm + 2 * kMBlock * kK, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kK), kMBlock, kKTile,
        static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Sixth, aGm + 2 * kMBlock * kK + kKTile,
        static_cast<uint8_t>(0), static_cast<uint64_t>(kK),
        kMBlock, kKTile, static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Seventh, aGm + 3 * kMBlock * kK, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kK), kMBlock, kKTile,
        static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_multi_nd2nz(
        aL1Eighth, aGm + 3 * kMBlock * kK + kKTile,
        static_cast<uint8_t>(0), static_cast<uint64_t>(kK),
        kMBlock, kKTile, static_cast<uint64_t>(0), false, false);
    copy_gm_to_cbuf_align_v2(
        bL1, bGm, static_cast<uint8_t>(0), 1, kPackedBBytes,
        0, 0, false, kPackedBBytes, kPackedBBytes);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));

    load_cbuf_to_cb_s4(
        reinterpret_cast<__cb__ void *>(bL0First),
        reinterpret_cast<__cbuf__ void *>(bL1),
        static_cast<uint16_t>(0), static_cast<uint16_t>(0),
        static_cast<uint8_t>(16), static_cast<uint8_t>(1),
        static_cast<int16_t>(0), static_cast<uint16_t>(0), false);
    load_cbuf_to_cb_s4(
        reinterpret_cast<__cb__ void *>(bL0Second),
        reinterpret_cast<__cbuf__ void *>(bL1 + kPackedBTileBytes),
        static_cast<uint16_t>(0), static_cast<uint16_t>(0),
        static_cast<uint8_t>(16), static_cast<uint8_t>(1),
        static_cast<int16_t>(0), static_cast<uint16_t>(0), false);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

    FixPipePreQuantParams<half> preQuantParams;
    preQuantParams.SetScalarValue(1.0f);
    preQuantParams.SetIsSigned(true);
    SetFixpipePreQuantFlag(preQuantParams);

    set_matrix_para(
        static_cast<uint64_t>(kMBlock) |
        (static_cast<uint64_t>(kKTile) << 16));
    const uint64_t initConfig =
        static_cast<uint64_t>(1) |
        (static_cast<uint64_t>(kN) << 48);
    const uint64_t accumulateAndDeqF16Config =
        (kDeqF16ScalarMode << 2) |
        (static_cast<uint64_t>(kN) << 48);

#define RUN_FP16_BLOCK(block, first_a, second_a)                              \
    set_cube_stride_para(                                                     \
        static_cast<uint64_t>(kANzC0Stride) |                                 \
        (static_cast<uint64_t>(kC1Int32Loop4DstStride) << 16));               \
    matmul_s8s4(                                                              \
        reinterpret_cast<__cbuf__ void *>(cL1 + (block) * kCBlockElements),  \
        first_a, reinterpret_cast<__cb__ void *>(bL0First),                   \
        reinterpret_cast<__cbuf__ int32_t *>(0), 0, initConfig);              \
    set_cube_stride_para(                                                     \
        static_cast<uint64_t>(kANzC0Stride) |                                 \
        (static_cast<uint64_t>(kC1Fp16Loop4DstStride) << 16));                \
    matmul_s8s4(                                                              \
        reinterpret_cast<__cbuf__ void *>(                                   \
            cL1Fp16 + (block) * kCBlockElements),                            \
        second_a, reinterpret_cast<__cb__ void *>(bL0Second),                 \
        cL1 + (block) * kCBlockElements, 0, accumulateAndDeqF16Config)

    RUN_FP16_BLOCK(0, aL1First, aL1Second);
    RUN_FP16_BLOCK(1, aL1Third, aL1Fourth);
    RUN_FP16_BLOCK(2, aL1Fifth, aL1Sixth);
    RUN_FP16_BLOCK(3, aL1Seventh, aL1Eighth);
#undef RUN_FP16_BLOCK

    set_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_MTE3, static_cast<event_t>(0));
#if QWEN35_EFF_FP16_OUTPUT_ND
    // The C1 FP16 tile is physically [M/4,N/16,4,16]. Scatter one
    // 32-byte N16 row at a time so a general-core consumer sees true ND
    // [M,N], without depending on a host-side layout annotation.
    for (uint32_t mBlock = 0; mBlock < kM / 4; ++mBlock) {
        for (uint32_t nBlock = 0; nBlock < kN / 16; ++nBlock) {
            for (uint32_t mInner = 0; mInner < 4; ++mInner) {
                const uint32_t sourceOffset =
                    (((mBlock * (kN / 16) + nBlock) * 4 + mInner) * 16);
                const uint32_t destinationOffset =
                    (mBlock * 4 + mInner) * kN + nBlock * 16;
                copy_cbuf_to_gm_align_v2(
                    outputGm + destinationOffset,
                    cL1Fp16 + sourceOffset,
                    static_cast<uint8_t>(0), 1, 32, 32, 32);
            }
        }
    }
#else
    copy_cbuf_to_gm_align_v2(
        outputGm, cL1Fp16, static_cast<uint8_t>(0), 1, kOutputBytes,
        kOutputBytes, kOutputBytes);
#endif
    pipe_barrier(PIPE_ALL);
}
