#include "kernel_operator.h"

using namespace AscendC;

namespace {
// Keep the complete two-slot gate/up/output working set below the device's
// reliably usable 128 KiB UB range: 2 * 3 * 8192 * sizeof(half) = 96 KiB.
constexpr uint32_t kTileElements = 8192;
constexpr uint32_t kBufferCount = 2;
constexpr uint32_t kElementsPerReg = 64;

constexpr MicroAPI::CastTrait kCastHalfToFloat = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait kCastFloatToHalf = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void SwiGLUTile(
    __ubuf__ half *output, __ubuf__ half *gate,
    __ubuf__ half *up, uint32_t count)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        const uint16_t repeats =
            static_cast<uint16_t>(count / kElementsPerReg);
        for (uint16_t i = 0; i < repeats; i += 2U) {
            MicroAPI::RegTensor<half> gateHalfA;
            MicroAPI::RegTensor<half> gateHalfB;
            MicroAPI::RegTensor<half> upHalfA;
            MicroAPI::RegTensor<half> upHalfB;
            MicroAPI::RegTensor<half> outputHalfA;
            MicroAPI::RegTensor<half> outputHalfB;
            MicroAPI::RegTensor<float> gateFloatA;
            MicroAPI::RegTensor<float> gateFloatB;
            MicroAPI::RegTensor<float> upFloatA;
            MicroAPI::RegTensor<float> upFloatB;
            MicroAPI::RegTensor<float> probabilityA;
            MicroAPI::RegTensor<float> probabilityB;
            MicroAPI::RegTensor<float> denominatorA;
            MicroAPI::RegTensor<float> denominatorB;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                gateHalfA, gate + i * kElementsPerReg);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                gateHalfB, gate + (i + 1U) * kElementsPerReg);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                upHalfA, up + i * kElementsPerReg);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                upHalfB, up + (i + 1U) * kElementsPerReg);
            MicroAPI::Cast<float, half, kCastHalfToFloat>(
                gateFloatA, gateHalfA, mask);
            MicroAPI::Cast<float, half, kCastHalfToFloat>(
                gateFloatB, gateHalfB, mask);
            MicroAPI::Cast<float, half, kCastHalfToFloat>(
                upFloatA, upHalfA, mask);
            MicroAPI::Cast<float, half, kCastHalfToFloat>(
                upFloatB, upHalfB, mask);
            MicroAPI::Muls(probabilityA, gateFloatA, -1.0f, mask);
            MicroAPI::Muls(probabilityB, gateFloatB, -1.0f, mask);
            MicroAPI::Exp(probabilityA, probabilityA, mask);
            MicroAPI::Exp(probabilityB, probabilityB, mask);
            MicroAPI::Adds(denominatorA, probabilityA, 1.0f, mask);
            MicroAPI::Adds(denominatorB, probabilityB, 1.0f, mask);
            MicroAPI::Duplicate(probabilityA, 1.0f, mask);
            MicroAPI::Duplicate(probabilityB, 1.0f, mask);
            MicroAPI::Div(probabilityA, probabilityA, denominatorA, mask);
            MicroAPI::Div(probabilityB, probabilityB, denominatorB, mask);
            MicroAPI::Mul(probabilityA, probabilityA, gateFloatA, mask);
            MicroAPI::Mul(probabilityB, probabilityB, gateFloatB, mask);
            MicroAPI::Mul(probabilityA, probabilityA, upFloatA, mask);
            MicroAPI::Mul(probabilityB, probabilityB, upFloatB, mask);
            MicroAPI::Cast<half, float, kCastFloatToHalf>(
                outputHalfA, probabilityA, mask);
            MicroAPI::Cast<half, float, kCastFloatToHalf>(
                outputHalfB, probabilityB, mask);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                output + i * kElementsPerReg, outputHalfA, mask);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                output + (i + 1U) * kElementsPerReg, outputHalfB, mask);
        }
    }
}

__aicore__ inline void SwiGLUDirect(
    GM_ADDR gate, GM_ADDR up, GM_ADDR y,
    uint32_t totalElements, uint32_t blockIdx, uint32_t blockDim)
{
    const uint32_t blockElements = totalElements / blockDim;
    const uint64_t blockOffset =
        static_cast<uint64_t>(blockIdx) * blockElements;
    __gm__ half *gateGm = reinterpret_cast<__gm__ half *>(gate) + blockOffset;
    __gm__ half *upGm = reinterpret_cast<__gm__ half *>(up) + blockOffset;
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y) + blockOffset;

    __ubuf__ half *gateUb = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *upUb = gateUb + kBufferCount * kTileElements;
    __ubuf__ half *yUb = upUb + kBufferCount * kTileElements;
    const uint32_t tileCount =
        (blockElements + kTileElements - 1U) / kTileElements;

    const uint32_t firstCount =
        blockElements < kTileElements ? blockElements : kTileElements;
    copy_gm_to_ubuf(gateUb, gateGm, 0, 1,
        static_cast<uint16_t>(firstCount / 16U), 0, 0);
    copy_gm_to_ubuf(upUb, upGm, 0, 1,
        static_cast<uint16_t>(firstCount / 16U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t tile = 0; tile < tileCount; ++tile) {
        const uint32_t slot = tile & 1U;
        const uint32_t offset = tile * kTileElements;
        const uint32_t count = blockElements - offset < kTileElements ?
            blockElements - offset : kTileElements;
        const uint32_t nextTile = tile + 1U;
        if (nextTile < tileCount) {
            const uint32_t nextSlot = nextTile & 1U;
            const uint32_t nextOffset = nextTile * kTileElements;
            const uint32_t nextCount =
                blockElements - nextOffset < kTileElements ?
                blockElements - nextOffset : kTileElements;
            if (tile > 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            copy_gm_to_ubuf(gateUb + nextSlot * kTileElements,
                gateGm + nextOffset, 0, 1,
                static_cast<uint16_t>(nextCount / 16U), 0, 0);
            copy_gm_to_ubuf(upUb + nextSlot * kTileElements,
                upGm + nextOffset, 0, 1,
                static_cast<uint16_t>(nextCount / 16U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        SwiGLUTile(yUb + slot * kTileElements,
            gateUb + slot * kTileElements,
            upUb + slot * kTileElements, count);
        const bool slotWillBeReused = tile + kBufferCount < tileCount;
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        copy_ubuf_to_gm(yGm + offset, yUb + slot * kTileElements,
            0, 1, static_cast<uint16_t>(count / 16U), 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}
}  // namespace

#ifndef QWEN35_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void swi_glu(
    GM_ADDR gate, GM_ADDR up, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    SwiGLUDirect(gate, up, y, tilingData.totalElements,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim);
}
#endif
