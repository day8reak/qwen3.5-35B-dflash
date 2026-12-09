#include "kernel_operator.h"
#define UB_SIZE 131072
#define ceil_div(a, b) ((a)+(b)-1)/(b)

extern "C" __global__ __aicore__ void silu_patch(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    using namespace AscendC;
    const uint32_t data_size = tiling_data.size;
    if (data_size == 0) return;

    constexpr uint32_t tile = 8192;
    constexpr uint32_t slotElems = tile + 64;
    GlobalTensor<half> xGm, zGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), data_size);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), data_size);

    TPipe pipe;
    TBuf<TPosition::VECCALC> UbBuf;
    pipe.InitBuffer(UbBuf, 4 * slotElems * sizeof(half));
    auto hBase = UbBuf.Get<half>();
    LocalTensor<half> inBuf[2] = {hBase[0], hBase[slotElems]};
    LocalTensor<half> outBuf[2] = {hBase[2 * slotElems], hBase[3 * slotElems]};

    const uint32_t numTiles = (data_size + tile - 1) / tile;
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    {
        const uint32_t c0 = data_size < tile ? data_size : tile;
        const uint32_t r0 = (c0 + 15) / 16 * 16;
        WaitFlag<HardEvent::V_MTE2>(0);
        if (c0 == r0) {
            DataCopy<half>(inBuf[0], xGm[0], c0);
        } else {
            DataCopyParams p{1, static_cast<uint16_t>(c0 * sizeof(half)), 0, 0};
            DataCopyPadParams pad{true, 0, static_cast<uint8_t>(r0 - c0), 0};
            DataCopyPad(inBuf[0], xGm[0], p, pad);
        }
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
        const uint32_t slot = tIdx & 1;
        const uint32_t pos = tIdx * tile;
        const uint32_t count = (data_size - pos < tile) ? (data_size - pos) : tile;
        if (tIdx + 1 < numTiles) {
            const uint32_t nextSlot = (tIdx + 1) & 1;
            const uint32_t nextPos = (tIdx + 1) * tile;
            const uint32_t nextCount = (data_size - nextPos < tile) ? (data_size - nextPos) : tile;
            const uint32_t nextRounded = (nextCount + 15) / 16 * 16;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            if (nextCount == nextRounded) {
                DataCopy<half>(inBuf[nextSlot], xGm[nextPos], nextCount);
            } else {
                DataCopyParams p{1, static_cast<uint16_t>(nextCount * sizeof(half)), 0, 0};
                DataCopyPadParams pad{true, 0, static_cast<uint8_t>(nextRounded - nextCount), 0};
                DataCopyPad(inBuf[nextSlot], xGm[nextPos], p, pad);
            }
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        const uint16_t vecElems = static_cast<uint16_t>(((count + 63) / 64) * 64);
        auto xp = (__ubuf__ half *)inBuf[slot].GetPhyAddr();
        auto zp = (__ubuf__ half *)outBuf[slot].GetPhyAddr();
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<half> hx, hz;
            Reg::RegTensor<float> xf, denom, res;
            for (uint16_t j = 0; j < vecElems; j += 64) {
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, xp + j);
                Reg::Cast<float, half, h2f>(xf, hx, all);
                Reg::Muls(denom, xf, -1.0f, all);
                Reg::Exp(denom, denom, all);
                Reg::Adds(denom, denom, 1.0f, all);
                Reg::Div(res, xf, denom, all);
                Reg::Cast<half, float, f2h>(hz, res, all);
                Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(zp + j, hz, all);
            }
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        const uint32_t rounded = (count + 15) / 16 * 16;
        if (count == rounded) {
            DataCopy<half>(zGm[pos], outBuf[slot], count);
        } else {
            DataCopyParams p{1, static_cast<uint16_t>(count * sizeof(half)), 0, 0};
            DataCopyPad(zGm[pos], outBuf[slot], p);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}