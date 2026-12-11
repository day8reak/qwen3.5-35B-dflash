#include "kernel_operator.h"
using namespace AscendC;

template <HardEvent E>
__aicore__ inline void Sync() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}

extern "C" __global__ __aicore__ void x90_sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    if (GetBlockIdx() != 0 || cfg.size == 0) return;
    constexpr uint32_t tile = 8192;
    constexpr uint32_t slotElems = tile + 64;
    GlobalTensor<half> input;
    GlobalTensor<half> output;
    input.SetGlobalBuffer((__gm__ half *)x, cfg.size);
    output.SetGlobalBuffer((__gm__ half *)y, cfg.size);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // Double-buffered in/out halves: 4 * (8192 + 64) * 2 B = ~64.5 KiB <= 128 KiB.
    pipe.InitBuffer(buf, 4 * slotElems * sizeof(half));
    auto base = buf.Get<half>();
    LocalTensor<half> inBuf[2] = {base[0], base[slotElems]};
    LocalTensor<half> outBuf[2] = {base[2 * slotElems], base[3 * slotElems]};

    const uint32_t numTiles = (cfg.size + tile - 1) / tile;
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    {
        const uint32_t c0 = cfg.size < tile ? cfg.size : tile;
        const uint32_t r0 = (c0 + 15) / 16 * 16;
        WaitFlag<HardEvent::V_MTE2>(0);
        if (c0 == r0) {
            DataCopy(inBuf[0], input[0], c0);
        } else {
            DataCopyParams params{1, static_cast<uint16_t>(c0 * sizeof(half)), 0, 0};
            DataCopyPadParams pad{true, 0, static_cast<uint8_t>(r0 - c0), 0};
            DataCopyPad(inBuf[0], input[0], params, pad);
        }
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
        const uint32_t slot = tIdx & 1;
        const uint32_t pos = tIdx * tile;
        uint32_t count = cfg.size - pos;
        if (count > tile) count = tile;
        if (tIdx + 1 < numTiles) {
            const uint32_t nextSlot = (tIdx + 1) & 1;
            const uint32_t nextPos = (tIdx + 1) * tile;
            uint32_t nextCount = cfg.size - nextPos;
            if (nextCount > tile) nextCount = tile;
            const uint32_t nextRounded = (nextCount + 15) / 16 * 16;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            if (nextCount == nextRounded) {
                DataCopy(inBuf[nextSlot], input[nextPos], nextCount);
            } else {
                DataCopyParams params{1, static_cast<uint16_t>(nextCount * sizeof(half)), 0, 0};
                DataCopyPadParams pad{true, 0, static_cast<uint8_t>(nextRounded - nextCount), 0};
                DataCopyPad(inBuf[nextSlot], input[nextPos], params, pad);
            }
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        const uint16_t vecElems = static_cast<uint16_t>(((count + 63) / 64) * 64);
        auto xp = (__ubuf__ half *)inBuf[slot].GetPhyAddr();
        auto yp = (__ubuf__ half *)outBuf[slot].GetPhyAddr();
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> one, clamp20, xf, arg, res;
            Reg::RegTensor<half> hx, hy;
            Reg::MaskReg valid;
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(clamp20, 20.0f, all);
            for (uint16_t j = 0; j < vecElems; j += 64) {
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, xp + j);
                Reg::Cast<float, half, h2f>(xf, hx, all);
                Reg::Compare<float, CMPMODE::EQ>(valid, xf, xf, all);
                Reg::Muls(arg, xf, -1.0f, all);
                Reg::Min(arg, arg, clamp20, all);
                Reg::Exp(arg, arg, all);
                Reg::Adds(arg, arg, 1.0f, all);
                Reg::Div(res, one, arg, all);
                Reg::Select(res, res, xf, valid);
                Reg::Cast<half, float, f2h>(hy, res, all);
                Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp + j, hy, all);
            }
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        const uint32_t rounded = (count + 15) / 16 * 16;
        if (count == rounded) {
            DataCopy(output[pos], outBuf[slot], count);
        } else {
            DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(half)), 0, 0};
            DataCopyPad(output[pos], outBuf[slot], params);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}
