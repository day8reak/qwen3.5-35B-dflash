#include "x90_dynamic_quant_inline.h"

extern "C" __global__ __aicore__ void x90_gdn_gate_quant(
    GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR codes, GM_ADDR scales,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    constexpr uint32_t kMaxTokens = 256;
    constexpr uint32_t kHeads = 32;
    constexpr uint32_t kHeadDim = 128;
    constexpr uint32_t kWidth = kHeads * kHeadDim;  // 4096
    constexpr uint32_t kTileTok = 2;
    constexpr uint32_t kTileElems = kTileTok * kWidth;  // 8192
    const uint32_t tokens = cfg.tokens;
    if (tokens == 0 || tokens > kMaxTokens || (tokens % kTileTok) != 0) return;
    const uint32_t numTiles = tokens / kTileTok;

    GlobalTensor<half> coreGM, gammaGM, gateGM;
    GlobalTensor<int8_t> codesGM;
    GlobalTensor<float> scalesGM;
    coreGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(core));
    gammaGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma));
    gateGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate));
    codesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    scalesGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));

    // UB layout (~88 KiB <= 128 KiB):
    // xBase[2*8192 half] (32K) | zBase[2*8192 half] (32K) | cBase[2*8192 int8] (16K)
    // gammaH[128 half] (256B) | scalesAll[256 f32] (1K) | maxima..selector (1K) | scalesPad[128*8 f32] (4K)
    TPipe pipe;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work, 90 * 1024);

    auto xBase = work.Get<half>();
    auto zBase = xBase[2 * kTileElems];
    auto cBase = zBase[2 * kTileElems].ReinterpretCast<int8_t>();
    auto gammaH = cBase[2 * kTileElems].ReinterpretCast<half>();
    auto scalesAll = gammaH[kHeadDim].ReinterpretCast<float>();
    auto maxima = scalesAll[kMaxTokens];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].ReinterpretCast<uint32_t>();
    auto scalesPad = selector[64].ReinterpretCast<float>();  // 128 tiles * 8 floats (32B aligned per tile)

    DataCopy(gammaH, gammaGM, kHeadDim);
    SetFlag<HardEvent::MTE2_V>(2);
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    {
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(xBase[0], coreGM[0], kTileElems);
        DataCopy(zBase[0], gateGM[0], kTileElems);
        SetFlag<HardEvent::MTE2_V>(0);
    }
    WaitFlag<HardEvent::MTE2_V>(2);

    auto wPtr = reinterpret_cast<__ubuf__ half*>(gammaH.GetPhyAddr());
    auto mp = reinterpret_cast<__ubuf__ float*>(maxima.GetPhyAddr());
    auto hmp = reinterpret_cast<__ubuf__ half*>(maxima.GetPhyAddr());
    auto cut = reinterpret_cast<__ubuf__ float*>(half63.GetPhyAddr());
    auto ip = reinterpret_cast<__ubuf__ float*>(invbuf.GetPhyAddr());
    auto sflags = reinterpret_cast<__ubuf__ uint32_t*>(selector.GetPhyAddr());
    auto scalesPadP = reinterpret_cast<__ubuf__ uint32_t*>(scalesPad.GetPhyAddr());

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t slot = ti & 1;
        if (ti + 1 < numTiles) {
            const uint32_t nextSlot = (ti + 1) & 1;
            const uint32_t nextOff = (ti + 1) * kTileElems;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            DataCopy(xBase[nextSlot * kTileElems], coreGM[nextOff], kTileElems);
            DataCopy(zBase[nextSlot * kTileElems], gateGM[nextOff], kTileElems);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        auto xp = reinterpret_cast<__ubuf__ half*>(xBase[slot * kTileElems].GetPhyAddr());
        auto zp = reinterpret_cast<__ubuf__ half*>(zBase[slot * kTileElems].GetPhyAddr());
        auto op = reinterpret_cast<__ubuf__ int8_t*>(cBase[slot * kTileElems].GetPhyAddr());

        // Single-pass fused RMSNorm(128) + SiLU(gate) -> in-place FP16 in xp + exact token-level FP16 maxAbs.
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<half> packed;
            Reg::RegTensor<float> gainLo, gainHi, one, invD, eps;
            Reg::RegTensor<uint16_t> mask7fff;
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(invD, 1.0f / 128.0f, all);
            Reg::Duplicate(eps, 1.0e-6f, all);
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, wPtr);
            Reg::Cast<float, half, h2f>(gainLo, packed, all);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, wPtr + 64);
            Reg::Cast<float, half, h2f>(gainHi, packed, all);

            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileTok); ++r) {
                Reg::RegTensor<uint16_t> largest16, mag16, red16;
                Reg::Duplicate(largest16, static_cast<uint16_t>(0), allH);
                const uint32_t tokBase = static_cast<uint32_t>(r) * kWidth;
                for (uint16_t h = 0; h < static_cast<uint16_t>(kHeads); ++h) {
                    const uint32_t off = tokBase + static_cast<uint32_t>(h) * kHeadDim;
                    Reg::RegTensor<float> xLo, xHi, sq, sum, inv, act, denom;

                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, xp + off);
                    Reg::Cast<float, half, h2f>(xLo, packed, all);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, xp + off + 64);
                    Reg::Cast<float, half, h2f>(xHi, packed, all);

                    Reg::Mul(sq, xLo, xLo, all);
                    Reg::MulAddDst(sq, xHi, xHi, all);
                    Reg::ReduceSum(sum, sq, all);
                    Reg::Duplicate(inv, sum, all);
                    Reg::Mul(inv, inv, invD, all);
                    Reg::Add(inv, inv, eps, all);
                    Reg::Sqrt(inv, inv, all);
                    Reg::Div(inv, one, inv, all);

                    // Low 64 channels
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, zp + off);
                    Reg::Cast<float, half, h2f>(act, packed, all);
                    Reg::Muls(denom, act, -1.0f, all);
                    Reg::Exp(denom, denom, all);
                    Reg::Adds(denom, denom, 1.0f, all);
                    Reg::Div(act, act, denom, all);
                    Reg::Mul(xLo, xLo, inv, all);
                    Reg::Mul(xLo, xLo, gainLo, all);
                    Reg::Mul(xLo, xLo, act, all);
                    Reg::Cast<half, float, f2h>(packed, xLo, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xp + off, packed, all);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)packed, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);

                    // High 64 channels
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, zp + off + 64);
                    Reg::Cast<float, half, h2f>(act, packed, all);
                    Reg::Muls(denom, act, -1.0f, all);
                    Reg::Exp(denom, denom, all);
                    Reg::Adds(denom, denom, 1.0f, all);
                    Reg::Div(act, act, denom, all);
                    Reg::Mul(xHi, xHi, inv, all);
                    Reg::Mul(xHi, xHi, gainHi, all);
                    Reg::Mul(xHi, xHi, act, all);
                    Reg::Cast<half, float, f2h>(packed, xHi, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xp + off + 64, packed, all);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)packed, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                }
                Reg::ReduceMax(red16, largest16, allH);
                Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp + r, red16, allH);
            }
        }
        PipeBarrier<PIPE_V>();

        X90DynQuant::ComputeExactScales(kTileTok, hmp, mp, scalesPadP + ti * 8, cut, ip, sflags);
        PipeBarrier<PIPE_V>();
        X90DynQuant::QuantizeRowsExact<static_cast<uint16_t>(kTileTok), static_cast<uint16_t>(kWidth)>(
            xp, op, mp, cut, ip, sflags);

        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(codesGM[ti * kTileElems], cBase[slot * kTileElems], kTileElems);
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        scalesAll.SetValue(ti * 2 + 0, scalesPad.GetValue(ti * 8 + 0));
        scalesAll.SetValue(ti * 2 + 1, scalesPad.GetValue(ti * 8 + 1));
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(scalesGM, scalesAll, tokens);
    PipeBarrier<PIPE_ALL>();
}
