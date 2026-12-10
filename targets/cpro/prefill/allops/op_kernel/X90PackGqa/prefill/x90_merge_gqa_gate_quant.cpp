#include "x90_dynamic_quant_inline.h"

extern "C" __global__ __aicore__ void x90_merge_gqa_gate_quant(
    GM_ADDR firstAddr, GM_ADDR secondAddr, GM_ADDR gateAddr,
    GM_ADDR codesOut, GM_ADDR scalesOut, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    constexpr uint32_t kMaxTokens = 256;
    constexpr uint32_t kWidth = 4096;
    constexpr uint32_t kTileTok = 2;
    constexpr uint32_t kTileElems = kTileTok * kWidth;  // 8192
    const uint32_t tokens = cfg.tokens;
    if (tokens == 0 || tokens > kMaxTokens || (tokens % kTileTok) != 0) return;
    const uint32_t numTiles = tokens / kTileTok;

    GlobalTensor<half> firstGM, secondGM, gateGM;
    GlobalTensor<int8_t> codesGM;
    GlobalTensor<float> scalesGM;
    firstGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(firstAddr));
    secondGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(secondAddr));
    gateGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateAddr));
    codesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesOut));
    scalesGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scalesOut));

    // UB layout (~82 KiB <= 128 KiB):
    // mBase[2*8192 half] (32K) | gBase[2*8192 half] (32K) | cBase[2*8192 int8] (16K)
    // scalesAll[256 f32] (1K) | maxima[64] + half63[64] + invbuf[64] + selector[64] (1K)
    TPipe pipe;
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work, 84 * 1024);

    auto mBase = work.Get<half>();
    auto gBase = mBase[2 * kTileElems];
    auto cBase = gBase[2 * kTileElems].ReinterpretCast<int8_t>();
    auto scalesAll = cBase[2 * kTileElems].ReinterpretCast<float>();
    auto maxima = scalesAll[kMaxTokens];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].ReinterpretCast<uint32_t>();
    auto scaleTmp = selector[64].ReinterpretCast<float>();

    const DataCopyParams gatherHeads{8, 16, static_cast<uint16_t>((tokens - 1) * 16), 0};

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    {
        WaitFlag<HardEvent::V_MTE2>(0);
        for (uint32_t r = 0; r < kTileTok; ++r) {
            DataCopy(mBase[r * kWidth], firstGM[r * 256], gatherHeads);
            DataCopy(mBase[r * kWidth + 2048], secondGM[r * 256], gatherHeads);
        }
        DataCopy(gBase[0], gateGM[0], kTileElems);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    auto mp = reinterpret_cast<__ubuf__ float*>(maxima.GetPhyAddr());
    auto hmp = reinterpret_cast<__ubuf__ half*>(maxima.GetPhyAddr());
    auto cut = reinterpret_cast<__ubuf__ float*>(half63.GetPhyAddr());
    auto ip = reinterpret_cast<__ubuf__ float*>(invbuf.GetPhyAddr());
    auto sflags = reinterpret_cast<__ubuf__ uint32_t*>(selector.GetPhyAddr());
    auto scaleTmpP = reinterpret_cast<__ubuf__ uint32_t*>(scaleTmp.GetPhyAddr());

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t slot = ti & 1;
        if (ti + 1 < numTiles) {
            const uint32_t nextSlot = (ti + 1) & 1;
            const uint32_t nextTok0 = (ti + 1) * kTileTok;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            for (uint32_t r = 0; r < kTileTok; ++r) {
                const uint32_t tok = nextTok0 + r;
                DataCopy(mBase[nextSlot * kTileElems + r * kWidth], firstGM[tok * 256], gatherHeads);
                DataCopy(mBase[nextSlot * kTileElems + r * kWidth + 2048], secondGM[tok * 256], gatherHeads);
            }
            DataCopy(gBase[nextSlot * kTileElems], gateGM[nextTok0 * kWidth], kTileElems);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        auto xp = reinterpret_cast<__ubuf__ half*>(mBase[slot * kTileElems].GetPhyAddr());
        auto gp = reinterpret_cast<__ubuf__ half*>(gBase[slot * kTileElems].GetPhyAddr());
        auto op = reinterpret_cast<__ubuf__ int8_t*>(cBase[slot * kTileElems].GetPhyAddr());

        // Pass 1: Exact X90Sigmoid(gate) -> FP16 * merged -> FP16 in-place in xp + token-level FP16 maxAbs.
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<float> one, clamp20;
            Reg::RegTensor<uint16_t> mask7fff;
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(clamp20, 20.0f, all);
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);

            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileTok); ++r) {
                Reg::RegTensor<uint16_t> largest16, mag16, red16;
                Reg::Duplicate(largest16, static_cast<uint16_t>(0), allH);
                const uint32_t tokOff = static_cast<uint32_t>(r) * kWidth;
                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 64) {
                    Reg::RegTensor<half> hm, hg, hsig, hy;
                    Reg::RegTensor<float> fm, fg, arg, sig, yv;
                    Reg::MaskReg valid;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hg, gp + tokOff + col);
                    Reg::Cast<float, half, h2f>(fg, hg, all);
                    Reg::Compare<float, CMPMODE::EQ>(valid, fg, fg, all);
                    Reg::Muls(arg, fg, -1.0f, all);
                    Reg::Min(arg, arg, clamp20, all);
                    Reg::Exp(arg, arg, all);
                    Reg::Adds(arg, arg, 1.0f, all);
                    Reg::Div(sig, one, arg, all);
                    Reg::Select(sig, sig, fg, valid);
                    Reg::Cast<half, float, f2h>(hsig, sig, all);
                    Reg::Cast<float, half, h2f>(sig, hsig, all);

                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hm, xp + tokOff + col);
                    Reg::Cast<float, half, h2f>(fm, hm, all);
                    Reg::Mul(yv, fm, sig, all);
                    Reg::Cast<half, float, f2h>(hy, yv, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xp + tokOff + col, hy, all);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hy, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                }
                Reg::ReduceMax(red16, largest16, allH);
                Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp + r, red16, allH);
            }
        }
        PipeBarrier<PIPE_V>();

        X90DynQuant::ComputeExactScales(kTileTok, hmp, mp, scaleTmpP, cut, ip, sflags);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        for (uint32_t r = 0; r < kTileTok; ++r) {
            scalesAll.SetValue(ti * kTileTok + r, scaleTmp.GetValue(r));
        }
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
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(scalesGM, scalesAll, tokens);
    PipeBarrier<PIPE_ALL>();
}
