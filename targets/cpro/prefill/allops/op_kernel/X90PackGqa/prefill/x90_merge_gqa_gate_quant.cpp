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

    // Split dataBuf (MTE2/MTE3 streaming) from metaBuf (scalar-read scales/metadata) -> zero MTE3.S #7!
    TPipe pipe;
    TBuf<TPosition::VECCALC> dataBuf, metaBuf;
    pipe.InitBuffer(dataBuf, 80 * 1024);
    pipe.InitBuffer(metaBuf, 8 * 1024);

    auto mBase = dataBuf.Get<half>();
    auto gBase = mBase[2 * kTileElems];
    auto cBase = gBase[2 * kTileElems].ReinterpretCast<int8_t>();
    auto scalesAll = metaBuf.Get<float>();
    auto maxima = scalesAll[kMaxTokens];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].ReinterpretCast<uint32_t>();
    auto scalesPad = selector[64].ReinterpretCast<float>(); // 128 tiles * 8 floats (32B aligned per tile)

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
    auto scalesPadP = reinterpret_cast<__ubuf__ uint32_t*>(scalesPad.GetPhyAddr());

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

            #pragma clang loop unroll(disable)
            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileTok); ++r) {
                Reg::RegTensor<uint16_t> largest16, mag16, red16;
                Reg::Duplicate(largest16, static_cast<uint16_t>(0), allH);
                __ubuf__ half* xpCur = xp + static_cast<uint32_t>(r) * kWidth;
                __ubuf__ half* gpCur = gp + static_cast<uint32_t>(r) * kWidth;
                #pragma clang loop unroll(disable)
                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 256) {
                    Reg::RegTensor<half> h0, h1, h2, h3;
                    Reg::RegTensor<float> fg0, fg1, fg2, fg3, a0, a1, a2, a3;
                    Reg::MaskReg v0, v1, v2, v3;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, gpCur + 0);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, gpCur + 64);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, gpCur + 128);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, gpCur + 192);
                    gpCur += 256;
                    Reg::Cast<float, half, h2f>(fg0, h0, all);
                    Reg::Cast<float, half, h2f>(fg1, h1, all);
                    Reg::Cast<float, half, h2f>(fg2, h2, all);
                    Reg::Cast<float, half, h2f>(fg3, h3, all);
                    Reg::Compare<float, CMPMODE::EQ>(v0, fg0, fg0, all);
                    Reg::Compare<float, CMPMODE::EQ>(v1, fg1, fg1, all);
                    Reg::Compare<float, CMPMODE::EQ>(v2, fg2, fg2, all);
                    Reg::Compare<float, CMPMODE::EQ>(v3, fg3, fg3, all);
                    Reg::Muls(a0, fg0, -1.0f, all);
                    Reg::Muls(a1, fg1, -1.0f, all);
                    Reg::Muls(a2, fg2, -1.0f, all);
                    Reg::Muls(a3, fg3, -1.0f, all);
                    Reg::Min(a0, a0, clamp20, all);
                    Reg::Min(a1, a1, clamp20, all);
                    Reg::Min(a2, a2, clamp20, all);
                    Reg::Min(a3, a3, clamp20, all);
                    Reg::Exp(a0, a0, all);
                    Reg::Exp(a1, a1, all);
                    Reg::Exp(a2, a2, all);
                    Reg::Exp(a3, a3, all);
                    Reg::Adds(a0, a0, 1.0f, all);
                    Reg::Adds(a1, a1, 1.0f, all);
                    Reg::Adds(a2, a2, 1.0f, all);
                    Reg::Adds(a3, a3, 1.0f, all);
                    Reg::Div(a0, one, a0, all);
                    Reg::Div(a1, one, a1, all);
                    Reg::Div(a2, one, a2, all);
                    Reg::Div(a3, one, a3, all);
                    Reg::Select(a0, a0, fg0, v0);
                    Reg::Select(a1, a1, fg1, v1);
                    Reg::Select(a2, a2, fg2, v2);
                    Reg::Select(a3, a3, fg3, v3);
                    Reg::Cast<half, float, f2h>(h0, a0, all);
                    Reg::Cast<half, float, f2h>(h1, a1, all);
                    Reg::Cast<half, float, f2h>(h2, a2, all);
                    Reg::Cast<half, float, f2h>(h3, a3, all);
                    Reg::Cast<float, half, h2f>(a0, h0, all);
                    Reg::Cast<float, half, h2f>(a1, h1, all);
                    Reg::Cast<float, half, h2f>(a2, h2, all);
                    Reg::Cast<float, half, h2f>(a3, h3, all);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xpCur + 0);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xpCur + 64);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, xpCur + 128);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, xpCur + 192);
                    Reg::Cast<float, half, h2f>(fg0, h0, all);
                    Reg::Cast<float, half, h2f>(fg1, h1, all);
                    Reg::Cast<float, half, h2f>(fg2, h2, all);
                    Reg::Cast<float, half, h2f>(fg3, h3, all);
                    Reg::Mul(fg0, fg0, a0, all);
                    Reg::Mul(fg1, fg1, a1, all);
                    Reg::Mul(fg2, fg2, a2, all);
                    Reg::Mul(fg3, fg3, a3, all);
                    Reg::Cast<half, float, f2h>(h0, fg0, all);
                    Reg::Cast<half, float, f2h>(h1, fg1, all);
                    Reg::Cast<half, float, f2h>(h2, fg2, all);
                    Reg::Cast<half, float, f2h>(h3, fg3, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 0, h0, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 64, h1, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 128, h2, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 192, h3, all);
                    xpCur += 256;
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)h0, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)h1, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)h2, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)h3, mask7fff, allH);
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
