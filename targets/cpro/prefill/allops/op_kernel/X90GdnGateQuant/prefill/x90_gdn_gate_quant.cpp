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

    // Split dataBuf (MTE2/MTE3 streaming buffers) from metaBuf (scalar-read metadata) so compiler
    // auto-sync never emits WAIT_FLAGI.MTE3.S #7 or MTE2.S #7 stalls on the main tile loop!
    TPipe pipe;
    TBuf<TPosition::VECCALC> dataBuf, metaBuf;
    pipe.InitBuffer(dataBuf, 80 * 1024);
    pipe.InitBuffer(metaBuf, 8 * 1024);

    auto xBase = dataBuf.Get<half>();
    auto zBase = xBase[2 * kTileElems];
    auto cBase = zBase[2 * kTileElems].ReinterpretCast<int8_t>();
    auto gammaH = metaBuf.Get<half>();
    auto scalesAll = gammaH[kHeadDim].ReinterpretCast<float>();
    auto maxima = scalesAll[kMaxTokens];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].ReinterpretCast<uint32_t>();
    auto headInv = selector[64].ReinterpretCast<float>();    // 64 floats (2 tokens * 32 heads)
    auto scalesPad = headInv[64];                            // 128 tiles * 8 floats (32B aligned per tile)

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
    auto headInvP = reinterpret_cast<__ubuf__ float*>(headInv.GetPhyAddr());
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

        // Pass 1a: Compute sum-of-squares for all 64 heads (2 tokens * 32 heads) and run ONE
        // batched 64-lane Sqrt + Div for inv = 1 / sqrt(mean + eps) (direct scalar lane-0 store!).
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<float> allSums, invD, eps, one, x0L, x0H, x1L, x1H, sq0, sq1, sum0, sum1;
            Reg::RegTensor<half> p0, p1, p2, p3;
            __ubuf__ half* xpCur = xp;
            #pragma clang loop unroll(disable)
            for (uint16_t h = 0; h < static_cast<uint16_t>(kTileTok * kHeads); h += 2) {
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p0, xpCur);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p1, xpCur + 64);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p2, xpCur + 128);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p3, xpCur + 192);
                xpCur += 256;
                Reg::Cast<float, half, h2f>(x0L, p0, all);
                Reg::Cast<float, half, h2f>(x0H, p1, all);
                Reg::Cast<float, half, h2f>(x1L, p2, all);
                Reg::Cast<float, half, h2f>(x1H, p3, all);
                Reg::Mul(sq0, x0L, x0L, all);
                Reg::Mul(sq1, x1L, x1L, all);
                Reg::MulAddDst(sq0, x0H, x0H, all);
                Reg::MulAddDst(sq1, x1H, x1H, all);
                Reg::ReduceSum(sum0, sq0, all);
                Reg::ReduceSum(sum1, sq1, all);
                Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(headInvP + h, sum0, all);
                Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(headInvP + h + 1, sum1, all);
            }
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::DataCopy(allSums, headInvP);
            Reg::Duplicate(invD, 1.0f / 128.0f, all);
            Reg::Duplicate(eps, 1.0e-6f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Mul(allSums, allSums, invD, all);
            Reg::Add(allSums, allSums, eps, all);
            Reg::Sqrt(allSums, allSums, all);
            Reg::Div(allSums, one, allSums, all);
            Reg::DataCopy(headInvP, allSums, all);
        }
        PipeBarrier<PIPE_V>();

        // Pass 1b: Spill-free 2-head interleaved SiLU(gate) -> RMSNorm*gate -> in-place FP16 + maxAbs.
        // Computing SiLU(z) before loading x drops live VRegs from 22 to 13 -> zero stack spills!
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<half> packed;
            Reg::RegTensor<float> gainLo, gainHi;
            Reg::RegTensor<uint16_t> mask7fff;
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, wPtr);
            Reg::Cast<float, half, h2f>(gainLo, packed, all);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, wPtr + 64);
            Reg::Cast<float, half, h2f>(gainHi, packed, all);

            #pragma clang loop unroll(disable)
            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileTok); ++r) {
                Reg::RegTensor<uint16_t> largest16, mag16, red16;
                Reg::Duplicate(largest16, static_cast<uint16_t>(0), allH);
                __ubuf__ half* xpCur = xp + static_cast<uint32_t>(r) * kWidth;
                __ubuf__ half* zpCur = zp + static_cast<uint32_t>(r) * kWidth;
                __ubuf__ float* invCur = headInvP + static_cast<uint32_t>(r) * kHeads;
                #pragma clang loop unroll(disable)
                for (uint16_t h = 0; h < static_cast<uint16_t>(kHeads); h += 2) {
                    Reg::RegTensor<half> p0, p1, p2, p3;
                    Reg::RegTensor<float> z0L, z0H, z1L, z1H, d0L, d0H, d1L, d1H, inv0, inv1;

                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p0, zpCur);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p1, zpCur + 64);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p2, zpCur + 128);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p3, zpCur + 192);
                    zpCur += 256;
                    Reg::Cast<float, half, h2f>(z0L, p0, all);
                    Reg::Cast<float, half, h2f>(z0H, p1, all);
                    Reg::Cast<float, half, h2f>(z1L, p2, all);
                    Reg::Cast<float, half, h2f>(z1H, p3, all);
                    Reg::Muls(d0L, z0L, -1.0f, all);
                    Reg::Muls(d0H, z0H, -1.0f, all);
                    Reg::Muls(d1L, z1L, -1.0f, all);
                    Reg::Muls(d1H, z1H, -1.0f, all);
                    Reg::Exp(d0L, d0L, all);
                    Reg::Exp(d0H, d0H, all);
                    Reg::Exp(d1L, d1L, all);
                    Reg::Exp(d1H, d1H, all);
                    Reg::Adds(d0L, d0L, 1.0f, all);
                    Reg::Adds(d0H, d0H, 1.0f, all);
                    Reg::Adds(d1L, d1L, 1.0f, all);
                    Reg::Adds(d1H, d1H, 1.0f, all);
                    Reg::Div(z0L, z0L, d0L, all);
                    Reg::Div(z0H, z0H, d0H, all);
                    Reg::Div(z1L, z1L, d1L, all);
                    Reg::Div(z1H, z1H, d1H, all);

                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv0, invCur);
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv1, invCur + 1);
                    invCur += 2;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p0, xpCur);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p1, xpCur + 64);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p2, xpCur + 128);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(p3, xpCur + 192);
                    Reg::Cast<float, half, h2f>(d0L, p0, all);
                    Reg::Cast<float, half, h2f>(d0H, p1, all);
                    Reg::Cast<float, half, h2f>(d1L, p2, all);
                    Reg::Cast<float, half, h2f>(d1H, p3, all);
                    Reg::Mul(d0L, d0L, inv0, all);
                    Reg::Mul(d0H, d0H, inv0, all);
                    Reg::Mul(d1L, d1L, inv1, all);
                    Reg::Mul(d1H, d1H, inv1, all);
                    Reg::Mul(d0L, d0L, gainLo, all);
                    Reg::Mul(d0H, d0H, gainHi, all);
                    Reg::Mul(d1L, d1L, gainLo, all);
                    Reg::Mul(d1H, d1H, gainHi, all);
                    Reg::Mul(d0L, d0L, z0L, all);
                    Reg::Mul(d0H, d0H, z0H, all);
                    Reg::Mul(d1L, d1L, z1L, all);
                    Reg::Mul(d1H, d1H, z1H, all);

                    Reg::Cast<half, float, f2h>(p0, d0L, all);
                    Reg::Cast<half, float, f2h>(p1, d0H, all);
                    Reg::Cast<half, float, f2h>(p2, d1L, all);
                    Reg::Cast<half, float, f2h>(p3, d1H, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur, p0, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 64, p1, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 128, p2, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 192, p3, all);
                    xpCur += 256;

                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)p0, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)p1, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)p2, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)p3, mask7fff, allH);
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
