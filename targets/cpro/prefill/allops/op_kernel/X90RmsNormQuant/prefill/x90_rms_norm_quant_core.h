#pragma once
#include "x90_dynamic_quant_inline.h"

namespace X90RmsQuant {

template <bool HasGate, bool HasResidualAdd = false>
__aicore__ inline void RunRmsNormQuant(uint32_t rows,
                                       GM_ADDR xAddr, GM_ADDR attnAddr, GM_ADDR deltaAddr, GM_ADDR gateWeightAddr,
                                       GM_ADDR hiddenOut, GM_ADDR codesOut, GM_ADDR scalesOut, GM_ADDR sharedGateOut) {
    constexpr uint32_t kMaxRows = 256;
    constexpr uint32_t kWidth = 2048;
    constexpr uint32_t kTileRows = HasResidualAdd ? 4 : 8;
    constexpr uint32_t kTileElems = kTileRows * kWidth;
    if (rows == 0 || rows > kMaxRows || (rows % kTileRows) != 0) return;
    const uint32_t numTiles = rows / kTileRows;

    GlobalTensor<half> input, attnGM, deltaGM, gateWGM, hiddenOutGM, sharedGateGM;
    GlobalTensor<int8_t> codesGM;
    GlobalTensor<float> scalesGM;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr));
    deltaGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(deltaAddr));
    codesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesOut));
    scalesGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scalesOut));
    if constexpr (HasResidualAdd) {
        attnGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attnAddr));
        hiddenOutGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(hiddenOut));
    }
    if constexpr (HasGate) {
        gateWGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateWeightAddr));
        sharedGateGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGateOut));
    }

    // Split TBufs: dataBuf holds MTE2/MTE3 row buffers, metaBuf holds scalar-read metadata
    // (sflags, scalePad, scalesAll, gatesAll) so --cce-auto-sync never aliases hiddenOutGM MTE3
    // with scalar reads (eliminates WAIT_FLAGI.MTE3.S #7 stall on X90AddRmsNormQuantGate).
    // HasResidualAdd=false (kTileRows=8): dataBuf=112K + metaBuf=11K = 123K <= 128K
    // HasResidualAdd=true  (kTileRows=4): dataBuf=96K  + metaBuf=19K = 115K <= 128K
    constexpr uint32_t kMaxTiles = kMaxRows / kTileRows;
    constexpr uint32_t kDataBytes = (HasResidualAdd ? (4 * kTileElems * 2 + 2 * kTileElems)
                                                    : (2 * kTileElems * 2 + 2 * kTileElems))
                                  + 2 * kWidth * sizeof(float);
    constexpr uint32_t kMetaBytes = (kMaxRows + kMaxRows / 2 + 64 * 4 + kMaxTiles * 64) * sizeof(float);
    static_assert(kDataBytes + kMetaBytes <= 128 * 1024, "KirinX90 UB capacity 128 KiB");
    TPipe pipe;
    TBuf<TPosition::VECCALC> dataBuf, metaBuf;
    pipe.InitBuffer(dataBuf, kDataBytes);
    pipe.InitBuffer(metaBuf, kMetaBytes);

    auto hBase = dataBuf.Get<half>();
    auto aBase = hBase[2 * kTileElems];
    auto cBase = (HasResidualAdd ? aBase[2 * kTileElems] : hBase[2 * kTileElems]).template ReinterpretCast<int8_t>();
    auto gamma = cBase[2 * kTileElems].template ReinterpretCast<float>();
    auto gateW = gamma[kWidth];

    auto scalesAll = metaBuf.Get<float>();
    auto gatesAll = scalesAll[kMaxRows].template ReinterpretCast<half>();
    auto maxima = scalesAll[kMaxRows + kMaxRows / 2];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].template ReinterpretCast<uint32_t>();
    auto scalesPad = selector[64].template ReinterpretCast<float>();

    // Load delta (and gate_weight if HasGate) once into UB.
    DataCopy(hBase[0], deltaGM, kWidth);
    if constexpr (HasGate) {
        DataCopy(hBase[kWidth], gateWGM, kWidth);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(gamma, hBase[0], RoundMode::CAST_NONE, kWidth);
    if constexpr (HasGate) {
        Cast(gateW, hBase[kWidth], RoundMode::CAST_NONE, kWidth);
    }
    PipeBarrier<PIPE_V>();
    Adds(gamma, gamma, 1.0f, kWidth);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    if constexpr (HasResidualAdd) {
        SetFlag<HardEvent::MTE3_MTE2>(2);
        SetFlag<HardEvent::MTE3_MTE2>(3);
    }

    auto gammaPtr = (__ubuf__ float*)gamma.GetPhyAddr();
    auto gateWPtr = (__ubuf__ float*)gateW.GetPhyAddr();
    auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
    auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
    auto cut = (__ubuf__ float*)half63.GetPhyAddr();
    auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
    auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();
    auto scalesPadP = (__ubuf__ uint32_t*)scalesPad.GetPhyAddr();

    {
        WaitFlag<HardEvent::V_MTE2>(0);
        if constexpr (HasResidualAdd) {
            WaitFlag<HardEvent::MTE3_MTE2>(2);
        }
        DataCopy(hBase[0], input[0], kTileElems);
        if constexpr (HasResidualAdd) {
            DataCopy(aBase[0], attnGM[0], kTileElems);
        }
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t t = 0; t < numTiles; ++t) {
        const uint32_t slot = t & 1;
        if (t + 1 < numTiles) {
            const uint32_t nextSlot = (t + 1) & 1;
            const uint32_t nextOff = (t + 1) * kTileElems;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            if constexpr (HasResidualAdd) {
                WaitFlag<HardEvent::MTE3_MTE2>(2 + nextSlot);
            }
            DataCopy(hBase[nextSlot * kTileElems], input[nextOff], kTileElems);
            if constexpr (HasResidualAdd) {
                DataCopy(aBase[nextSlot * kTileElems], attnGM[nextOff], kTileElems);
            }
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        auto xp = (__ubuf__ half*)hBase[slot * kTileElems].GetPhyAddr();
        auto ap = (__ubuf__ half*)aBase[slot * kTileElems].GetPhyAddr();
        auto op = (__ubuf__ int8_t*)cBase[slot * kTileElems].GetPhyAddr();
        auto gateOutPtr = (__ubuf__ uint16_t*)gatesAll[t * kTileRows].GetPhyAddr();

        // Pass 1: Optional FP16 residual add (stored to ap) + register-fused FP32 RMSNorm
        // -> in-place FP16 normalized (in xp) + exact FP16 maxAbs (+ optional shared_gate).
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> invWidth, eps, one, clamp20;
            Reg::RegTensor<uint16_t> mask7fff;
            Reg::Duplicate(invWidth, 1.0f / static_cast<float>(kWidth), all);
            Reg::Duplicate(eps, 0.000001f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
            if constexpr (HasGate) {
                Reg::Duplicate(clamp20, 20.0f, all);
            }

            #pragma clang loop unroll(disable)
            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileRows); ++r) {
                const uint32_t offset = r * kWidth;
                Reg::RegTensor<float> part, val0, val1, sum, scale;
                Reg::RegTensor<half> hv0, hv1;
                Reg::Duplicate(part, 0.0f, all);
                __ubuf__ half* xpCur = xp + offset;
                __ubuf__ half* apCur = ap + offset;
                #pragma clang loop unroll(disable)
                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 128) {
                    if constexpr (HasResidualAdd) {
                        Reg::RegTensor<half> ha0, ha1, hs0, hs1;
                        Reg::RegTensor<float> va0, va1;
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, xpCur);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, xpCur + 64);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(ha0, apCur);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(ha1, apCur + 64);
                        Reg::Cast<float, half, h2f>(val0, hv0, all);
                        Reg::Cast<float, half, h2f>(val1, hv1, all);
                        Reg::Cast<float, half, h2f>(va0, ha0, all);
                        Reg::Cast<float, half, h2f>(va1, ha1, all);
                        Reg::Add(val0, val0, va0, all);
                        Reg::Add(val1, val1, va1, all);
                        Reg::Cast<half, float, f2h>(hs0, val0, all);
                        Reg::Cast<half, float, f2h>(hs1, val1, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur, hs0, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 64, hs1, all);
                        Reg::Cast<float, half, h2f>(val0, hs0, all);
                        Reg::Cast<float, half, h2f>(val1, hs1, all);
                    } else {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, xpCur);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, xpCur + 64);
                        Reg::Cast<float, half, h2f>(val0, hv0, all);
                        Reg::Cast<float, half, h2f>(val1, hv1, all);
                    }
                    xpCur += 128;
                    apCur += 128;
                    Reg::MulAddDst(part, val0, val0, all);
                    Reg::MulAddDst(part, val1, val1, all);
                }
                if constexpr (HasResidualAdd) {
                    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                }
                Reg::ReduceSum(sum, part, all);
                Reg::Duplicate(scale, sum, all);
                Reg::Mul(scale, scale, invWidth, all);
                Reg::Add(scale, scale, eps, all);
                Reg::Sqrt(scale, scale, all);
                Reg::Div(scale, one, scale, all);

                Reg::RegTensor<uint16_t> largest16, mag16, red16;
                Reg::Duplicate(largest16, static_cast<uint16_t>(0), allH);
                Reg::RegTensor<float> dotSum;
                if constexpr (HasGate) {
                    Reg::Duplicate(dotSum, 0.0f, all);
                }

                xpCur = xp + offset;
                apCur = ap + offset;
                __ubuf__ float* gCur = gammaPtr;
                __ubuf__ float* gwCur = gateWPtr;
                #pragma clang loop unroll(disable)
                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 128) {
                    Reg::RegTensor<float> g0, g1;
                    if constexpr (HasResidualAdd) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, apCur);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, apCur + 64);
                    } else {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, xpCur);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, xpCur + 64);
                    }
                    Reg::LoadAlign(g0, gCur);
                    Reg::LoadAlign(g1, gCur + 64);
                    Reg::Cast<float, half, h2f>(val0, hv0, all);
                    Reg::Cast<float, half, h2f>(val1, hv1, all);
                    Reg::Mul(val0, val0, scale, all);
                    Reg::Mul(val1, val1, scale, all);
                    Reg::Mul(val0, val0, g0, all);
                    Reg::Mul(val1, val1, g1, all);
                    Reg::Cast<half, float, f2h>(hv0, val0, all);
                    Reg::Cast<half, float, f2h>(hv1, val1, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur, hv0, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xpCur + 64, hv1, all);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv0, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv1, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    if constexpr (HasGate) {
                        Reg::RegTensor<float> nf0, nf1, gw0, gw1;
                        Reg::LoadAlign(gw0, gwCur);
                        Reg::LoadAlign(gw1, gwCur + 64);
                        Reg::Cast<float, half, h2f>(nf0, hv0, all);
                        Reg::Cast<float, half, h2f>(nf1, hv1, all);
                        Reg::MulAddDst(dotSum, nf0, gw0, all);
                        Reg::MulAddDst(dotSum, nf1, gw1, all);
                        gwCur += 128;
                    }
                    xpCur += 128;
                    apCur += 128;
                    gCur += 128;
                }
                Reg::ReduceMax(red16, largest16, allH);
                Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp + r, red16, allH);

                if constexpr (HasGate) {
                    Reg::RegTensor<float> dotRed, dotF, dotArg, dotSig;
                    Reg::RegTensor<half> dotH, dotSigH;
                    Reg::MaskReg dotValid;
                    Reg::ReduceSum(dotRed, dotSum, all);
                    Reg::Cast<half, float, f2h>(dotH, dotRed, all);
                    Reg::Cast<float, half, h2f>(dotF, dotH, all);
                    Reg::Compare<float, CMPMODE::EQ>(dotValid, dotF, dotF, all);
                    Reg::Muls(dotArg, dotF, -1.0f, all);
                    Reg::Min(dotArg, dotArg, clamp20, all);
                    Reg::Exp(dotArg, dotArg, all);
                    Reg::Adds(dotArg, dotArg, 1.0f, all);
                    Reg::Div(dotSig, one, dotArg, all);
                    Reg::Select(dotSig, dotSig, dotF, dotValid);
                    Reg::Cast<half, float, f2h>(dotSigH, dotSig, all);
                    Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
                        gateOutPtr + r, (Reg::RegTensor<uint16_t>&)dotSigH, allH);
                }
            }
        }
        if constexpr (HasResidualAdd) {
            SetFlag<HardEvent::V_MTE3>(2 + slot);
            WaitFlag<HardEvent::V_MTE3>(2 + slot);
            DataCopy(hiddenOutGM[t * kTileElems], aBase[slot * kTileElems], kTileElems);
            SetFlag<HardEvent::MTE3_MTE2>(2 + slot);
        }
        PipeBarrier<PIPE_V>();

        // Pass 2 & Pass 3: Exact DynamicQuant scales + INT8 codes (scales stored to scalesPad[t*64],
        // compacted once after tile loop to eliminate per-tile V->S stalls!).
        X90DynQuant::ComputeExactScales(kTileRows, hmp, mp, scalesPadP + t * 64, cut, ip, sflags);
        PipeBarrier<PIPE_V>();
        X90DynQuant::QuantizeRowsExact<static_cast<uint16_t>(kTileRows), static_cast<uint16_t>(kWidth)>(
            xp, op, mp, cut, ip, sflags);

        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(codesGM[t * kTileElems], cBase[slot * kTileElems], kTileElems);
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    if constexpr (HasResidualAdd) {
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(3);
    }
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (uint32_t t = 0; t < numTiles; ++t) {
        for (uint32_t r = 0; r < kTileRows; ++r) {
            scalesAll.SetValue(t * kTileRows + r, scalesPad.GetValue(t * 64 + r));
        }
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scalesGM, scalesAll, rows);
    if constexpr (HasGate) {
        DataCopy(sharedGateGM, gatesAll, rows);
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace X90RmsQuant
