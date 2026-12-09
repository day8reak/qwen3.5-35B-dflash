#pragma once
#include "kernel_operator.h"
using namespace AscendC;

namespace X90RmsQuant {

template <bool HasGate>
__aicore__ inline void RunRmsNormQuant(GM_ADDR xAddr, GM_ADDR deltaAddr, GM_ADDR gateWeightAddr,
                                       GM_ADDR codesOut, GM_ADDR scalesOut, GM_ADDR sharedGateOut) {
    constexpr uint32_t kRows = 64;
    constexpr uint32_t kWidth = 2048;
    constexpr uint32_t kTileRows = 8;
    constexpr uint32_t kTileElems = kTileRows * kWidth;
    constexpr uint32_t kTiles = kRows / kTileRows; // 8

    GlobalTensor<half> input, deltaGM, gateWGM, sharedGateGM;
    GlobalTensor<int8_t> codesGM;
    GlobalTensor<float> scalesGM;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr));
    deltaGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(deltaAddr));
    codesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesOut));
    scalesGM.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scalesOut));
    if constexpr (HasGate) {
        gateWGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateWeightAddr));
        sharedGateGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGateOut));
    }

    // UB layout (~113.5 KiB <= 128 KiB):
    // hBase[2 * 8 * 2048] half (64 KiB) | cBase[2 * 8 * 2048] int8 (32 KiB)
    // gamma[2048] f32 (8 KiB) | gateW[2048] f32 (8 KiB)
    // scalesAll[64] + gatesAll[64 f32 slot] + maxima[64] + half63[64] + invbuf[64] + selector[64] (1.5 KiB)
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 116 * 1024);

    auto hBase = buf.Get<half>();
    auto cBase = hBase[2 * kTileElems].template ReinterpretCast<int8_t>();
    auto gamma = cBase[2 * kTileElems].template ReinterpretCast<float>();
    auto gateW = gamma[kWidth];
    auto scalesAll = gateW[kWidth];
    auto gatesAll = scalesAll[64].template ReinterpretCast<half>();
    auto maxima = scalesAll[128];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].template ReinterpretCast<uint32_t>();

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

    auto gammaPtr = (__ubuf__ float*)gamma.GetPhyAddr();
    auto gateWPtr = (__ubuf__ float*)gateW.GetPhyAddr();
    auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
    auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
    auto cut = (__ubuf__ float*)half63.GetPhyAddr();
    auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
    auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();

    // Prefetch tile 0.
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(hBase[0], input[0], kTileElems);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t t = 0; t < kTiles; ++t) {
        const uint32_t slot = t & 1;
        if (t + 1 < kTiles) {
            const uint32_t nextSlot = (t + 1) & 1;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            DataCopy(hBase[nextSlot * kTileElems], input[(t + 1) * kTileElems], kTileElems);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        auto xp = (__ubuf__ half*)hBase[slot * kTileElems].GetPhyAddr();
        auto op = (__ubuf__ int8_t*)cBase[slot * kTileElems].GetPhyAddr();
        auto scaleP = (__ubuf__ uint32_t*)scalesAll[t * kTileRows].GetPhyAddr();
        auto gateOutPtr = (__ubuf__ uint16_t*)gatesAll[t * kTileRows].GetPhyAddr();

        // Pass 1: Register-fused FP32 RMSNorm -> in-place FP16 normalized + exact FP16 maxAbs (+ optional shared_gate).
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

            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileRows); ++r) {
                const uint32_t offset = r * kWidth;
                Reg::RegTensor<float> part, val, sq, sum, scale;
                Reg::RegTensor<half> hv;
                Reg::Duplicate(part, 0.0f, all);
                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 64) {
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, xp + offset + col);
                    Reg::Cast<float, half, h2f>(val, hv, all);
                    Reg::Mul(sq, val, val, all);
                    Reg::Add(part, part, sq, all);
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

                for (uint16_t col = 0; col < static_cast<uint16_t>(kWidth); col += 64) {
                    Reg::RegTensor<float> g;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, xp + offset + col);
                    Reg::Cast<float, half, h2f>(val, hv, all);
                    Reg::LoadAlign(g, gammaPtr + col);
                    Reg::Mul(val, val, scale, all);
                    Reg::Mul(val, val, g, all);
                    Reg::Cast<half, float, f2h>(hv, val, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xp + offset + col, hv, all);
                    // Even lanes hold the 64 normalized FP16 values; odd lanes are 0 (RegLayout::ZERO).
                    Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv, mask7fff, allH);
                    Reg::Max(largest16, largest16, mag16, allH);
                    if constexpr (HasGate) {
                        Reg::RegTensor<float> nf, gw, prod;
                        Reg::Cast<float, half, h2f>(nf, hv, all);
                        Reg::LoadAlign(gw, gateWPtr + col);
                        Reg::Mul(prod, nf, gw, all);
                        Reg::Add(dotSum, dotSum, prod, all);
                    }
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
        PipeBarrier<PIPE_V>();

        // Pass 2: Exact DynamicQuant IEEE FP32 scale, reciprocal, and tie-handling flags for 8 rows.
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            uint32_t nmask = kTileRows;
            auto active = Reg::UpdateMask<float>(nmask);
            Reg::RegTensor<half> h;
            Reg::RegTensor<float> maxFp, halfFp, sentinel;
            Reg::RegTensor<uint32_t> bits, m, E, signif, num, s6, s7, f6, f7, v, tmp, a, b, c, d, one, zero, hidden,
                q, rem, adj, scaleBits, expR, invBits, extra, flags, seed, minus, selected, sh;
            Reg::MaskReg positive, lowerShift, larger, eq, hasHalf63;
            Reg::Duplicate(hidden, 8388608u, active);
            Reg::Duplicate(one, 1u, active);
            Reg::Duplicate(zero, 0u, active);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, hmp);
            Reg::Cast<float, half, up>(maxFp, h, active);
            Reg::DataCopy(mp, maxFp, active);
            bits = (Reg::RegTensor<uint32_t>&)maxFp;
            Reg::Compare<uint32_t, CMPMODE::NE>(positive, bits, zero, active);
            Reg::ShiftRights(E, bits, static_cast<int16_t>(23), active);
            Reg::Duplicate(tmp, 0x7fffffu, active);
            Reg::And(m, bits, tmp, active);
            Reg::Or(m, m, hidden, active);
            Reg::ShiftRights(signif, m, static_cast<int16_t>(13), active);
            Reg::Duplicate(tmp, 2032u, active);
            Reg::Compare<uint32_t, CMPMODE::GE>(lowerShift, signif, tmp, active);
            Reg::ShiftLefts(s6, m, static_cast<int16_t>(6), active);
            Reg::ShiftLefts(s7, m, static_cast<int16_t>(7), active);
            Reg::Select(num, s6, s7, lowerShift);
            Reg::Adds(v, num, 63u, active);
            Reg::ShiftRights(a, v, static_cast<int16_t>(7), active);
            Reg::ShiftRights(b, v, static_cast<int16_t>(14), active);
            Reg::ShiftRights(c, v, static_cast<int16_t>(21), active);
            Reg::ShiftRights(d, v, static_cast<int16_t>(28), active);
            Reg::Add(q, a, b, active);
            Reg::Add(q, q, c, active);
            Reg::Add(q, q, d, active);
            Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), active);
            Reg::Sub(tmp, tmp, q, active);
            Reg::Sub(rem, v, tmp, active);
            Reg::ShiftRights(adj, rem, static_cast<int16_t>(7), active);
            Reg::Add(adj, adj, rem, active);
            Reg::Adds(adj, adj, 1u, active);
            Reg::ShiftRights(adj, adj, static_cast<int16_t>(7), active);
            Reg::Add(q, q, adj, active);
            Reg::Duplicate(f6, 6u, active);
            Reg::Duplicate(f7, 7u, active);
            Reg::Select(sh, f6, f7, lowerShift);
            Reg::Sub(expR, E, sh, active);
            Reg::ShiftLefts(expR, expR, static_cast<int16_t>(23), active);
            Reg::Sub(tmp, q, hidden, active);
            Reg::Add(scaleBits, expR, tmp, active);
            Reg::Select(scaleBits, scaleBits, zero, positive);
            Reg::DataCopy(scaleP, scaleBits, active);
            Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), active);
            Reg::Sub(tmp, tmp, q, active);
            Reg::Sub(tmp, tmp, num, active);
            Reg::ShiftRights(extra, q, static_cast<int16_t>(18), active);
            Reg::Compare<int32_t, CMPMODE::GT>(hasHalf63, (Reg::RegTensor<int32_t>&)tmp, (Reg::RegTensor<int32_t>&)extra, active);
            Reg::Muls(halfFp, maxFp, 0.5f, active);
            Reg::Duplicate(sentinel, -1.f, active);
            Reg::Select(halfFp, halfFp, sentinel, hasHalf63);
            Reg::DataCopy(cut, halfFp, active);
            Reg::Duplicate(tmp, 127u, active);
            Reg::And(a, signif, tmp, active);
            Reg::ShiftRights(b, signif, static_cast<int16_t>(7), active);
            Reg::Add(a, a, b, active);
            Reg::Compare<uint32_t, CMPMODE::EQ>(eq, a, tmp, active);
            Reg::Select(flags, one, zero, eq);
            Reg::Select(flags, flags, one, positive);
            Reg::DataCopy(sflags, flags, active);
            Reg::Duplicate(a, 2032u, active);
            Reg::Duplicate(b, 4064u, active);
            Reg::Compare<uint32_t, CMPMODE::LE>(lowerShift, signif, a, active);
            Reg::Select(seed, a, b, lowerShift);
            Reg::Sub(rem, seed, signif, active);
            Reg::Duplicate(q, 1u, active);
            for (uint16_t bit = 0; bit < 23; ++bit) {
                Reg::ShiftLefts(rem, rem, static_cast<int16_t>(1), active);
                Reg::Compare<uint32_t, CMPMODE::GE>(larger, rem, signif, active);
                Reg::Sub(minus, rem, signif, active);
                Reg::Select(rem, minus, rem, larger);
                Reg::Select(selected, one, zero, larger);
                Reg::ShiftLefts(q, q, static_cast<int16_t>(1), active);
                Reg::Or(q, q, selected, active);
            }
            Reg::ShiftLefts(rem, rem, static_cast<int16_t>(1), active);
            Reg::Compare<uint32_t, CMPMODE::GT>(larger, rem, signif, active);
            Reg::Select(adj, one, zero, larger);
            Reg::Add(q, q, adj, active);
            Reg::Duplicate(a, 260u, active);
            Reg::Duplicate(b, 259u, active);
            Reg::Select(expR, a, b, lowerShift);
            Reg::Sub(expR, expR, E, active);
            Reg::ShiftLefts(expR, expR, static_cast<int16_t>(23), active);
            Reg::Sub(tmp, q, hidden, active);
            Reg::Add(invBits, expR, tmp, active);
            Reg::Select(invBits, invBits, zero, positive);
            Reg::DataCopy((__ubuf__ uint32_t*)ip, invBits, active);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        PipeBarrier<PIPE_V>();

        // Pass 3: Exact INT8 quantization from in-place normalized FP16 rows.
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait floorInt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
            static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            uint32_t lanes = 64;
            auto bytes = Reg::UpdateMask<uint8_t>(lanes);
            Reg::RegTensor<float> a, inv, one, limit, only63, m63, fp, mag, ratio, lo, hi, mid, lhs, rhs, value, negative, zero;
            Reg::RegTensor<int32_t> q;
            Reg::RegTensor<half> h;
            Reg::RegTensor<float> hp, hm, cv, negcv;
            Reg::MaskReg gt, eq, except, sign;
            Reg::Duplicate(one, 1.f, all);
            Reg::Duplicate(limit, 127.f, all);
            Reg::Duplicate(m63, 63.f, all);
            Reg::Duplicate(zero, 0.f, all);
            for (uint16_t r = 0; r < static_cast<uint16_t>(kTileRows); ++r) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a, mp + r);
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(only63, cut + r);
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip + r);
                Reg::Muls(hp, a, 0.5f, all);
                Reg::Neg(hm, hp, all);
                Reg::Compare<float, CMPMODE::EQ>(eq, hp, only63, all);
                Reg::Duplicate(cv, 64.f, all);
                Reg::Select(cv, m63, cv, eq);
                Reg::Neg(negcv, cv, all);
                if (!sflags[r]) {
                    for (uint16_t j = 0; j < static_cast<uint16_t>(kWidth); j += 64) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, xp + r * kWidth + j);
                        Reg::Cast<float, half, up>(fp, h, all);
                        Reg::Mul(value, fp, inv, all);
                        Reg::Compare<float, CMPMODE::EQ>(eq, fp, hp, all);
                        Reg::Select(value, cv, value, eq);
                        Reg::Compare<float, CMPMODE::EQ>(eq, fp, hm, all);
                        Reg::Select(value, negcv, value, eq);
                        Reg::Cast<int32_t, float, nearest>(q, value, all);
                        Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                        Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                        Reg::DataCopy(op + r * kWidth + j, (Reg::RegTensor<int8_t>&)q, bytes);
                    }
                    continue;
                }
                for (uint16_t j = 0; j < static_cast<uint16_t>(kWidth); j += 64) {
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, xp + r * kWidth + j);
                    Reg::Cast<float, half, up>(fp, h, all);
                    Reg::Abs(mag, fp, all);
                    Reg::Mul(ratio, mag, inv, all);
                    Reg::Cast<int32_t, float, floorInt>(q, ratio, all);
                    Reg::Cast<float, int32_t, toFloat>(lo, q, all);
                    Reg::Adds(hi, lo, 1.f, all);
                    Reg::Adds(mid, lo, 0.5f, all);
                    Reg::Muls(lhs, mag, 127.f, all);
                    Reg::Mul(rhs, mid, a, all);
                    Reg::Compare<float, CMPMODE::GT>(gt, lhs, rhs, all);
                    Reg::Compare<float, CMPMODE::EQ>(eq, lhs, rhs, all);
                    Reg::Select(value, hi, lo, gt);
                    Reg::Select(value, mid, value, eq);
                    Reg::Compare<float, CMPMODE::EQ>(except, mag, only63, all);
                    Reg::Select(value, m63, value, except);
                    Reg::Neg(negative, value, all);
                    Reg::Compare<float, CMPMODE::LT>(sign, fp, zero, all);
                    Reg::Select(value, negative, value, sign);
                    Reg::Cast<int32_t, float, nearest>(q, value, all);
                    Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                    Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                    Reg::DataCopy(op + r * kWidth + j, (Reg::RegTensor<int8_t>&)q, bytes);
                }
            }
        }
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
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scalesGM, scalesAll, kRows);
    if constexpr (HasGate) {
        DataCopy(sharedGateGM, gatesAll, kRows);
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace X90RmsQuant
