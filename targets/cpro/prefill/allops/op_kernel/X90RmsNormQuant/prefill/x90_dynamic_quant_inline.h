#pragma once
#include "kernel_operator.h"
using namespace AscendC;

namespace X90DynQuant {

// Exact IEEE FP32 DynamicQuant scale/reciprocal/tie-selector for `nRows` (<= 64) rows
// whose FP16 absmax bit-patterns sit in `hmp[0..nRows-1]`.
// Uses hardware VDIV(127.0f, maxFp) + mod-2^32 exact remainder refinement (0-ULP bit-exact
// across all 31,744 non-negative finite FP16 values, replacing the 23-iteration bit-div loop).
__aicore__ inline void ComputeExactScales(uint32_t nRows,
                                          __ubuf__ half* hmp,
                                          __ubuf__ float* mp,
                                          __ubuf__ uint32_t* scaleP,
                                          __ubuf__ float* cut,
                                          __ubuf__ float* ip,
                                          __ubuf__ uint32_t* sflags) {
    __VEC_SCOPE__ {
        static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        uint32_t nmask = nRows;
        auto active = Reg::UpdateMask<float>(nmask);
        Reg::RegTensor<half> h;
        Reg::RegTensor<float> maxFp, halfFp, sentinel, c127, oneF, safeMax, invDiv;
        Reg::RegTensor<uint32_t> bits, m, E, signif, num, s6, s7, f6, f7, v, tmp, a, b, c, d, one, zero, hidden,
            q, rem, adj, scaleBits, expR, invBits, extra, flags, sh, q0, prodLo, targetLo, c7f, cfe, invPlus, invMinus;
        Reg::RegTensor<int32_t> err, err2, negSignif;
        Reg::MaskReg positive, lowerShift, eq, hasHalf63, needInc, needDec;
        Reg::Duplicate(hidden, 8388608u, active);
        Reg::Duplicate(one, 1u, active);
        Reg::Duplicate(zero, 0u, active);
        Reg::Duplicate(c127, 127.0f, active);
        Reg::Duplicate(oneF, 1.0f, active);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, hmp);
        Reg::Cast<float, half, up>(maxFp, h, active);
        Reg::DataCopy(mp, maxFp, active);
        bits = (Reg::RegTensor<uint32_t>&)maxFp;
        Reg::Compare<uint32_t, CMPMODE::NE>(positive, bits, zero, active);
        // Launch hardware VDIV(127.0f, safeMax) early to overlap with scale & tie computation.
        Reg::Select(safeMax, maxFp, oneF, positive);
        Reg::Div(invDiv, c127, safeMax, active);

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

        // Exact 0-ULP refinement of hardware VDIV(127.0f, maxFp) via mod-2^32 remainder.
        Reg::Duplicate(tmp, 2032u, active);
        Reg::Compare<uint32_t, CMPMODE::LE>(lowerShift, signif, tmp, active);
        Reg::Duplicate(c7f, 0xf8000000u, active);
        Reg::Duplicate(cfe, 0xf0000000u, active);
        Reg::Select(targetLo, c7f, cfe, lowerShift);
        invBits = (Reg::RegTensor<uint32_t>&)invDiv;
        Reg::Duplicate(tmp, 0x7fffffu, active);
        Reg::And(q0, invBits, tmp, active);
        Reg::Or(q0, q0, hidden, active);
        Reg::Mul((Reg::RegTensor<int32_t>&)prodLo, (Reg::RegTensor<int32_t>&)q0, (Reg::RegTensor<int32_t>&)signif, active);
        Reg::Sub((Reg::RegTensor<int32_t>&)err, (Reg::RegTensor<int32_t>&)targetLo, (Reg::RegTensor<int32_t>&)prodLo, active);
        Reg::Add(err2, err, err, active);
        Reg::Sub(negSignif, (Reg::RegTensor<int32_t>&)zero, (Reg::RegTensor<int32_t>&)signif, active);
        Reg::Compare<int32_t, CMPMODE::GT>(needInc, err2, (Reg::RegTensor<int32_t>&)signif, active);
        Reg::Compare<int32_t, CMPMODE::LT>(needDec, err2, negSignif, active);
        Reg::Adds(invPlus, invBits, 1u, active);
        Reg::Sub(invMinus, invBits, one, active);
        Reg::Select(invBits, invPlus, invBits, needInc);
        Reg::Select(invBits, invMinus, invBits, needDec);
        Reg::Select(invBits, invBits, zero, positive);
        Reg::DataCopy((__ubuf__ uint32_t*)ip, invBits, active);
    }
}

// Fast 2x-unrolled branchless quantization VF (all rows have sflags[r] == 0).
template <uint16_t kTileRows, uint16_t kWidth>
__simd_vf__ inline void QuantizeRowsFastVF(__ubuf__ half* xp,
                                           __ubuf__ int8_t* op,
                                           __ubuf__ float* mp,
                                           __ubuf__ float* cut,
                                           __ubuf__ float* ip) {
    static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                          Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
    Reg::RegTensor<float> a, inv, only63, m63, c64, hp, hm, cv, negcv;
    Reg::RegTensor<float> fp0, fp1, val0, val1;
    Reg::RegTensor<int32_t> q0, q1;
    Reg::RegTensor<half> h0, h1;
    Reg::MaskReg eq0, eq1;
    Reg::Duplicate(m63, 63.f, all);
    Reg::Duplicate(c64, 64.f, all);
    #pragma clang loop unroll(disable)
    for (uint16_t r = 0; r < kTileRows; ++r) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a, mp + r);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(only63, cut + r);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip + r);
        Reg::Muls(hp, a, 0.5f, all);
        Reg::Neg(hm, hp, all);
        Reg::Compare<float, CMPMODE::EQ>(eq0, hp, only63, all);
        Reg::Select(cv, m63, c64, eq0);
        Reg::Neg(negcv, cv, all);
        __ubuf__ half* xRow = xp + static_cast<uint32_t>(r) * kWidth;
        __ubuf__ int8_t* oRow = op + static_cast<uint32_t>(r) * kWidth;
        #pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < kWidth; j += 128) {
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xRow + j);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xRow + j + 64);
            Reg::Cast<float, half, up>(fp0, h0, all);
            Reg::Cast<float, half, up>(fp1, h1, all);
            Reg::Mul(val0, fp0, inv, all);
            Reg::Mul(val1, fp1, inv, all);
            Reg::Compare<float, CMPMODE::EQ>(eq0, fp0, hp, all);
            Reg::Compare<float, CMPMODE::EQ>(eq1, fp1, hp, all);
            Reg::Select(val0, cv, val0, eq0);
            Reg::Select(val1, cv, val1, eq1);
            Reg::Compare<float, CMPMODE::EQ>(eq0, fp0, hm, all);
            Reg::Compare<float, CMPMODE::EQ>(eq1, fp1, hm, all);
            Reg::Select(val0, negcv, val0, eq0);
            Reg::Select(val1, negcv, val1, eq1);
            Reg::Cast<int32_t, float, nearest>(q0, val0, all);
            Reg::Cast<int32_t, float, nearest>(q1, val1, all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q0, (Reg::RegTensor<uint32_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q1, (Reg::RegTensor<uint32_t>&)q1);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q0, (Reg::RegTensor<uint16_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q1, (Reg::RegTensor<uint16_t>&)q1);
            Reg::DataCopy(oRow + j, (Reg::RegTensor<int8_t>&)q0, bytes);
            Reg::DataCopy(oRow + j + 64, (Reg::RegTensor<int8_t>&)q1, bytes);
        }
    }
}

// Exact INT8 quantization of `kTileRows` rows of `kWidth` FP16 elements in `xp` -> `op`.
template <uint16_t kTileRows, uint16_t kWidth>
__aicore__ inline void QuantizeRowsExact(__ubuf__ half* xp,
                                         __ubuf__ int8_t* op,
                                         __ubuf__ float* mp,
                                         __ubuf__ float* cut,
                                         __ubuf__ float* ip,
                                         __ubuf__ uint32_t* sflags) {
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    uint32_t anySlow = 0;
    for (uint16_t r = 0; r < kTileRows; ++r) {
        anySlow |= sflags[r];
    }
    if (anySlow == 0) {
        QuantizeRowsFastVF<kTileRows, kWidth>(xp, op, mp, cut, ip);
        return;
    }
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
        for (uint16_t r = 0; r < kTileRows; ++r) {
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
                for (uint16_t j = 0; j < kWidth; j += 64) {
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
            for (uint16_t j = 0; j < kWidth; j += 64) {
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
}

}  // namespace X90DynQuant
