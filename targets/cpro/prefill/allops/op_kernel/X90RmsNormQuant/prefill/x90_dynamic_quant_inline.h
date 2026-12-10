#pragma once
#include "kernel_operator.h"
using namespace AscendC;

namespace X90DynQuant {

// Exact IEEE FP32 DynamicQuant scale/reciprocal/tie-selector for `nRows` (<= 64) rows
// whose FP16 absmax bit-patterns sit in `hmp[0..nRows-1]`.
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
}

// Exact INT8 quantization of `kTileRows` rows of `kWidth` FP16 elements in `xp` -> `op`.
template <uint16_t kTileRows, uint16_t kWidth>
__aicore__ inline void QuantizeRowsExact(__ubuf__ half* xp,
                                         __ubuf__ int8_t* op,
                                         __ubuf__ float* mp,
                                         __ubuf__ float* cut,
                                         __ubuf__ float* ip,
                                         __ubuf__ uint32_t* sflags) {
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
