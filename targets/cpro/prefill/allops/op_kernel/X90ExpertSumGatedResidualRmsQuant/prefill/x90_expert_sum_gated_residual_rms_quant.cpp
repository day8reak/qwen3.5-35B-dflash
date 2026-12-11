#include "x90_dynamic_quant_inline.h"
using namespace AscendC;

namespace X90ExpsumRmsQ {
constexpr uint32_t kRows = 64;
constexpr uint32_t kMaxRows = 256;
constexpr uint16_t kWidth = 2048;
constexpr uint16_t kExperts = 8;
constexpr uint32_t kMetadata = kRows * kExperts;
// Per ping-pong slot (in half elements): 8 experts (16384) + shared (2048) + skip (2048)
// + hiddenOut (2048) + codesOut (1024 halfs = 2048 int8) = 23552 halfs = 46 KiB.
constexpr uint32_t kSlotHalfs = (kExperts + 3) * kWidth + kWidth / 2;

// Fuses expert weighted sum + gated shared + residual + next-layer RMSNorm + FP16 maxAbs
// for 1 token row. Bit-exact to X90ExpertSumGatedResidual -> X90RmsNormQuant.
// Writes hidden (FP16) to `out` and normalized (FP16) back into `x` (expert 0's dead buffer),
// and maxAbs (FP16) to `hmp[0]`. Uses 8 UB pointers (<= 16 VF params -> zero DSB).
__simd_vf__ inline void ReduceGatedResidualRmsVF(__ubuf__ half* x, __ubuf__ float* w,
                                                 __ubuf__ half* sh, __ubuf__ half* sg,
                                                 __ubuf__ half* sk, __ubuf__ half* out,
                                                 __ubuf__ float* gamma, __ubuf__ uint16_t* hmp)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto maskH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    auto maskU16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait extend = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<half> sgVec;
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sgVec, sg);

    // Fused Loop 1+2: 8-expert FP32 weighted sum -> FP16 round + (shared * shared_gate) + skip
    // -> store hidden (FP16) to `out` AND accumulate exact FP32 sum-of-squares in registers!
    // Eliminates 32 VST + LocalMemBar + 32 VLD per row (100% bit-exact to separate loops).
    Reg::RegTensor<float> part;
    Reg::Duplicate(part, 0.0f, mask);
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 128) {
        Reg::RegTensor<half> pLo, pHi, hLo, hHi, sh0, sh1, sk0, sk1;
        Reg::RegTensor<float> g, vLo, vHi, sumLo, sumHi;
        __ubuf__ half* xCur = x + col;
        __ubuf__ float* wCur = w;

        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g, wCur);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pLo, xCur);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pHi, xCur + 64);
        Reg::Cast<float, half, extend>(vLo, pLo, mask);
        Reg::Cast<float, half, extend>(vHi, pHi, mask);
        Reg::Mul(sumLo, vLo, g, mask);
        Reg::Mul(sumHi, vHi, g, mask);

        #pragma clang loop unroll(disable)
        for (uint16_t e = 1; e < kExperts; ++e) {
            xCur += kWidth;
            wCur += 1;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g, wCur);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pLo, xCur);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pHi, xCur + 64);
            Reg::Cast<float, half, extend>(vLo, pLo, mask);
            Reg::Cast<float, half, extend>(vHi, pHi, mask);
            Reg::MulAddDst(sumLo, vLo, g, mask);
            Reg::MulAddDst(sumHi, vHi, g, mask);
        }

        Reg::Cast<half, float, narrow>(hLo, sumLo, mask);
        Reg::Cast<half, float, narrow>(hHi, sumHi, mask);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sh0, sh + col);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sh1, sh + col + 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sk0, sk + col);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sk1, sk + col + 64);
        Reg::Mul(sh0, sh0, sgVec, maskH);
        Reg::Mul(sh1, sh1, sgVec, maskH);
        Reg::Add(hLo, hLo, sh0, maskH);
        Reg::Add(hHi, hHi, sh1, maskH);
        Reg::Add(hLo, sk0, hLo, maskH);
        Reg::Add(hHi, sk1, hHi, maskH);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col, hLo, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col + 64, hHi, mask);
        Reg::Cast<float, half, extend>(vLo, hLo, mask);
        Reg::Cast<float, half, extend>(vHi, hHi, mask);
        Reg::MulAddDst(part, vLo, vLo, mask);
        Reg::MulAddDst(part, vHi, vHi, mask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Exact inv_rms matching X90RmsNormQuant.
    Reg::RegTensor<float> sum, scale, invWidth, eps, one;
    Reg::Duplicate(invWidth, 1.0f / static_cast<float>(kWidth), mask);
    Reg::Duplicate(eps, 0.000001f, mask);
    Reg::Duplicate(one, 1.0f, mask);
    Reg::ReduceSum(sum, part, mask);
    Reg::Duplicate(scale, sum, mask);
    Reg::Mul(scale, scale, invWidth, mask);
    Reg::Add(scale, scale, eps, mask);
    Reg::Sqrt(scale, scale, mask);
    Reg::Div(scale, one, scale, mask);

    // Loop 3: RMSNorm(hidden) * (1 + next_delta) -> FP16 stored into `x` (dead expert-0 buffer) + maxAbs.
    Reg::RegTensor<uint16_t> mask7fff, largest16, mag16, red16;
    Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), maskU16);
    Reg::Duplicate(largest16, static_cast<uint16_t>(0), maskU16);
    __ubuf__ half* outCur = out;
    __ubuf__ half* normCur = x;
    __ubuf__ float* gCur = gamma;
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 128) {
        Reg::RegTensor<half> hv0, hv1;
        Reg::RegTensor<float> val0, val1, g0, g1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, outCur);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, outCur + 64);
        Reg::LoadAlign(g0, gCur);
        Reg::LoadAlign(g1, gCur + 64);
        Reg::Cast<float, half, extend>(val0, hv0, mask);
        Reg::Cast<float, half, extend>(val1, hv1, mask);
        Reg::Mul(val0, val0, scale, mask);
        Reg::Mul(val1, val1, scale, mask);
        Reg::Mul(val0, val0, g0, mask);
        Reg::Mul(val1, val1, g1, mask);
        Reg::Cast<half, float, narrow>(hv0, val0, mask);
        Reg::Cast<half, float, narrow>(hv1, val1, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(normCur, hv0, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(normCur + 64, hv1, mask);
        Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv0, mask7fff, maskU16);
        Reg::Max(largest16, largest16, mag16, maskU16);
        Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv1, mask7fff, maskU16);
        Reg::Max(largest16, largest16, mag16, maskU16);
        outCur += 128;
        normCur += 128;
        gCur += 128;
    }
    Reg::ReduceMax(red16, largest16, maskU16);
    Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(hmp, red16, maskU16);
}

// Exact IEEE scale + 0-ULP reciprocal + 2x-unrolled branchless INT8 quant for 1 row
// with ZERO V->S stall inside the 64-row loop!
// Writes exact FP32 scale to `*scaleOut` and rare slow-path flag (8/1024 mantissas) to `*slowOut`.
__simd_vf__ inline void ExactScaleAndFastQuantOneRowVF(__ubuf__ half* xp,
                                                       __ubuf__ int8_t* op,
                                                       __ubuf__ half* hmp,
                                                       __ubuf__ uint32_t* scaleOut,
                                                       __ubuf__ uint32_t* slowOut)
{
    static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                          Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto allU = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);

    Reg::RegTensor<half> hMax;
    Reg::RegTensor<float> a, halfFp, sentinel, c127, oneF, safeMax, invDiv;
    Reg::RegTensor<uint32_t> bits, m, E, signif, num, s6, s7, f6, f7, v, tmp, ta, tb, tc, td,
        one, zero, hidden, q, rem, adj, scaleBits, expR, invBits, extra, flags, sh, q0, prodLo,
        targetLo, c7f, cfe, invPlus, invMinus;
    Reg::RegTensor<int32_t> err, err2, negSignif;
    Reg::MaskReg positive, lowerShift, eq, hasHalf63, needInc, needDec;

    Reg::Duplicate(hidden, 8388608u, allU);
    Reg::Duplicate(one, 1u, allU);
    Reg::Duplicate(zero, 0u, allU);
    Reg::Duplicate(c127, 127.0f, all);
    Reg::Duplicate(oneF, 1.0f, all);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(hMax, hmp);
    Reg::Cast<float, half, up>(a, hMax, all);
    bits = (Reg::RegTensor<uint32_t>&)a;
    Reg::Compare<uint32_t, CMPMODE::NE>(positive, bits, zero, allU);
    Reg::Select(safeMax, a, oneF, positive);
    Reg::Div(invDiv, c127, safeMax, all);

    Reg::ShiftRights(E, bits, static_cast<int16_t>(23), allU);
    Reg::Duplicate(tmp, 0x7fffffu, allU);
    Reg::And(m, bits, tmp, allU);
    Reg::Or(m, m, hidden, allU);
    Reg::ShiftRights(signif, m, static_cast<int16_t>(13), allU);
    Reg::Duplicate(tmp, 2032u, allU);
    Reg::Compare<uint32_t, CMPMODE::GE>(lowerShift, signif, tmp, allU);
    Reg::ShiftLefts(s6, m, static_cast<int16_t>(6), allU);
    Reg::ShiftLefts(s7, m, static_cast<int16_t>(7), allU);
    Reg::Select(num, s6, s7, lowerShift);
    Reg::Adds(v, num, 63u, allU);
    Reg::ShiftRights(ta, v, static_cast<int16_t>(7), allU);
    Reg::ShiftRights(tb, v, static_cast<int16_t>(14), allU);
    Reg::ShiftRights(tc, v, static_cast<int16_t>(21), allU);
    Reg::ShiftRights(td, v, static_cast<int16_t>(28), allU);
    Reg::Add(q, ta, tb, allU);
    Reg::Add(q, q, tc, allU);
    Reg::Add(q, q, td, allU);
    Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), allU);
    Reg::Sub(tmp, tmp, q, allU);
    Reg::Sub(rem, v, tmp, allU);
    Reg::ShiftRights(adj, rem, static_cast<int16_t>(7), allU);
    Reg::Add(adj, adj, rem, allU);
    Reg::Adds(adj, adj, 1u, allU);
    Reg::ShiftRights(adj, adj, static_cast<int16_t>(7), allU);
    Reg::Add(q, q, adj, allU);
    Reg::Duplicate(f6, 6u, allU);
    Reg::Duplicate(f7, 7u, allU);
    Reg::Select(sh, f6, f7, lowerShift);
    Reg::Sub(expR, E, sh, allU);
    Reg::ShiftLefts(expR, expR, static_cast<int16_t>(23), allU);
    Reg::Sub(tmp, q, hidden, allU);
    Reg::Add(scaleBits, expR, tmp, allU);
    Reg::Select(scaleBits, scaleBits, zero, positive);
    Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut, scaleBits, allU);

    Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), allU);
    Reg::Sub(tmp, tmp, q, allU);
    Reg::Sub(tmp, tmp, num, allU);
    Reg::ShiftRights(extra, q, static_cast<int16_t>(18), allU);
    Reg::Compare<int32_t, CMPMODE::GT>(hasHalf63, (Reg::RegTensor<int32_t>&)tmp, (Reg::RegTensor<int32_t>&)extra, allU);
    Reg::Muls(halfFp, a, 0.5f, all);
    Reg::Duplicate(sentinel, -1.f, all);
    Reg::Select(halfFp, halfFp, sentinel, hasHalf63);

    Reg::Duplicate(tmp, 127u, allU);
    Reg::And(ta, signif, tmp, allU);
    Reg::ShiftRights(tb, signif, static_cast<int16_t>(7), allU);
    Reg::Add(ta, ta, tb, allU);
    Reg::Compare<uint32_t, CMPMODE::EQ>(eq, ta, tmp, allU);
    Reg::Select(flags, one, zero, eq);
    Reg::Select(flags, flags, zero, positive);
    Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(slowOut, flags, allU);

    Reg::Duplicate(tmp, 2032u, allU);
    Reg::Compare<uint32_t, CMPMODE::LE>(lowerShift, signif, tmp, allU);
    Reg::Duplicate(c7f, 0xf8000000u, allU);
    Reg::Duplicate(cfe, 0xf0000000u, allU);
    Reg::Select(targetLo, c7f, cfe, lowerShift);
    invBits = (Reg::RegTensor<uint32_t>&)invDiv;
    Reg::Duplicate(tmp, 0x7fffffu, allU);
    Reg::And(q0, invBits, tmp, allU);
    Reg::Or(q0, q0, hidden, allU);
    Reg::Mul((Reg::RegTensor<int32_t>&)prodLo, (Reg::RegTensor<int32_t>&)q0, (Reg::RegTensor<int32_t>&)signif, allU);
    Reg::Sub((Reg::RegTensor<int32_t>&)err, (Reg::RegTensor<int32_t>&)targetLo, (Reg::RegTensor<int32_t>&)prodLo, allU);
    Reg::Add(err2, err, err, allU);
    Reg::Sub(negSignif, (Reg::RegTensor<int32_t>&)zero, (Reg::RegTensor<int32_t>&)signif, allU);
    Reg::Compare<int32_t, CMPMODE::GT>(needInc, err2, (Reg::RegTensor<int32_t>&)signif, allU);
    Reg::Compare<int32_t, CMPMODE::LT>(needDec, err2, negSignif, allU);
    Reg::Adds(invPlus, invBits, 1u, allU);
    Reg::Sub(invMinus, invBits, one, allU);
    Reg::Select(invBits, invPlus, invBits, needInc);
    Reg::Select(invBits, invMinus, invBits, needDec);
    Reg::Select(invBits, invBits, zero, positive);

    Reg::RegTensor<float> inv, m63, c64, hp, hm, cv, negcv;
    Reg::RegTensor<float> fp0, fp1, val0, val1;
    Reg::RegTensor<int32_t> rq0, rq1;
    Reg::RegTensor<half> h0, h1;
    Reg::MaskReg eq0, eq1;
    inv = (Reg::RegTensor<float>&)invBits;
    Reg::Duplicate(m63, 63.f, all);
    Reg::Duplicate(c64, 64.f, all);
    Reg::Muls(hp, a, 0.5f, all);
    Reg::Neg(hm, hp, all);
    Reg::Compare<float, CMPMODE::EQ>(eq0, hp, halfFp, all);
    Reg::Select(cv, m63, c64, eq0);
    Reg::Neg(negcv, cv, all);
    // Guard maxAbs == 0 (positive == false) so 0.0 never matches hp == 0.0!
    Reg::Select(hp, hp, sentinel, positive);
    Reg::Select(hm, hm, sentinel, positive);

    #pragma clang loop unroll(disable)
    for (uint16_t j = 0; j < kWidth; j += 128) {
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, xp + j);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, xp + j + 64);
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
        Reg::Cast<int32_t, float, nearest>(rq0, val0, all);
        Reg::Cast<int32_t, float, nearest>(rq1, val1, all);
        Reg::Pack((Reg::RegTensor<uint16_t>&)rq0, (Reg::RegTensor<uint32_t>&)rq0);
        Reg::Pack((Reg::RegTensor<uint16_t>&)rq1, (Reg::RegTensor<uint32_t>&)rq1);
        Reg::Pack((Reg::RegTensor<uint8_t>&)rq0, (Reg::RegTensor<uint16_t>&)rq0);
        Reg::Pack((Reg::RegTensor<uint8_t>&)rq1, (Reg::RegTensor<uint16_t>&)rq1);
        Reg::DataCopy(op + j, (Reg::RegTensor<int8_t>&)rq0, bytes);
        Reg::DataCopy(op + j + 64, (Reg::RegTensor<int8_t>&)rq1, bytes);
    }
}

// Rare (< 0.8%) exact slow-path helper: RMSNorm one hidden row in-place -> normBuf + hmp.
__simd_vf__ inline void RmsNormOneRowVF(__ubuf__ half* hidden, __ubuf__ float* gamma, __ubuf__ uint16_t* hmp)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto maskU16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait extend = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> part, sum, scale, invWidth, eps, one;
    Reg::Duplicate(part, 0.0f, mask);
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 128) {
        Reg::RegTensor<half> hv0, hv1;
        Reg::RegTensor<float> val0, val1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, hidden + col);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, hidden + col + 64);
        Reg::Cast<float, half, extend>(val0, hv0, mask);
        Reg::Cast<float, half, extend>(val1, hv1, mask);
        Reg::MulAddDst(part, val0, val0, mask);
        Reg::MulAddDst(part, val1, val1, mask);
    }
    Reg::Duplicate(invWidth, 1.0f / static_cast<float>(kWidth), mask);
    Reg::Duplicate(eps, 0.000001f, mask);
    Reg::Duplicate(one, 1.0f, mask);
    Reg::ReduceSum(sum, part, mask);
    Reg::Duplicate(scale, sum, mask);
    Reg::Mul(scale, scale, invWidth, mask);
    Reg::Add(scale, scale, eps, mask);
    Reg::Sqrt(scale, scale, mask);
    Reg::Div(scale, one, scale, mask);

    Reg::RegTensor<uint16_t> mask7fff, largest16, mag16, red16;
    Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), maskU16);
    Reg::Duplicate(largest16, static_cast<uint16_t>(0), maskU16);
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 128) {
        Reg::RegTensor<half> hv0, hv1;
        Reg::RegTensor<float> val0, val1, g0, g1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv0, hidden + col);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv1, hidden + col + 64);
        Reg::LoadAlign(g0, gamma + col);
        Reg::LoadAlign(g1, gamma + col + 64);
        Reg::Cast<float, half, extend>(val0, hv0, mask);
        Reg::Cast<float, half, extend>(val1, hv1, mask);
        Reg::Mul(val0, val0, scale, mask);
        Reg::Mul(val1, val1, scale, mask);
        Reg::Mul(val0, val0, g0, mask);
        Reg::Mul(val1, val1, g1, mask);
        Reg::Cast<half, float, narrow>(hv0, val0, mask);
        Reg::Cast<half, float, narrow>(hv1, val1, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hidden + col, hv0, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hidden + col + 64, hv1, mask);
        Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv0, mask7fff, maskU16);
        Reg::Max(largest16, largest16, mag16, maskU16);
        Reg::And(mag16, (Reg::RegTensor<uint16_t>&)hv1, mask7fff, maskU16);
        Reg::Max(largest16, largest16, mag16, maskU16);
    }
    Reg::ReduceMax(red16, largest16, maskU16);
    Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(hmp, red16, maskU16);
}

__aicore__ inline void FetchExpertRow(uint32_t rowBase, uint32_t row, uint32_t slot, LocalTensor<int32_t>& map,
                                      LocalTensor<half>& base, GlobalTensor<half>& experts,
                                      GlobalTensor<half>& sharedOutput, GlobalTensor<half>& skip) {
    const uint32_t slotOff = slot * kSlotHalfs;
    WaitFlag<HardEvent::V_MTE2>(slot);
    for (uint32_t e = 0; e < kExperts; ++e) {
        const uint32_t source = static_cast<uint32_t>(map.GetValue(row * kExperts + e));
        DataCopy(base[slotOff + e * kWidth], experts[static_cast<uint64_t>(source) * kWidth], kWidth);
    }
    DataCopy(base[slotOff + kExperts * kWidth], sharedOutput[static_cast<uint64_t>(rowBase + row) * kWidth], kWidth);
    DataCopy(base[slotOff + (kExperts + 1) * kWidth], skip[static_cast<uint64_t>(rowBase + row) * kWidth], kWidth);
    SetFlag<HardEvent::MTE2_V>(slot);
}
} // namespace X90ExpsumRmsQ

extern "C" __global__ __aicore__ void x90_expert_sum_gated_residual_rms_quant(
    GM_ADDR expanded, GM_ADDR mapping, GM_ADDR scales, GM_ADDR shared,
    GM_ADDR shared_gate, GM_ADDR residual, GM_ADDR next_delta,
    GM_ADDR output, GM_ADDR next_codes, GM_ADDR next_scales,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace X90ExpsumRmsQ;
    GET_TILING_DATA(cfg, tiling);
    const uint32_t totalRows = cfg.rows;
    if (totalRows == 0 || totalRows > kMaxRows || (totalRows % kRows) != 0) return;

    GlobalTensor<half> experts, weights, sharedOutput, sharedGateGM, skip, nextDeltaGM, result;
    GlobalTensor<int32_t> indices;
    GlobalTensor<int8_t> codesGM;
    GlobalTensor<float> scalesGM;
    experts.SetGlobalBuffer((__gm__ half*)expanded);
    indices.SetGlobalBuffer((__gm__ int32_t*)mapping);
    weights.SetGlobalBuffer((__gm__ half*)scales);
    sharedOutput.SetGlobalBuffer((__gm__ half*)shared);
    sharedGateGM.SetGlobalBuffer((__gm__ half*)shared_gate);
    skip.SetGlobalBuffer((__gm__ half*)residual);
    nextDeltaGM.SetGlobalBuffer((__gm__ half*)next_delta);
    result.SetGlobalBuffer((__gm__ half*)output);
    codesGM.SetGlobalBuffer((__gm__ int8_t*)next_codes);
    scalesGM.SetGlobalBuffer((__gm__ float*)next_scales);

    TPipe pipe;
    // Ping-pong UB layout (~108 KiB <= 128 KiB):
    // ids(2K) + scores(1K) + gains(2K) + sgBuf(128B) + gamma(8K) + pingpong(92K) + metaBuf(2.75K)
    TBuf<TPosition::VECCALC> ids, scores, gains, sgBuf, gammaBuf, pingpong, metaBuf;
    pipe.InitBuffer(ids, kMetadata * sizeof(int32_t));
    pipe.InitBuffer(scores, kMetadata * sizeof(half));
    pipe.InitBuffer(gains, kMetadata * sizeof(float));
    pipe.InitBuffer(sgBuf, kRows * sizeof(half));
    pipe.InitBuffer(gammaBuf, kWidth * sizeof(float));
    pipe.InitBuffer(pingpong, 2 * kSlotHalfs * sizeof(half));
    pipe.InitBuffer(metaBuf, (kMaxRows + 7 * 64) * sizeof(float));

    auto map = ids.Get<int32_t>();
    auto score = scores.Get<half>();
    auto gain = gains.Get<float>();
    auto sgLocal = sgBuf.Get<half>();
    auto gamma = gammaBuf.Get<float>();
    auto base = pingpong.Get<half>();

    auto scalesAll = metaBuf.Get<float>();
    auto maxima = scalesAll[kMaxRows];
    auto half63 = maxima[64];
    auto invbuf = half63[64];
    auto selector = invbuf[64].template ReinterpretCast<uint32_t>();
    auto scaleTmp = selector[64].template ReinterpretCast<float>();
    auto rowSlow = scaleTmp[64].template ReinterpretCast<uint32_t>();
    auto anySlow = rowSlow[64];

    auto gammaPtr = (__ubuf__ float*)gamma.GetPhyAddr();
    auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
    auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
    auto cut = (__ubuf__ float*)half63.GetPhyAddr();
    auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
    auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();
    auto scaleTmpP = (__ubuf__ uint32_t*)scaleTmp.GetPhyAddr();
    auto scalesAllU32 = (__ubuf__ uint32_t*)scalesAll.GetPhyAddr();
    auto rowSlowP = (__ubuf__ uint32_t*)rowSlow.GetPhyAddr();
    auto anySlowP = (__ubuf__ uint32_t*)anySlow.GetPhyAddr();

    // Load next_delta once into base[0] and precompute gamma = 1.0f + float(next_delta).
    DataCopy(base[0], nextDeltaGM, kWidth);
    PipeBarrier<PIPE_ALL>();
    Cast(gamma, base[0], RoundMode::CAST_NONE, kWidth);
    PipeBarrier<PIPE_V>();
    Adds(gamma, gamma, 1.0f, kWidth);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t rowBase = 0; rowBase < totalRows; rowBase += kRows) {
        DataCopy(map, indices[rowBase * kExperts], kMetadata);
        DataCopy(score, weights[rowBase * kExperts], kMetadata);
        DataCopy(sgLocal, sharedGateGM[rowBase], kRows);
        PipeBarrier<PIPE_ALL>();
        Cast(gain, score, RoundMode::CAST_NONE, kMetadata);
        PipeBarrier<PIPE_ALL>();

        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        FetchExpertRow(rowBase, 0, 0, map, base, experts, sharedOutput, skip);
        for (uint32_t row = 0; row < kRows; ++row) {
            const uint32_t slot = row & 1;
            const uint32_t slotOff = slot * kSlotHalfs;
            if (row + 1 < kRows) {
                FetchExpertRow(rowBase, row + 1, (row + 1) & 1, map, base, experts, sharedOutput, skip);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);

            auto normBuf = base[slotOff];
            auto hiddenOut = base[slotOff + (kExperts + 2) * kWidth];
            auto codesOut = base[slotOff + (kExperts + 3) * kWidth].template ReinterpretCast<int8_t>();

            ReduceGatedResidualRmsVF((__ubuf__ half*)normBuf.GetPhyAddr(),
                                     (__ubuf__ float*)gain[row * kExperts].GetPhyAddr(),
                                     (__ubuf__ half*)base[slotOff + kExperts * kWidth].GetPhyAddr(),
                                     (__ubuf__ half*)sgLocal[row].GetPhyAddr(),
                                     (__ubuf__ half*)base[slotOff + (kExperts + 1) * kWidth].GetPhyAddr(),
                                     (__ubuf__ half*)hiddenOut.GetPhyAddr(),
                                     gammaPtr,
                                     (__ubuf__ uint16_t*)hmp);
            PipeBarrier<PIPE_V>();
            ExactScaleAndFastQuantOneRowVF((__ubuf__ half*)normBuf.GetPhyAddr(),
                                           (__ubuf__ int8_t*)codesOut.GetPhyAddr(),
                                           hmp,
                                           scalesAllU32 + (rowBase + row),
                                           rowSlowP + row);

            SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            const uint64_t outRowOff = static_cast<uint64_t>(rowBase + row) * kWidth;
            DataCopy(result[outRowOff], hiddenOut, kWidth);
            DataCopy(codesGM[outRowOff], codesOut, kWidth);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();

        // Single block-level check for rare (< 0.8%) slow-path rows (exact 127-multiple mantissas).
        __VEC_SCOPE__ {
            auto allU = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<uint32_t> fl, mx;
            Reg::DataCopy(fl, rowSlowP);
            Reg::ReduceMax(mx, fl, allU);
            Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(anySlowP, mx, allU);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        if (anySlowP[0] != 0) {
            for (uint32_t r = 0; r < kRows; ++r) {
                if (rowSlowP[r] == 0) continue;
                const uint64_t outRowOff = static_cast<uint64_t>(rowBase + r) * kWidth;
                auto normBuf = base[0];
                auto codesOut = base[(kExperts + 3) * kWidth].template ReinterpretCast<int8_t>();
                DataCopy(normBuf, result[outRowOff], kWidth);
                PipeBarrier<PIPE_ALL>();
                RmsNormOneRowVF((__ubuf__ half*)normBuf.GetPhyAddr(), gammaPtr, (__ubuf__ uint16_t*)hmp);
                PipeBarrier<PIPE_V>();
                X90DynQuant::ComputeExactScales(1, hmp, mp, scaleTmpP, cut, ip, sflags);
                PipeBarrier<PIPE_V>();
                X90DynQuant::QuantizeRowsExact<1, kWidth>((__ubuf__ half*)normBuf.GetPhyAddr(),
                                                          (__ubuf__ int8_t*)codesOut.GetPhyAddr(),
                                                          mp, cut, ip, sflags);
                PipeBarrier<PIPE_ALL>();
                DataCopy(codesGM[outRowOff], codesOut, kWidth);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scalesGM, scalesAll, totalRows);
    PipeBarrier<PIPE_ALL>();
}
