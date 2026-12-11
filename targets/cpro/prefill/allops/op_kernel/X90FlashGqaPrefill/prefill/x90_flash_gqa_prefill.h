#pragma once
#include "kernel_operator.h"

namespace AscendC {
namespace X90FlashGqa {

// Contiguous 1-float per-row state stride (64 floats = 256B = 1 full RVEC vector per head!).
constexpr uint32_t kRowStateStride = 1;

// Fast unmasked 64x64 Online Softmax VF (used for >98% of KV blocks in 4K/8K/32K/128K!).
// Processes 2 rows/iter for p = exp(s - mNew), accumulates mNew/rsum purely in RVEC registers (ZERO
// unaligned scalar UB stores!), then runs ONE single 64-lane VEXP + VMADD for alpha & l across all 64 rows!
__simd_vf__ inline void OnlineSoftmax64x64UnmaskedVF(
    __ubuf__ half* sPtr, __ubuf__ half* pPtr,
    __ubuf__ float* mBuf, __ubuf__ float* lBuf, __ubuf__ float* alphaBuf) {
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> minExp, vMNew, vRSum;
    Reg::RegTensor<int32_t> ramp, vRow0, vRow1;
    Reg::Duplicate(minExp, -88.0f, all);
    Reg::Duplicate(vMNew, 0.0f, all);
    Reg::Duplicate(vRSum, 0.0f, all);
    Reg::Arange(ramp, 0);
    Reg::Duplicate(vRow0, 0, allI);
    Reg::Duplicate(vRow1, 1, allI);

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 64U; r += 2U) {
        __ubuf__ half* sRow0 = sPtr + r * 64U;
        __ubuf__ half* sRow1 = sRow0 + 64U;
        __ubuf__ half* pRow0 = pPtr + r * 64U;
        __ubuf__ half* pRow1 = pRow0 + 64U;
        Reg::RegTensor<half> sH0, sH1, pH0, pH1;
        Reg::RegTensor<float> s0, s1, rm0, rm1, mO0, mO1, mN0, mN1, p0, p1, rs0, rs1;
        Reg::MaskReg eq0, eq1;

        Reg::Compare<int32_t, CMPMODE::EQ>(eq0, ramp, vRow0, allI);
        Reg::Compare<int32_t, CMPMODE::EQ>(eq1, ramp, vRow1, allI);
        Reg::Adds(vRow0, vRow0, 2, allI);
        Reg::Adds(vRow1, vRow1, 2, allI);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sH0, sRow0);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sH1, sRow1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(mO0, mBuf + r);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(mO1, mBuf + r + 1U);

        Reg::Cast<float, half, h2f>(s0, sH0, all);
        Reg::Cast<float, half, h2f>(s1, sH1, all);
        Reg::ReduceMax(rm0, s0, all);
        Reg::ReduceMax(rm1, s1, all);
        Reg::Duplicate(rm0, rm0, all);
        Reg::Duplicate(rm1, rm1, all);
        Reg::Max(mN0, mO0, rm0, all);
        Reg::Max(mN1, mO1, rm1, all);

        Reg::Select(vMNew, mN0, vMNew, eq0);
        Reg::Select(vMNew, mN1, vMNew, eq1);

        Reg::Sub(p0, s0, mN0, all);
        Reg::Sub(p1, s1, mN1, all);
        Reg::Max(p0, p0, minExp, all);
        Reg::Max(p1, p1, minExp, all);
        Reg::Exp(p0, p0, all);
        Reg::Exp(p1, p1, all);

        Reg::ReduceSum(rs0, p0, all);
        Reg::ReduceSum(rs1, p1, all);
        Reg::Duplicate(rs0, rs0, all);
        Reg::Duplicate(rs1, rs1, all);
        Reg::Select(vRSum, rs0, vRSum, eq0);
        Reg::Select(vRSum, rs1, vRSum, eq1);

        Reg::Cast<half, float, f2h>(pH0, p0, all);
        Reg::Cast<half, float, f2h>(pH1, p1, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(pRow0, pH0, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(pRow1, pH1, all);
    }

    // Vectorized 64-row state update in ONE single 64-lane VEXP + VMADD (32B/256B aligned)!
    Reg::RegTensor<float> vMOld, vAlpha, vLOld;
    Reg::DataCopy(vMOld, mBuf);
    Reg::DataCopy(vLOld, lBuf);
    Reg::Sub(vAlpha, vMOld, vMNew, all);
    Reg::Max(vAlpha, vAlpha, minExp, all);
    Reg::Exp(vAlpha, vAlpha, all);
    Reg::MulDstAdd(vLOld, vAlpha, vRSum, all);
    Reg::DataCopy(mBuf, vMNew, all);
    Reg::DataCopy(lBuf, vLOld, all);
    Reg::DataCopy(alphaBuf, vAlpha, all);
}

// Causal/tail-masked 64x64 Online Softmax VF: 100% branchless, pure-register mNew/rsum + vectorized alpha/l!
// lBuf is fixed at mBuf + 512 (8 heads * 64 floats) to keep scalar VF params <= 7 (single PUSH_PB!).
__simd_vf__ inline void OnlineSoftmax64x64MaskedVF(
    __ubuf__ half* sPtr, __ubuf__ half* pPtr,
    __ubuf__ float* mBuf, __ubuf__ float* alphaBuf, __ubuf__ int32_t* limitBuf) {
    __ubuf__ float* lBuf = mBuf + 512U;
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> negInf, minExp, zero, one, vMNew, vRSum;
    Reg::RegTensor<int32_t> ramp, vRow;
    Reg::Duplicate(minExp, -88.0f, all);
    Reg::Mul(negInf, minExp, minExp, all);      // +7744.0f
    Reg::Mul(negInf, negInf, minExp, all);      // -681472.0f (< FP16_MIN = -65504, saves 1 PUSH_PB slot!)
    Reg::Duplicate(zero, 0.0f, all);
    Reg::Exp(one, zero, all);                   // 1.0f without extra PUSH_PB slot!
    Reg::Duplicate(vMNew, 0.0f, all);
    Reg::Duplicate(vRSum, 0.0f, all);
    Reg::Arange(ramp, 0);
    Reg::Duplicate(vRow, 0, allI);

    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 64U; ++r) {
        __ubuf__ half* sRow = sPtr + r * 64U;
        __ubuf__ half* pRow = pPtr + r * 64U;
        Reg::RegTensor<int32_t> vLim;
        Reg::MaskReg visMask, rowActive, eqR;
        Reg::RegTensor<half> sH, pH;
        Reg::RegTensor<float> s, rmax, mOld, mNew, p, rsum;

        Reg::Compare<int32_t, CMPMODE::EQ>(eqR, ramp, vRow, allI);
        Reg::Adds(vRow, vRow, 1, allI);
        Reg::DataCopy<int32_t, Reg::LoadDist::DIST_BRC_B32>(vLim, limitBuf + r);
        Reg::CompareScalar<int32_t, CMPMODE::GT>(rowActive, vLim, 0, allI);
        Reg::Compare<int32_t, CMPMODE::LT>(visMask, ramp, vLim, allI);

        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sH, sRow);
        Reg::Cast<float, half, h2f>(s, sH, all);
        Reg::Select(s, s, negInf, visMask);
        Reg::ReduceMax(rmax, s, all);
        Reg::Duplicate(rmax, rmax, all);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(mOld, mBuf + r);
        Reg::Max(mNew, mOld, rmax, all);
        Reg::Select(mNew, mNew, mOld, rowActive);
        Reg::Select(vMNew, mNew, vMNew, eqR);

        Reg::Sub(p, s, mNew, all);
        Reg::Max(p, p, minExp, all);
        Reg::Exp(p, p, all);
        Reg::Select(p, p, zero, visMask);
        Reg::ReduceSum(rsum, p, all);
        Reg::Duplicate(rsum, rsum, all);
        Reg::Select(vRSum, rsum, vRSum, eqR);

        Reg::Cast<half, float, f2h>(pH, p, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(pRow, pH, all);
    }

    // Vectorized 64-row masked state update in ONE single 64-lane VEXP + VMADD!
    Reg::RegTensor<int32_t> vLimAll;
    Reg::MaskReg activeAll;
    Reg::RegTensor<float> vMOld, vAlpha, vLOld;
    Reg::DataCopy(vLimAll, limitBuf);
    Reg::CompareScalar<int32_t, CMPMODE::GT>(activeAll, vLimAll, 0, allI);
    Reg::DataCopy(vMOld, mBuf);
    Reg::DataCopy(vLOld, lBuf);
    Reg::Sub(vAlpha, vMOld, vMNew, all);
    Reg::Max(vAlpha, vAlpha, minExp, all);
    Reg::Exp(vAlpha, vAlpha, all);
    Reg::Select(vAlpha, vAlpha, one, activeAll);
    Reg::MulDstAdd(vLOld, vAlpha, vRSum, all);
    Reg::DataCopy(mBuf, vMNew, all);
    Reg::DataCopy(lBuf, vLOld, all);
    Reg::DataCopy(alphaBuf, vAlpha, all);
}

// First KV block (kb==0): cast FP16 dO[16, 256] -> FP32 O[16, 256] without reading uninitialized L1_O.
__simd_vf__ inline void InitCast16x256VF(__ubuf__ float* oPtr, __ubuf__ half* dOPtr) {
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    auto all = Reg::CreateMask<float>();
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 16U; ++r) {
        __ubuf__ float* oRow = oPtr + r * 256U;
        __ubuf__ half* dRow = dOPtr + r * 256U;
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> d0, d1, d2, d3;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, dRow + 0);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, dRow + 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, dRow + 128);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, dRow + 192);
        Reg::Cast<float, half, h2f>(d0, h0, all);
        Reg::Cast<float, half, h2f>(d1, h1, all);
        Reg::Cast<float, half, h2f>(d2, h2, all);
        Reg::Cast<float, half, h2f>(d3, h3, all);
        Reg::DataCopy(oRow + 0, d0, all);
        Reg::DataCopy(oRow + 64, d1, all);
        Reg::DataCopy(oRow + 128, d2, all);
        Reg::DataCopy(oRow + 192, d3, all);
    }
}

// Subsequent KV blocks (kb>0): rescale & accumulate 16 rows x 256 cols FP32: O[r] = O[r] * alpha[r] + float(dO[r]).
__simd_vf__ inline void RescaleAccum16x256VF(
    __ubuf__ float* oPtr, __ubuf__ half* dOPtr, __ubuf__ float* alphaBuf) {
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    auto all = Reg::CreateMask<float>();
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 16U; ++r) {
        __ubuf__ float* oRow = oPtr + r * 256U;
        __ubuf__ half* dRow = dOPtr + r * 256U;
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> va, o0, o1, o2, o3, d0, d1, d2, d3;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(va, alphaBuf + r * kRowStateStride);
        Reg::DataCopy(o0, oRow + 0);
        Reg::DataCopy(o1, oRow + 64);
        Reg::DataCopy(o2, oRow + 128);
        Reg::DataCopy(o3, oRow + 192);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, dRow + 0);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, dRow + 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, dRow + 128);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, dRow + 192);
        Reg::Cast<float, half, h2f>(d0, h0, all);
        Reg::Cast<float, half, h2f>(d1, h1, all);
        Reg::Cast<float, half, h2f>(d2, h2, all);
        Reg::Cast<float, half, h2f>(d3, h3, all);
        Reg::MulDstAdd(o0, va, d0, all);
        Reg::MulDstAdd(o1, va, d1, all);
        Reg::MulDstAdd(o2, va, d2, all);
        Reg::MulDstAdd(o3, va, d3, all);
        Reg::DataCopy(oRow + 0, o0, all);
        Reg::DataCopy(oRow + 64, o1, all);
        Reg::DataCopy(oRow + 128, o2, all);
        Reg::DataCopy(oRow + 192, o3, all);
    }
}

// Finalize 16 rows x 256 cols: 100% branchless! out_f16[r] = half(O[r] / l[r]) (or +0.0 if l[r] <= 0).
__simd_vf__ inline void FinalizeNormalize16x256VF(
    __ubuf__ half* outPtr, __ubuf__ float* oPtr, __ubuf__ float* lBuf) {
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> one, zero;
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(zero, 0.0f, all);
    #pragma clang loop unroll(disable)
    for (uint32_t r = 0; r < 16U; ++r) {
        __ubuf__ half* dstRow = outPtr + r * 256U;
        __ubuf__ float* oRow = oPtr + r * 256U;
        Reg::RegTensor<float> vl, invL;
        Reg::MaskReg pos;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(vl, lBuf + r * kRowStateStride);
        Reg::CompareScalar<float, CMPMODE::GT>(pos, vl, 0.0f, all);
        Reg::Select(vl, vl, one, pos);
        Reg::Div(invL, one, vl, all);
        #pragma clang loop unroll(disable)
        for (uint32_t c = 0; c < 4U; ++c) {
            Reg::RegTensor<float> ov;
            Reg::RegTensor<half> hv;
            Reg::DataCopy(ov, oRow + c * 64U);
            Reg::Mul(ov, ov, invL, all);
            Reg::Select(ov, ov, zero, pos);
            Reg::Cast<half, float, f2h>(hv, ov, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dstRow + c * 64U, hv, all);
        }
    }
}

__aicore__ inline void L12L0A_NZ_64(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t k) {
    const uint16_t kStep = k / 16U;
    for (uint16_t i = 0; i < 4U; ++i) {
        load_cbuf_to_ca((__ca__ half*)(dst[i * 16U * k].GetPhyAddr()),
                        (__cbuf__ half*)(src[i * 256U].GetPhyAddr()),
                        0, kStep, 4, 0, false, inc);
    }
}

__aicore__ inline void L12L0B_KT_64x256(const LocalTensor<half>& dst, const LocalTensor<half>& src) {
    load_cbuf_to_cb((__cb__ half*)(dst.GetPhyAddr()), (__cbuf__ half*)(src.GetPhyAddr()),
                    0, 64, 1, 0, false, inc);
}

__aicore__ inline void L12L0B_V_64x256(const LocalTensor<half>& dst, const LocalTensor<half>& src) {
    for (uint16_t i = 0; i < 4U; ++i) {
        load_cbuf_to_cb((__cb__ half*)(dst[i * 16U * 256U].GetPhyAddr()),
                        (__cbuf__ half*)(src[i * 256U].GetPhyAddr()),
                        0, 16, 4, 0, true, inc);
    }
}

__aicore__ inline void UB2L1_ND2NZ(const LocalTensor<half>& dst, const LocalTensor<half>& src,
                                   uint16_t rows, uint16_t cols) {
    DataCopyParams p{};
    p.blockCount = rows;
    p.blockLen = 1;
    p.srcStride = static_cast<uint16_t>(cols / 16U - 1U);
    p.dstStride = 0;
    const uint16_t nBlocks = cols / 16U;
    for (uint16_t i = 0; i < nBlocks; ++i) {
        DataCopy(dst[static_cast<uint32_t>(i) * rows * 16U], src[static_cast<uint32_t>(i) * 16U], p);
    }
}

__aicore__ inline void LoadKvBlockToL1(
    const LocalTensor<half>& l1KBase, const LocalTensor<half>& l1VBase, uint32_t slot,
    const GlobalTensor<half>& kGM, const GlobalTensor<half>& vGM,
    const LocalTensor<int32_t>& pagesUB, uint32_t kvHead, uint32_t kb,
    uint32_t maxPages, uint32_t slabEndKv) {
    const uint32_t lp0 = kb * 2U;
    const uint32_t lp1 = lp0 + 1U;
    const uint64_t p0 = static_cast<uint64_t>(static_cast<uint32_t>(pagesUB.GetValue(lp0 < maxPages ? lp0 : 0U)));
    const bool hasP1 = (lp1 * 32U < slabEndKv) && (lp1 < maxPages);
    const uint64_t p1 = hasP1 ? static_cast<uint64_t>(static_cast<uint32_t>(pagesUB.GetValue(lp1))) : p0;
    const uint32_t slotOff = slot * 16384U;
    const DataCopyParams pageCopy{16, 32, 0, 32};
    DataCopy(l1KBase[slotOff],       kGM[(p0 * 2ULL + kvHead) * 8192ULL], pageCopy);
    DataCopy(l1KBase[slotOff + 512], kGM[(p1 * 2ULL + kvHead) * 8192ULL], pageCopy);
    DataCopy(l1VBase[slotOff],       vGM[(p0 * 2ULL + kvHead) * 8192ULL], pageCopy);
    DataCopy(l1VBase[slotOff + 512], vGM[(p1 * 2ULL + kvHead) * 8192ULL], pageCopy);
}

__aicore__ inline void LaunchQK(
    const LocalTensor<half>& l0aQ, const LocalTensor<half>& l1Q, const LocalTensor<half>& l0bK,
    const LocalTensor<half>& l0cS, const LocalTensor<half>& l1S,
    const MmadParams& mmQk, const FixpipeParamsV220& fpQk, uint32_t hIdx) {
    const uint32_t sSlot = hIdx & 1U;
    WaitFlag<HardEvent::M_MTE1>(5);
    L12L0A_NZ_64(l0aQ, l1Q[hIdx * 16384U], 256);
    SetFlag<HardEvent::MTE1_M>(0);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0cS, l0aQ, l0bK, mmQk);
    SetFlag<HardEvent::M_MTE1>(5);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::MTE1_FIX>(sSlot);
    Fixpipe<half, half, CFG_ROW_MAJOR>(l1S[sSlot * 4096U], l0cS, fpQk);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_MTE1>(sSlot);
}

__aicore__ inline void RunRescaleAccum(
    const LocalTensor<float>& l1O, const LocalTensor<half>& l1dO,
    const LocalTensor<float>& ubO, const LocalTensor<half>& ubdO,
    __ubuf__ float* ubOPtr, __ubuf__ half* ubdOPtr, __ubuf__ float* ubAlphaPtr,
    uint32_t hIdx, uint32_t curKb) {
    const uint32_t dSlot = hIdx & 1U;
    const uint32_t dOff = dSlot * 16384U;
    const uint32_t aBase = dSlot * 64U;
    WaitFlag<HardEvent::FIX_MTE1>(2U + dSlot);
    for (uint32_t q = 0; q < 4U; ++q) {
        const uint32_t qSlot = q & 1U;
        const uint32_t ev = 2U + qSlot;
        const uint32_t qOff = q * 4096U;
        WaitFlag<HardEvent::MTE3_MTE1>(ev);
        DataCopy(ubdO[qSlot * 4096U], l1dO[dOff + qOff], 4096U);
        if (curKb > 0U) {
            DataCopy(ubO[qSlot * 4096U], l1O[hIdx * 16384U + qOff], 4096U);
        }
        if (q == 3U) {
            SetFlag<HardEvent::MTE1_FIX>(2U + dSlot);  // L1_dO[dSlot] fully read by MTE1!
        }
        SetFlag<HardEvent::MTE1_V>(ev);
        WaitFlag<HardEvent::MTE1_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
        if (curKb == 0U) {
            InitCast16x256VF(ubOPtr + qSlot * 4096U, ubdOPtr + qSlot * 4096U);
        } else {
            RescaleAccum16x256VF(ubOPtr + qSlot * 4096U, ubdOPtr + qSlot * 4096U,
                                 ubAlphaPtr + aBase + q * 16U * kRowStateStride);
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(l1O[hIdx * 16384U + qOff], ubO[qSlot * 4096U], 4096U);
        SetFlag<HardEvent::MTE3_MTE1>(ev);
        SetFlag<HardEvent::MTE3_V>(ev);
    }
}

__aicore__ inline void RunFlashGqaPrefill(
    GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR pagesAddr,
    GM_ADDR allQLenAddr, GM_ADDR effLenAddr, GM_ADDR out0Addr, GM_ADDR out1Addr,
    uint32_t tokens, uint32_t maxPages) {
    // Supports up to 4096 pages = 131,072 tokens (128K context)!
    if ((tokens != 64U && tokens != 128U && tokens != 256U) || maxPages == 0U || maxPages > 4096U) {
        return;
    }

    GlobalTensor<half> qGM, kGM, vGM, out0GM, out1GM;
    GlobalTensor<int32_t> pagesGM;
    GlobalTensor<int64_t> allQLenGM;
    GlobalTensor<int16_t> effLenGM;
    qGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr));
    kGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr));
    vGM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr));
    pagesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pagesAddr));
    allQLenGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(allQLenAddr));
    effLenGM.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(effLenAddr));
    out0GM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out0Addr));
    out1GM.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out1Addr));

    const int64_t rawEnd = allQLenGM.GetValue(0);
    const int16_t rawValid = effLenGM.GetValue(0);
    const uint32_t maxTokensCap = maxPages * 32U;
    const uint32_t endPos = (rawEnd <= 0) ? 0U : (static_cast<uint64_t>(rawEnd) > maxTokensCap ? maxTokensCap : static_cast<uint32_t>(rawEnd));
    const uint32_t validLen = (rawValid <= 0) ? 0U : (static_cast<uint32_t>(rawValid) > tokens ? tokens : static_cast<uint32_t>(rawValid));
    const uint32_t startPos = (endPos >= validLen) ? (endPos - validLen) : 0U;

    TPipe pipe;
    // L1: 992 KiB total (<= 1024 KiB)
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    // UB: dataUB (64 KiB) + metaUB (8 KiB) + pagesUB (16 KiB) = 88 KiB (<= 128 KiB, up to 128K context!)
    TBuf<TPosition::VECCALC> dataUB, metaUB, pagesBuf;
    pipe.InitBuffer(l1Buf, 992U * 1024U);
    pipe.InitBuffer(l0aBuf, 40U * 1024U);
    pipe.InitBuffer(l0bBuf, 64U * 1024U);
    pipe.InitBuffer(l0cBuf, 64U * 1024U);
    pipe.InitBuffer(dataUB, 64U * 1024U);
    pipe.InitBuffer(metaUB, 8U * 1024U);
    pipe.InitBuffer(pagesBuf, 16U * 1024U);

    auto l1H = l1Buf.Get<half>();
    auto l1Q = l1H[0];                                  // 0..256 KiB (8 * 16384 halfs NZ)
    auto l1O = l1H[131072].ReinterpretCast<float>();    // 256..768 KiB (8 * 16384 floats ND)
    auto l1K = l1H[393216];                             // 768..832 KiB (2 * 16384 halfs NZ)
    auto l1V = l1H[425984];                             // 832..896 KiB (2 * 16384 halfs NZ)
    auto l1S = l1H[458752];                             // 896..912 KiB (2 * 4096 halfs ND)
    auto l1P = l1H[466944];                             // 912..928 KiB (2 * 4096 halfs NZ)
    auto l1dO = l1H[475136];                            // 928..992 KiB (2 * 16384 halfs ND)

    auto l0aH = l0aBuf.Get<half>();
    auto l0aQ = l0aH[0];                                // 0..32 KiB
    auto l0aP = l0aH[16384];                            // 32..40 KiB

    auto l0bH = l0bBuf.Get<half>();
    auto l0bK = l0bH[0];                                // 0..32 KiB
    auto l0bV = l0bH[16384];                            // 32..64 KiB

    // dav-l300 FP16xFP16 Cube natively accumulates into half L0C!
    auto l0cH = l0cBuf.Get<half>();
    auto l0cS = l0cH[0];                                // 0..8 KiB (64x64 half)
    auto l0cdO = l0cH[16384];                           // 32..64 KiB (64x256 half)

    auto dH = dataUB.Get<half>();
    auto ubS = dH[0];                                   // 0..8 KiB (4096 halfs)
    auto ubP = dH[4096];                                // 8..16 KiB (4096 halfs)
    auto ubO = dH[8192].ReinterpretCast<float>();       // 16..48 KiB (2 * 4096 floats, double-buffered!)
    auto ubQ = dH[0];                                   // 0..64 KiB (2 * 16384 halfs, double-buffered Q prologue!)
    auto ubdO = dH[24576];                              // 48..64 KiB (2 * 4096 halfs, double-buffered!)
    auto ubOut = dH[24576];                             // 48..64 KiB (2 * 4096 halfs, epilogue double buffer!)

    auto mF = metaUB.Get<float>();
    auto ubM = mF[0];                                   // 0..2 KiB (8 * 64 floats)
    auto ubL = mF[512];                                 // 2..4 KiB (8 * 64 floats)
    auto ubAlpha = mF[1024];                            // 4..4.5 KiB (2 * 64 floats, double-buffered across heads!)
    auto ubLim = mF[1152].ReinterpretCast<int32_t>();   // 4.5..4.75 KiB (64 int32s, limit per row for masked blocks)

    auto ubPages = pagesBuf.Get<int32_t>();             // 0..16 KiB (up to 4096 pages = 128K!)

    // Load block_table once into pagesUB (32B aligned length).
    const uint32_t pagesCopyLen = (maxPages + 7U) / 8U * 8U;
    DataCopy(ubPages, pagesGM, pagesCopyLen);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);

    MmadParams mmQk{};
    mmQk.m = 64; mmQk.n = 64; mmQk.k = 256; mmQk.cmatrixInitVal = true;
    MmadParams mmPv{};
    mmPv.m = 64; mmPv.n = 256; mmPv.k = 64; mmPv.cmatrixInitVal = true;

    FixpipeParamsV220 fpQk{};
    fpQk.mSize = 64; fpQk.nSize = 64; fpQk.srcStride = 64; fpQk.dstStride = 64; fpQk.quantPre = QuantMode_t::NoQuant;
    FixpipeParamsV220 fpPv{};
    fpPv.mSize = 64; fpPv.nSize = 256; fpPv.srcStride = 64; fpPv.dstStride = 256; fpPv.quantPre = QuantMode_t::NoQuant;

    auto ubSPtr = reinterpret_cast<__ubuf__ half*>(ubS.GetPhyAddr());
    auto ubPPtr = reinterpret_cast<__ubuf__ half*>(ubP.GetPhyAddr());
    auto ubOPtr = reinterpret_cast<__ubuf__ float*>(ubO.GetPhyAddr());
    auto ubdOPtr = reinterpret_cast<__ubuf__ half*>(ubdO.GetPhyAddr());
    auto ubMPtr = reinterpret_cast<__ubuf__ float*>(ubM.GetPhyAddr());
    auto ubLPtr = reinterpret_cast<__ubuf__ float*>(ubL.GetPhyAddr());
    auto ubAlphaPtr = reinterpret_cast<__ubuf__ float*>(ubAlpha.GetPhyAddr());
    auto ubLimPtr = reinterpret_cast<__ubuf__ int32_t*>(ubLim.GetPhyAddr());

    const DataCopyParams qLoadParams{64, 16, 240, 0};

    for (uint32_t kvHead = 0; kvHead < 2U; ++kvHead) {
        GlobalTensor<half>& outGM = (kvHead == 0U) ? out0GM : out1GM;

        for (uint32_t slab = 0; slab < tokens; slab += 64U) {
            const uint32_t validInSlab = (validLen > slab) ? ((validLen - slab) < 64U ? (validLen - slab) : 64U) : 0U;

            // Fast path: fully padded slab -> emit exact zeros with zero Cube/KV work.
            if (validInSlab == 0U || endPos == 0U) {
                Duplicate(ubOut, static_cast<half>(0.0f), 8192U);
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint32_t h = 0; h < 8U; ++h) {
                    DataCopy(outGM[(h * tokens + slab) * 256U], ubOut, 8192U);
                    DataCopy(outGM[(h * tokens + slab + 32U) * 256U], ubOut, 8192U);
                }
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                continue;
            }

            const uint32_t slabQStart = startPos + slab;
            const uint32_t slabEndKv = slabQStart + validInSlab;
            const uint32_t numKvBlocks = (slabEndKv + 63U) / 64U;

            // 1. Double-buffered Q Prologue: load, scale (0.0625), and stage all 8 Q heads [64, 256] NZ into L1_Q.
            SetFlag<HardEvent::MTE3_MTE2>(0);
            SetFlag<HardEvent::MTE3_MTE2>(1);
            for (uint32_t h = 0; h < 8U; ++h) {
                const uint32_t qSlot = h & 1U;
                WaitFlag<HardEvent::MTE3_MTE2>(qSlot);
                DataCopy(ubQ[qSlot * 16384U], qGM[(slab * 16U + kvHead * 8U + h) * 256U], qLoadParams);
                SetFlag<HardEvent::MTE2_V>(qSlot);
                WaitFlag<HardEvent::MTE2_V>(qSlot);
                Muls(ubQ[qSlot * 16384U], ubQ[qSlot * 16384U], static_cast<half>(0.0625f), 16384U);
                SetFlag<HardEvent::V_MTE3>(qSlot);
                WaitFlag<HardEvent::V_MTE3>(qSlot);
                UB2L1_ND2NZ(l1Q[h * 16384U], ubQ[qSlot * 16384U], 64, 256);
                SetFlag<HardEvent::MTE3_MTE2>(qSlot);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(1);
            // Ensure all MTE3 (l1Q) writes are visible to MTE1 and UB (ubQ overlaps ubS/ubP/ubO) is free.
            SetFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);

            // 2. Initialize online softmax state for all 8 heads (m = -1e20, l = 0).
            Duplicate(ubM, -1.0e20f, 512U);
            Duplicate(ubL, 0.0f, 512U);
            PipeBarrier<PIPE_V>();

            // 3. Pipelined KV block loop + 8-head Cube/Vector software pipeline!
            //    K/V double-buffered in L1, resident in L0B across all 8 heads.
            //    Across h=0..7: Cube QK(h+1) overlaps Vector Softmax(h); Cube PV(h) overlaps Vector RescaleAccum(h-1)!
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::M_MTE1>(4);   // L0B_K + L0B_V free
            SetFlag<HardEvent::M_MTE1>(5);   // L0A_Q free
            SetFlag<HardEvent::M_MTE1>(6);   // L0A_P free
            SetFlag<HardEvent::FIX_M>(0);    // L0C_S free
            SetFlag<HardEvent::FIX_M>(1);    // L0C_dO free
            SetFlag<HardEvent::MTE1_FIX>(0); // L1_S[0] free
            SetFlag<HardEvent::MTE1_FIX>(1); // L1_S[1] free
            SetFlag<HardEvent::MTE1_FIX>(2); // L1_dO[0] free
            SetFlag<HardEvent::MTE1_FIX>(3); // L1_dO[1] free
            SetFlag<HardEvent::MTE1_MTE3>(0); // L1_P[0] free
            SetFlag<HardEvent::MTE1_MTE3>(1); // L1_P[1] free
            SetFlag<HardEvent::MTE3_V>(0);    // ubP free
            SetFlag<HardEvent::V_MTE1>(0);    // ubS free
            SetFlag<HardEvent::MTE3_MTE1>(2); // ubO[0] + ubdO[0] free
            SetFlag<HardEvent::MTE3_MTE1>(3); // ubO[1] + ubdO[1] free
            SetFlag<HardEvent::MTE3_V>(2);    // ubO[0] free for V
            SetFlag<HardEvent::MTE3_V>(3);    // ubO[1] free for V

            // Prefetch kb = 0 into slot 0.
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            LoadKvBlockToL1(l1K, l1V, 0U, kGM, vGM, ubPages, kvHead, 0U, maxPages, slabEndKv);
            SetFlag<HardEvent::MTE2_MTE1>(0);

            for (uint32_t kb = 0; kb < numKvBlocks; ++kb) {
                const uint32_t slot = kb & 1U;
                const uint32_t nextSlot = 1U - slot;
                const uint32_t kvStart = kb * 64U;
                const uint32_t kvValid = (slabEndKv - kvStart) < 64U ? (slabEndKv - kvStart) : 64U;
                const uint32_t isMasked = (kvStart + 64U <= slabQStart && validInSlab == 64U) ? 0U : 1U;

                // Prefetch next KV block overlapped with all 8 heads of current KV block.
                if (kb + 1U < numKvBlocks) {
                    WaitFlag<HardEvent::MTE1_MTE2>(nextSlot);
                    LoadKvBlockToL1(l1K, l1V, nextSlot, kGM, vGM, ubPages, kvHead, kb + 1U, maxPages, slabEndKv);
                    SetFlag<HardEvent::MTE2_MTE1>(nextSlot);
                }

                // Precompute per-row visible column limits ONCE per masked KV block (shared by all 8 heads!).
                if (isMasked) {
                    if (kb > 0U) {
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                    }
                    for (uint32_t r = 0; r < 64U; ++r) {
                        int32_t lim = 0;
                        if (r < validInSlab) {
                            const uint32_t qPos = slabQStart + r;
                            if (qPos >= kvStart) {
                                const uint32_t vis = qPos - kvStart + 1U;
                                lim = static_cast<int32_t>(vis < kvValid ? vis : kvValid);
                            }
                        }
                        ubLim.SetValue(r * kRowStateStride, lim);
                    }
                    SetFlag<HardEvent::S_V>(0);
                    WaitFlag<HardEvent::S_V>(0);
                }

                // Wait for current K/V in L1 and L0B free, then load K^T -> L0B_K, V -> L0B_V ONCE for all 8 heads!
                WaitFlag<HardEvent::MTE2_MTE1>(slot);
                WaitFlag<HardEvent::M_MTE1>(4);
                L12L0B_KT_64x256(l0bK, l1K[slot * 16384U]);
                L12L0B_V_64x256(l0bV, l1V[slot * 16384U]);
                SetFlag<HardEvent::MTE1_MTE2>(slot);

                // Kick off head 0 QK immediately on Cube!
                LaunchQK(l0aQ, l1Q, l0bK, l0cS, l1S, mmQk, fpQk, 0U);

                for (uint32_t h = 0; h < 8U; ++h) {
                    const uint32_t cur = h & 1U;

                    // 1. Copy S[h] -> ubS and launch QK(h+1) on Cube so Cube QK(h+1) overlaps Vector Softmax(h)!
                    WaitFlag<HardEvent::FIX_MTE1>(cur);
                    WaitFlag<HardEvent::V_MTE1>(0);
                    DataCopy(ubS, l1S[cur * 4096U], 4096U);
                    SetFlag<HardEvent::MTE1_FIX>(cur);
                    SetFlag<HardEvent::MTE1_V>(0);

                    if (h + 1U < 8U) {
                        LaunchQK(l0aQ, l1Q, l0bK, l0cS, l1S, mmQk, fpQk, h + 1U);
                    }

                    // 2. Vector Softmax(h) -> ubP -> MTE3 ND2NZ -> L1_P[cur] (overlaps Cube QK(h+1)!).
                    WaitFlag<HardEvent::MTE1_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    PipeBarrier<PIPE_V>();
                    if (isMasked) {
                        OnlineSoftmax64x64MaskedVF(ubSPtr, ubPPtr, ubMPtr + h * 64U,
                                                   ubAlphaPtr + cur * 64U, ubLimPtr);
                    } else {
                        OnlineSoftmax64x64UnmaskedVF(ubSPtr, ubPPtr, ubMPtr + h * 64U, ubLPtr + h * 64U,
                                                     ubAlphaPtr + cur * 64U);
                    }
                    SetFlag<HardEvent::V_MTE1>(0);
                    SetFlag<HardEvent::V_MTE3>(0);

                    WaitFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::MTE1_MTE3>(cur);
                    UB2L1_ND2NZ(l1P[cur * 4096U], ubP, 64, 64);
                    SetFlag<HardEvent::MTE3_V>(0);
                    SetFlag<HardEvent::MTE3_MTE1>(cur);

                    // 3. Kick off Cube PV(h) -> L1_dO[cur] BEFORE running Vector RescaleAccum(h-1)!
                    //    Cube PV(h) runs 100% in parallel with Vector RescaleAccum(h-1)!
                    WaitFlag<HardEvent::MTE3_MTE1>(cur);
                    WaitFlag<HardEvent::M_MTE1>(6);
                    L12L0A_NZ_64(l0aP, l1P[cur * 4096U], 64);
                    SetFlag<HardEvent::MTE1_MTE3>(cur);
                    SetFlag<HardEvent::MTE1_M>(1);
                    WaitFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    Mmad(l0cdO, l0aP, l0bV, mmPv);
                    SetFlag<HardEvent::M_MTE1>(6);
                    if (h == 7U) {
                        SetFlag<HardEvent::M_MTE1>(4);  // L0B_K & L0B_V done for this kb!
                    }
                    SetFlag<HardEvent::M_FIX>(1);
                    WaitFlag<HardEvent::M_FIX>(1);
                    WaitFlag<HardEvent::MTE1_FIX>(2U + cur);
                    Fixpipe<half, half, CFG_ROW_MAJOR>(l1dO[cur * 16384U], l0cdO, fpPv);
                    SetFlag<HardEvent::FIX_M>(1);
                    SetFlag<HardEvent::FIX_MTE1>(2U + cur);

                    // 4. Run Vector RescaleAccum(h-1) in parallel with Cube PV(h)!
                    if (h > 0U) {
                        RunRescaleAccum(l1O, l1dO, ubO, ubdO, ubOPtr, ubdOPtr, ubAlphaPtr, h - 1U, kb);
                    }
                }
                // Drain head 7 RescaleAccum for this kb (overlaps with next kb's MTE2 KV prefetch!).
                RunRescaleAccum(l1O, l1dO, ubO, ubdO, ubOPtr, ubdOPtr, ubAlphaPtr, 7U, kb);
            }

            // Drain all main-loop events before Epilogue reuses UB/L1_O.
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::M_MTE1>(4);
            WaitFlag<HardEvent::M_MTE1>(5);
            WaitFlag<HardEvent::M_MTE1>(6);
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::MTE1_FIX>(0);
            WaitFlag<HardEvent::MTE1_FIX>(1);
            WaitFlag<HardEvent::MTE1_FIX>(2);
            WaitFlag<HardEvent::MTE1_FIX>(3);
            WaitFlag<HardEvent::MTE1_MTE3>(0);
            WaitFlag<HardEvent::MTE1_MTE3>(1);
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::V_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::MTE3_MTE1>(3);
            WaitFlag<HardEvent::MTE3_V>(2);
            WaitFlag<HardEvent::MTE3_V>(3);

            // 4. Epilogue: double-buffered MTE1 (L1_O->ubO) + V (FinalizeVF) + MTE3 (ubOut->outGM).
            SetFlag<HardEvent::V_MTE1>(0);
            SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            uint32_t outStep = 0;
            for (uint32_t h = 0; h < 8U; ++h) {
                for (uint32_t q = 0; q < 4U; ++q) {
                    const uint32_t oSlot = outStep & 1U;
                    const uint32_t rowBase = q * 16U;
                    WaitFlag<HardEvent::V_MTE1>(oSlot);
                    DataCopy(ubO[oSlot * 4096U], l1O[h * 16384U + q * 4096U], 4096U);
                    SetFlag<HardEvent::MTE1_V>(oSlot);
                    WaitFlag<HardEvent::MTE1_V>(oSlot);
                    WaitFlag<HardEvent::MTE3_V>(oSlot);
                    FinalizeNormalize16x256VF(
                        reinterpret_cast<__ubuf__ half*>(ubOut[oSlot * 4096U].GetPhyAddr()),
                        ubOPtr + oSlot * 4096U, ubLPtr + h * 64U + rowBase * kRowStateStride);
                    SetFlag<HardEvent::V_MTE1>(oSlot);
                    SetFlag<HardEvent::V_MTE3>(oSlot);
                    WaitFlag<HardEvent::V_MTE3>(oSlot);
                    DataCopy(outGM[(h * tokens + slab + rowBase) * 256U], ubOut[oSlot * 4096U], 4096U);
                    SetFlag<HardEvent::MTE3_V>(oSlot);
                    ++outStep;
                }
            }
            WaitFlag<HardEvent::V_MTE1>(0);
            WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
            PipeBarrier<PIPE_ALL>();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

} // namespace X90FlashGqa
} // namespace AscendC
