#pragma once
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"

using namespace AscendC;

namespace FlashDecodeCube {

// Scale 8 rows x 256 cols of Q by 0.0625f into dst[0..7, 256] and zero pad rows [8..15, 256].
// Params: 2 (<= 7).
__simd_vf__ inline void PrepQ16x256VF(__ubuf__ half *dst, __ubuf__ half *src) {
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> vScale, vZero;
    Reg::Duplicate(vScale, 0.0625f, all);
    Reg::Duplicate(vZero, 0.0f, all);
    #pragma clang loop unroll(disable)
    for (uint16_t i = 0; i < 32; ++i) {
        Reg::RegTensor<half> h;
        Reg::RegTensor<float> f;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, src + i * 64);
        Reg::Cast<float, half, h2f>(f, h, all);
        Reg::Mul(f, f, vScale, all);
        Reg::Cast<half, float, f2h>(h, f, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dst + i * 64, h, all);
    }
    Reg::RegTensor<half> hZero;
    Reg::Cast<half, float, f2h>(hZero, vZero, all);
    #pragma clang loop unroll(disable)
    for (uint16_t i = 32; i < 64; ++i) {
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dst + i * 64, hZero, all);
    }
}

// Init mOld[0..7] = -1e20f, lOld[0..7] = 0.0f, ubO[8*256] = 0.0f, ubP[8..15, 64] = 0.0h.
// metaBuf layout (256 floats): [0..15]=mOld, [16..31]=lOld, [32..47]=alpha, [48..63]=beta.
// Params: 3 (<= 7).
__simd_vf__ inline void InitStateVF(__ubuf__ float *ubO, __ubuf__ float *metaBuf, __ubuf__ half *ubPPad) {
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    uint32_t eight = 8;
    auto m8 = Reg::UpdateMask<float>(eight);
    Reg::RegTensor<float> vZero, vNegInf;
    Reg::Duplicate(vZero, 0.0f, all);
    Reg::Duplicate(vNegInf, -1.0e20f, m8);
    Reg::StoreAlign(metaBuf,      vNegInf, m8);
    Reg::StoreAlign(metaBuf + 16, vZero,   m8);
    #pragma clang loop unroll(disable)
    for (uint16_t i = 0; i < 32; ++i) {
        Reg::StoreAlign(ubO + i * 64, vZero, all);
    }
    Reg::RegTensor<half> hZero;
    Reg::Cast<half, float, f2h>(hZero, vZero, all);
    #pragma clang loop unroll(disable)
    for (uint16_t i = 0; i < 8; ++i) {
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(ubPPad + i * 64, hZero, all);
    }
}

// Sanitize a partial V page [16 d_blks, 32 toks, 16 c0]: zero token slots [validToks..31]
// so Cube P@V never multiplies 0.0h * NaN/Inf from uninitialized KV cache tail slots!
// Only called ONCE per sequence if n % 32 != 0.
// Params: 2 (<= 7).
__simd_vf__ inline void SanitizeTailVPageVF(__ubuf__ half *pageV, uint32_t validToks) {
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    uint32_t sixteen = 16;
    auto m16 = Reg::UpdateMask<float>(sixteen);
    Reg::RegTensor<float> vZero;
    Reg::Duplicate(vZero, 0.0f, all);
    Reg::RegTensor<half> hZero;
    Reg::Cast<half, float, f2h>(hZero, vZero, m16);
    const uint16_t firstZero = static_cast<uint16_t>(validToks);
    const uint16_t nZero = static_cast<uint16_t>(32U - validToks);
    #pragma clang loop unroll(disable)
    for (uint16_t d = 0; d < 16; ++d) {
        __ubuf__ half *base = pageV + d * 512 + firstZero * 16;
        #pragma clang loop unroll(disable)
        for (uint16_t t = 0; t < nZero; ++t) {
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(base + t * 16, hZero, m16);
        }
    }
}

// Online softmax for 8 heads x 64 tokens using LOCAL BLOCK NORMALIZATION:
//   p_local = exp(clamp(s - mBlk, -88)) -> max(p_local) == 1.0 on EVERY block (zero FP16 underflow!)
//   mNew  = max(mOld, mBlk)
//   alpha = exp(clamp(mOld - mNew, -88))
//   beta  = exp(clamp(mBlk - mNew, -88))
//   lNew  = lOld * alpha + sum(p_local) * beta
// Stores half(p_local) into ubP[0..7, 64] (1 DIST_PACK_B32 VSTI per row!).
// Params: 4 (<= 7).
__simd_vf__ inline void OnlineSoftmax8x64VF(
    __ubuf__ half *ubS,
    __ubuf__ half *ubP,
    __ubuf__ float *metaBuf,
    uint32_t span)
{
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    uint32_t eight = 8;
    auto m8 = Reg::UpdateMask<float>(eight);
    uint32_t spanCopy = span;
    auto mSpan = Reg::UpdateMask<float>(spanCopy);

    Reg::RegTensor<float> vZero, vNegInf, vClamp, vMNew, vLNew, vAlpha, vBeta;
    Reg::Duplicate(vZero,   0.0f,     all);
    Reg::Duplicate(vNegInf, -1.0e20f, all);
    Reg::Duplicate(vClamp,  -88.0f,   all);
    Reg::Duplicate(vMNew,   -1.0e20f, m8);
    Reg::Duplicate(vLNew,   0.0f,     m8);
    Reg::Duplicate(vAlpha,  1.0f,     m8);
    Reg::Duplicate(vBeta,   1.0f,     m8);

    Reg::RegTensor<int32_t> headIds, vHead;
    Reg::Arange(headIds, 0);
    Reg::Duplicate(vHead, 0, m8);

    #pragma clang loop unroll(disable)
    for (uint16_t a = 0; a < 8; ++a) {
        Reg::RegTensor<half> sH, pH;
        Reg::RegTensor<float> s, sMasked, mBlk, mBlkB, mOld, mNew, dOld, dBlk, alpha, beta, sShift, p, sumP, sumPB, lOld, lNew;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(sH, ubS + a * 64);
        Reg::Cast<float, half, h2f>(s, sH, all);
        Reg::Select(sMasked, s, vNegInf, mSpan);
        Reg::ReduceMax(mBlk, sMasked, all);
        Reg::Duplicate(mBlkB, mBlk, all);

        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(mOld, metaBuf + a);
        Reg::Max(mNew, mOld, mBlkB, all);

        Reg::Sub(dOld, mOld, mNew, all);
        Reg::Max(dOld, dOld, vClamp, all);
        Reg::Exp(alpha, dOld, all);

        Reg::Sub(dBlk, mBlkB, mNew, all);
        Reg::Max(dBlk, dBlk, vClamp, all);
        Reg::Exp(beta, dBlk, all);

        // Normalize local block by mBlkB so max(p) == 1.0 -> zero FP16 underflow at 64K!
        Reg::Sub(sShift, sMasked, mBlkB, all);
        Reg::Max(sShift, sShift, vClamp, all);
        Reg::Exp(p, sShift, all);
        Reg::Select(p, p, vZero, mSpan);

        Reg::Cast<half, float, f2h>(pH, p, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(ubP + a * 64, pH, all);

        Reg::ReduceSum(sumP, p, all);
        Reg::Duplicate(sumPB, sumP, all);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lOld, metaBuf + 16 + a);
        Reg::Mul(lNew, lOld, alpha, all);
        Reg::MulAddDst(lNew, sumPB, beta, all);

        Reg::MaskReg isH;
        Reg::Compare<int32_t, CMPMODE::EQ>(isH, headIds, vHead, m8);
        Reg::Select(vMNew,  mNew,  vMNew,  isH);
        Reg::Select(vLNew,  lNew,  vLNew,  isH);
        Reg::Select(vAlpha, alpha, vAlpha, isH);
        Reg::Select(vBeta,  beta,  vBeta,  isH);
        Reg::Adds(vHead, vHead, 1, m8);
    }
    Reg::StoreAlign(metaBuf,      vMNew,  m8);
    Reg::StoreAlign(metaBuf + 16, vLNew,  m8);
    Reg::StoreAlign(metaBuf + 32, vAlpha, m8);
    Reg::StoreAlign(metaBuf + 48, vBeta,  m8);
}

// Update ubO[8, 256] = ubO * alpha + float(ubdO[8, 256]) * beta in FP32.
// Params: 3 (<= 7).
__simd_vf__ inline void RescaleAccum8x256VF(
    __ubuf__ float *ubO,
    __ubuf__ half *ubdO,
    __ubuf__ float *metaBuf)
{
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    auto all = Reg::CreateMask<float>();
    #pragma clang loop unroll(disable)
    for (uint16_t a = 0; a < 8; ++a) {
        Reg::RegTensor<float> vAlpha, vBeta;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(vAlpha, metaBuf + 32 + a);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(vBeta,  metaBuf + 48 + a);
        __ubuf__ float *oRow = ubO + a * 256;
        __ubuf__ half *dRow = ubdO + a * 256;
        #pragma clang loop unroll(disable)
        for (uint16_t c = 0; c < 4; ++c) {
            Reg::RegTensor<float> ov, dv;
            Reg::RegTensor<half> dh;
            Reg::LoadAlign(ov, oRow + c * 64);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(dh, dRow + c * 64);
            Reg::Cast<float, half, h2f>(dv, dh, all);
            Reg::Mul(ov, ov, vAlpha, all);
            Reg::MulAddDst(ov, dv, vBeta, all);
            Reg::StoreAlign(oRow + c * 64, ov, all);
        }
    }
}

// Normalize ubO[8, 256] / lOld[0..7] -> FP16 outH[8, 256] (1 DIST_PACK_B32 VSTI per iter!).
// Params: 3 (<= 7).
__simd_vf__ inline void Finalize8x256VF(
    __ubuf__ half *outH,
    __ubuf__ float *ubO,
    __ubuf__ float *lBuf)
{
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    static constexpr Reg::DivSpecificMode divMode = {
        Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    Reg::RegTensor<float> vOne;
    Reg::Duplicate(vOne, 1.0f, all);
    #pragma clang loop unroll(disable)
    for (uint16_t a = 0; a < 8; ++a) {
        Reg::RegTensor<float> vL, vInvL;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(vL, lBuf + a);
        Reg::Div<float, &divMode>(vInvL, vOne, vL, all);
        __ubuf__ float *oRow = ubO + a * 256;
        __ubuf__ half *yRow = outH + a * 256;
        #pragma clang loop unroll(disable)
        for (uint16_t c = 0; c < 4; ++c) {
            Reg::RegTensor<float> ov;
            Reg::RegTensor<half> yh;
            Reg::LoadAlign(ov, oRow + c * 64);
            Reg::Mul(ov, ov, vInvL, all);
            Reg::Cast<half, float, f2h>(yh, ov, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yRow + c * 64, yh, all);
        }
    }
}

__aicore__ inline void UB2L1_ND2NZ_16(const LocalTensor<half> &dst, const LocalTensor<half> &src, uint16_t cols) {
    DataCopyParams p{};
    p.blockCount = 16;
    p.blockLen = 1;
    p.srcStride = static_cast<uint16_t>(cols / 16U - 1U);
    p.dstStride = 0;
    const uint16_t nBlocks = cols / 16U;
    for (uint16_t i = 0; i < nBlocks; ++i) {
        DataCopy(dst[static_cast<uint32_t>(i) * 256U], src[static_cast<uint32_t>(i) * 16U], p);
    }
}

__aicore__ inline void L12L0B_KT_64x256(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    load_cbuf_to_cb((__cb__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()),
                    0, 64, 1, 0, false, inc);
}

__aicore__ inline void L12L0B_V_64x256(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    for (uint16_t i = 0; i < 4U; ++i) {
        load_cbuf_to_cb((__cb__ half *)(dst[i * 16U * 256U].GetPhyAddr()),
                        (__cbuf__ half *)(src[i * 256U].GetPhyAddr()),
                        0, 16, 4, 0, true, inc);
    }
}

}  // namespace FlashDecodeCube

class TiledPackedAttention {
    static constexpr uint32_t kGroup = 8;
    static constexpr uint32_t kHeadDim = 256;
    static constexpr uint32_t kPageToks = 32;
    static constexpr uint32_t kPageElems = 8192;      // [16 d, 32 t, 16 c0] = 16 KiB
    static constexpr uint32_t kMaxPagesChunk = 2048;  // 64K in 1 load; reloads for >64K
    static constexpr uint32_t kMaxContext = 131072;

    TPipe pipe;
    TBuf<TPosition::A1> l1Buf;
    TBuf<TPosition::A2> l0aBuf;
    TBuf<TPosition::B2> l0bBuf;
    TBuf<TPosition::CO1> l0cBuf;
    TBuf<TPosition::VECCALC> ubBuf;

    GlobalTensor<half> query, key, value, output;
    GlobalTensor<int32_t> pages;

    __aicore__ inline void LoadKvBlock(
        const LocalTensor<half> &l1K, const LocalTensor<half> &l1V, uint32_t slot,
        const LocalTensor<half> &ubTmp, const LocalTensor<int32_t> &pagesBuf,
        uint32_t loadedStart, uint32_t kvHead, uint32_t kb, uint32_t nPages, uint32_t nToks)
    {
        const uint32_t lp0 = kb * 2U;
        const uint32_t lp1 = lp0 + 1U;
        const uint64_t p0 = static_cast<uint64_t>(static_cast<uint32_t>(pagesBuf.GetValue(lp0 - loadedStart)));
        const bool hasP1 = (lp1 < nPages);
        const uint64_t p1 = hasP1 ? static_cast<uint64_t>(static_cast<uint32_t>(pagesBuf.GetValue(lp1 - loadedStart))) : p0;

        const uint32_t slotOff = slot * 16384U;
        const DataCopyParams pageCopy{16, 32, 0, 32};
        const uint64_t off0 = (p0 * 2ULL + kvHead) * kPageElems;
        const uint64_t off1 = (p1 * 2ULL + kvHead) * kPageElems;

        // K always streams straight GM -> L1 (NaN in unused tail K columns is masked by Vector Softmax).
        DataCopy(l1K[slotOff],       key[off0], pageCopy);
        DataCopy(l1K[slotOff + 512], key[off1], pageCopy);

        // V streams straight GM -> L1 for every full page; ONLY a partial last page (nToks % 32 != 0)
        // is sanitized in UB so Cube P@V never encounters 0.0h * NaN/Inf from uninitialized tail slots!
        const uint32_t tailMod = nToks & 31U;
        const bool p0Partial = (lp0 + 1U == nPages) && (tailMod != 0U);
        const bool p1Partial = hasP1 && (lp1 + 1U == nPages) && (tailMod != 0U);

        if (!p0Partial && !p1Partial) {
            DataCopy(l1V[slotOff],       value[off0], pageCopy);
            DataCopy(l1V[slotOff + 512], value[off1], pageCopy);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
            return;
        }

        // Rare path: executes at most ONCE per kvHead on the very last partial page.
        if (p0Partial) {
            // Ensure previous Vector/MTE3 uses of ubTmp are complete.
            DataCopy(ubTmp, value[off0], kPageElems);
            SetFlag<HardEvent::MTE2_V>(2);
            WaitFlag<HardEvent::MTE2_V>(2);
            FlashDecodeCube::SanitizeTailVPageVF((__ubuf__ half *)ubTmp.GetPhyAddr(), tailMod);
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            DataCopy(l1V[slotOff],       ubTmp, pageCopy);
            DataCopy(l1V[slotOff + 512], ubTmp, pageCopy);
            SetFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::MTE3_MTE1>(2);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        } else {
            // p0 is full, p1 is partial.
            DataCopy(l1V[slotOff], value[off0], pageCopy);
            DataCopy(ubTmp, value[off1], kPageElems);
            SetFlag<HardEvent::MTE2_V>(2);
            WaitFlag<HardEvent::MTE2_V>(2);
            FlashDecodeCube::SanitizeTailVPageVF((__ubuf__ half *)ubTmp.GetPhyAddr(), tailMod);
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            DataCopy(l1V[slotOff + 512], ubTmp, pageCopy);
            SetFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::MTE3_MTE1>(2);
            SetFlag<HardEvent::MTE2_MTE1>(slot);
        }
    }

public:
    __aicore__ inline void run(GM_ADDR qv, GM_ADDR kv, GM_ADDR vv, GM_ADDR /*mv*/,
                               GM_ADDR pv, GM_ADDR total, GM_ADDR yv,
                               bool rawPtrKv = false)
    {
        GlobalTensor<int64_t> nt;
        nt.SetGlobalBuffer((__gm__ int64_t *)total, 1);
        const uint32_t n = static_cast<uint32_t>(nt.GetValue(0));
        if (n == 0 || n > kMaxContext) return;

        query.SetGlobalBuffer((__gm__ half *)qv);
        if (rawPtrKv) {
            key.SetGlobalBuffer((__gm__ half *)kv);
            value.SetGlobalBuffer((__gm__ half *)vv);
        } else {
            key.SetGlobalBuffer(ListTensorDesc(kv).GetDataPtr<half>(0));
            value.SetGlobalBuffer(ListTensorDesc(vv).GetDataPtr<half>(0));
        }
        output.SetGlobalBuffer((__gm__ half *)yv);
        const uint32_t nPages = (n + kPageToks - 1U) / kPageToks;
        const uint32_t numBlocks = (nPages + 1U) / 2U;
        pages.SetGlobalBuffer((__gm__ int32_t *)pv, nPages);

        // L1 layout (148 KiB <= 512 KiB):
        //   [0..64K)     l1K[2 * 16384 half]
        //   [64..128K)   l1V[2 * 16384 half]
        //   [128..136K)  l1Q[4096 half]
        //   [136..138K)  l1S[1024 half]
        //   [138..140K)  l1P[1024 half]
        //   [140..148K)  l1dO[4096 half]
        pipe.InitBuffer(l1Buf,  148 * 1024);
        pipe.InitBuffer(l0aBuf,  10 * 1024);  // l0aQ (8K) + l0aP (2K) disjoint!
        pipe.InitBuffer(l0bBuf,  64 * 1024);  // l0bK (32K) + l0bV (32K)
        pipe.InitBuffer(l0cBuf,  10 * 1024);  // l0cS (2K) + l0cdO (8K)
        // UB layout (44 KiB <= 126 KiB):
        //   [0..8K)      ubO    (2048 float)   [8, 256]
        //   [8..9K)      ubS    (512 half)     [8, 64]
        //   [9..11K)     ubP    (1024 half)    [16, 64]
        //   [11..15K)    ubdO   (2048 half)    [8, 256]
        //   [15..16K)    ubMeta (256 float)    m, l, alpha, beta
        //   [16..32K)    ubTmp  (8192 half)    Q/Y staging + tail V sanitize
        //   [32..40K)    ubPages(2048 int32)   page indices
        pipe.InitBuffer(ubBuf,   40 * 1024);

        auto l1H = l1Buf.Get<half>();
        auto l1K  = l1H[0];
        auto l1V  = l1H[32768];
        auto l1Q  = l1H[65536];
        auto l1S  = l1H[69632];
        auto l1P  = l1H[70656];
        auto l1dO = l1H[71680];

        auto l0aH = l0aBuf.Get<half>();
        auto l0aQ = l0aH[0];
        auto l0aP = l0aH[4096];

        auto l0bH = l0bBuf.Get<half>();
        auto l0bK = l0bH[0];
        auto l0bV = l0bH[16384];

        auto l0cH  = l0cBuf.Get<half>();
        auto l0cS  = l0cH[0];
        auto l0cdO = l0cH[1024];

        auto ubF    = ubBuf.Get<float>();
        auto ubO    = ubF[0];                                  // 0..8 KiB
        auto ubS    = ubF[2048].ReinterpretCast<half>();       // 8..9 KiB
        auto ubP    = ubS[512];                                // 9..11 KiB
        auto ubdO   = ubP[1024];                               // 11..15 KiB
        auto ubMeta = ubdO[2048].ReinterpretCast<float>();     // 15..16 KiB
        auto ubTmp  = ubMeta[256].ReinterpretCast<half>();     // 16..32 KiB
        auto pagesBuf = ubTmp[8192].ReinterpretCast<int32_t>(); // 32..40 KiB

        MmadParams mmQk{};
        mmQk.m = 16; mmQk.n = 64; mmQk.k = 256; mmQk.cmatrixInitVal = true;
        MmadParams mmPv{};
        mmPv.m = 16; mmPv.n = 256; mmPv.k = 64; mmPv.cmatrixInitVal = true;

        FixpipeParamsV220 fpQk{};
        fpQk.mSize = 16; fpQk.nSize = 64; fpQk.srcStride = 16; fpQk.dstStride = 64; fpQk.quantPre = QuantMode_t::NoQuant;
        FixpipeParamsV220 fpPv{};
        fpPv.mSize = 16; fpPv.nSize = 256; fpPv.srcStride = 16; fpPv.dstStride = 256; fpPv.quantPre = QuantMode_t::NoQuant;

        uint32_t loadedStart = 0;
        const uint32_t initCnt = nPages < kMaxPagesChunk ? nPages : kMaxPagesChunk;
        const uint32_t initAligned = ((initCnt + 7U) / 8U) * 8U;
        DataCopy(pagesBuf, pages[0], initAligned);
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);

        for (uint32_t kvHead = 0; kvHead < 2U; ++kvHead) {
            const uint32_t base = kvHead * kGroup;
            if (loadedStart != 0U) {
                loadedStart = 0U;
                DataCopy(pagesBuf, pages[0], initAligned);
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
            }

            // 1. Load Q[base..base+7, 256] (4 KiB) -> scale * 0.0625 + zero pad rows 8..15 -> L1_Q NZ -> L0A_Q (resident!).
            DataCopy(ubTmp[4096], query[base * kHeadDim], kGroup * kHeadDim);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            FlashDecodeCube::PrepQ16x256VF((__ubuf__ half *)ubTmp.GetPhyAddr(),
                                           (__ubuf__ half *)ubTmp[4096].GetPhyAddr());
            PipeBarrier<PIPE_V>();
            FlashDecodeCube::InitStateVF((__ubuf__ float *)ubO.GetPhyAddr(),
                                         (__ubuf__ float *)ubMeta.GetPhyAddr(),
                                         (__ubuf__ half *)ubP[512].GetPhyAddr());
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            FlashDecodeCube::UB2L1_ND2NZ_16(l1Q, ubTmp, 256);
            SetFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            load_cbuf_to_ca((__ca__ half *)l0aQ.GetPhyAddr(), (__cbuf__ half *)l1Q.GetPhyAddr(),
                            0, 16, 1, 0, false, inc);
            SetFlag<HardEvent::MTE1_M>(0);
            WaitFlag<HardEvent::MTE1_M>(0);
            // Free ubTmp for tail-V sanitization if needed.
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);

            // 2. Initialize pipeline flags (NEVER use M_MTE1(0,1,2) or #7!).
            SetFlag<HardEvent::MTE1_MTE2>(0);
            SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::M_MTE1>(4);     // L0B + L0A_P free
            SetFlag<HardEvent::MTE1_FIX>(0);   // L1_S free
            SetFlag<HardEvent::MTE1_FIX>(1);   // L1_dO free
            SetFlag<HardEvent::V_MTE1>(0);     // ubS free
            SetFlag<HardEvent::V_MTE1>(1);     // ubdO free
            SetFlag<HardEvent::MTE3_V>(0);     // ubP free

            // Prefetch kb = 0 into slot 0.
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            LoadKvBlock(l1K, l1V, 0U, ubTmp, pagesBuf, loadedStart, kvHead, 0U, nPages, n);

            for (uint32_t kb = 0; kb < numBlocks; ++kb) {
                const uint32_t slot = kb & 1U;
                const uint32_t nextSlot = 1U - slot;
                const uint32_t tokStart = kb * 64U;
                const uint32_t remToks = n - tokStart;
                const uint32_t span = remToks < 64U ? remToks : 64U;

                // Prefetch kb + 1 (64 KiB K+V DMA straight GM -> L1) overlapped with all compute of kb!
                if (kb + 1U < numBlocks) {
                    const uint32_t nextLp0 = (kb + 1U) * 2U;
                    if (nextLp0 >= loadedStart + kMaxPagesChunk) {
                        loadedStart = nextLp0;
                        const uint32_t remP = nPages - loadedStart;
                        const uint32_t cnt = remP < kMaxPagesChunk ? remP : kMaxPagesChunk;
                        DataCopy(pagesBuf, pages[loadedStart], ((cnt + 7U) / 8U) * 8U);
                        SetFlag<HardEvent::MTE2_S>(0);
                        WaitFlag<HardEvent::MTE2_S>(0);
                    }
                    WaitFlag<HardEvent::MTE1_MTE2>(nextSlot);
                    LoadKvBlock(l1K, l1V, nextSlot, ubTmp, pagesBuf, loadedStart, kvHead, kb + 1U, nPages, n);
                }

                // Wait for K/V[slot] in L1 and L0B free, load K^T -> L0B_K and V -> L0B_V, release L1[slot] immediately!
                WaitFlag<HardEvent::MTE2_MTE1>(slot);
                WaitFlag<HardEvent::M_MTE1>(4);
                FlashDecodeCube::L12L0B_KT_64x256(l0bK, l1K[slot * 16384U]);
                FlashDecodeCube::L12L0B_V_64x256(l0bV, l1V[slot * 16384U]);
                SetFlag<HardEvent::MTE1_MTE2>(slot);
                SetFlag<HardEvent::MTE1_M>(0);

                // Cube Q @ K^T [16, 256] x [256, 64] -> L0C_S -> Fixpipe L1_S
                WaitFlag<HardEvent::MTE1_M>(0);
                Mmad(l0cS, l0aQ, l0bK, mmQk);
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::MTE1_FIX>(0);
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1S, l0cS, fpQk);
                SetFlag<HardEvent::FIX_MTE1>(0);

                // Copy rows 0..7 of L1_S (1 KiB) -> ubS -> Vector Online Softmax -> ubP[0..7, 64]
                WaitFlag<HardEvent::FIX_MTE1>(0);
                WaitFlag<HardEvent::V_MTE1>(0);
                DataCopy(ubS, l1S, 512);
                SetFlag<HardEvent::MTE1_FIX>(0);
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                FlashDecodeCube::OnlineSoftmax8x64VF((__ubuf__ half *)ubS.GetPhyAddr(),
                                                     (__ubuf__ half *)ubP.GetPhyAddr(),
                                                     (__ubuf__ float *)ubMeta.GetPhyAddr(),
                                                     span);
                SetFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::V_MTE3>(0);

                // Stage ubP[16, 64] ND -> l1P NZ (2 KiB) -> l0aP
                WaitFlag<HardEvent::V_MTE3>(0);
                FlashDecodeCube::UB2L1_ND2NZ_16(l1P, ubP, 64);
                SetFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                load_cbuf_to_ca((__ca__ half *)l0aP.GetPhyAddr(), (__cbuf__ half *)l1P.GetPhyAddr(),
                                0, 4, 1, 0, false, inc);
                SetFlag<HardEvent::MTE1_M>(1);

                // Cube P @ V [16, 64] x [64, 256] -> L0C_dO -> Fixpipe L1_dO (and release L0B+L0A_P!)
                WaitFlag<HardEvent::MTE1_M>(1);
                Mmad(l0cdO, l0aP, l0bV, mmPv);
                SetFlag<HardEvent::M_MTE1>(4);
                SetFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::MTE1_FIX>(1);
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1dO, l0cdO, fpPv);
                SetFlag<HardEvent::FIX_MTE1>(1);

                // Copy rows 0..7 of L1_dO (4 KiB) -> ubdO -> Vector O = O * alpha + dO * beta
                WaitFlag<HardEvent::FIX_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                DataCopy(ubdO, l1dO, 2048);
                SetFlag<HardEvent::MTE1_FIX>(1);
                SetFlag<HardEvent::MTE1_V>(1);

                WaitFlag<HardEvent::MTE1_V>(1);
                FlashDecodeCube::RescaleAccum8x256VF((__ubuf__ float *)ubO.GetPhyAddr(),
                                                     (__ubuf__ half *)ubdO.GetPhyAddr(),
                                                     (__ubuf__ float *)ubMeta.GetPhyAddr());
                SetFlag<HardEvent::V_MTE1>(1);
            }

            // Drain all balanced pipeline flags cleanly before finalize!
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::M_MTE1>(4);
            WaitFlag<HardEvent::MTE1_FIX>(0);
            WaitFlag<HardEvent::MTE1_FIX>(1);
            WaitFlag<HardEvent::V_MTE1>(0);
            WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_V>(0);

            // 3. Finalize: O / l -> FP16 into ubTmp (4 KiB) -> GM output[base..base+7, 256]
            PipeBarrier<PIPE_V>();
            FlashDecodeCube::Finalize8x256VF((__ubuf__ half *)ubTmp.GetPhyAddr(),
                                             (__ubuf__ float *)ubO.GetPhyAddr(),
                                             (__ubuf__ float *)ubMeta[16].GetPhyAddr());
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(output[base * kHeadDim], ubTmp, kGroup * kHeadDim);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
