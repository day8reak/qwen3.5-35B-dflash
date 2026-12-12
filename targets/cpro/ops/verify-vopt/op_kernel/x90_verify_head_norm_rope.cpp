#include "kernel_operator.h"
using namespace AscendC;

// Fused OffsetRmsNorm(256) + PartialRoPE(64) for Full-Attn K (H=2 heads, supports M=16 AND M=8!).
// Input:  x[M, 512] FP16 ([M, 2, 256]), gamma[256] FP16, pos[M] INT32, cos[2048, 64] FP16, sin[2048, 64] FP16
// Output: y[M, 512] FP16
namespace VerifyHeadNormRope {

constexpr uint32_t kHeads = 2;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kTokWords = kHeads * kHeadDim; // 512

template<uint32_t kRows>
__simd_vf__ inline void NormAndRopeAllK(
    __ubuf__ half* kBuf, __ubuf__ float* gammaF, __ubuf__ half* cosBuf, __ubuf__ half* sinBuf, __ubuf__ float* scratch) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t half32 = 32;
    auto mask32 = Reg::UpdateMask<float>(half32);
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    Reg::RegTensor<float> g0, g1, g2, g3, one;
    Reg::LoadAlign(g0, gammaF);
    Reg::LoadAlign(g1, gammaF + 64);
    Reg::LoadAlign(g2, gammaF + 128);
    Reg::LoadAlign(g3, gammaF + 192);
    Reg::Duplicate(one, 1.0f, all);

    for (uint16_t m = 0; m < static_cast<uint16_t>(kRows); ++m) {
        Reg::RegTensor<half> hc0, hs0, hc1, hs1;
        Reg::RegTensor<float> c0, c1, s0, s1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc0, cosBuf + m * 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs0, sinBuf + m * 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc1, cosBuf + m * 64 + 32);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs1, sinBuf + m * 64 + 32);
        Reg::Cast<float, half, h2f>(c0, hc0, mask32);
        Reg::Cast<float, half, h2f>(s0, hs0, mask32);
        Reg::Cast<float, half, h2f>(c1, hc1, mask32);
        Reg::Cast<float, half, h2f>(s1, hs1, mask32);

        for (uint16_t h = 0; h < kHeads; ++h) {
            __ubuf__ half* kp = kBuf + m * kTokWords + h * kHeadDim;
            Reg::RegTensor<half> h0, h1, h2, h3;
            Reg::RegTensor<float> x0, x1, x2, x3, sq, s, inv;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, kp);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, kp + 64);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, kp + 128);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, kp + 192);
            Reg::Cast<float, half, h2f>(x0, h0, all);
            Reg::Cast<float, half, h2f>(x1, h1, all);
            Reg::Cast<float, half, h2f>(x2, h2, all);
            Reg::Cast<float, half, h2f>(x3, h3, all);

            Reg::Mul(sq, x0, x0, all);
            Reg::MulAddDst(sq, x1, x1, all);
            Reg::MulAddDst(sq, x2, x2, all);
            Reg::MulAddDst(sq, x3, x3, all);
            Reg::ReduceSum(s, sq, all);
            Reg::Muls(s, s, 1.0f / 256.0f, all);
            Reg::Adds(s, s, 1e-6f, all);
            Reg::Sqrt(s, s, all);
            Reg::Div(inv, one, s, all);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scratch, inv, all);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, scratch);

            Reg::Mul(x0, x0, inv, all); Reg::Mul(x0, x0, g0, all);
            Reg::Mul(x1, x1, inv, all); Reg::Mul(x1, x1, g1, all);
            Reg::Mul(x2, x2, inv, all); Reg::Mul(x2, x2, g2, all);
            Reg::Mul(x3, x3, inv, all); Reg::Mul(x3, x3, g3, all);

            Reg::Cast<half, float, f2h>(h0, x0, all);
            Reg::Cast<half, float, f2h>(h1, x1, all);
            Reg::Cast<half, float, f2h>(h2, x2, all);
            Reg::Cast<half, float, f2h>(h3, x3, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp, h0, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp + 64, h1, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp + 128, h2, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp + 192, h3, all);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

            Reg::RegTensor<half> ha, hb, ho0, ho1;
            Reg::RegTensor<float> a, b, negB, r0, r1, t0, t1;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(ha, kp);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hb, kp + 32);
            Reg::Cast<float, half, h2f>(a, ha, mask32);
            Reg::Cast<float, half, h2f>(b, hb, mask32);

            Reg::Mul(r0, a, c0, mask32);
            Reg::Muls(negB, b, -1.0f, mask32);
            Reg::Mul(t0, negB, s0, mask32);
            Reg::Add(r0, r0, t0, mask32);

            Reg::Mul(r1, b, c1, mask32);
            Reg::Mul(t1, a, s1, mask32);
            Reg::Add(r1, r1, t1, mask32);

            Reg::Cast<half, float, f2h>(ho0, r0, mask32);
            Reg::Cast<half, float, f2h>(ho1, r1, mask32);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp, ho0, mask32);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(kp + 32, ho1, mask32);
        }
    }
}

template<uint32_t kRows>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR gamma, GM_ADDR pos, GM_ADDR cosTbl, GM_ADDR sinTbl, GM_ADDR y, uint32_t cosRows) {
    GlobalTensor<half> xGm, gammaGm, cosGm, sinGm, yGm;
    GlobalTensor<int32_t> posGm;
    xGm.SetGlobalBuffer((__gm__ half*)x);
    gammaGm.SetGlobalBuffer((__gm__ half*)gamma, kHeadDim);
    posGm.SetGlobalBuffer((__gm__ int32_t*)pos);
    cosGm.SetGlobalBuffer((__gm__ half*)cosTbl);
    sinGm.SetGlobalBuffer((__gm__ half*)sinTbl);
    yGm.SetGlobalBuffer((__gm__ half*)y);

    // Entire M*512 = 16 KB (M=16) or 8 KB (M=8) fits in UB in ONE shot!
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 32 * 1024);

    auto kBuf    = buf.Get<half>();                         // 16 * 512 half = 16 KB
    auto cosBuf  = kBuf[16 * kTokWords];                    // 16 * 64 half  = 2 KB
    auto sinBuf  = cosBuf[16 * 64];                         // 16 * 64 half  = 2 KB
    auto gammaH  = sinBuf[16 * 64];                         // 256 half      = 512 B
    auto gammaF  = gammaH[kHeadDim].ReinterpretCast<float>(); // 256 float   = 1 KB
    auto posUB   = gammaF[kHeadDim].ReinterpretCast<int32_t>(); // 16 int32  = 64 B
    auto scratch = posUB[16].ReinterpretCast<float>();      // 64 float      = 256 B

    DataCopy(gammaH, gammaGm, kHeadDim);
    DataCopy(posUB, posGm, kRows);
    DataCopy(kBuf, xGm, kRows * kTokWords);
    PipeBarrier<PIPE_ALL>();
    Cast(gammaF, gammaH, RoundMode::CAST_NONE, kHeadDim);
    PipeBarrier<PIPE_V>();
    Adds(gammaF, gammaF, 1.0f, kHeadDim);

    if (cosRows == kRows) {
        DataCopy(cosBuf, cosGm, kRows * 64u);
        DataCopy(sinBuf, sinGm, kRows * 64u);
    } else {
        const int32_t maxPos = (cosRows > 0) ? static_cast<int32_t>(cosRows - 1u) : 0;
        for (uint32_t m = 0; m < kRows; ++m) {
            int32_t p = posUB.GetValue(m);
            if (p < 0) p = 0;
            if (p > maxPos) p = maxPos;
            DataCopy(cosBuf[m * 64], cosGm[static_cast<uint64_t>(p) * 64u], 64);
            DataCopy(sinBuf[m * 64], sinGm[static_cast<uint64_t>(p) * 64u], 64);
        }
    }
    PipeBarrier<PIPE_ALL>();

    NormAndRopeAllK<kRows>(
        (__ubuf__ half*)kBuf.GetPhyAddr(),
        (__ubuf__ float*)gammaF.GetPhyAddr(),
        (__ubuf__ half*)cosBuf.GetPhyAddr(),
        (__ubuf__ half*)sinBuf.GetPhyAddr(),
        (__ubuf__ float*)scratch.GetPhyAddr());
    PipeBarrier<PIPE_ALL>();

    DataCopy(yGm, kBuf, kRows * kTokWords);
    PipeBarrier<PIPE_ALL>();
}
} // namespace VerifyHeadNormRope

extern "C" __global__ __aicore__ void x90_verify_head_norm_rope(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR pos, GM_ADDR cos_tbl, GM_ADDR sin_tbl,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        VerifyHeadNormRope::Run<8>(x, gamma, pos, cos_tbl, sin_tbl, y, t.cosRows);
    } else {
        VerifyHeadNormRope::Run<16>(x, gamma, pos, cos_tbl, sin_tbl, y, t.cosRows);
    }
}
