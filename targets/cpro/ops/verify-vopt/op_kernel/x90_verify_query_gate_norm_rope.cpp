#include "kernel_operator.h"
using namespace AscendC;

// Fused X90VerifyQueryGate + OffsetRmsNorm(256) + PartialRoPE(64) for Full-Attn Q (supports M=16 AND M=8!).
// Input:  projected[M, 8192] FP16 ([M, 16, 2, 256]), gamma[256] FP16, pos[M] INT32, cos[2048, 64] FP16, sin[2048, 64] FP16
// Output: query[M, 16, 256] FP16, gate[M, 4096] FP16
// Eliminates QueryGate16 + TargetNorm(256) + TargetRope16 = 20 ops across 10 Full-Attn layers!
namespace VerifyQGNormRope {

constexpr uint32_t kHeads = 16;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kTokWords = kHeads * kHeadDim; // 4096

__simd_vf__ inline void NormAndRope16Heads(
    __ubuf__ half* qBuf, __ubuf__ float* gammaF, __ubuf__ half* cosH, __ubuf__ half* sinH, __ubuf__ float* scratch) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t half32 = 32;
    auto mask32 = Reg::UpdateMask<float>(half32);
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    Reg::RegTensor<float> g0, g1, g2, g3, one, c0, c1, s0, s1;
    Reg::RegTensor<half> hc0, hs0, hc1, hs1;
    Reg::LoadAlign(g0, gammaF);
    Reg::LoadAlign(g1, gammaF + 64);
    Reg::LoadAlign(g2, gammaF + 128);
    Reg::LoadAlign(g3, gammaF + 192);
    Reg::Duplicate(one, 1.0f, all);

    // cos[0..31] in c0, cos[32..63] in c1 (same for sin)
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc0, cosH);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs0, sinH);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc1, cosH + 32);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs1, sinH + 32);
    Reg::Cast<float, half, h2f>(c0, hc0, mask32);
    Reg::Cast<float, half, h2f>(s0, hs0, mask32);
    Reg::Cast<float, half, h2f>(c1, hc1, mask32);
    Reg::Cast<float, half, h2f>(s1, hs1, mask32);

    for (uint16_t h = 0; h < kHeads; ++h) {
        __ubuf__ half* qp = qBuf + h * kHeadDim;
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> x0, x1, x2, x3, sq, s, inv;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, qp);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, qp + 64);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, qp + 128);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, qp + 192);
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

        // Round normalized heads to FP16 first (matching standalone OffsetRmsNorm -> PartialRoPE)
        Reg::Cast<half, float, f2h>(h0, x0, all);
        Reg::Cast<half, float, f2h>(h1, x1, all);
        Reg::Cast<half, float, f2h>(h2, x2, all);
        Reg::Cast<half, float, f2h>(h3, x3, all);
        // Write tail 64..255 immediately + store 0..63 to qp for 32-lane split RoPE load
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp, h0, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp + 64, h1, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp + 128, h2, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp + 192, h3, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        // Partial RoPE on dims [0..63]:
        //   out[0..31]  = a * c0 - b * s0
        //   out[32..63] = b * c1 + a * s1
        Reg::RegTensor<half> ha, hb, ho0, ho1;
        Reg::RegTensor<float> a, b, negB, r0, r1, t0, t1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(ha, qp);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hb, qp + 32);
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
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp, ho0, mask32);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(qp + 32, ho1, mask32);
    }
}

template<uint32_t kRows>
__aicore__ inline void Run(GM_ADDR projected, GM_ADDR gamma, GM_ADDR pos, GM_ADDR cosTbl, GM_ADDR sinTbl,
                           GM_ADDR qOut, GM_ADDR gOut, uint32_t cosRows) {
    GlobalTensor<half> projGm, gammaGm, cosGm, sinGm, qOutGm, gOutGm;
    GlobalTensor<int32_t> posGm;
    projGm.SetGlobalBuffer((__gm__ half*)projected);
    gammaGm.SetGlobalBuffer((__gm__ half*)gamma, kHeadDim);
    posGm.SetGlobalBuffer((__gm__ int32_t*)pos);
    cosGm.SetGlobalBuffer((__gm__ half*)cosTbl);
    sinGm.SetGlobalBuffer((__gm__ half*)sinTbl);
    qOutGm.SetGlobalBuffer((__gm__ half*)qOut);
    gOutGm.SetGlobalBuffer((__gm__ half*)gOut);

    // UB: q[2](16KB) + g[2](16KB) + cos[2](256B) + sin[2](256B) + gammaF(1KB) + pos(64B) + scratch(256B) = ~34 KB << 128 KB
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 48 * 1024);

    auto qBase   = buf.Get<half>();                         // 2 * 4096 half = 16 KB
    auto gBase   = qBase[2 * kTokWords];                    // 2 * 4096 half = 16 KB
    auto cosBase = gBase[2 * kTokWords];                    // 2 * 64 half   = 256 B
    auto sinBase = cosBase[2 * 64];                         // 2 * 64 half   = 256 B
    auto gammaF  = sinBase[2 * 64].ReinterpretCast<float>(); // 256 float     = 1 KB
    auto posUB   = gammaF[kHeadDim].ReinterpretCast<int32_t>(); // 16 int32    = 64 B
    auto scratch = posUB[16].ReinterpretCast<float>();      // 64 float      = 256 B

    DataCopy(qBase[0], gammaGm, kHeadDim);
    DataCopy(posUB, posGm, kRows);
    PipeBarrier<PIPE_ALL>();
    Cast(gammaF, qBase[0], RoundMode::CAST_NONE, kHeadDim);
    PipeBarrier<PIPE_V>();
    Adds(gammaF, gammaF, 1.0f, kHeadDim);
    PipeBarrier<PIPE_ALL>();

    int32_t posArr[16];
    const int32_t maxPos = (cosRows > 0) ? static_cast<int32_t>(cosRows - 1u) : 0;
    for (uint32_t m = 0; m < kRows; ++m) {
        if (cosRows == kRows) {
            posArr[m] = static_cast<int32_t>(m);
        } else {
            int32_t p = posUB.GetValue(m);
            if (p < 0) p = 0;
            if (p > maxPos) p = maxPos;
            posArr[m] = p;
        }
    }

    const DataCopyParams extract{static_cast<uint16_t>(kHeads), static_cast<uint16_t>(kHeadDim / 16),
                                 static_cast<uint16_t>(kHeadDim / 16), 0};

    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::MTE3_MTE2>(2);
    SetFlag<HardEvent::MTE3_MTE2>(3);

    // Prefetch token 0
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    DataCopy(qBase[0], projGm[0], extract);
    DataCopy(gBase[0], projGm[kHeadDim], extract);
    DataCopy(cosBase[0], cosGm[static_cast<uint64_t>(posArr[0]) * 64u], 64);
    DataCopy(sinBase[0], sinGm[static_cast<uint64_t>(posArr[0]) * 64u], 64);
    SetFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::MTE2_MTE3>(2);

    for (uint32_t m = 0; m < kRows; ++m) {
        const uint32_t slot = m & 1;
        if (m + 1 < kRows) {
            const uint32_t nxt = (m + 1) & 1;
            const uint32_t baseOff = (m + 1) * 2 * kTokWords;
            WaitFlag<HardEvent::MTE3_MTE2>(nxt);
            WaitFlag<HardEvent::MTE3_MTE2>(2 + nxt);
            DataCopy(qBase[nxt * kTokWords], projGm[baseOff], extract);
            DataCopy(gBase[nxt * kTokWords], projGm[baseOff + kHeadDim], extract);
            DataCopy(cosBase[nxt * 64], cosGm[static_cast<uint64_t>(posArr[m + 1]) * 64u], 64);
            DataCopy(sinBase[nxt * 64], sinGm[static_cast<uint64_t>(posArr[m + 1]) * 64u], 64);
            SetFlag<HardEvent::MTE2_V>(nxt);
            SetFlag<HardEvent::MTE2_MTE3>(2 + nxt);
        }

        // Write gate directly without waiting for Vector!
        WaitFlag<HardEvent::MTE2_MTE3>(2 + slot);
        DataCopy(gOutGm[m * kTokWords], gBase[slot * kTokWords], kTokWords);
        SetFlag<HardEvent::MTE3_MTE2>(2 + slot);

        // Norm + PartialRoPE on Q in-place
        WaitFlag<HardEvent::MTE2_V>(slot);
        NormAndRope16Heads(
            (__ubuf__ half*)qBase[slot * kTokWords].GetPhyAddr(),
            (__ubuf__ float*)gammaF.GetPhyAddr(),
            (__ubuf__ half*)cosBase[slot * 64].GetPhyAddr(),
            (__ubuf__ half*)sinBase[slot * 64].GetPhyAddr(),
            (__ubuf__ float*)scratch.GetPhyAddr());
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(qOutGm[m * kTokWords], qBase[slot * kTokWords], kTokWords);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    WaitFlag<HardEvent::MTE3_MTE2>(2);
    WaitFlag<HardEvent::MTE3_MTE2>(3);
    PipeBarrier<PIPE_ALL>();
}
} // namespace VerifyQGNormRope

extern "C" __global__ __aicore__ void x90_verify_query_gate_norm_rope(
    GM_ADDR projected, GM_ADDR gamma, GM_ADDR pos, GM_ADDR cos_tbl, GM_ADDR sin_tbl,
    GM_ADDR query, GM_ADDR gate, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        VerifyQGNormRope::Run<8>(projected, gamma, pos, cos_tbl, sin_tbl, query, gate, t.cosRows);
    } else {
        VerifyQGNormRope::Run<16>(projected, gamma, pos, cos_tbl, sin_tbl, query, gate, t.cosRows);
    }
}
