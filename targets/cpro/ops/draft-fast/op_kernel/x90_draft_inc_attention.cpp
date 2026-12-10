#include "kernel_operator.h"
using namespace AscendC;

namespace {

// Online FP32 softmax for 64 query rows (16 tokens x 4 Q-heads) against <= 32 KV slots.
// If applyMask != 0, adds mask[qRow, 0..span-1] (for causal noise tile!).
__simd_vf__ inline void onlineSoftmax64x32(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span, uint16_t applyMask) {
    uint32_t sp = span;
    uint32_t sp32 = 32;
    auto mSpan = Reg::UpdateMask<float>(sp);
    auto m32   = Reg::UpdateMask<float>(sp32);
    for (uint16_t qRow = 0; qRow < 16; ++qRow) {
        Reg::RegTensor<float> mk;
        if (applyMask) {
            Reg::LoadAlign(mk, mask + qRow * 32);
        }
        #pragma unroll
        for (uint16_t h = 0; h < 4; ++h) {
            uint16_t idx = qRow * 4 + h;
            __ubuf__ float* sp_ptr = scores + idx * 32;
            Reg::RegTensor<float> s, tmax;
            Reg::LoadAlign(s, sp_ptr);
            if (applyMask) {
                Reg::Add(s, s, mk, mSpan);
                Reg::StoreAlign(sp_ptr, s, mSpan);
            }
            Reg::ReduceMax(tmax, s, mSpan);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, tmax, mSpan);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f, m32);
    for (uint16_t idx = 0; idx < 64; ++idx) {
        __ubuf__ float* sp_ptr = scores + idx * 32;
        Reg::RegTensor<float> s, tmax, mold, mnew, diff, p, lold, al, sumP, lnew;
        Reg::LoadAlign(s, sp_ptr);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(tmax, alphaVec + idx);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(mold, mVec + idx);
        Reg::Max(mnew, mold, tmax, mSpan);
        Reg::Sub(diff, mold, mnew, mSpan);
        Reg::Exp(al, diff, mSpan);
        Reg::Sub(s, s, mnew, mSpan);
        Reg::Exp(p, s, mSpan);
        Reg::ReduceSum(sumP, p, mSpan);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lold, lVec + idx);
        Reg::Mul(lnew, lold, al, mSpan);
        Reg::Add(lnew, lnew, sumP, mSpan);
        if (span < 32) {
            Reg::StoreAlign(sp_ptr, zero, m32);
        }
        Reg::StoreAlign(sp_ptr, p, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mVec + idx, mnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(lVec + idx, lnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, al, mSpan);
    }
}

// Rescale acc[64, 128] by alphaVec[0..63] and add pv[64, 128] in ONE SIMD pass!
__simd_vf__ inline void rescaleAdd64x128(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* alphaVec) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 64; ++r) {
        Reg::RegTensor<float> al, a0, a1, v0, v1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(al, alphaVec + r);
        __ubuf__ float* ap = acc + r * 128;
        __ubuf__ float* vp = pv  + r * 128;
        Reg::LoadAlign(a0, ap);
        Reg::LoadAlign(a1, ap + 64);
        Reg::LoadAlign(v0, vp);
        Reg::LoadAlign(v1, vp + 64);
        Reg::MulAddDst(v0, a0, al, all);
        Reg::MulAddDst(v1, a1, al, all);
        Reg::StoreAlign(ap, v0, all);
        Reg::StoreAlign(ap + 64, v1, all);
    }
}

// Normalize acc[64, 128] by invL[0..63]
__simd_vf__ inline void norm64x128(__ubuf__ float* acc, __ubuf__ float* invL) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 64; ++r) {
        Reg::RegTensor<float> il, a0, a1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(il, invL + r);
        __ubuf__ float* ap = acc + r * 128;
        Reg::LoadAlign(a0, ap);
        Reg::LoadAlign(a1, ap + 64);
        Reg::Mul(a0, a0, il, all);
        Reg::Mul(a1, a1, il, all);
        Reg::StoreAlign(ap, a0, all);
        Reg::StoreAlign(ap + 64, a1, all);
    }
}

} // namespace

// Cube FP16 FlashAttention for 6-layer DFlash Draft (16 tokens, 32 Q-heads / 8 KV-heads, D=128, TILE=32).
// Runs all 8 KV heads on 1 unified KirinX90 core with zero scalar inner loops!
extern "C" __global__ __aicore__ void x90_draft_inc_attention(
    GM_ADDR q_gm, GM_ADDR kc_gm, GM_ADDR vc_gm, GM_ADDR kn_gm, GM_ADDR vn_gm,
    GM_ADDR total_ctx_gm, GM_ADDR causal_gm, GM_ADDR y_gm,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    (void)tiling;
    constexpr uint32_t QROWS = 16;
    constexpr uint32_t GQA   = 4;
    constexpr uint32_t D     = 128;
    constexpr uint32_t TILE  = 32;
    constexpr float    SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    GlobalTensor<half> Q, Kc, Vc, Kn, Vn, Y;
    GlobalTensor<int32_t> TC, CG;
    Q.SetGlobalBuffer((__gm__ half*)q_gm);
    Kc.SetGlobalBuffer((__gm__ half*)kc_gm);
    Vc.SetGlobalBuffer((__gm__ half*)vc_gm);
    Kn.SetGlobalBuffer((__gm__ half*)kn_gm);
    Vn.SetGlobalBuffer((__gm__ half*)vn_gm);
    TC.SetGlobalBuffer((__gm__ int32_t*)total_ctx_gm, 8);
    CG.SetGlobalBuffer((__gm__ int32_t*)causal_gm, 8);
    Y.SetGlobalBuffer((__gm__ half*)y_gm);

    TPipe pipe;
    // L1: l1_Q(16KB) + l1_K(8KB) + l1_V(8KB) + l1_P(4KB) + l1_S(4KB) + l1_PV(16KB) = 56 KB
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(l1,  (8192 + 4096 + 4096 + 2048 + 2048 + 8192) * sizeof(half)); // 56 KB
    pipe.InitBuffer(l0a, (8192 + 2048) * sizeof(half));                             // 20 KB
    pipe.InitBuffer(l0b, (4096 + 4096) * sizeof(half));                             // 16 KB
    pipe.InitBuffer(l0c, (2048 + 8192) * sizeof(half));                             // 20 KB
    pipe.InitBuffer(ub,  (8192 + 8192 + 2048 + 1024 + 512 + 256) * sizeof(float));  // 78.5 KB

    auto l1_h   = l1.Get<half>();
    auto l1_Q   = l1_h[0];
    auto l1_K   = l1_h[8192];
    auto l1_V   = l1_h[12288];
    auto l1_P   = l1_h[16384];
    auto l1_S   = l1_h[18432];
    auto l1_PV  = l1_h[20480];

    auto l0a_Q  = l0a.Get<half>();
    auto l0a_P  = l0a_Q[8192];
    auto l0b_K  = l0b.Get<half>();
    auto l0b_V  = l0b_K[4096];
    auto l0c_S  = l0c.Get<half>();
    auto l0c_PV = l0c_S[2048];

    auto ub_f    = ub.Get<float>();
    auto ub_acc  = ub_f[0];                                 // [64, 128] float = 32 KB
    auto ub_pv   = ub_f[8192];                              // [64, 128] float = 32 KB (also scratch half[16384]!)
    auto ub_S    = ub_f[16384];                             // [64, 32]  float = 8 KB
    auto ub_P_h  = ub_f[18432].ReinterpretCast<half>();     // [64, 32]  half  = 4 KB
    auto ub_mask = ub_f[19456];                             // [16, 32]  float = 2 KB (causal noise mask)
    auto ub_m    = ub_f[19968];                             // 64 floats
    auto ub_l    = ub_f[20032];                             // 64 floats
    auto ub_al   = ub_f[20096];                             // 64 floats
    auto ub_meta = ub_f[20160].ReinterpretCast<int32_t>();  // 64 int32s

    DataCopy(ub_meta, TC, 8);
    DataCopy(ub_meta[8], CG, 8);
    PipeBarrier<PIPE_ALL>();
    int32_t ctx_len = ub_meta.GetValue(0);
    int32_t causal  = ub_meta.GetValue(8);
    if (ctx_len < 0) ctx_len = 0;
    if (ctx_len > 2048) ctx_len = 2048;
    const uint32_t ctx_tiles = (static_cast<uint32_t>(ctx_len) + TILE - 1u) / TILE;

    // Prebuild causal noise mask [16, 32] once in UB (only used on final noise tile if causal != 0)
    if (causal != 0) {
        Duplicate(ub_mask, -1.0e9f, 512);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < QROWS; ++t) {
            for (uint32_t j = 0; j <= t; ++j) {
                ub_mask.SetValue(t * 32u + j, 0.0f);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    auto ub_q_h  = ub_pv.ReinterpretCast<half>();  // up to 16384 halfs (32 KB)
    auto ub_kv_h = ub_pv.ReinterpretCast<half>();  // [32, 128] = 4096 halfs (8 KB)

    for (uint32_t kvh = 0; kvh < 8; ++kvh) {
        // 1. Load Q [16, 4, 128] = [64, 128] half -> scale by 1/sqrt(128) -> pack FRACTAL_NZ -> L1 -> L0A
        for (uint32_t t = 0; t < QROWS; ++t) {
            DataCopy(ub_q_h[t * 512u], Q[(t * 32u + kvh * GQA) * D], 512);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(ub_acc, ub_q_h, RoundMode::CAST_NONE, 8192);
        PipeBarrier<PIPE_V>();
        Muls(ub_acc, ub_acc, SCALE, 8192);
        PipeBarrier<PIPE_V>();
        Cast(ub_q_h, ub_acc, RoundMode::CAST_RINT, 8192);
        PipeBarrier<PIPE_ALL>();

        // Pack [64, 128] ND -> [8 d16, 64, 16] FRACTAL_NZ in L1
        DataCopyParams q2nz{64, 1, 7, 0};
        for (uint32_t d16 = 0; d16 < 8; ++d16) {
            DataCopy(l1_Q[d16 * 1024u], ub_q_h[d16 * 16u], q2nz);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint16_t i = 0; i < 4; ++i) {
            load_cbuf_to_ca((__ca__ half*)(l0a_Q[i * 16 * 128].GetPhyAddr()),
                            (__cbuf__ half*)(l1_Q[256 * i].GetPhyAddr()),
                            0, 8, 4, 0, false, inc);
        }
        PipeBarrier<PIPE_ALL>();

        // 2. Init online softmax state & acc[64, 128] = 0
        Duplicate(ub_acc, 0.0f, 8192);
        Duplicate(ub_m, -1.0e30f, 64);
        Duplicate(ub_l, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();

        // 3. KV tile loop: ctx_tiles context tiles (span <= 32) + 1 noise tile (span = 16)
        const uint32_t total_tiles = ctx_tiles + 1u;
        for (uint32_t ti = 0; ti < total_tiles; ++ti) {
            const bool is_noise = (ti == ctx_tiles);
            uint16_t span = 16;
            if (!is_noise) {
                uint32_t j0 = ti * TILE;
                uint32_t rem = static_cast<uint32_t>(ctx_len) - j0;
                span = (rem < TILE) ? static_cast<uint16_t>(rem) : static_cast<uint16_t>(TILE);
                uint64_t off = (static_cast<uint64_t>(j0) * 8ULL + kvh) * D;
                DataCopy(ub_kv_h, Kc[off], DataCopyParams{span, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                if (span < TILE) {
                    Duplicate(ub_kv_h[static_cast<uint32_t>(span) * D], static_cast<half>(0), (TILE - span) * D);
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t d16 = 0; d16 < 8; ++d16) {
                    DataCopy(l1_K[d16 * 512u], ub_kv_h[d16 * 16u], DataCopyParams{32, 1, 7, 0});
                }
                PipeBarrier<PIPE_ALL>();

                DataCopy(ub_kv_h, Vc[off], DataCopyParams{span, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                if (span < TILE) {
                    Duplicate(ub_kv_h[static_cast<uint32_t>(span) * D], static_cast<half>(0), (TILE - span) * D);
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t d16 = 0; d16 < 8; ++d16) {
                    DataCopy(l1_V[d16 * 512u], ub_kv_h[d16 * 16u], DataCopyParams{32, 1, 7, 0});
                }
                PipeBarrier<PIPE_ALL>();
            } else {
                uint64_t off = static_cast<uint64_t>(kvh) * D;
                DataCopy(ub_kv_h, Kn[off], DataCopyParams{16, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[16 * D], static_cast<half>(0), 16 * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) {
                    DataCopy(l1_K[d16 * 512u], ub_kv_h[d16 * 16u], DataCopyParams{32, 1, 7, 0});
                }
                PipeBarrier<PIPE_ALL>();

                DataCopy(ub_kv_h, Vn[off], DataCopyParams{16, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[16 * D], static_cast<half>(0), 16 * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) {
                    DataCopy(l1_V[d16 * 512u], ub_kv_h[d16 * 16u], DataCopyParams{32, 1, 7, 0});
                }
                PipeBarrier<PIPE_ALL>();
            }

            // Load K^T [128, 32] and V [32, 128] into L0B
            load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()),
                            (__cbuf__ half*)(l1_K.GetPhyAddr()),
                            0, 16, 1, 0, false, inc);
            for (uint16_t i = 0; i < 2; ++i) {
                load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 128].GetPhyAddr()),
                                (__cbuf__ half*)(l1_V[256 * i].GetPhyAddr()),
                                0, 8, 2, 0, true, inc);
            }
            PipeBarrier<PIPE_ALL>();

            // QK^T on Cube: [64, 128] @ [128, 32] -> [64, 32] FP16
            mad((__cc__ half*)(l0c_S.GetPhyAddr()),
                (__ca__ half*)(l0a_Q.GetPhyAddr()),
                (__cb__ half*)(l0b_K.GetPhyAddr()),
                64, 128, 32, 0, false, false, true);
            PipeBarrier<PIPE_ALL>();
            FixpipeParamsV220 fpS{};
            fpS.mSize = 64; fpS.nSize = 32; fpS.srcStride = 64; fpS.dstStride = 32;
            fpS.quantPre = QuantMode_t::NoQuant;
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
            PipeBarrier<PIPE_ALL>();

            DataCopy(ub_P_h, l1_S, 2048);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, 2048);
            PipeBarrier<PIPE_V>();

            const uint16_t applyMask = (is_noise && causal != 0) ? 1 : 0;
            onlineSoftmax64x32((__ubuf__ float*)ub_S.GetPhyAddr(),
                               (__ubuf__ float*)ub_mask.GetPhyAddr(),
                               (__ubuf__ float*)ub_m.GetPhyAddr(),
                               (__ubuf__ float*)ub_l.GetPhyAddr(),
                               (__ubuf__ float*)ub_al.GetPhyAddr(),
                               span, applyMask);
            PipeBarrier<PIPE_V>();
            Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, 2048);
            PipeBarrier<PIPE_ALL>();

            // Pack P [64, 32] -> FRACTAL_NZ [2, 64, 16] -> L0A_P
            DataCopy(l1_P[0],    ub_P_h[0],  DataCopyParams{64, 1, 1, 0});
            DataCopy(l1_P[1024], ub_P_h[16], DataCopyParams{64, 1, 1, 0});
            PipeBarrier<PIPE_ALL>();
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 32].GetPhyAddr()),
                                (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                0, 2, 4, 0, false, inc);
            }
            PipeBarrier<PIPE_ALL>();

            // PV on Cube: [64, 32] @ [32, 128] -> [64, 128] FP16
            mad((__cc__ half*)(l0c_PV.GetPhyAddr()),
                (__ca__ half*)(l0a_P.GetPhyAddr()),
                (__cb__ half*)(l0b_V.GetPhyAddr()),
                64, 32, 128, 0, false, false, true);
            PipeBarrier<PIPE_ALL>();
            FixpipeParamsV220 fpPV{};
            fpPV.mSize = 64; fpPV.nSize = 128; fpPV.srcStride = 64; fpPV.dstStride = 128;
            fpPV.quantPre = QuantMode_t::NoQuant;
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
            PipeBarrier<PIPE_ALL>();

            // Copy all [64, 128] PV -> UB in 2 halves of 4096 halfs, cast to FP32, rescaleAdd64x128!
            auto pv_h = ub_S.ReinterpretCast<half>(); // 4096 halfs = 8 KB
            DataCopy(pv_h, l1_PV[0], 4096);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_pv[0], pv_h, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_ALL>();
            DataCopy(pv_h, l1_PV[4096], 4096);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_pv[4096], pv_h, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            rescaleAdd64x128((__ubuf__ float*)ub_acc.GetPhyAddr(),
                             (__ubuf__ float*)ub_pv.GetPhyAddr(),
                             (__ubuf__ float*)ub_al.GetPhyAddr());
            PipeBarrier<PIPE_ALL>();
        }

        // 4. Final normalize acc /= l and store to Y[t, kvh*4 + g, 128]
        Reciprocal(ub_al, ub_l, 64);
        PipeBarrier<PIPE_V>();
        norm64x128((__ubuf__ float*)ub_acc.GetPhyAddr(), (__ubuf__ float*)ub_al.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        Cast(ub_q_h, ub_acc, RoundMode::CAST_RINT, 8192);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < QROWS; ++t) {
            DataCopy(Y[(t * 32u + kvh * GQA) * D], ub_q_h[t * 512u], 512);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
