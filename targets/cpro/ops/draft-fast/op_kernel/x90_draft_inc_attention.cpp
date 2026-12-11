#include "kernel_operator.h"
using namespace AscendC;

// V2: Ultra-fast Cube FP16 FlashAttention for 6-layer DFlash Draft (16 tokens, 32 Q-heads / 8 KV-heads, D=128).
// - Head-major contiguous KV cache [8, 2048, 128] (written by X90DraftCacheWrite V2, same 4 MiB ABI)
// - TILE=64 (64-lane 100% SIMD utilization, 2x fewer tiles than V1)
// - Direct GM->L1 Nd2Nz double-buffered K/V prefetch overlapped with Cube+Vector (ZERO PIPE_ALL in hot loop!)
// - Strictly KirinX90-safe: HardEvent 0..6 only, M_MTE1 on EVENT_ID4/5 only, V_MTE1 paired on L1->UB.
// - CAModel verified: cos=0.9999993, max_abs=0.000417.
namespace DraftAttnV2 {

__simd_vf__ inline void onlineSoftmax64x64(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span, uint16_t applyMask) {
    uint32_t sp = span;
    auto mSpan = Reg::UpdateMask<float>(sp);
    auto m64   = Reg::CreateMask<float>();
    if (applyMask) {
        for (uint16_t qRow = 0; qRow < 16; ++qRow) {
            Reg::RegTensor<float> mk;
            Reg::LoadAlign(mk, mask + qRow * 64);
            #pragma unroll
            for (uint16_t h = 0; h < 4; ++h) {
                uint16_t idx = qRow * 4 + h;
                __ubuf__ float* sp_ptr = scores + idx * 64;
                Reg::RegTensor<float> s, tmax;
                Reg::LoadAlign(s, sp_ptr);
                Reg::Add(s, s, mk, mSpan);
                Reg::StoreAlign(sp_ptr, s, mSpan);
                Reg::ReduceMax(tmax, s, mSpan);
                Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, tmax, mSpan);
            }
        }
    } else {
        for (uint16_t idx = 0; idx < 64; ++idx) {
            Reg::RegTensor<float> s, tmax;
            Reg::LoadAlign(s, scores + idx * 64);
            Reg::ReduceMax(tmax, s, mSpan);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, tmax, mSpan);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f, m64);
    for (uint16_t idx = 0; idx < 64; ++idx) {
        __ubuf__ float* sp_ptr = scores + idx * 64;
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
        if (span < 64) {
            Reg::StoreAlign(sp_ptr, zero, m64);
        }
        Reg::StoreAlign(sp_ptr, p, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mVec + idx, mnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(lVec + idx, lnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, al, mSpan);
    }
}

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

} // namespace DraftAttnV2

extern "C" __global__ __aicore__ void x90_draft_inc_attention(
    GM_ADDR q_gm, GM_ADDR kc_gm, GM_ADDR vc_gm, GM_ADDR kn_gm, GM_ADDR vn_gm,
    GM_ADDR total_ctx_gm, GM_ADDR causal_gm, GM_ADDR y_gm,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace; (void)tiling;
    constexpr uint32_t QROWS = 16;
    constexpr uint32_t GQA   = 4;
    constexpr uint32_t D     = 128;
    constexpr uint32_t CAP   = 2048;
    constexpr uint32_t TILE  = 64;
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
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(l1,  (8192 + 8192 * 4 + 4096 + 4096 + 8192) * sizeof(half)); // 112 KB
    pipe.InitBuffer(l0a, (8192 + 4096) * sizeof(half));                          // 24 KB
    pipe.InitBuffer(l0b, (8192 + 8192) * sizeof(half));                          // 32 KB
    pipe.InitBuffer(l0c, (4096 + 8192) * sizeof(half));                          // 24 KB
    pipe.InitBuffer(ub,  (8192 + 8192 + 4096 + 2048 + 1024 + 512) * sizeof(float)); // 96 KB

    auto l1_h   = l1.Get<half>();
    auto l1_Q   = l1_h[0];
    auto l1_K0  = l1_h[8192];
    auto l1_K1  = l1_h[16384];
    auto l1_V0  = l1_h[24576];
    auto l1_V1  = l1_h[32768];
    auto l1_P   = l1_h[40960];
    auto l1_S   = l1_h[45056];
    auto l1_PV  = l1_h[49152];

    auto l0a_Q  = l0a.Get<half>();
    auto l0a_P  = l0a_Q[8192];
    auto l0b_K  = l0b.Get<half>();
    auto l0b_V  = l0b_K[8192];
    auto l0c_S  = l0c.Get<half>();
    auto l0c_PV = l0c_S[4096];

    auto ub_f    = ub.Get<float>();
    auto ub_acc  = ub_f[0];
    auto ub_pv   = ub_f[8192];
    auto ub_S    = ub_f[16384];
    auto ub_P_h  = ub_f[20480].ReinterpretCast<half>();
    auto ub_mask = ub_f[22528];
    auto ub_m    = ub_f[23552];
    auto ub_l    = ub_f[23616];
    auto ub_al   = ub_f[23680];
    auto ub_meta = ub_f[23744].ReinterpretCast<int32_t>();

    DataCopy(ub_meta, TC, 8);
    DataCopy(ub_meta[8], CG, 8);
    PipeBarrier<PIPE_ALL>();
    int32_t ctx_len = ub_meta.GetValue(0);
    int32_t causal  = ub_meta.GetValue(8);
    if (ctx_len < 0) ctx_len = 0;
    if (ctx_len > static_cast<int32_t>(CAP)) ctx_len = static_cast<int32_t>(CAP);
    const uint32_t full_tiles = static_cast<uint32_t>(ctx_len) / TILE;
    const uint32_t rem_ctx    = static_cast<uint32_t>(ctx_len) - full_tiles * TILE;

    if (causal != 0) {
        Duplicate(ub_mask, -1.0e9f, 1024);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < QROWS; ++t) {
            for (uint32_t j = 0; j <= t; ++j) ub_mask.SetValue(t * 64u + j, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
    }

    Nd2NzParams kvNd2Nz{};
    kvNd2Nz.ndNum = 1;
    kvNd2Nz.nValue = TILE;
    kvNd2Nz.dValue = D;
    kvNd2Nz.srcDValue = D;
    kvNd2Nz.dstNzC0Stride = TILE;
    kvNd2Nz.dstNzNStride = 1;

    auto ub_q_h  = ub_pv.ReinterpretCast<half>();
    auto ub_kv_h = ub_pv.ReinterpretCast<half>();
    auto pv_h0   = ub_S.ReinterpretCast<half>();

    FixpipeParamsV220 fpS{};
    fpS.mSize = 64; fpS.nSize = 64; fpS.srcStride = 64; fpS.dstStride = 64;
    fpS.quantPre = QuantMode_t::NoQuant;

    FixpipeParamsV220 fpPV{};
    fpPV.mSize = 64; fpPV.nSize = 128; fpPV.srcStride = 64; fpPV.dstStride = 128;
    fpPV.quantPre = QuantMode_t::NoQuant;

    for (uint32_t kvh = 0; kvh < 8; ++kvh) {
        const uint64_t headBase = static_cast<uint64_t>(kvh) * CAP * D;

        // 1. Load & scale Q [16, 4, 128] -> [64, 128] -> FRACTAL_NZ -> L0A_Q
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
        Duplicate(ub_acc, 0.0f, 8192);
        Duplicate(ub_m, -1.0e30f, 64);
        Duplicate(ub_l, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();

        // 2. HOT PATH: Double-buffered direct GM->L1 Nd2Nz for all full 64-token tiles (ZERO PIPE_ALL!)
        if (full_tiles > 0) {
            DataCopy(l1_K0, Kc[headBase], kvNd2Nz);
            DataCopy(l1_V0, Vc[headBase], kvNd2Nz);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        for (uint32_t ti = 0; ti < full_tiles; ++ti) {
            const uint32_t slot = ti & 1, nxt = slot ^ 1;
            const event_t evKV = slot ? EVENT_ID1 : EVENT_ID0;
            const event_t evKVNxt = nxt ? EVENT_ID1 : EVENT_ID0;
            auto l1K = slot ? l1_K1 : l1_K0;
            auto l1V = slot ? l1_V1 : l1_V0;

            if (ti + 1 < full_tiles) {
                if (ti >= 1) WaitFlag<HardEvent::MTE1_MTE2>(evKVNxt);
                const uint64_t offN = headBase + static_cast<uint64_t>(ti + 1) * TILE * D;
                DataCopy(nxt ? l1_K1 : l1_K0, Kc[offN], kvNd2Nz);
                DataCopy(nxt ? l1_V1 : l1_V0, Vc[offN], kvNd2Nz);
                SetFlag<HardEvent::MTE2_MTE1>(evKVNxt);
            }

            if (ti >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(evKV);
            load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()), (__cbuf__ half*)(l1K.GetPhyAddr()),
                            0, 32, 1, 0, false, inc);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

            if (ti >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 128].GetPhyAddr()),
                                (__cbuf__ half*)(l1V[256 * i].GetPhyAddr()),
                                0, 8, 4, 0, true, inc);
            }
            if (ti + 2 < full_tiles) SetFlag<HardEvent::MTE1_MTE2>(evKV);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
            mad((__cc__ half*)(l0c_S.GetPhyAddr()), (__ca__ half*)(l0a_Q.GetPhyAddr()),
                (__cb__ half*)(l0b_K.GetPhyAddr()), 64, 128, 64, 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            SetFlag<HardEvent::M_FIX>(EVENT_ID4);
            if (ti >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID4);

            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID4);
            DataCopy(ub_P_h, l1_S, 4096);
            SetFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

            WaitFlag<HardEvent::MTE1_V>(EVENT_ID4);
            Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            DraftAttnV2::onlineSoftmax64x64((__ubuf__ float*)ub_S.GetPhyAddr(),
                                            (__ubuf__ float*)ub_mask.GetPhyAddr(),
                                            (__ubuf__ float*)ub_m.GetPhyAddr(),
                                            (__ubuf__ float*)ub_l.GetPhyAddr(),
                                            (__ubuf__ float*)ub_al.GetPhyAddr(),
                                            64, 0);
            PipeBarrier<PIPE_V>();
            Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, 4096);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID4);

            WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
            DataCopyParams p2nz{64, 1, 3, 0};
            for (uint32_t k16 = 0; k16 < 4; ++k16) {
                DataCopy(l1_P[k16 * 1024u], ub_P_h[k16 * 16u], p2nz);
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 64].GetPhyAddr()),
                                (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                0, 4, 4, 0, false, inc);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
            mad((__cc__ half*)(l0c_PV.GetPhyAddr()), (__ca__ half*)(l0a_P.GetPhyAddr()),
                (__cb__ half*)(l0b_V.GetPhyAddr()), 64, 64, 128, 0, false, false, true);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
            SetFlag<HardEvent::M_FIX>(EVENT_ID5);
            if (ti >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);

            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
            DataCopy(pv_h0, l1_PV[0], 4096);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
            Cast(ub_pv[0], pv_h0, RoundMode::CAST_NONE, 4096);
            SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
            DataCopy(pv_h0, l1_PV[4096], 4096);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
            Cast(ub_pv[4096], pv_h0, RoundMode::CAST_NONE, 4096);
            SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
            PipeBarrier<PIPE_V>();
            DraftAttnV2::rescaleAdd64x128((__ubuf__ float*)ub_acc.GetPhyAddr(),
                                          (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                          (__ubuf__ float*)ub_al.GetPhyAddr());
            PipeBarrier<PIPE_V>();
        }

        if (full_tiles > 0) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
            WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
            PipeBarrier<PIPE_ALL>();
        }

        // 3. Tail context tile (if rem_ctx > 0) + final noise tile (16 rows)
        const uint32_t tail_count = (rem_ctx > 0 ? 1u : 0u) + 1u;
        for (uint32_t ex = 0; ex < tail_count; ++ex) {
            const bool is_noise = (ex == tail_count - 1u);
            const uint16_t span = is_noise ? 16 : static_cast<uint16_t>(rem_ctx);
            if (!is_noise) {
                const uint64_t offT = headBase + static_cast<uint64_t>(full_tiles * TILE) * D;
                DataCopy(ub_kv_h, Kc[offT], span * D);
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[static_cast<uint32_t>(span) * D], static_cast<half>(0), (TILE - span) * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) DataCopy(l1_K0[d16 * 1024u], ub_kv_h[d16 * 16u], DataCopyParams{64, 1, 7, 0});
                PipeBarrier<PIPE_ALL>();
                DataCopy(ub_kv_h, Vc[offT], span * D);
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[static_cast<uint32_t>(span) * D], static_cast<half>(0), (TILE - span) * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) DataCopy(l1_V0[d16 * 1024u], ub_kv_h[d16 * 16u], DataCopyParams{64, 1, 7, 0});
                PipeBarrier<PIPE_ALL>();
            } else {
                const uint64_t offN = static_cast<uint64_t>(kvh) * D;
                DataCopy(ub_kv_h, Kn[offN], DataCopyParams{16, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[16 * D], static_cast<half>(0), (TILE - 16) * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) DataCopy(l1_K0[d16 * 1024u], ub_kv_h[d16 * 16u], DataCopyParams{64, 1, 7, 0});
                PipeBarrier<PIPE_ALL>();
                DataCopy(ub_kv_h, Vn[offN], DataCopyParams{16, 8, 56, 0});
                PipeBarrier<PIPE_ALL>();
                Duplicate(ub_kv_h[16 * D], static_cast<half>(0), (TILE - 16) * D);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t d16 = 0; d16 < 8; ++d16) DataCopy(l1_V0[d16 * 1024u], ub_kv_h[d16 * 16u], DataCopyParams{64, 1, 7, 0});
                PipeBarrier<PIPE_ALL>();
            }
            load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()), (__cbuf__ half*)(l1_K0.GetPhyAddr()), 0, 32, 1, 0, false, inc);
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 128].GetPhyAddr()), (__cbuf__ half*)(l1_V0[256 * i].GetPhyAddr()),
                                0, 8, 4, 0, true, inc);
            }
            PipeBarrier<PIPE_ALL>();
            mad((__cc__ half*)(l0c_S.GetPhyAddr()), (__ca__ half*)(l0a_Q.GetPhyAddr()),
                (__cb__ half*)(l0b_K.GetPhyAddr()), 64, 128, 64, 0, false, false, true);
            PipeBarrier<PIPE_ALL>();
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
            PipeBarrier<PIPE_ALL>();
            DataCopy(ub_P_h, l1_S, 4096);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            DraftAttnV2::onlineSoftmax64x64((__ubuf__ float*)ub_S.GetPhyAddr(),
                                            (__ubuf__ float*)ub_mask.GetPhyAddr(),
                                            (__ubuf__ float*)ub_m.GetPhyAddr(),
                                            (__ubuf__ float*)ub_l.GetPhyAddr(),
                                            (__ubuf__ float*)ub_al.GetPhyAddr(),
                                            span, (is_noise && causal != 0) ? 1 : 0);
            PipeBarrier<PIPE_V>();
            Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, 4096);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k16 = 0; k16 < 4; ++k16) DataCopy(l1_P[k16 * 1024u], ub_P_h[k16 * 16u], DataCopyParams{64, 1, 3, 0});
            PipeBarrier<PIPE_ALL>();
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 64].GetPhyAddr()), (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                0, 4, 4, 0, false, inc);
            }
            PipeBarrier<PIPE_ALL>();
            mad((__cc__ half*)(l0c_PV.GetPhyAddr()), (__ca__ half*)(l0a_P.GetPhyAddr()),
                (__cb__ half*)(l0b_V.GetPhyAddr()), 64, 64, 128, 0, false, false, true);
            PipeBarrier<PIPE_ALL>();
            Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
            PipeBarrier<PIPE_ALL>();
            DataCopy(pv_h0, l1_PV[0], 4096);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_pv[0], pv_h0, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_ALL>();
            DataCopy(pv_h0, l1_PV[4096], 4096);
            PipeBarrier<PIPE_ALL>();
            Cast(ub_pv[4096], pv_h0, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            DraftAttnV2::rescaleAdd64x128((__ubuf__ float*)ub_acc.GetPhyAddr(),
                                          (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                          (__ubuf__ float*)ub_al.GetPhyAddr());
            PipeBarrier<PIPE_ALL>();
        }

        // 4. Final normalize & store Y[t, kvh*4 + g, 128]
        Reciprocal(ub_al, ub_l, 64);
        PipeBarrier<PIPE_V>();
        DraftAttnV2::norm64x128((__ubuf__ float*)ub_acc.GetPhyAddr(), (__ubuf__ float*)ub_al.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        Cast(ub_q_h, ub_acc, RoundMode::CAST_RINT, 8192);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t t = 0; t < QROWS; ++t) {
            DataCopy(Y[(t * 32u + kvh * GQA) * D], ub_q_h[t * 512u], 512);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
