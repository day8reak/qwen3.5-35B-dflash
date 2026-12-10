#include "kernel_operator.h"
using namespace AscendC;

namespace {

// Online FP32 softmax for 64 query rows (16 tokens x 4 Q-heads) against 32 KV slots (span <= 32).
__simd_vf__ inline void onlineSoftmax64x32(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span) {
    uint32_t sp = span;
    uint32_t sp32 = 32;
    auto mSpan = Reg::UpdateMask<float>(sp);
    auto m32   = Reg::UpdateMask<float>(sp32);
    for (uint16_t qRow = 0; qRow < 16; ++qRow) {
        Reg::RegTensor<float> mk;
        Reg::LoadAlign(mk, mask + qRow * 32);
        #pragma unroll
        for (uint16_t h = 0; h < 4; ++h) {
            uint16_t idx = qRow * 4 + h;
            __ubuf__ float* sp_ptr = scores + idx * 32;
            Reg::RegTensor<float> s, tmax;
            Reg::LoadAlign(s, sp_ptr);
            Reg::Add(s, s, mk, mSpan);
            Reg::StoreAlign(sp_ptr, s, mSpan);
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

// Rescale acc[16, 256] by alphaVec[0..15] and add pv[16, 256] in 1 SIMD pass
__simd_vf__ inline void rescaleAdd16x256(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* alphaVec) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 16; ++r) {
        Reg::RegTensor<float> al;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(al, alphaVec + r);
        #pragma unroll
        for (uint16_t p = 0; p < 4; ++p) {
            __ubuf__ float* ap = acc + r * 256 + p * 64;
            __ubuf__ float* vp = pv  + r * 256 + p * 64;
            Reg::RegTensor<float> a, v;
            Reg::LoadAlign(a, ap);
            Reg::LoadAlign(v, vp);
            Reg::MulAddDst(v, a, al, all);
            Reg::StoreAlign(ap, v, all);
        }
    }
}

__simd_vf__ inline void norm32x256(__ubuf__ float* acc, __ubuf__ float* invL) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 32; ++r) {
        Reg::RegTensor<float> il;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(il, invL + r);
        #pragma unroll
        for (uint16_t p = 0; p < 4; ++p) {
            __ubuf__ float* ap = acc + r * 256 + p * 64;
            Reg::RegTensor<float> a;
            Reg::LoadAlign(a, ap);
            Reg::Mul(a, a, il, all);
            Reg::StoreAlign(ap, a, all);
        }
    }
}

} // namespace

// Pipelined Cube FP16 FlashAttention (M=64: 16 tokens x 4 Q-heads per pass, 4 passes on 1 unified core).
// Double-buffered L1 K[2]/V[2] + UB mask[2] + double-buffered PV unpack; zero PipeBarrier<PIPE_ALL>() in page loop!
extern "C" __global__ __aicore__ void x90_verify_flat_attention16_v2(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR pages, GM_ADDR length,
    GM_ADDR context, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    (void)tiling;
    GlobalTensor<half> qGM, kGM, vGM, mGM, yGM;
    GlobalTensor<int32_t> pGM;
    GlobalTensor<int64_t> lGM;
    qGM.SetGlobalBuffer((__gm__ half*)query);
    kGM.SetGlobalBuffer((__gm__ half*)key);
    vGM.SetGlobalBuffer((__gm__ half*)value);
    mGM.SetGlobalBuffer((__gm__ half*)mask);
    pGM.SetGlobalBuffer((__gm__ int32_t*)pages, 64);
    lGM.SetGlobalBuffer((__gm__ int64_t*)length, 1);
    yGM.SetGlobalBuffer((__gm__ half*)context);

    const int64_t rawLen = lGM.GetValue(0);
    const uint32_t totalLen = (rawLen <= 0) ? 0u : ((rawLen > 2048) ? 2048u : static_cast<uint32_t>(rawLen));
    const uint32_t numPages = (totalLen + 31u) / 32u;

    TPipe pipe;
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(l1,  (16384 + 16384 + 16384 + 2048 + 2048 + 16384) * sizeof(half)); // 136 KB
    pipe.InitBuffer(l0a, (16384 + 2048) * sizeof(half));
    pipe.InitBuffer(l0b, (8192 + 8192) * sizeof(half));
    pipe.InitBuffer(l0c, (2048 + 16384) * sizeof(half));
    pipe.InitBuffer(ub,  (16384 + 8192 + 2048 + 1024 + 512 + 512 + 192 + 64) * sizeof(float)); // 115.5 KB

    auto l1_h   = l1.Get<half>();
    auto l1_Q   = l1_h[0];
    auto l1_K0  = l1_h[16384];
    auto l1_K1  = l1_h[24576];
    auto l1_V0  = l1_h[32768];
    auto l1_V1  = l1_h[40960];
    auto l1_P   = l1_h[49152];
    auto l1_S   = l1_h[51200];
    auto l1_PV  = l1_h[53248];

    auto l0a_Q  = l0a.Get<half>();
    auto l0a_P  = l0a_Q[16384];
    auto l0b_K  = l0b.Get<half>();
    auto l0b_V  = l0b_K[8192];
    auto l0c_S  = l0c.Get<half>();
    auto l0c_PV = l0c_S[2048];

    auto ub_f    = ub.Get<float>();
    auto ub_acc  = ub_f[0];
    auto ub_pv   = ub_f[16384]; // [0..4096) float = 16 KB, [4096..6144) pv_h0 = 8 KB, [6144..8192) pv_h1 = 8 KB
    auto ub_S    = ub_f[24576];
    auto ub_P_h  = ub_f[26624].ReinterpretCast<half>();
    auto ub_mf   = ub_f[27648];
    auto ub_mh0  = ub_f[28160].ReinterpretCast<half>();
    auto ub_mh1  = ub_mh0[512];
    auto ub_m    = ub_f[28672];
    auto ub_l    = ub_f[28736];
    auto ub_al   = ub_f[28800];
    auto ub_pgs  = ub_f[28864].ReinterpretCast<int32_t>();

    auto pv_h0 = ub_pv[4096].ReinterpretCast<half>();
    auto pv_h1 = ub_pv[6144].ReinterpretCast<half>();

    DataCopy(ub_pgs, pGM, 64);
    PipeBarrier<PIPE_ALL>();
    uint32_t pageIds[64];
    for (uint32_t p = 0; p < numPages; ++p) {
        pageIds[p] = static_cast<uint32_t>(ub_pgs.GetValue(p));
    }

    const DataCopyParams maskCopy{16, 2, (2048 - 32) / 16, 0};

    for (uint32_t kvHead = 0; kvHead < 2; ++kvHead) {
        for (uint32_t qHalf = 0; qHalf < 2; ++qHalf) {
            const uint32_t qHeadBase = kvHead * 8u + qHalf * 4u;

            // 1. Load Q [16, 4, 256] = [64, 256] half, scale by 1/16, pack FRACTAL_NZ -> L1 -> L0A!
            auto ub_q_h = ub_pv.ReinterpretCast<half>();
            for (uint32_t qRow = 0; qRow < 16; ++qRow) {
                DataCopy(ub_q_h[qRow * 1024], qGM[(qRow * 16u + qHeadBase) * 256u], 1024);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t chunk = 0; chunk < 2; ++chunk) {
                Cast(ub_acc, ub_q_h[chunk * 8192], RoundMode::CAST_NONE, 8192);
                PipeBarrier<PIPE_V>();
                Muls(ub_acc, ub_acc, 0.0625f, 8192);
                PipeBarrier<PIPE_V>();
                Cast(ub_q_h[chunk * 8192], ub_acc, RoundMode::CAST_RINT, 8192);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyParams q2nz{64, 1, 15, 0};
            for (uint32_t d16 = 0; d16 < 16; ++d16) {
                DataCopy(l1_Q[d16 * 1024], ub_q_h[d16 * 16], q2nz);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_Q[i * 16 * 256].GetPhyAddr()),
                                (__cbuf__ half*)(l1_Q[256 * i].GetPhyAddr()),
                                0, 16, 4, 0, false, inc);
            }
            // 2. Init online softmax state & acc[64, 256] = 0
            Duplicate(ub_acc, 0.0f, 16384);
            Duplicate(ub_m, -1e30f, 64);
            Duplicate(ub_l, 0.0f, 64);
            PipeBarrier<PIPE_ALL>();

            if (numPages > 0) {
                // Prefetch page 0 into slot 0!
                const uint64_t kvOff0 = static_cast<uint64_t>(pageIds[0]) * 16384u + static_cast<uint64_t>(kvHead) * 8192u;
                DataCopy(l1_K0, kGM[kvOff0], 8192);
                DataCopy(l1_V0, vGM[kvOff0], 8192);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                DataCopy(ub_mh0, mGM[0], maskCopy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            // 3. Double-buffered page loop (ZERO PipeBarrier<PIPE_ALL>() inside!)
            for (uint32_t pIdx = 0; pIdx < numPages; ++pIdx) {
                const uint32_t slot = pIdx & 1;
                const uint32_t nxt  = slot ^ 1;
                const event_t evKV    = slot ? EVENT_ID1 : EVENT_ID0;
                const event_t evKVNxt = nxt  ? EVENT_ID1 : EVENT_ID0;
                const event_t evM     = slot ? EVENT_ID3 : EVENT_ID2;
                const event_t evMNxt  = nxt  ? EVENT_ID3 : EVENT_ID2;
                auto l1K = slot ? l1_K1 : l1_K0;
                auto l1V = slot ? l1_V1 : l1_V0;
                auto ubM = slot ? ub_mh1 : ub_mh0;

                const uint32_t rem = totalLen - pIdx * 32u;
                const uint16_t span = (rem < 32u) ? static_cast<uint16_t>(rem) : 32u;

                // Issue MTE2 prefetch for pIdx + 1 immediately!
                if (pIdx + 1 < numPages) {
                    if (pIdx >= 1) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evKVNxt);
                        WaitFlag<HardEvent::V_MTE2>(evMNxt);
                    }
                    const uint64_t kvOffN = static_cast<uint64_t>(pageIds[pIdx + 1]) * 16384u + static_cast<uint64_t>(kvHead) * 8192u;
                    DataCopy(nxt ? l1_K1 : l1_K0, kGM[kvOffN], 8192);
                    DataCopy(nxt ? l1_V1 : l1_V0, vGM[kvOffN], 8192);
                    SetFlag<HardEvent::MTE2_MTE1>(evKVNxt);
                    DataCopy(nxt ? ub_mh1 : ub_mh0, mGM[(pIdx + 1) * 32u], maskCopy);
                    SetFlag<HardEvent::MTE2_V>(evMNxt);
                }

                // Load K -> l0b_K (wait for previous page's mad(QK^T) to release l0b_K)
                if (pIdx >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_MTE1>(evKV);
                load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()),
                                (__cbuf__ half*)(l1K.GetPhyAddr()),
                                0, 32, 1, 0, false, inc);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                // Overlap: while Cube computes QK^T, load V -> l0b_V on MTE1!
                if (pIdx >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                for (uint16_t i = 0; i < 2; ++i) {
                    load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 256].GetPhyAddr()),
                                    (__cbuf__ half*)(l1V[256 * i].GetPhyAddr()),
                                    0, 16, 2, 0, true, inc);
                }
                SetFlag<HardEvent::MTE1_MTE2>(evKV); // l1K & l1V free for next prefetch!
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

                // Cube QK^T: [64, 256] @ [256, 32] -> l0c_S -> Fixpipe l1_S
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                mad((__cc__ half*)(l0c_S.GetPhyAddr()),
                    (__ca__ half*)(l0a_Q.GetPhyAddr()),
                    (__cb__ half*)(l0b_K.GetPhyAddr()),
                    64, 256, 32, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                SetFlag<HardEvent::M_FIX>(EVENT_ID4);
                if (pIdx >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
                FixpipeParamsV220 fpS{};
                fpS.mSize = 64; fpS.nSize = 32; fpS.srcStride = 64; fpS.dstStride = 32;
                fpS.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID4);

                // MTE1: l1_S -> ub_P_h
                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID4);
                DataCopy(ub_P_h, l1_S, 2048);
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

                // Vector: Cast mask & S -> onlineSoftmax64x32 -> Cast P -> ub_P_h
                WaitFlag<HardEvent::MTE2_V>(evM);
                Cast(ub_mf, ubM, RoundMode::CAST_NONE, 512);
                SetFlag<HardEvent::V_MTE2>(evM);
                WaitFlag<HardEvent::MTE1_V>(EVENT_ID4);
                Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, 2048);
                PipeBarrier<PIPE_V>();
                onlineSoftmax64x32((__ubuf__ float*)ub_S.GetPhyAddr(),
                                   (__ubuf__ float*)ub_mf.GetPhyAddr(),
                                   (__ubuf__ float*)ub_m.GetPhyAddr(),
                                   (__ubuf__ float*)ub_l.GetPhyAddr(),
                                   (__ubuf__ float*)ub_al.GetPhyAddr(),
                                   span);
                PipeBarrier<PIPE_V>();
                Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, 2048);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);

                // MTE3: pack P [64, 32] -> FRACTAL_NZ l1_P -> MTE1 l0a_P
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                DataCopy(l1_P[0],    ub_P_h[0],  DataCopyParams{64, 1, 1, 0});
                DataCopy(l1_P[1024], ub_P_h[16], DataCopyParams{64, 1, 1, 0});
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                for (uint16_t i = 0; i < 4; ++i) {
                    load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 32].GetPhyAddr()),
                                    (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                    0, 2, 4, 0, false, inc);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                // Cube PV: [64, 32] @ [32, 256] -> l0c_PV -> Fixpipe l1_PV
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                mad((__cc__ half*)(l0c_PV.GetPhyAddr()),
                    (__ca__ half*)(l0a_P.GetPhyAddr()),
                    (__cb__ half*)(l0b_V.GetPhyAddr()),
                    64, 32, 256, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_FIX>(EVENT_ID5);
                if (pIdx >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
                FixpipeParamsV220 fpPV{};
                fpPV.mSize = 64; fpPV.nSize = 256; fpPV.srcStride = 64; fpPV.dstStride = 256;
                fpPV.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);

                // Double-buffered 4 x [16, 256] L1->UB unpack + Cast + rescaleAdd16x256!
                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
                DataCopy(pv_h0, l1_PV[0], 4096);
                SetFlag<HardEvent::MTE1_V>(EVENT_ID0);
                for (uint32_t sl = 0; sl < 4; ++sl) {
                    const uint32_t ps = sl & 1;
                    const uint32_t pn = ps ^ 1;
                    if (sl + 1 < 4) {
                        if (sl >= 1) WaitFlag<HardEvent::V_MTE1>(pn ? EVENT_ID1 : EVENT_ID0);
                        DataCopy(pn ? pv_h1 : pv_h0, l1_PV[(sl + 1) * 4096], 4096);
                        SetFlag<HardEvent::MTE1_V>(pn ? EVENT_ID1 : EVENT_ID0);
                    }
                    WaitFlag<HardEvent::MTE1_V>(ps ? EVENT_ID1 : EVENT_ID0);
                    Cast(ub_pv, ps ? pv_h1 : pv_h0, RoundMode::CAST_NONE, 4096);
                    SetFlag<HardEvent::V_MTE1>(ps ? EVENT_ID1 : EVENT_ID0);
                    PipeBarrier<PIPE_V>();
                    rescaleAdd16x256((__ubuf__ float*)ub_acc[sl * 4096].GetPhyAddr(),
                                     (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                     (__ubuf__ float*)ub_al[sl * 16].GetPhyAddr());
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                WaitFlag<HardEvent::V_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE1>(EVENT_ID1);
            }

            // Drain remaining flags from final page(s) before next pass
            if (numPages > 0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                const uint32_t last = (numPages - 1) & 1;
                WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID1 : EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(last ? EVENT_ID3 : EVENT_ID2);
                if (numPages >= 2) {
                    const uint32_t prev = last ^ 1;
                    WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID1 : EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
                }
            }
            PipeBarrier<PIPE_ALL>();

            // 4. Final normalize acc /= l and store directly to [16, 4096] FP16!
            Reciprocal(ub_al, ub_l, 64);
            PipeBarrier<PIPE_V>();
            auto ub_out_h = ub_pv.ReinterpretCast<half>();
            for (uint32_t sl = 0; sl < 2; ++sl) {
                norm32x256((__ubuf__ float*)ub_acc[sl * 8192].GetPhyAddr(),
                           (__ubuf__ float*)ub_al[sl * 32].GetPhyAddr());
                PipeBarrier<PIPE_V>();
                Cast(ub_out_h[sl * 8192], ub_acc[sl * 8192], RoundMode::CAST_RINT, 8192);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qRow = 0; qRow < 16; ++qRow) {
                DataCopy(yGM[qRow * 4096u + qHeadBase * 256u], ub_out_h[qRow * 1024u], 1024);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}
