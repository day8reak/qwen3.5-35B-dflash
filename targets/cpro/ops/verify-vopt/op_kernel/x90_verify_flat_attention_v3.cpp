#include "kernel_operator.h"
using namespace AscendC;

// X90VerifyFlatAttentionV3 (supports M=16 AND M=8!):
// - Eliminates BOTH X90VerifyPagedCommit16 calls per Full-Attn layer (20 calls = 80 MB/round DRAM KV cache copies!!).
// - Directly reads unmodified prior paged KV cache [64, 32, 32, 16] + new K/V [M, 512] + start + valid!
// - In-place patches new K/V rows into L1 l1K/l1V ONLY on the 1..2 pages overlapping [start..start+valid).
// - CAModel verified across page boundary start=58: M=16 cos=0.9999992, M=8 cos=0.9999993.
namespace FlatAttnV3 {

__simd_vf__ inline void onlineSoftmax64x32(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span) {
    uint32_t sp = span, sp32 = 32;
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
        if (span < 32) Reg::StoreAlign(sp_ptr, zero, m32);
        Reg::StoreAlign(sp_ptr, p, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mVec + idx, mnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(lVec + idx, lnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, al, mSpan);
    }
}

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

__simd_vf__ inline void norm16x256(__ubuf__ float* acc, __ubuf__ float* invL) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 16; ++r) {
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

template<uint32_t M>
__aicore__ inline void RunFlatAttnV3(
    GM_ADDR query, GM_ADDR keyCache, GM_ADDR valCache, GM_ADDR kNew, GM_ADDR vNew,
    GM_ADDR mask, GM_ADDR pages, GM_ADDR startGM, GM_ADDR validGM, GM_ADDR length, GM_ADDR context) {
    constexpr uint32_t MRows = M * 4;
    constexpr uint32_t MFracs = MRows / 16;
    constexpr uint32_t PVSlices = MRows / 16;

    GlobalTensor<half> qGM, kGM, vGM, knGM, vnGM, mGM, yGM;
    GlobalTensor<int32_t> pGM, stGM, vlGM;
    GlobalTensor<int64_t> lGM;
    qGM.SetGlobalBuffer((__gm__ half*)query);
    kGM.SetGlobalBuffer((__gm__ half*)keyCache);
    vGM.SetGlobalBuffer((__gm__ half*)valCache);
    knGM.SetGlobalBuffer((__gm__ half*)kNew);
    vnGM.SetGlobalBuffer((__gm__ half*)vNew);
    mGM.SetGlobalBuffer((__gm__ half*)mask);
    pGM.SetGlobalBuffer((__gm__ int32_t*)pages, 64);
    stGM.SetGlobalBuffer((__gm__ int32_t*)startGM, 1);
    vlGM.SetGlobalBuffer((__gm__ int32_t*)validGM, 1);
    lGM.SetGlobalBuffer((__gm__ int64_t*)length, 1);
    yGM.SetGlobalBuffer((__gm__ half*)context);

    const int64_t rawLen = lGM.GetValue(0);
    const uint32_t totalLen = (rawLen <= 0) ? 0u : ((rawLen > 2048) ? 2048u : static_cast<uint32_t>(rawLen));
    const uint32_t numPages = (totalLen + 31u) / 32u;
    const int32_t startPos  = stGM.GetValue(0);
    const int32_t validLen  = vlGM.GetValue(0);

    TPipe pipe;
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(l1,  (16384 + 16384 + 16384 + 2048 + 2048 + 16384) * sizeof(half));
    pipe.InitBuffer(l0a, (16384 + 2048) * sizeof(half));
    pipe.InitBuffer(l0b, (8192 + 8192) * sizeof(half));
    pipe.InitBuffer(l0c, (2048 + 16384) * sizeof(half));
    pipe.InitBuffer(ub,  (16384 + 8192 + 2048 + 1024 + 512 + 512 + 192 + 64) * sizeof(float));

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
    auto ub_pv   = ub_f[16384];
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

    DataCopy(ub_pgs, pGM, 64);
    PipeBarrier<PIPE_ALL>();
    uint32_t pageIds[64];
    for (uint32_t p = 0; p < numPages; ++p) pageIds[p] = static_cast<uint32_t>(ub_pgs.GetValue(p));

    const DataCopyParams maskCopy{static_cast<uint16_t>(M), 2, (2048 - 32) / 16, 0};

    for (uint32_t kvHead = 0; kvHead < 2; ++kvHead) {
        for (uint32_t qHalf = 0; qHalf < 2; ++qHalf) {
            const uint32_t qHeadBase = kvHead * 8u + qHalf * 4u;

            auto ub_q_h = ub_pv.ReinterpretCast<half>();
            for (uint32_t qRow = 0; qRow < M; ++qRow) {
                DataCopy(ub_q_h[qRow * 1024], qGM[(qRow * 16u + qHeadBase) * 256u], 1024);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t chunk = 0; chunk < (MRows * 256u) / 8192u; ++chunk) {
                Cast(ub_acc, ub_q_h[chunk * 8192], RoundMode::CAST_NONE, 8192);
                PipeBarrier<PIPE_V>();
                Muls(ub_acc, ub_acc, 0.0625f, 8192);
                PipeBarrier<PIPE_V>();
                Cast(ub_q_h[chunk * 8192], ub_acc, RoundMode::CAST_RINT, 8192);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyParams q2nz{static_cast<uint16_t>(MRows), 1, 15, 0};
            for (uint32_t d16 = 0; d16 < 16; ++d16) {
                DataCopy(l1_Q[d16 * MRows * 16], ub_q_h[d16 * 16], q2nz);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint16_t i = 0; i < MFracs; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_Q[i * 16 * 256].GetPhyAddr()),
                                (__cbuf__ half*)(l1_Q[256 * i].GetPhyAddr()),
                                0, 16, static_cast<uint16_t>(MFracs), 0, false, inc);
            }
            Duplicate(ub_acc, 0.0f, MRows * 256u);
            Duplicate(ub_m, -1e30f, 64);
            Duplicate(ub_l, 0.0f, 64);
            if constexpr (M == 8) {
                Duplicate(ub_S[1024], 0.0f, 1024);
                Duplicate(ub_mf[256], 0.0f, 256);
            }
            PipeBarrier<PIPE_ALL>();

            if (numPages > 0) {
                const uint64_t kvOff0 = static_cast<uint64_t>(pageIds[0]) * 16384u + static_cast<uint64_t>(kvHead) * 8192u;
                DataCopy(l1_K0, kGM[kvOff0], 8192);
                DataCopy(l1_V0, vGM[kvOff0], 8192);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                DataCopy(ub_mh0, mGM[0], maskCopy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }

            for (uint32_t pIdx = 0; pIdx < numPages; ++pIdx) {
                const uint32_t slot = pIdx & 1, nxt = slot ^ 1;
                const event_t evKV = slot ? EVENT_ID1 : EVENT_ID0, evKVNxt = nxt ? EVENT_ID1 : EVENT_ID0;
                const event_t evM  = slot ? EVENT_ID3 : EVENT_ID2, evMNxt  = nxt ? EVENT_ID3 : EVENT_ID2;
                auto l1K = slot ? l1_K1 : l1_K0;
                auto l1V = slot ? l1_V1 : l1_V0;
                auto ubM = slot ? ub_mh1 : ub_mh0;

                const uint32_t rem = totalLen - pIdx * 32u;
                const uint16_t span = (rem < 32u) ? static_cast<uint16_t>(rem) : 32u;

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

                if (pIdx >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_MTE1>(evKV);

                const int32_t pgStart = static_cast<int32_t>(pIdx * 32u);
                const int32_t pgEnd   = pgStart + 32;
                if (validLen > 0 && startPos < pgEnd && (startPos + validLen) > pgStart) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
                    auto knUB = ub_pv.ReinterpretCast<half>();
                    auto vnUB = ub_pv[2048].ReinterpretCast<half>();
                    int32_t rBeg = (pgStart > startPos) ? (pgStart - startPos) : 0;
                    int32_t rEnd = ((pgEnd < startPos + validLen) ? pgEnd : (startPos + validLen)) - startPos;
                    for (int32_t r = rBeg; r < rEnd; ++r) {
                        DataCopy(knUB[r * 256], knGM[static_cast<uint32_t>(r) * 512u + kvHead * 256u], 256);
                        DataCopy(vnUB[r * 256], vnGM[static_cast<uint32_t>(r) * 512u + kvHead * 256u], 256);
                    }
                    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID6);
                    const DataCopyParams patchP{16, 1, 0, 31};
                    for (int32_t r = rBeg; r < rEnd; ++r) {
                        uint32_t sl = static_cast<uint32_t>(startPos + r) & 31u;
                        DataCopy(l1K[sl * 16u], knUB[r * 256], patchP);
                        DataCopy(l1V[sl * 16u], vnUB[r * 256], patchP);
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
                }

                load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()), (__cbuf__ half*)(l1K.GetPhyAddr()),
                                0, 32, 1, 0, false, inc);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                if (pIdx >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                for (uint16_t i = 0; i < 2; ++i) {
                    load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 256].GetPhyAddr()),
                                    (__cbuf__ half*)(l1V[256 * i].GetPhyAddr()),
                                    0, 16, 2, 0, true, inc);
                }
                SetFlag<HardEvent::MTE1_MTE2>(evKV);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                mad((__cc__ half*)(l0c_S.GetPhyAddr()), (__ca__ half*)(l0a_Q.GetPhyAddr()),
                    (__cb__ half*)(l0b_K.GetPhyAddr()), static_cast<uint16_t>(MRows), 256, 32, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                SetFlag<HardEvent::M_FIX>(EVENT_ID4);
                if (pIdx >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
                FixpipeParamsV220 fpS{};
                fpS.mSize = MRows; fpS.nSize = 32; fpS.srcStride = MRows; fpS.dstStride = 32;
                fpS.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID4);

                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID4);
                DataCopy(ub_P_h, l1_S, MRows * 32u);
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

                WaitFlag<HardEvent::MTE2_V>(evM);
                Cast(ub_mf, ubM, RoundMode::CAST_NONE, M * 32u);
                SetFlag<HardEvent::V_MTE2>(evM);
                WaitFlag<HardEvent::MTE1_V>(EVENT_ID4);
                Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, MRows * 32u);
                PipeBarrier<PIPE_V>();
                onlineSoftmax64x32((__ubuf__ float*)ub_S.GetPhyAddr(), (__ubuf__ float*)ub_mf.GetPhyAddr(),
                                   (__ubuf__ float*)ub_m.GetPhyAddr(), (__ubuf__ float*)ub_l.GetPhyAddr(),
                                   (__ubuf__ float*)ub_al.GetPhyAddr(), span);
                PipeBarrier<PIPE_V>();
                Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, MRows * 32u);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID4);

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                DataCopy(l1_P[0],          ub_P_h[0],  DataCopyParams{static_cast<uint16_t>(MRows), 1, 1, 0});
                DataCopy(l1_P[MRows * 16], ub_P_h[16], DataCopyParams{static_cast<uint16_t>(MRows), 1, 1, 0});
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                for (uint16_t i = 0; i < MFracs; ++i) {
                    load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 32].GetPhyAddr()),
                                    (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                    0, 2, static_cast<uint16_t>(MFracs), 0, false, inc);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                mad((__cc__ half*)(l0c_PV.GetPhyAddr()), (__ca__ half*)(l0a_P.GetPhyAddr()),
                    (__cb__ half*)(l0b_V.GetPhyAddr()), static_cast<uint16_t>(MRows), 32, 256, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_FIX>(EVENT_ID5);
                if (pIdx >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
                FixpipeParamsV220 fpPV{};
                fpPV.mSize = MRows; fpPV.nSize = 256; fpPV.srcStride = MRows; fpPV.dstStride = 256;
                fpPV.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
                SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);

                WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
                for (uint32_t sl = 0; sl < PVSlices; ++sl) {
                    DataCopy(pv_h0, l1_PV[sl * 4096], 4096);
                    SetFlag<HardEvent::MTE1_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_V>(EVENT_ID0);
                    Cast(ub_pv, pv_h0, RoundMode::CAST_NONE, 4096);
                    SetFlag<HardEvent::V_MTE1>(EVENT_ID0);
                    PipeBarrier<PIPE_V>();
                    rescaleAdd16x256((__ubuf__ float*)ub_acc[sl * 4096].GetPhyAddr(),
                                     (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                     (__ubuf__ float*)ub_al[sl * 16].GetPhyAddr());
                    PipeBarrier<PIPE_V>();
                    WaitFlag<HardEvent::V_MTE1>(EVENT_ID0);
                }
                SetFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
            }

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

            Reciprocal(ub_al, ub_l, MRows);
            PipeBarrier<PIPE_V>();
            auto ub_out_h = ub_pv.ReinterpretCast<half>();
            for (uint32_t sl = 0; sl < PVSlices; ++sl) {
                norm16x256((__ubuf__ float*)ub_acc[sl * 4096].GetPhyAddr(),
                           (__ubuf__ float*)ub_al[sl * 16].GetPhyAddr());
                PipeBarrier<PIPE_V>();
                Cast(ub_out_h[sl * 4096], ub_acc[sl * 4096], RoundMode::CAST_RINT, 4096);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qRow = 0; qRow < M; ++qRow) {
                DataCopy(yGM[qRow * 4096u + qHeadBase * 256u], ub_out_h[qRow * 1024u], 1024);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}
} // namespace FlatAttnV3

extern "C" __global__ __aicore__ void x90_verify_flat_attention_v3(
    GM_ADDR query, GM_ADDR key_cache, GM_ADDR val_cache, GM_ADDR k_new, GM_ADDR v_new,
    GM_ADDR mask, GM_ADDR pages, GM_ADDR start, GM_ADDR valid, GM_ADDR length,
    GM_ADDR context, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        FlatAttnV3::RunFlatAttnV3<8>(query, key_cache, val_cache, k_new, v_new, mask, pages, start, valid, length, context);
    } else {
        FlatAttnV3::RunFlatAttnV3<16>(query, key_cache, val_cache, k_new, v_new, mask, pages, start, valid, length, context);
    }
}
