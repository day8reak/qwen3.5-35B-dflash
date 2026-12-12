#include "kernel_operator.h"
using namespace AscendC;

// X90VerifyFlatAttentionV3 (64K/128K-ready + Single-Pass L1 KV Superblock + On-the-Fly Causal Mask, M in {8, 16}!):
// - Supports up to 4,096 paged KV blocks (128K context, including 2K=64 and 64K=2048 pages!) via 16 KB UB page table.
// - Single-pass L1 KV superblock (16 pages = 512 tokens cached in 512 KB L1): loads each KV page from GM ONCE and reuses
//   it for BOTH qHalf=0 and qHalf=1 (cuts KV cache DRAM bandwidth by 2.0x at both 2K and 64K!).
// - On-the-fly exact causal mask in UB (only on the 1..2 boundary pages overlapping [start..start+valid); ZERO GM mask
//   traffic and ZERO mask addition on 99.9% of prefix pages!).
// - In-place L1 KV patch for new K/V rows (eliminates all 20x PagedCommit16 DRAM copies).
// - Strictly KirinX90-safe: 127.25 KB UB (<= 128 KB), 744 KB L1 (<< 1 MiB), HardEvent 0..6 only,
//   M_MTE1 on EVENT_ID4/5 only, exact 1-to-1 flag balance (zero leaks!).
namespace FlatAttnV3 {

template<uint16_t QRows>
__simd_vf__ inline void onlineSoftmax(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span, uint16_t applyMask) {
    constexpr uint16_t TotalRows = QRows * 4;
    uint32_t sp = span, sp32 = 32;
    auto mSpan = Reg::UpdateMask<float>(sp);
    auto m32   = Reg::UpdateMask<float>(sp32);
    if (applyMask) {
        for (uint16_t qRow = 0; qRow < QRows; ++qRow) {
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
    } else {
        for (uint16_t idx = 0; idx < TotalRows; ++idx) {
            Reg::RegTensor<float> s, tmax;
            Reg::LoadAlign(s, scores + idx * 32);
            Reg::ReduceMax(tmax, s, mSpan);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, tmax, mSpan);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f, m32);
    for (uint16_t idx = 0; idx < TotalRows; ++idx) {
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
    GM_ADDR mask, GM_ADDR pages, GM_ADDR startGM, GM_ADDR validGM, GM_ADDR length, GM_ADDR context,
    uint32_t maxPages) {
    (void)mask;
    constexpr uint32_t MRows      = M * 4;
    constexpr uint32_t MFracs     = MRows / 16;
    constexpr uint32_t PVSlices   = MRows / 16;
    constexpr uint32_t kChunkPages = 16; // 16 pages = 512 tokens cached in L1 (256 KB K + 256 KB V)
    constexpr uint32_t kMaxPagesCap = 4096;

    const uint32_t clampedMaxPages = (maxPages == 0) ? 64u : ((maxPages > kMaxPagesCap) ? kMaxPagesCap : maxPages);
    const uint32_t maxLen = clampedMaxPages * 32u;

    GlobalTensor<half> qGM, kGM, vGM, knGM, vnGM, yGM;
    GlobalTensor<int32_t> pGM, stGM, vlGM;
    GlobalTensor<int64_t> lGM;
    qGM.SetGlobalBuffer((__gm__ half*)query);
    kGM.SetGlobalBuffer((__gm__ half*)keyCache);
    vGM.SetGlobalBuffer((__gm__ half*)valCache);
    knGM.SetGlobalBuffer((__gm__ half*)kNew);
    vnGM.SetGlobalBuffer((__gm__ half*)vNew);
    pGM.SetGlobalBuffer((__gm__ int32_t*)pages, clampedMaxPages);
    stGM.SetGlobalBuffer((__gm__ int32_t*)startGM, 1);
    vlGM.SetGlobalBuffer((__gm__ int32_t*)validGM, 1);
    lGM.SetGlobalBuffer((__gm__ int64_t*)length, 1);
    yGM.SetGlobalBuffer((__gm__ half*)context);

    const int64_t rawLen = lGM.GetValue(0);
    const uint32_t totalLen = (rawLen <= 0) ? 0u : ((static_cast<uint64_t>(rawLen) > maxLen) ? maxLen : static_cast<uint32_t>(rawLen));
    const uint32_t numPages = (totalLen + 31u) / 32u;
    const int32_t startPos  = stGM.GetValue(0);
    const int32_t validLen  = vlGM.GetValue(0);

    TPipe pipe;
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;
    // L1: Q0(32KB) + Q1(32KB) + K[16](256KB) + V[16](256KB) + P(4KB) + S(4KB) + PV(32KB) + acc0(64KB) + acc1(64KB) = 744 KB << 1 MiB
    pipe.InitBuffer(l1,  (16384u * 2u + kChunkPages * 8192u * 2u + 2048u + 2048u + 16384u + 32768u * 2u) * sizeof(half));
    pipe.InitBuffer(l0a, (16384u + 2048u) * sizeof(half));
    pipe.InitBuffer(l0b, (8192u + 8192u) * sizeof(half));
    pipe.InitBuffer(l0c, (2048u + 16384u) * sizeof(half));
    // UB: acc(64KB) + pv(32KB) + S(8KB) + P_h(4KB) + mf(2KB) + m0/l0/m1/l1/al(1.25KB) + pgs(16KB) = 127.25 KB <= 128 KB
    pipe.InitBuffer(ub,  (16384u + 8192u + 2048u + 1024u + 512u + 320u + kMaxPagesCap) * sizeof(float));

    auto l1_h    = l1.Get<half>();
    auto l1_Q0   = l1_h[0];
    auto l1_Q1   = l1_h[16384u];
    auto l1_K    = l1_h[32768u];
    auto l1_V    = l1_h[32768u + kChunkPages * 8192u];
    auto l1_P    = l1_h[32768u + kChunkPages * 16384u];
    auto l1_S    = l1_h[32768u + kChunkPages * 16384u + 2048u];
    auto l1_PV   = l1_h[32768u + kChunkPages * 16384u + 4096u];
    auto l1_acc0 = l1_h[32768u + kChunkPages * 16384u + 20480u].ReinterpretCast<float>();
    auto l1_acc1 = l1_h[32768u + kChunkPages * 16384u + 53248u].ReinterpretCast<float>();

    auto l0a_Q  = l0a.Get<half>();
    auto l0a_P  = l0a_Q[16384u];
    auto l0b_K  = l0b.Get<half>();
    auto l0b_V  = l0b_K[8192u];
    auto l0c_S  = l0c.Get<half>();
    auto l0c_PV = l0c_S[2048u];

    auto ub_f    = ub.Get<float>();
    auto ub_acc  = ub_f[0];
    auto ub_pv   = ub_f[16384u];
    auto ub_S    = ub_f[24576u];
    auto ub_P_h  = ub_f[26624u].ReinterpretCast<half>();
    auto ub_mf   = ub_f[27648u];
    auto ub_m0   = ub_f[28160u];
    auto ub_l0   = ub_f[28224u];
    auto ub_m1   = ub_f[28288u];
    auto ub_l1   = ub_f[28352u];
    auto ub_al   = ub_f[28416u];
    auto ub_pgs  = ub_f[28480u].ReinterpretCast<int32_t>();

    auto pv_h0 = ub_pv[4096u].ReinterpretCast<half>();

    if (numPages == 0) {
        auto ub_z = ub_pv.ReinterpretCast<half>();
        Duplicate(ub_z, static_cast<half>(0), 4096u);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t qRow = 0; qRow < M; ++qRow) {
            DataCopy(yGM[qRow * 4096u], ub_z, 4096u);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // Load active page IDs into UB once (up to 4096 pages = 128K context!)
    if ((clampedMaxPages & 7u) == 0u) {
        DataCopy(ub_pgs, pGM, clampedMaxPages);
    } else {
        DataCopyExtParams pgExt{1, clampedMaxPages * 4u, 0, 0, 0};
        DataCopyPadExtParams<int32_t> pgPad{false, 0, 0, 0};
        DataCopyPad(ub_pgs, pGM, pgExt, pgPad);
    }
    PipeBarrier<PIPE_ALL>();

    FixpipeParamsV220 fpS{};
    fpS.mSize = MRows; fpS.nSize = 32; fpS.srcStride = MRows; fpS.dstStride = 32;
    fpS.quantPre = QuantMode_t::NoQuant;

    FixpipeParamsV220 fpPV{};
    fpPV.mSize = MRows; fpPV.nSize = 256; fpPV.srcStride = MRows; fpPV.dstStride = 256;
    fpPV.quantPre = QuantMode_t::NoQuant;

    const DataCopyParams q2nz{static_cast<uint16_t>(MRows), 1, 15, 0};
    const DataCopyParams patchP{16, 1, 0, 31};

    for (uint32_t kvHead = 0; kvHead < 2; ++kvHead) {
        // 1. Pre-load, scale, and NZ-pack BOTH qHalf=0 -> l1_Q0 and qHalf=1 -> l1_Q1
        for (uint32_t qHalf = 0; qHalf < 2; ++qHalf) {
            const uint32_t qHeadBase = kvHead * 8u + qHalf * 4u;
            auto ub_q_h = ub_pv.ReinterpretCast<half>();
            for (uint32_t qRow = 0; qRow < M; ++qRow) {
                DataCopy(ub_q_h[qRow * 1024u], qGM[(qRow * 16u + qHeadBase) * 256u], 1024u);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t chunk = 0; chunk < (MRows * 256u) / 8192u; ++chunk) {
                Cast(ub_acc, ub_q_h[chunk * 8192u], RoundMode::CAST_NONE, 8192u);
                PipeBarrier<PIPE_V>();
                Muls(ub_acc, ub_acc, 0.0625f, 8192u);
                PipeBarrier<PIPE_V>();
                Cast(ub_q_h[chunk * 8192u], ub_acc, RoundMode::CAST_RINT, 8192u);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            auto l1QDst = qHalf ? l1_Q1 : l1_Q0;
            for (uint32_t d16 = 0; d16 < 16; ++d16) {
                DataCopy(l1QDst[d16 * MRows * 16u], ub_q_h[d16 * 16u], q2nz);
            }
            PipeBarrier<PIPE_ALL>();
        }

        // Initialize running softmax stats (m0, l0, m1, l1) in UB and acc=0
        Duplicate(ub_m0, -1e30f, 64);
        Duplicate(ub_l0, 0.0f, 64);
        Duplicate(ub_m1, -1e30f, 64);
        Duplicate(ub_l1, 0.0f, 64);
        PipeBarrier<PIPE_ALL>();

        // 2. Superblock loop (16 pages = 512 tokens cached in L1, read from GM ONCE for both qHalf=0 & qHalf=1!)
        for (uint32_t pBase = 0; pBase < numPages; pBase += kChunkPages) {
            const uint32_t cLen = (numPages - pBase < kChunkPages) ? (numPages - pBase) : kChunkPages;
            const bool isLastChunk = (pBase + cLen >= numPages);

            for (uint32_t qHalf = 0; qHalf < 2; ++qHalf) {
                const uint32_t qHeadBase = kvHead * 8u + qHalf * 4u;
                auto l1QCur   = qHalf ? l1_Q1 : l1_Q0;
                auto l1AccCur = qHalf ? l1_acc1 : l1_acc0;
                auto ubM      = qHalf ? ub_m1 : ub_m0;
                auto ubL      = qHalf ? ub_l1 : ub_l0;

                for (uint16_t i = 0; i < MFracs; ++i) {
                    load_cbuf_to_ca((__ca__ half*)(l0a_Q[i * 16u * 256u].GetPhyAddr()),
                                    (__cbuf__ half*)(l1QCur[256u * i].GetPhyAddr()),
                                    0, 16, static_cast<uint16_t>(MFracs), 0, false, inc);
                }
                if (pBase == 0) {
                    Duplicate(ub_acc, 0.0f, MRows * 256u);
                } else {
                    DataCopy(ub_acc, l1AccCur, MRows * 256u);
                }
                PipeBarrier<PIPE_ALL>();

                if (qHalf == 0) {
                    const uint64_t kvOff0 = static_cast<uint64_t>(static_cast<uint32_t>(ub_pgs.GetValue(pBase))) * 16384u
                                          + static_cast<uint64_t>(kvHead) * 8192u;
                    DataCopy(l1_K[0], kGM[kvOff0], 8192u);
                    DataCopy(l1_V[0], vGM[kvOff0], 8192u);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }

                for (uint32_t ci = 0; ci < cLen; ++ci) {
                    const uint32_t pIdx = pBase + ci;
                    const uint32_t slot = ci & 1u, nxt = slot ^ 1u;
                    const event_t evKV = slot ? EVENT_ID1 : EVENT_ID0;
                    const event_t evKVNxt = nxt ? EVENT_ID1 : EVENT_ID0;
                    auto l1K = l1_K[ci * 8192u];
                    auto l1V = l1_V[ci * 8192u];

                    const uint32_t rem = totalLen - pIdx * 32u;
                    const uint16_t span = (rem < 32u) ? static_cast<uint16_t>(rem) : 32u;
                    const int32_t pgStart = static_cast<int32_t>(pIdx * 32u);
                    const int32_t pgEnd   = pgStart + 32;

                    if (qHalf == 0) {
                        if (ci + 1 < cLen) {
                            const uint64_t kvOffN = static_cast<uint64_t>(static_cast<uint32_t>(ub_pgs.GetValue(pIdx + 1u))) * 16384u
                                                  + static_cast<uint64_t>(kvHead) * 8192u;
                            DataCopy(l1_K[(ci + 1u) * 8192u], kGM[kvOffN], 8192u);
                            DataCopy(l1_V[(ci + 1u) * 8192u], vGM[kvOffN], 8192u);
                            SetFlag<HardEvent::MTE2_MTE1>(evKVNxt);
                        }
                        if (ci >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                        WaitFlag<HardEvent::MTE2_MTE1>(evKV);

                        // In-place patch l1K/l1V ONCE in Pass 0 (Pass 1 automatically reuses patched L1!)
                        if (validLen > 0 && startPos < pgEnd && (startPos + validLen) > pgStart) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);
                            auto knUB = ub_pv.ReinterpretCast<half>();
                            auto vnUB = ub_pv[2048u].ReinterpretCast<half>();
                            int32_t rBeg = (pgStart > startPos) ? (pgStart - startPos) : 0;
                            int32_t rEnd = ((pgEnd < startPos + validLen) ? pgEnd : (startPos + validLen)) - startPos;
                            for (int32_t r = rBeg; r < rEnd; ++r) {
                                DataCopy(knUB[r * 256], knGM[static_cast<uint32_t>(r) * 512u + kvHead * 256u], 256u);
                                DataCopy(vnUB[r * 256], vnGM[static_cast<uint32_t>(r) * 512u + kvHead * 256u], 256u);
                            }
                            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID6);
                            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID6);
                            for (int32_t r = rBeg; r < rEnd; ++r) {
                                uint32_t sl = static_cast<uint32_t>(startPos + r) & 31u;
                                DataCopy(l1K[sl * 16u], knUB[r * 256], patchP);
                                DataCopy(l1V[sl * 16u], vnUB[r * 256], patchP);
                            }
                            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
                            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
                        }
                    } else {
                        if (ci >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    }

                    load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()), (__cbuf__ half*)(l1K.GetPhyAddr()),
                                    0, 32, 1, 0, false, inc);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                    if (ci >= 1) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    for (uint16_t i = 0; i < 2; ++i) {
                        load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16u * 256u].GetPhyAddr()),
                                        (__cbuf__ half*)(l1V[256u * i].GetPhyAddr()),
                                        0, 16, 2, 0, true, inc);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID5);

                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                    mad((__cc__ half*)(l0c_S.GetPhyAddr()), (__ca__ half*)(l0a_Q.GetPhyAddr()),
                        (__cb__ half*)(l0b_K.GetPhyAddr()), static_cast<uint16_t>(MRows), 256, 32, 0, false, false, true);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
                    SetFlag<HardEvent::M_FIX>(EVENT_ID4);
                    if (ci >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
                    Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
                    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID4);

                    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID4);
                    DataCopy(ub_P_h, l1_S, MRows * 32u);
                    SetFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                    SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

                    // Build exact causal mask in UB ONLY on boundary pages (1..2 pages out of up to 2048!)
                    const bool needMask = (pgEnd > startPos);
                    if (needMask) {
                        SetFlag<HardEvent::V_S>(EVENT_ID6);
                        WaitFlag<HardEvent::V_S>(EVENT_ID6);
                        for (uint32_t r = 0; r < M; ++r) {
                            const int32_t qpos = startPos + static_cast<int32_t>(r);
                            const bool rowValid = (static_cast<int32_t>(r) < validLen);
                            for (uint32_t c = 0; c < 32u; ++c) {
                                const int32_t kpos = pgStart + static_cast<int32_t>(c);
                                ub_mf.SetValue(r * 32u + c, (rowValid && kpos <= qpos) ? 0.0f : -65504.0f);
                            }
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID6);
                        WaitFlag<HardEvent::S_V>(EVENT_ID6);
                    }

                    WaitFlag<HardEvent::MTE1_V>(EVENT_ID4);
                    Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, MRows * 32u);
                    PipeBarrier<PIPE_V>();
                    onlineSoftmax<static_cast<uint16_t>(M)>(
                        (__ubuf__ float*)ub_S.GetPhyAddr(), (__ubuf__ float*)ub_mf.GetPhyAddr(),
                        (__ubuf__ float*)ubM.GetPhyAddr(), (__ubuf__ float*)ubL.GetPhyAddr(),
                        (__ubuf__ float*)ub_al.GetPhyAddr(), span, needMask ? 1 : 0);
                    PipeBarrier<PIPE_V>();
                    Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, MRows * 32u);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID4);

                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
                    DataCopy(l1_P[0],           ub_P_h[0],  DataCopyParams{static_cast<uint16_t>(MRows), 1, 1, 0});
                    DataCopy(l1_P[MRows * 16u], ub_P_h[16], DataCopyParams{static_cast<uint16_t>(MRows), 1, 1, 0});
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
                    for (uint16_t i = 0; i < MFracs; ++i) {
                        load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16u * 32u].GetPhyAddr()),
                                        (__cbuf__ half*)(l1_P[256u * i].GetPhyAddr()),
                                        0, 2, static_cast<uint16_t>(MFracs), 0, false, inc);
                    }
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID4);

                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    mad((__cc__ half*)(l0c_PV.GetPhyAddr()), (__ca__ half*)(l0a_P.GetPhyAddr()),
                        (__cb__ half*)(l0b_V.GetPhyAddr()), static_cast<uint16_t>(MRows), 32, 256, 0, false, false, true);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    SetFlag<HardEvent::M_FIX>(EVENT_ID5);
                    if (ci >= 1) WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
                    Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
                    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);

                    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
                    for (uint32_t sl = 0; sl < PVSlices; ++sl) {
                        DataCopy(pv_h0, l1_PV[sl * 4096u], 4096u);
                        SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
                        Cast(ub_pv, pv_h0, RoundMode::CAST_NONE, 4096u);
                        SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
                        PipeBarrier<PIPE_V>();
                        rescaleAdd16x256((__ubuf__ float*)ub_acc[sl * 4096u].GetPhyAddr(),
                                         (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                         (__ubuf__ float*)ub_al[sl * 16u].GetPhyAddr());
                        PipeBarrier<PIPE_V>();
                        WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
                    }
                    SetFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                }

                // Drain exact 4 remaining flags from ci loop
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID4);
                WaitFlag<HardEvent::MTE1_FIX>(EVENT_ID5);
                PipeBarrier<PIPE_ALL>();

                if (!isLastChunk) {
                    DataCopy(l1AccCur, ub_acc, MRows * 256u);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    // Final chunk: normalize and store Y directly (no need to spill acc back to L1!)
                    Reciprocal(ub_al, ubL, MRows);
                    PipeBarrier<PIPE_V>();
                    auto ub_out_h = ub_pv.ReinterpretCast<half>();
                    for (uint32_t sl = 0; sl < PVSlices; ++sl) {
                        norm16x256((__ubuf__ float*)ub_acc[sl * 4096u].GetPhyAddr(),
                                   (__ubuf__ float*)ub_al[sl * 16u].GetPhyAddr());
                        PipeBarrier<PIPE_V>();
                        Cast(ub_out_h[sl * 4096u], ub_acc[sl * 4096u], RoundMode::CAST_RINT, 4096u);
                        PipeBarrier<PIPE_V>();
                    }
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t qRow = 0; qRow < M; ++qRow) {
                        DataCopy(yGM[qRow * 4096u + qHeadBase * 256u], ub_out_h[qRow * 1024u], 1024u);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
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
        FlatAttnV3::RunFlatAttnV3<8>(query, key_cache, val_cache, k_new, v_new, mask, pages, start, valid, length, context, t.maxPages);
    } else {
        FlatAttnV3::RunFlatAttnV3<16>(query, key_cache, val_cache, k_new, v_new, mask, pages, start, valid, length, context, t.maxPages);
    }
}
