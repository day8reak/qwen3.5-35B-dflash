#include "kernel_operator.h"
using namespace AscendC;

namespace {

// Online FP32 softmax for 64 query rows (16 tokens x 4 Q-heads) against 32 KV slots (span <= 32).
// Single LocalMemBar across all 64 rows!
__simd_vf__ inline void onlineSoftmax64x32(
    __ubuf__ float* scores, __ubuf__ float* mask,
    __ubuf__ float* mVec, __ubuf__ float* lVec, __ubuf__ float* alphaVec,
    uint16_t span) {
    uint32_t sp = span;
    uint32_t sp32 = 32;
    auto mSpan = Reg::UpdateMask<float>(sp);
    auto m32   = Reg::UpdateMask<float>(sp32);
    // Pass 1: add mask[qRow, 0..span-1], find tile max per row -> store in alphaVec[0..63]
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
    // Pass 2: online update mnew, al=exp(mold-mnew), p=exp(s-mnew) (zeroed for j>=span!), lnew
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
        // Zero full 32 elements first if partial page, then write valid span elements
        if (span < 32) {
            Reg::StoreAlign(sp_ptr, zero, m32);
        }
        Reg::StoreAlign(sp_ptr, p, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(mVec + idx, mnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(lVec + idx, lnew, mSpan);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(alphaVec + idx, al, mSpan);
    }
}

// Rescale acc[32, 256] by alphaVec[0..31] and add pv[32, 256] in 1 SIMD pass!
__simd_vf__ inline void rescaleAdd32x256(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* alphaVec) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < 32; ++r) {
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

// Normalize acc[32, 256] by 1/lVec[0..31]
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

// Cube FP16 FlashAttention (M=64: 16 tokens x 4 Q-heads per pass, 4 passes on 1 unified core).
// Zero Transpose (reads [16,16,256], writes [16,4096]), zero KV unpack (directly uses GM FRACTAL_NZ pages!).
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
    // L1 (1 MB available; we use only 136 KB with double-buffered K[2] and V[2]!):
    //   l1_Q    : [16, 64, 16] half = 32 KB (16384 halfs)
    //   l1_K[2] : 2 x 16 KB         = 32 KB (16384 halfs)
    //   l1_V[2] : 2 x 16 KB         = 32 KB (16384 halfs)
    //   l1_P    : [2,  64, 16] half =  4 KB ( 2048 halfs)
    //   l1_S    : [64, 32]     half =  4 KB ( 2048 halfs)
    //   l1_PV   : [64, 256]    half = 32 KB (16384 halfs)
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

    DataCopy(ub_pgs, pGM, 64);
    PipeBarrier<PIPE_ALL>();
    uint32_t pageIds[64];
    for (uint32_t p = 0; p < numPages; ++p) {
        pageIds[p] = static_cast<uint32_t>(ub_pgs.GetValue(p));
    }

    for (uint32_t kvHead = 0; kvHead < 2; ++kvHead) {
        for (uint32_t qHalf = 0; qHalf < 2; ++qHalf) {
            const uint32_t qHeadBase = kvHead * 8u + qHalf * 4u;

            // 1. Load Q [16 tokens, 4 Q-heads, 256] = [64, 256] half, scale by 1/16, pack FRACTAL_NZ -> L1 -> L0A!
            // Reuse ub_pv (32 KB = 16384 halfs = full [64, 256] half!) and ub_acc[0..8192) as f32 scratch!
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
            // Pack [64, 256] ND in UB -> [16 d16, 64, 16] FRACTAL_NZ in L1
            DataCopyParams q2nz{64, 1, 15, 0};
            for (uint32_t d16 = 0; d16 < 16; ++d16) {
                DataCopy(l1_Q[d16 * 1024], ub_q_h[d16 * 16], q2nz);
            }
            PipeBarrier<PIPE_ALL>();
            // Load Q into L0A[0..32KB) ONCE for all pages!
            for (uint16_t i = 0; i < 4; ++i) {
                load_cbuf_to_ca((__ca__ half*)(l0a_Q[i * 16 * 256].GetPhyAddr()),
                                (__cbuf__ half*)(l1_Q[256 * i].GetPhyAddr()),
                                0, 16, 4, 0, false, inc);
            }
            PipeBarrier<PIPE_ALL>();

            // 2. Init online softmax state & acc[64, 256] = 0
            Duplicate(ub_acc, 0.0f, 16384);
            Duplicate(ub_m, -1e30f, 64);
            Duplicate(ub_l, 0.0f, 64);
            PipeBarrier<PIPE_ALL>();

            // 3. Page loop (32 tokens per page; proven Wave 3B barriers)
            for (uint32_t pIdx = 0; pIdx < numPages; ++pIdx) {
                const uint32_t rem = totalLen - pIdx * 32u;
                const uint16_t span = (rem < 32u) ? static_cast<uint16_t>(rem) : 32u;
                const uint64_t kvOff = static_cast<uint64_t>(pageIds[pIdx]) * 16384u + static_cast<uint64_t>(kvHead) * 8192u;

                // Load K, V (already FRACTAL_NZ in GM!), and mask slice
                DataCopy(l1_K0, kGM[kvOff], 8192);
                DataCopy(l1_V0, vGM[kvOff], 8192);
                DataCopy(ub_mh0, mGM[pIdx * 32u], DataCopyParams{16, 2, (2048 - 32) / 16, 0});
                PipeBarrier<PIPE_ALL>();

                load_cbuf_to_cb((__cb__ half*)(l0b_K.GetPhyAddr()),
                                (__cbuf__ half*)(l1_K0.GetPhyAddr()),
                                0, 32, 1, 0, false, inc);
                for (uint16_t i = 0; i < 2; ++i) {
                    load_cbuf_to_cb((__cb__ half*)(l0b_V[i * 16 * 256].GetPhyAddr()),
                                    (__cbuf__ half*)(l1_V0[256 * i].GetPhyAddr()),
                                    0, 16, 2, 0, true, inc);
                }
                PipeBarrier<PIPE_ALL>();

                // QK^T on Cube: [64, 256] @ [256, 32] -> [64, 32] FP16!
                mad((__cc__ half*)(l0c_S.GetPhyAddr()),
                    (__ca__ half*)(l0a_Q.GetPhyAddr()),
                    (__cb__ half*)(l0b_K.GetPhyAddr()),
                    64, 256, 32, 0, false, false, true);
                PipeBarrier<PIPE_ALL>();
                FixpipeParamsV220 fpS{};
                fpS.mSize = 64; fpS.nSize = 32; fpS.srcStride = 64; fpS.dstStride = 32;
                fpS.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_S, l0c_S, fpS);
                PipeBarrier<PIPE_ALL>();

                DataCopy(ub_P_h, l1_S, 2048);
                PipeBarrier<PIPE_ALL>();
                Cast(ub_mf, ub_mh0, RoundMode::CAST_NONE, 512);
                Cast(ub_S, ub_P_h, RoundMode::CAST_NONE, 2048);
                PipeBarrier<PIPE_V>();

                // Online FP32 softmax across all 64 rows x 32 slots
                onlineSoftmax64x32((__ubuf__ float*)ub_S.GetPhyAddr(),
                                   (__ubuf__ float*)ub_mf.GetPhyAddr(),
                                   (__ubuf__ float*)ub_m.GetPhyAddr(),
                                   (__ubuf__ float*)ub_l.GetPhyAddr(),
                                   (__ubuf__ float*)ub_al.GetPhyAddr(),
                                   span);
                PipeBarrier<PIPE_V>();
                Cast(ub_P_h, ub_S, RoundMode::CAST_RINT, 2048);
                PipeBarrier<PIPE_ALL>();

                // Pack P [64, 32] -> FRACTAL_NZ [2, 64, 16] in L1 -> L0A_P
                DataCopy(l1_P[0],    ub_P_h[0],  DataCopyParams{64, 1, 1, 0});
                DataCopy(l1_P[1024], ub_P_h[16], DataCopyParams{64, 1, 1, 0});
                PipeBarrier<PIPE_ALL>();
                for (uint16_t i = 0; i < 4; ++i) {
                    load_cbuf_to_ca((__ca__ half*)(l0a_P[i * 16 * 32].GetPhyAddr()),
                                    (__cbuf__ half*)(l1_P[256 * i].GetPhyAddr()),
                                    0, 2, 4, 0, false, inc);
                }
                PipeBarrier<PIPE_ALL>();

                // PV on Cube: [64, 32] @ [32, 256] -> [64, 256] FP16!
                mad((__cc__ half*)(l0c_PV.GetPhyAddr()),
                    (__ca__ half*)(l0a_P.GetPhyAddr()),
                    (__cb__ half*)(l0b_V.GetPhyAddr()),
                    64, 32, 256, 0, false, false, true);
                PipeBarrier<PIPE_ALL>();
                FixpipeParamsV220 fpPV{};
                fpPV.mSize = 64; fpPV.nSize = 256; fpPV.srcStride = 64; fpPV.dstStride = 256;
                fpPV.quantPre = QuantMode_t::NoQuant;
                Fixpipe<half, half, CFG_ROW_MAJOR>(l1_PV, l0c_PV, fpPV);
                PipeBarrier<PIPE_ALL>();

                // Online rescale + accumulate acc[64, 256] in 2 slices of [32, 256]
                for (uint32_t sl = 0; sl < 2; ++sl) {
                    auto pv_h0 = ub_S.ReinterpretCast<half>(); // 4096 halfs = 8 KB (16 x 256)
                    DataCopy(pv_h0, l1_PV[(sl * 2 + 0) * 4096], 4096);
                    PipeBarrier<PIPE_ALL>();
                    Cast(ub_pv, pv_h0, RoundMode::CAST_NONE, 4096);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(pv_h0, l1_PV[(sl * 2 + 1) * 4096], 4096);
                    PipeBarrier<PIPE_ALL>();
                    Cast(ub_pv[4096], pv_h0, RoundMode::CAST_NONE, 4096);
                    PipeBarrier<PIPE_V>();
                    rescaleAdd32x256((__ubuf__ float*)ub_acc[sl * 8192].GetPhyAddr(),
                                     (__ubuf__ float*)ub_pv.GetPhyAddr(),
                                     (__ubuf__ float*)ub_al[sl * 32].GetPhyAddr());
                    PipeBarrier<PIPE_ALL>();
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
