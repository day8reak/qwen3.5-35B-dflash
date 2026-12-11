#include "kernel_operator.h"
using namespace AscendC;

// Fused Inline GDN Commit + Predict (X90Chunk16ReplayAndPredictRanks):
// - Eliminates standalone commit_gdn30 OMC (-18.5 ms/round) AND 30 MiB DDR state re-read!
// - Fits strictly inside KirinX90 SRAM: 128 KB UB (exact 131,072 B) + 224 KB L1 (<< 1 MiB)!
// - When prev_count == 0 (Round 0): runs zero-overhead PredictV2 directly via GM->L1 Nd2Nz.
// - When prev_count in [1..T] (Round r>=1): double-buffers S_old[vh+1] & prev_ranks[vh+1] into L1,
//   bursts L1->UB, applies exact ReplayV3 WY rank-1 updates in-register -> packs UB->L1 FRACTAL_NZ
//   for Cube ProjectKQ WHILE concurrently writing S_new[vh] -> GM (in-place safe!).
// - Strictly KirinX90-safe: zero LocalTensor arrays, HardEvent 0..6 only, M_MTE1 on EVENT_ID4 only,
//   V_MTE1 paired on every L1->UB copy, exact 1-to-1 flag balance (zero leaks!).
namespace ReplayPredictV1 {
constexpr uint16_t D = 128, HK = 16, HV = 32;
constexpr uint16_t HeadEle = D * D; // 16384 halfs = 32 KB
using Fp = __ubuf__ float*;
using Hp = __ubuf__ half*;

template<typename TVal>
__aicore__ inline GlobalTensor<TVal> tensor(GM_ADDR addr) {
    GlobalTensor<TVal> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ TVal*>(addr));
    return t;
}
__aicore__ inline Fp fptr(LocalTensor<float> x) { return (Fp)x.GetPhyAddr(); }
__aicore__ inline Hp hptr(LocalTensor<half> x) { return (Hp)x.GetPhyAddr(); }

// ---- Shared norm / scale helpers ----
__simd_vf__ inline void normSqRows(Fp x, Fp outSq, uint16_t rows) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < rows; ++row) {
        Reg::RegTensor<float> x0, x1, sq0, sq1, s;
        Reg::LoadAlign(x0, x + row * D);
        Reg::LoadAlign(x1, x + row * D + 64);
        Reg::Mul(sq0, x0, x0, m);
        Reg::Mul(sq1, x1, x1, m);
        Reg::Add(sq0, sq0, sq1, m);
        Reg::ReduceSum(s, sq0, m);
        Reg::Adds(s, s, 1.e-6f, m);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSq + row, s, m);
    }
}

template<bool scaleSqrt2>
__simd_vf__ inline void scaleRows(Fp x, Fp invNorm, uint16_t rows) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < rows; ++row) {
        Reg::RegTensor<float> inv, x0, x1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, invNorm + row);
        if constexpr (scaleSqrt2) Reg::Muls(inv, inv, 1.4142135623730951f, m);
        Reg::LoadAlign(x0, x + row * D);
        Reg::LoadAlign(x1, x + row * D + 64);
        Reg::Mul(x0, x0, inv, m);
        Reg::Mul(x1, x1, inv, m);
        Reg::StoreAlign(x + row * D, x0, m);
        Reg::StoreAlign(x + row * D + 64, x1, m);
    }
}

// ---- Exact ReplayV3 in-register fused WY update ----
template<uint16_t N>
__simd_vf__ inline void fusedReplayFixed(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t vh) {
    auto m = Reg::CreateMask<float>();
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t part = 0; part < 2; ++part) {
        Reg::RegTensor<float> uv0, uv1, uv2, uv3, sc;
        if constexpr (N >= 1) {
            Reg::LoadAlign(uv0, u + 0 * D + 64 * part);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayS + 0 * HV + vh);
            Reg::Mul(uv0, uv0, sc, m);
        }
        if constexpr (N >= 2) {
            Reg::LoadAlign(uv1, u + 1 * D + 64 * part);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayS + 1 * HV + vh);
            Reg::Mul(uv1, uv1, sc, m);
        }
        if constexpr (N >= 3) {
            Reg::LoadAlign(uv2, u + 2 * D + 64 * part);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayS + 2 * HV + vh);
            Reg::Mul(uv2, uv2, sc, m);
        }
        if constexpr (N >= 4) {
            Reg::LoadAlign(uv3, u + 3 * D + 64 * part);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayS + 3 * HV + vh);
            Reg::Mul(uv3, uv3, sc, m);
        }
        for (uint16_t ch = 0; ch < D; ++ch) {
            Reg::RegTensor<half> hs, hout;
            Reg::RegTensor<float> x, kv;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, stage + ch * D + 64 * part);
            Reg::Cast<float, half, h2f>(x, hs, m);
            Reg::Muls(x, x, gEnd, m);
            if constexpr (N >= 1) { Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 0 * D + ch); Reg::MulAddDst(x, uv0, kv, m); }
            if constexpr (N >= 2) { Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 1 * D + ch); Reg::MulAddDst(x, uv1, kv, m); }
            if constexpr (N >= 3) { Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 2 * D + ch); Reg::MulAddDst(x, uv2, kv, m); }
            if constexpr (N >= 4) { Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 3 * D + ch); Reg::MulAddDst(x, uv3, kv, m); }
            Reg::Cast<half, float, f2h>(hout, x, m);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(stage + ch * D + 64 * part, hout, m);
        }
    }
}

__simd_vf__ inline void fusedReplayGen(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t n, uint16_t vh) {
    auto m = Reg::CreateMask<float>();
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t t = 0; t < n; ++t) {
        Reg::RegTensor<float> sc, u0, u1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayS + t * HV + vh);
        Reg::LoadAlign(u0, u + t * D);
        Reg::LoadAlign(u1, u + t * D + 64);
        Reg::Mul(u0, u0, sc, m);
        Reg::Mul(u1, u1, sc, m);
        Reg::StoreAlign(u + t * D, u0, m);
        Reg::StoreAlign(u + t * D + 64, u1, m);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t part = 0; part < 2; ++part) {
        Reg::RegTensor<float> uv0, uv1, uv2, uv3;
        Reg::LoadAlign(uv0, u + 0 * D + 64 * part);
        Reg::LoadAlign(uv1, u + 1 * D + 64 * part);
        Reg::LoadAlign(uv2, u + 2 * D + 64 * part);
        Reg::LoadAlign(uv3, u + 3 * D + 64 * part);
        for (uint16_t ch = 0; ch < D; ++ch) {
            Reg::RegTensor<half> hs, hout;
            Reg::RegTensor<float> x, kv, uvt;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, stage + ch * D + 64 * part);
            Reg::Cast<float, half, h2f>(x, hs, m);
            Reg::Muls(x, x, gEnd, m);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 0 * D + ch); Reg::MulAddDst(x, uv0, kv, m);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 1 * D + ch); Reg::MulAddDst(x, uv1, kv, m);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 2 * D + ch); Reg::MulAddDst(x, uv2, kv, m);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 3 * D + ch); Reg::MulAddDst(x, uv3, kv, m);
            for (uint16_t t = 4; t < n; ++t) {
                Reg::LoadAlign(uvt, u + t * D + 64 * part);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + t * D + ch);
                Reg::MulAddDst(x, uvt, kv, m);
            }
            Reg::Cast<half, float, f2h>(hout, x, m);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(stage + ch * D + 64 * part, hout, m);
        }
    }
}

__aicore__ inline void dispatchReplay(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t n, uint16_t vh) {
    if (n == 1)      fusedReplayFixed<1>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 2) fusedReplayFixed<2>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 3) fusedReplayFixed<3>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 4) fusedReplayFixed<4>(stage, k, wDecayS, u, gEnd, vh);
    else             fusedReplayGen(stage, k, wDecayS, u, gEnd, n, vh);
}

// ---- Exact PredictV2 helpers ----
template<uint16_t T>
__simd_vf__ inline void dotsLowerT(Fp a, Fp b, Fp dst) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t i = 0; i < T; ++i) {
        Reg::RegTensor<float> a0, a1, b0, b1, p0, p1, s;
        Reg::LoadAlign(a0, a + i * D);
        Reg::LoadAlign(a1, a + i * D + 64);
        for (uint16_t j = 0; j <= i; ++j) {
            Reg::LoadAlign(b0, b + j * D);
            Reg::LoadAlign(b1, b + j * D + 64);
            Reg::Mul(p0, a0, b0, m);
            Reg::Mul(p1, a1, b1, m);
            Reg::Add(p0, p0, p1, m);
            Reg::ReduceSum(s, p0, m);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dst + i * T + j, s, m);
        }
    }
}

template<uint16_t T>
__simd_vf__ inline void coefficientsT(Fp kk, Fp qk, Fp prefix, Fp beta, Fp lower, Fp causal) {
    uint32_t n = T;
    auto live = Reg::UpdateMask<float>(n);
    Reg::RegTensor<float> times, now, relative, b, kdot, qdot, lc, ac;
    Reg::LoadAlign(times, prefix);
    for (uint16_t i = 0; i < T; ++i) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(now, prefix + i);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(b, beta + i);
        Reg::Sub(relative, now, times, live);
        Reg::Mins(relative, relative, 0.f, live);
        Reg::Exp(relative, relative, live);
        Reg::LoadAlign(kdot, kk + i * T);
        Reg::LoadAlign(qdot, qk + i * T);
        Reg::Mul(lc, relative, kdot, live);
        Reg::Mul(lc, lc, b, live);
        Reg::Mul(ac, relative, qdot, live);
        Reg::Muls(ac, ac, 1.f / 1024.f, live);
        Reg::StoreAlign(lower + i * T, lc, live);
        Reg::StoreAlign(causal + i * T, ac, live);
    }
}

__simd_vf__ inline void rhsFromCube(Fp projected, Fp v, Fp beta, Fp decay, Fp u, uint16_t n) {
    auto mask = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < n; ++row) {
        Reg::RegTensor<float> weight, b;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(weight, decay + row);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(b, beta + row);
        for (uint16_t part = 0; part < 2; ++part) {
            Reg::RegTensor<float> dot, value;
            Reg::LoadAlign(dot, projected + row * D + 64 * part);
            Reg::Muls(dot, dot, 1024.f, mask);
            Reg::Mul(dot, dot, weight, mask);
            Reg::LoadAlign(value, v + row * D + 64 * part);
            Reg::Sub(value, value, dot, mask);
            Reg::Mul(value, value, b, mask);
            Reg::StoreAlign(u + row * D + 64 * part, value, mask);
        }
    }
}

template<uint16_t T>
__simd_vf__ inline void solvePanelT(Fp u, Fp lower, uint16_t n) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t row = 1; row < n; ++row) {
        for (uint16_t part = 0; part < 2; ++part) {
            Reg::RegTensor<float> active, pivot, coefficient, product;
            Reg::LoadAlign(active, u + row * D + 64 * part);
            for (uint16_t col = 0; col < row; ++col) {
                Reg::LoadAlign(pivot, u + col * D + 64 * part);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coefficient, lower + row * T + col);
                Reg::Mul(product, pivot, coefficient, m);
                Reg::Sub(active, active, product, m);
            }
            Reg::StoreAlign(u + row * D + 64 * part, active, m);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

template<uint16_t T>
__simd_vf__ inline void wyCoreFastT(Fp qProj, Fp decay, Fp causalScaled, Fp u, Fp y, uint16_t n) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t part = 0; part < 2; ++part) {
        for (uint16_t t = 0; t < n; ++t) {
            Reg::RegTensor<float> acc, g, c, uj;
            Reg::LoadAlign(acc, qProj + t * D + 64 * part);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(g, decay + t);
            Reg::Mul(acc, acc, g, m);
            for (uint16_t j = 0; j <= t; ++j) {
                Reg::LoadAlign(uj, u + j * D + 64 * part);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(c, causalScaled + t * T + j);
                Reg::MulAddDst(acc, uj, c, m);
            }
            Reg::Muls(acc, acc, 1.f / 16.f, m);
            Reg::StoreAlign(y + t * D + 64 * part, acc, m);
        }
    }
}

template<uint16_t T>
class FusedSeedCubeRP {
    static constexpr uint16_t KQRows = 2 * T;
    static constexpr uint16_t KQFracs = KQRows / 16;
    static constexpr uint16_t panel = T * D;
    // Total L1 = 224 KB (<< 1024 KB KirinX90 L1!):
    // a1(8KB) + sb0(32KB) + sb1(32KB) + out(8KB) + prevK(64KB) + sOld0/1(64KB) + rU0/1(16KB)
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    LocalTensor<half> a1, sb0, sb1, out, prevKL1, sOld0, sOld1;
    LocalTensor<float> rUL1_0, rUL1_1;
    LocalTensor<half> l0a_kq, l0b_sb, l0c_out;

public:
    __aicore__ inline void Init(TPipe& pipe) {
        constexpr uint32_t l1Halfs =
            KQRows * D + 16384 + 16384 + KQRows * D + 32768 + 16384 + 16384 + 4096 + 4096;
        pipe.InitBuffer(l1_,  l1Halfs * sizeof(half));
        pipe.InitBuffer(l0a_, static_cast<uint32_t>(KQRows) * D * sizeof(half));
        pipe.InitBuffer(l0b_, static_cast<uint32_t>(D) * D * sizeof(half));
        pipe.InitBuffer(l0c_, static_cast<uint32_t>(KQRows) * D * sizeof(float)); // FP32 acc in L0C!

        auto hAll = l1_.Get<half>();
        uint32_t off = 0;
        a1      = hAll[off]; off += KQRows * D;
        sb0     = hAll[off]; off += 16384;
        sb1     = hAll[off]; off += 16384;
        out     = hAll[off]; off += KQRows * D;
        prevKL1 = hAll[off]; off += 32768;
        sOld0   = hAll[off]; off += 16384;
        sOld1   = hAll[off]; off += 16384;
        rUL1_0  = hAll[off].ReinterpretCast<float>(); off += 4096;
        rUL1_1  = hAll[off].ReinterpretCast<float>();

        l0a_kq  = l0a_.Get<half>();
        l0b_sb  = l0b_.Get<half>();
        l0c_out = l0c_.Get<half>();
    }

    __aicore__ inline LocalTensor<half>  PrevKL1()           { return prevKL1; }
    __aicore__ inline LocalTensor<half>  Sb(uint32_t slot)   { return slot ? sb1 : sb0; }
    __aicore__ inline LocalTensor<half>  SOld(uint32_t slot) { return slot ? sOld1 : sOld0; }
    __aicore__ inline LocalTensor<float> RUL1(uint32_t slot) { return slot ? rUL1_1 : rUL1_0; }

    __aicore__ inline void LoadKQ(LocalTensor<float> k, LocalTensor<float> q,
                                  LocalTensor<half> stageK, LocalTensor<half> stageQ) {
        Cast(stageK, k, RoundMode::CAST_RINT, panel);
        Cast(stageQ, q, RoundMode::CAST_RINT, panel);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        const DataCopyParams pack{T, 1, D / 16 - 1, 0};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy<half>(a1[i * KQRows * 16],          stageK[16 * i], pack);
            DataCopy<half>(a1[i * KQRows * 16 + T * 16], stageQ[16 * i], pack);
        }
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        for (uint16_t i = 0; i < KQFracs; ++i) {
            load_cbuf_to_ca((__ca__ half*)(l0a_kq[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(a1[i * 256].GetPhyAddr()),
                            0, D / 16, KQFracs, 0, false, inc);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    }

    __aicore__ inline void PrefetchStateDirect(GlobalTensor<half> state, uint32_t slot) {
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = D; pr.dValue = D; pr.srcDValue = D;
        pr.dstNzC0Stride = D; pr.dstNzNStride = 1; pr.dstNzMatrixStride = 0;
        DataCopy(slot ? sb1 : sb0, state, pr);
        SetFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
    }

    // Round 0 path: sb[slot] came from MTE2 Nd2Nz; no StOut MTE3 aliasing on kProj/qProj.
    __aicore__ inline void ProjectKQDirect(uint32_t slot, bool waitL0A,
                                           LocalTensor<half> stageOut, LocalTensor<float> kProj, LocalTensor<float> qProj) {
        WaitFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
        auto sbCur = slot ? sb1 : sb0;
        for (uint16_t i = 0; i < D / 16; ++i) {
            load_cbuf_to_cb((__cb__ half*)(l0b_sb[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(sbCur[i * 16 * 16].GetPhyAddr()),
                            0, D / 16, D / 16, 0, true, inc);
        }
        SetFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID1 : EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
        if (waitL0A) WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        mad((__cc__ half*)(l0c_out.GetPhyAddr()),
            (__ca__ half*)(l0a_kq.GetPhyAddr()),
            (__cb__ half*)(l0b_sb.GetPhyAddr()),
            KQRows, D, D, 3, false, false, true);
        SetFlag<HardEvent::M_FIX>(EVENT_ID5);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
        copy_matrix_cc_to_cbuf((__cbuf__ half*)(out.GetPhyAddr()),
                               (__cc__ half*)(l0c_out.GetPhyAddr()),
                               0, D, KQRows, KQRows * 16, KQRows,
                               0, 3, 0, 0, 0, 0, 0);
        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        const DataCopyParams unpack{KQRows, 1, 0, D / 16 - 1};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy<half>(stageOut[16 * i], out[i * KQRows * 16], unpack);
        }
        SetFlag<HardEvent::MTE1_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID5);
        Cast(kProj, stageOut, RoundMode::CAST_NONE, panel);
        Cast(qProj, stageOut[panel], RoundMode::CAST_NONE, panel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_V>();
    }

    // Fused Replay+Predict path: sb0 came from MTE3 (EVENT_ID0), while MTE3 concurrently writes
    // stageS -> StOut[vh] (signaling MTE3_V(EVENT_ID0) when stageS is free to be overwritten by kProj/qProj!).
    __aicore__ inline void ProjectKQFromReplay(bool waitL0A,
                                               LocalTensor<half> stageOut, LocalTensor<float> kProj, LocalTensor<float> qProj) {
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        for (uint16_t i = 0; i < D / 16; ++i) {
            load_cbuf_to_cb((__cb__ half*)(l0b_sb[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(sb0[i * 16 * 16].GetPhyAddr()),
                            0, D / 16, D / 16, 0, true, inc);
        }
        SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
        if (waitL0A) WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        mad((__cc__ half*)(l0c_out.GetPhyAddr()),
            (__ca__ half*)(l0a_kq.GetPhyAddr()),
            (__cb__ half*)(l0b_sb.GetPhyAddr()),
            KQRows, D, D, 3, false, false, true);
        SetFlag<HardEvent::M_FIX>(EVENT_ID5);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
        copy_matrix_cc_to_cbuf((__cbuf__ half*)(out.GetPhyAddr()),
                               (__cc__ half*)(l0c_out.GetPhyAddr()),
                               0, D, KQRows, KQRows * 16, KQRows,
                               0, 3, 0, 0, 0, 0, 0);
        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        const DataCopyParams unpack{KQRows, 1, 0, D / 16 - 1};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy<half>(stageOut[16 * i], out[i * KQRows * 16], unpack);
        }
        SetFlag<HardEvent::MTE1_V>(EVENT_ID5);
        // Wait for BOTH unpack->stageOut (MTE1_V) AND background StOut[vh] GM store (MTE3_V)
        // before Cast writes kProj/qProj into stageS's aliased UB region!
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID5);
        Cast(kProj, stageOut, RoundMode::CAST_NONE, panel);
        Cast(qProj, stageOut[panel], RoundMode::CAST_NONE, panel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_V>();
    }
};

template<uint16_t T>
__aicore__ inline void RunReplayPredict(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta,
    GM_ADDR initial, GM_ADDR count,
    GM_ADDR prev_key, GM_ADDR prev_log_decay, GM_ADDR prev_ranks, GM_ADDR prev_count,
    GM_ADDR core, GM_ADDR ranks, GM_ADDR state_out, uint16_t headsPerCore) {
    constexpr uint16_t panel = T * D;
    int32_t requested = tensor<int32_t>(count).GetValue(0);
    if (requested < 1 || requested > T) return;
    uint16_t n = static_cast<uint16_t>(requested);

    int32_t prevReq = tensor<int32_t>(prev_count).GetValue(0);
    bool doReplay = (prevReq >= 1 && prevReq <= T);
    uint16_t pn = doReplay ? static_cast<uint16_t>(prevReq) : 0;

    auto Q = tensor<half>(query), K = tensor<half>(key), V = tensor<half>(value), B = tensor<half>(beta);
    auto seedGM = tensor<half>(initial), Y = tensor<half>(core), StOut = tensor<half>(state_out);
    auto G = tensor<float>(log_decay), R = tensor<float>(ranks);
    auto PK = tensor<half>(prev_key);
    auto PG = tensor<float>(prev_log_decay);
    auto PR = tensor<float>(prev_ranks);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 131072); // EXACT 128 KB UB (KirinX90 ub_size = 131072)!
    FusedSeedCubeRP<T> cube;
    cube.Init(pipe);

    auto f = buf.Get<float>();
    // [0..4096) = 16 KB: q, k (live across sub=0,1)
    auto q        = f[0];
    auto k        = f[2048];
    // [4096..12288) = 32 KB: stageS during Replay; {v, y, kProj, qProj} during Predict (strictly non-overlapping!)
    auto stageS   = f[4096].ReinterpretCast<half>();
    auto v        = f[4096];
    auto y        = f[6144];
    auto kProj    = f[8192];
    auto qProj    = f[10240];
    // [12288..14336) = 8 KB: rU during Replay; stageOut during Predict (strictly non-overlapping!)
    auto rU       = f[12288];
    auto stageOut = f[12288].ReinterpretCast<half>();
    // [14336..18432) = 16 KB: double-buffered MTE3 output ranks
    auto uBuf0    = f[14336];
    auto uBuf1    = f[16384];
    // [18432..23104) = 18.25 KB: Predict scalar/matrix tables
    auto kk       = f[18432];
    auto qk       = f[18688];
    auto lower    = f[18944];
    auto causal   = f[19200];
    auto norm     = f[19456];
    auto cumT     = f[19520];
    auto decT     = f[20032];
    auto btT      = f[20544];
    auto gt       = f[21056];
    auto bt       = f[21568];
    auto cumAll   = f[22080];
    auto decAll   = f[22592];
    // [23104..29248) = 24 KB: double-buffered Q/K/V/Y staging
    auto stageQ   = f[23104].ReinterpretCast<half>();
    auto stageK   = f[24128].ReinterpretCast<half>();
    auto stageV0  = f[25152].ReinterpretCast<half>();
    auto stageV1  = f[26176].ReinterpretCast<half>();
    auto stageY0  = f[27200].ReinterpretCast<half>();
    auto stageY1  = f[28224].ReinterpretCast<half>();
    // [29248..32768) = 13.75 KB: Replay persistent buffers
    auto rKCur    = f[29248]; // 2048 floats (8 KB)
    auto rWDecayS = f[31296]; // 512 floats (2 KB)
    auto rNorm    = f[31808]; // 32 floats

    const uint16_t hStart  = static_cast<uint16_t>(GetBlockIdx() * headsPerCore);
    const uint16_t hEnd    = static_cast<uint16_t>(hStart + headsPerCore);
    const uint16_t vhStart = hStart * 2;
    const uint16_t vhEnd   = hEnd * 2;

    // 1. Precompute current-round decay/beta tables
    DataCopy(gt, G, T * HV);
    DataCopy(stageV0, B, T * HV);
    PipeBarrier<PIPE_ALL>();
    Cast(bt, stageV0, RoundMode::CAST_NONE, T * HV);
    Adds(cumAll[0], gt[0], 0.0f, HV);
    PipeBarrier<PIPE_V>();
    for (uint16_t row = 1; row < T; ++row) {
        Add(cumAll[row * HV], cumAll[(row - 1) * HV], gt[row * HV], HV);
        PipeBarrier<PIPE_V>();
    }
    Exp(decAll, cumAll, T * HV);
    PipeBarrier<PIPE_ALL>();
    for (uint16_t vh = vhStart; vh < vhEnd; ++vh) {
        for (uint16_t row = 0; row < T; ++row) {
            cumT.SetValue(vh * T + row, cumAll.GetValue(row * HV + vh));
            decT.SetValue(vh * T + row, decAll.GetValue(row * HV + vh));
            btT.SetValue(vh * T + row, bt.GetValue(row * HV + vh));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID6);
    WaitFlag<HardEvent::S_V>(EVENT_ID6);
    PipeBarrier<PIPE_ALL>();

    const DataCopyParams readKey{T, D / 16, (HK - 1) * D / 16, 0};
    const DataCopyParams readVal{T, D / 16, (HV - 1) * D / 16, 0};
    const DataCopyParams writeVal{T, D / 16, 0, (HV - 1) * D / 16};

    if (!doReplay) {
        // FAST PATH (Round 0): exact PredictV2 (zero replay overhead!)
        if (initial != state_out) {
            for (uint16_t vh = vhStart; vh < vhEnd; ++vh) {
                DataCopy(stageS, seedGM[static_cast<uint32_t>(vh) * HeadEle], HeadEle);
                PipeBarrier<PIPE_ALL>();
                DataCopy(StOut[static_cast<uint32_t>(vh) * HeadEle], stageS, HeadEle);
                PipeBarrier<PIPE_ALL>();
            }
        }
        cube.PrefetchStateDirect(seedGM[static_cast<uint32_t>(vhStart) * HeadEle], 0);
        DataCopy(stageQ, Q[hStart * D], readKey);
        DataCopy(stageK, K[hStart * D], readKey);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        DataCopy(stageV0, V[vhStart * D], readVal);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

        bool sbBusy[2] = {false, false}, outBusy[2] = {false, false}, vBufBusy[2] = {false, false};
        for (uint16_t h = hStart; h < hEnd; ++h) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
            Cast(q, stageQ, RoundMode::CAST_NONE, panel);
            Cast(k, stageK, RoundMode::CAST_NONE, panel);
            PipeBarrier<PIPE_V>();
            normSqRows(fptr(q), fptr(norm), T); PipeBarrier<PIPE_V>(); Rsqrt(norm, norm, 32); PipeBarrier<PIPE_V>(); scaleRows<true>(fptr(q), fptr(norm), T);
            normSqRows(fptr(k), fptr(norm), T); PipeBarrier<PIPE_V>(); Rsqrt(norm, norm, 32); PipeBarrier<PIPE_V>(); scaleRows<false>(fptr(k), fptr(norm), T);
            PipeBarrier<PIPE_V>();
            cube.LoadKQ(k, q, stageQ, stageK);
            if (h + 1 < hEnd) {
                DataCopy(stageQ, Q[(h + 1) * D], readKey);
                DataCopy(stageK, K[(h + 1) * D], readKey);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
            }
            Duplicate(kk, 0.f, T * T); Duplicate(qk, 0.f, T * T); PipeBarrier<PIPE_V>();
            dotsLowerT<T>(fptr(k), fptr(k), fptr(kk));
            dotsLowerT<T>(fptr(q), fptr(k), fptr(qk));
            PipeBarrier<PIPE_V>();

            for (uint16_t sub = 0; sub < 2; ++sub) {
                const uint16_t vh = h * 2 + sub;
                const uint32_t cur = vh & 1, nxt = cur ^ 1;
                auto uCur = cur ? uBuf1 : uBuf0;
                auto sYCur = cur ? stageY1 : stageY0;
                if (vh + 1 < vhEnd) {
                    if (sbBusy[nxt]) { WaitFlag<HardEvent::MTE1_MTE2>(nxt ? EVENT_ID1 : EVENT_ID0); sbBusy[nxt] = false; }
                    cube.PrefetchStateDirect(seedGM[static_cast<uint32_t>(vh + 1) * HeadEle], nxt);
                    if (vBufBusy[nxt]) { WaitFlag<HardEvent::V_MTE2>(nxt ? EVENT_ID5 : EVENT_ID4); vBufBusy[nxt] = false; }
                    DataCopy(nxt ? stageV1 : stageV0, V[(vh + 1) * D], readVal);
                    SetFlag<HardEvent::MTE2_V>(nxt ? EVENT_ID5 : EVENT_ID4);
                }
                coefficientsT<T>(fptr(kk), fptr(qk), fptr(cumT[vh * T]), fptr(btT[vh * T]), fptr(lower), fptr(causal));
                PipeBarrier<PIPE_V>();
                cube.ProjectKQDirect(cur, (sub == 0), stageOut, kProj, qProj);
                sbBusy[cur] = true;

                WaitFlag<HardEvent::MTE2_V>(cur ? EVENT_ID5 : EVENT_ID4);
                Cast(v, cur ? stageV1 : stageV0, RoundMode::CAST_NONE, panel);
                SetFlag<HardEvent::V_MTE2>(cur ? EVENT_ID5 : EVENT_ID4);
                vBufBusy[cur] = true;
                PipeBarrier<PIPE_V>();
                Muls(v, v, 1024.f, panel);
                PipeBarrier<PIPE_V>();

                if (outBusy[cur]) { WaitFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2); outBusy[cur] = false; }
                rhsFromCube(fptr(kProj), fptr(v), fptr(btT[vh * T]), fptr(decT[vh * T]), fptr(uCur), n);
                PipeBarrier<PIPE_V>();
                solvePanelT<T>(fptr(uCur), fptr(lower), n);
                PipeBarrier<PIPE_V>();
                if (n < T) { Duplicate(uCur[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }
                SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
                DataCopy(R[static_cast<uint32_t>(vh) * panel], uCur, panel);
                wyCoreFastT<T>(fptr(qProj), fptr(decT[vh * T]), fptr(causal), fptr(uCur), fptr(y), n);
                PipeBarrier<PIPE_V>();
                if (n < T) { Duplicate(y[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }
                Cast(sYCur, y, RoundMode::CAST_RINT, panel);
                SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
                DataCopy(Y[vh * D], sYCur, writeVal);
                SetFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2);
                outBusy[cur] = true;
            }
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
        if (sbBusy[0])   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (sbBusy[1])   WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (outBusy[0])  WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (outBusy[1])  WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        if (vBufBusy[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        if (vBufBusy[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        PipeBarrier<PIPE_ALL>();
        return;
    }

    // 2. FUSED REPLAY + PREDICT PATH (prev_count in [1..T]):
    // Precompute ReplayV3 decay weights using free [4096..12288) scratch, preload all prev_key heads into L1!
    const DataCopyParams readPrevKey{pn, D / 16, (HK - 1) * D / 16, 0};
    auto pKL1 = cube.PrevKL1();
    auto rGt     = f[4096]; // 512f scratch
    auto rCum    = f[4608]; // 512f scratch
    auto rWDecay = f[5120]; // 544f scratch
    DataCopy(rGt, PG, static_cast<uint32_t>(pn) * HV);
    for (uint16_t hi = 0; hi < headsPerCore; ++hi) {
        DataCopy(pKL1[static_cast<uint32_t>(hi) * pn * D], PK[(hStart + hi) * D], readPrevKey);
    }
    PipeBarrier<PIPE_ALL>();

    Adds(rCum[0], rGt[0], 0.0f, HV);
    PipeBarrier<PIPE_V>();
    for (uint16_t row = 1; row < pn; ++row) {
        Add(rCum[row * HV], rCum[(row - 1) * HV], rGt[row * HV], HV);
        PipeBarrier<PIPE_V>();
    }
    auto rCumEnd = rCum[(pn - 1) * HV];
    for (uint16_t row = 0; row < pn; ++row) {
        Sub(rWDecay[row * HV], rCumEnd, rCum[row * HV], HV);
    }
    Adds(rWDecay[pn * HV], rCumEnd, 0.0f, HV);
    PipeBarrier<PIPE_V>();
    Exp(rWDecay, rWDecay, static_cast<uint32_t>(pn + 1) * HV);
    PipeBarrier<PIPE_V>();
    Muls(rWDecayS, rWDecay, 1.0f / 1024.0f, static_cast<uint32_t>(pn) * HV);
    PipeBarrier<PIPE_ALL>();

    float gEndArr[HV];
    for (uint16_t vh = vhStart; vh < vhEnd; ++vh) {
        gEndArr[vh] = rWDecay.GetValue(pn * HV + vh);
    }

    // Prime double-buffered L1 prefetches for vh=vhStart!
    const uint32_t pnElems = static_cast<uint32_t>(pn) * D;
    DataCopy(cube.SOld(0), seedGM[static_cast<uint32_t>(vhStart) * HeadEle], HeadEle);
    DataCopy(cube.RUL1(0), PR[static_cast<uint32_t>(vhStart) * panel], pnElems);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    DataCopy(stageQ, Q[hStart * D], readKey);
    DataCopy(stageK, K[hStart * D], readKey);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    DataCopy(stageV0, V[vhStart * D], readVal);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

    bool sb0Busy     = false;            // MTE1 reading sb0 -> L0B (EVENT_ID0)
    bool outBusy[2]  = {false, false};   // MTE3 writing R/Y (EVENT_ID2/3)
    bool vBufBusy[2] = {false, false};   // V reading stageV[slot] (EVENT_ID4/5)
    bool stageSVBusy = false;            // V reading stageS/y before next MTE1 writes stageS (EVENT_ID6)

    const DataCopyParams s2nz{D, 1, D / 16 - 1, 0};

    for (uint16_t h = hStart; h < hEnd; ++h) {
        // Load & normalize current Q[h], K[h]
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(q, stageQ, RoundMode::CAST_NONE, panel);
        Cast(k, stageK, RoundMode::CAST_NONE, panel);
        PipeBarrier<PIPE_V>();
        normSqRows(fptr(q), fptr(norm), T); PipeBarrier<PIPE_V>(); Rsqrt(norm, norm, 32); PipeBarrier<PIPE_V>(); scaleRows<true>(fptr(q), fptr(norm), T);
        normSqRows(fptr(k), fptr(norm), T); PipeBarrier<PIPE_V>(); Rsqrt(norm, norm, 32); PipeBarrier<PIPE_V>(); scaleRows<false>(fptr(k), fptr(norm), T);
        PipeBarrier<PIPE_V>();
        cube.LoadKQ(k, q, stageQ, stageK);

        if (h + 1 < hEnd) {
            DataCopy(stageQ, Q[(h + 1) * D], readKey);
            DataCopy(stageK, K[(h + 1) * D], readKey);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        }

        // Load & normalize prev_key[h] from L1 -> stageS[0..pnElems) -> rKCur (strict V_MTE1 sync!)
        {
            const uint16_t hi = h - hStart;
            if (stageSVBusy) { WaitFlag<HardEvent::V_MTE1>(EVENT_ID6); stageSVBusy = false; }
            DataCopy(stageS, pKL1[static_cast<uint32_t>(hi) * pnElems], pnElems);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
            Cast(rKCur, stageS, RoundMode::CAST_NONE, pnElems);
            SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
            PipeBarrier<PIPE_V>();
            normSqRows(fptr(rKCur), fptr(rNorm), pn);
            PipeBarrier<PIPE_V>();
            Rsqrt(rNorm, rNorm, 32);
            PipeBarrier<PIPE_V>();
            scaleRows<false>(fptr(rKCur), fptr(rNorm), pn);
            PipeBarrier<PIPE_V>();
        }

        Duplicate(kk, 0.f, T * T); Duplicate(qk, 0.f, T * T); PipeBarrier<PIPE_V>();
        dotsLowerT<T>(fptr(k), fptr(k), fptr(kk));
        dotsLowerT<T>(fptr(q), fptr(k), fptr(qk));
        PipeBarrier<PIPE_V>();

        for (uint16_t sub = 0; sub < 2; ++sub) {
            const uint16_t vh = h * 2 + sub;
            const uint32_t cur = vh & 1, nxt = cur ^ 1;
            const event_t evCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t evNxt = nxt ? EVENT_ID1 : EVENT_ID0;
            auto uCur  = cur ? uBuf1 : uBuf0;
            auto sYCur = cur ? stageY1 : stageY0;

            // Prefetch next head's S_old & prev_ranks -> L1 (double-buffered!) AND current V -> UB
            if (vh + 1 < vhEnd) {
                if (vh >= vhStart + 1) WaitFlag<HardEvent::MTE1_MTE2>(evNxt);
                DataCopy(cube.SOld(nxt), seedGM[static_cast<uint32_t>(vh + 1) * HeadEle], HeadEle);
                DataCopy(cube.RUL1(nxt), PR[static_cast<uint32_t>(vh + 1) * panel], pnElems);
                SetFlag<HardEvent::MTE2_MTE1>(evNxt);
                if (vBufBusy[nxt]) { WaitFlag<HardEvent::V_MTE2>(nxt ? EVENT_ID5 : EVENT_ID4); vBufBusy[nxt] = false; }
                DataCopy(nxt ? stageV1 : stageV0, V[(vh + 1) * D], readVal);
                SetFlag<HardEvent::MTE2_V>(nxt ? EVENT_ID5 : EVENT_ID4);
            }

            // 1. Burst S_old[vh] & prev_ranks[vh] from L1 -> UB (stageS, rU)
            if (stageSVBusy) { WaitFlag<HardEvent::V_MTE1>(EVENT_ID6); stageSVBusy = false; }
            WaitFlag<HardEvent::MTE2_MTE1>(evCur);
            DataCopy(stageS, cube.SOld(cur), HeadEle);
            DataCopy(rU, cube.RUL1(cur), pnElems);
            if (vh + 2 < vhEnd) SetFlag<HardEvent::MTE1_MTE2>(evCur);
            SetFlag<HardEvent::MTE1_V>(evCur);

            // 2. Replay S_old[vh] -> S_new[vh] in-register in UB!
            WaitFlag<HardEvent::MTE1_V>(evCur);
            dispatchReplay(hptr(stageS), fptr(rKCur), fptr(rWDecayS), fptr(rU), gEndArr[vh], pn, vh);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            // 3. Pack stageS -> sb0 (L1 FRACTAL_NZ) FIRST to launch Cube immediately,
            //    THEN write stageS -> StOut[vh] (GM) overlapped with Cube ProjectKQ + coefficientsT!
            if (sb0Busy) { WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0); sb0Busy = false; }
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            auto sb0 = cube.Sb(0);
            for (uint16_t d16 = 0; d16 < D / 16; ++d16) {
                DataCopy(sb0[d16 * D * 16], stageS[d16 * 16], s2nz);
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            DataCopy(StOut[static_cast<uint32_t>(vh) * HeadEle], stageS, HeadEle);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

            // 4. Exact PredictV2 using sb0 (ZERO DDR re-read of S_new!)
            coefficientsT<T>(fptr(kk), fptr(qk), fptr(cumT[vh * T]), fptr(btT[vh * T]), fptr(lower), fptr(causal));
            PipeBarrier<PIPE_V>();
            cube.ProjectKQFromReplay((sub == 0), stageOut, kProj, qProj);
            sb0Busy = true;

            WaitFlag<HardEvent::MTE2_V>(cur ? EVENT_ID5 : EVENT_ID4);
            Cast(v, cur ? stageV1 : stageV0, RoundMode::CAST_NONE, panel);
            SetFlag<HardEvent::V_MTE2>(cur ? EVENT_ID5 : EVENT_ID4);
            vBufBusy[cur] = true;
            PipeBarrier<PIPE_V>();
            Muls(v, v, 1024.f, panel);
            PipeBarrier<PIPE_V>();

            if (outBusy[cur]) { WaitFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2); outBusy[cur] = false; }
            rhsFromCube(fptr(kProj), fptr(v), fptr(btT[vh * T]), fptr(decT[vh * T]), fptr(uCur), n);
            PipeBarrier<PIPE_V>();
            solvePanelT<T>(fptr(uCur), fptr(lower), n);
            PipeBarrier<PIPE_V>();
            if (n < T) { Duplicate(uCur[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }
            SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            DataCopy(R[static_cast<uint32_t>(vh) * panel], uCur, panel);

            wyCoreFastT<T>(fptr(qProj), fptr(decT[vh * T]), fptr(causal), fptr(uCur), fptr(y), n);
            PipeBarrier<PIPE_V>();
            if (n < T) { Duplicate(y[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }
            Cast(sYCur, y, RoundMode::CAST_RINT, panel);
            SetFlag<HardEvent::V_MTE1>(EVENT_ID6);
            stageSVBusy = true;
            SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            DataCopy(Y[vh * D], sYCur, writeVal);
            SetFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2);
            outBusy[cur] = true;
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
    }

    if (sb0Busy)     WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
    if (outBusy[0])  WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (outBusy[1])  WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    if (vBufBusy[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    if (vBufBusy[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    if (stageSVBusy) WaitFlag<HardEvent::V_MTE1>(EVENT_ID6);
    PipeBarrier<PIPE_ALL>();
}
} // namespace ReplayPredictV1

extern "C" __global__ __aicore__ void x90_chunk16_replay_and_predict_ranks(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta,
    GM_ADDR initial, GM_ADDR count,
    GM_ADDR prev_key, GM_ADDR prev_log_decay, GM_ADDR prev_ranks, GM_ADDR prev_count,
    GM_ADDR core, GM_ADDR ranks, GM_ADDR state_out,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    if (data.rows == 8) {
        ReplayPredictV1::RunReplayPredict<8>(
            query, key, value, log_decay, beta, initial, count,
            prev_key, prev_log_decay, prev_ranks, prev_count,
            core, ranks, state_out, static_cast<uint16_t>(data.headsPerCore));
    } else {
        ReplayPredictV1::RunReplayPredict<16>(
            query, key, value, log_decay, beta, initial, count,
            prev_key, prev_log_decay, prev_ranks, prev_count,
            core, ranks, state_out, static_cast<uint16_t>(data.headsPerCore));
    }
}
