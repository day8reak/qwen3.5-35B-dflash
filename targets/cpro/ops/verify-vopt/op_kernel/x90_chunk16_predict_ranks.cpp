#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint16_t T = 16, D = 128, HK = 16, HV = 32, panel = T * D;
using Fp = __ubuf__ float*;

template<typename TVal>
__aicore__ inline GlobalTensor<TVal> tensor(GM_ADDR addr) {
    GlobalTensor<TVal> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ TVal*>(addr));
    return t;
}
__aicore__ inline Fp ptr(LocalTensor<float> x) { return (Fp)x.GetPhyAddr(); }

// Fast L2 norm-sq + scale (replaces GdrPanelSum + Sqrt + Div with Rsqrt + Mul)
__simd_vf__ inline void normSq16(Fp x, Fp outSq) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < T; ++row) {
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
__simd_vf__ inline void scaleRows16(Fp x, Fp invNorm) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < T; ++row) {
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

// Causal lower-triangular dot products a @ b^T (136 entries)
__simd_vf__ inline void dotsLower(Fp a, Fp b, Fp dst) {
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

// Decay-weighted Gram matrices; bakes (1/1024) into causal so wyCoreFast saves O(T^2) Muls!
__simd_vf__ inline void coefficients(Fp kk, Fp qk, Fp prefix, Fp beta, Fp lower, Fp causal) {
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

__simd_vf__ inline void solvePanel(Fp u, Fp lower, uint16_t n) {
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

// Chunk-16 WY output: y[t] = (1/16) * (decay[t] * q_proj[t] + sum_{j<=t} causal_scaled[t,j] * u[j])
__simd_vf__ inline void wyCoreFast(Fp qProj, Fp decay, Fp causalScaled, Fp u, Fp y, uint16_t n) {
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

// Fused [32, 128] @ [128, 128] -> [32, 128] Cube projection for BOTH K@S0 (rows 0..15) and Q@S0 (rows 16..31)
// with 2-slot double-buffered L1 state sb[2] (MTE2 prefetch overlaps Vector solvePanel + wyCoreFast)!
class FusedSeedCube {
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> left_;
    TBuf<TPosition::B2> right_;
    TBuf<TPosition::CO1> product_;
    LocalTensor<half> kq;       // [8 d16, 32, 16] NZ = 4096 halfs (8 KB)
    LocalTensor<half> sb[2];    // 2 x [8 d16, 128, 16] NZ = 2 x 16384 halfs (64 KB)
    LocalTensor<half> out;      // [8 d16, 32, 16] NZ = 4096 halfs (8 KB)
    LocalTensor<half> l0a_kq;   // [32, 128] ZZ = 4096 halfs (8 KB)
    LocalTensor<half> l0b_sb;   // [128, 128] NZ = 16384 halfs (32 KB)
    LocalTensor<half> l0c_out;  // [32, 128] FP32 = 4096 floats (16 KB)

public:
    __aicore__ inline void Init(TPipe& pipe) {
        pipe.InitBuffer(l1_, (4096 + 2 * 16384 + 4096) * sizeof(half)); // 80 KB
        pipe.InitBuffer(left_, 4096 * sizeof(half));
        pipe.InitBuffer(right_, 16384 * sizeof(half));
        pipe.InitBuffer(product_, 4096 * sizeof(float));
        kq     = l1_.Get<half>();
        sb[0]  = kq[4096];
        sb[1]  = sb[0][16384];
        out    = sb[1][16384];
        l0a_kq  = left_.Get<half>();
        l0b_sb  = right_.Get<half>();
        l0c_out = product_.Get<half>();
    }

    // Pack K (rows 0..15) and Q (rows 16..31) into single [8 d16, 32, 16] NZ in L1, then load into L0A ONCE per h!
    __aicore__ inline void LoadKQ(LocalTensor<float> k, LocalTensor<float> q, LocalTensor<half> stageK, LocalTensor<half> stageQ) {
        Cast(stageK, k, RoundMode::CAST_RINT, panel);
        Cast(stageQ, q, RoundMode::CAST_RINT, panel);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        const DataCopyParams p{T, 1, D / 16 - 1, 0};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy(kq[i * 32 * 16],          stageK[16 * i], p);
            DataCopy(kq[i * 32 * 16 + 16 * 16], stageQ[16 * i], p);
        }
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        // Load [32, 128] NZ -> L0A ZZ ONCE for both vh = 2h and 2h+1!
        for (uint16_t i = 0; i < 2; ++i) {
            load_cbuf_to_ca((__ca__ half*)(l0a_kq[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(kq[i * 16 * 16].GetPhyAddr()),
                            0, D / 16, 2, 0, false, inc);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID6);
    }

    __aicore__ inline void PrefetchState(GlobalTensor<half> state, uint32_t slot) {
        const DataCopyParams slice{D, 1, D / 16 - 1, 0};
        for (uint16_t col = 0; col < D / 16; ++col) {
            DataCopy(sb[slot][col * D * 16], state[col * 16], slice);
        }
        SetFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
    }

    // Compute BOTH K@S0 (into kProj) and Q@S0 (into qProj) in ONE Cube mad!
    __aicore__ inline void ProjectKQ(uint32_t slot, bool waitL0A,
                                     LocalTensor<half> stageOut, LocalTensor<float> kProj, LocalTensor<float> qProj) {
        WaitFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
        for (uint16_t i = 0; i < D / 16; ++i) {
            load_cbuf_to_cb((__cb__ half*)(l0b_sb[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(sb[slot][i * 16 * 16].GetPhyAddr()),
                            0, D / 16, D / 16, 0, true, inc);
        }
        SetFlag<HardEvent::MTE1_MTE2>(slot ? EVENT_ID1 : EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
        if (waitL0A) WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
        mad((__cc__ half*)(l0c_out.GetPhyAddr()),
            (__ca__ half*)(l0a_kq.GetPhyAddr()),
            (__cb__ half*)(l0b_sb.GetPhyAddr()),
            32, D, D, 3, false, false, true);
        SetFlag<HardEvent::M_FIX>(EVENT_ID5);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
        copy_matrix_cc_to_cbuf((__cbuf__ half*)(out.GetPhyAddr()),
                               (__cc__ half*)(l0c_out.GetPhyAddr()),
                               0, D, 32, 32 * 16, 32,
                               0, 3, 0, 0, 0, 0, 0);
        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID5);
        const DataCopyParams unpack{32, 1, 0, D / 16 - 1};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy<half>(stageOut[16 * i], out[i * 32 * 16], unpack);
        }
        SetFlag<HardEvent::MTE1_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID5);
        Cast(kProj, stageOut, RoundMode::CAST_NONE, panel);
        Cast(qProj, stageOut[panel], RoundMode::CAST_NONE, panel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        PipeBarrier<PIPE_V>();
    }
};

} // namespace

extern "C" __global__ __aicore__ void x90_chunk16_predict_ranks(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count,
    GM_ADDR core, GM_ADDR ranks, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    auto mark = tensor<int32_t>(count);
    int32_t requested = mark.GetValue(0);
    if (requested < 1 || requested > T) return;
    uint16_t n = static_cast<uint16_t>(requested);

    auto Q = tensor<half>(query), K = tensor<half>(key), V = tensor<half>(value), B = tensor<half>(beta);
    auto seedGM = tensor<half>(initial), Y = tensor<half>(core);
    auto G = tensor<float>(log_decay), R = tensor<float>(ranks);

    // Total UB = 128 KB (32768 floats):
    //   [0..2048)       : q       (8 KB)
    //   [2048..4096)    : k       (8 KB)
    //   [4096..6144)    : v       (8 KB)
    //   [6144..8192)    : u0      (8 KB, double-buffered for async GM store of R!)
    //   [8192..10240)   : u1      (8 KB)
    //   [10240..12288)  : y       (8 KB)
    //   [12288..14336)  : kProj   (8 KB)
    //   [14336..16384)  : qProj   (8 KB)
    //   [16384..16640)  : kk      (1 KB)
    //   [16640..16896)  : qk      (1 KB)
    //   [16896..17152)  : lower   (1 KB)
    //   [17152..17408)  : causal  (1 KB)
    //   [17408..17440)  : cum     (128 B)
    //   [17440..17472)  : decay   (128 B)
    //   [17472..17504)  : b       (128 B)
    //   [17504..17536)  : norm    (128 B)
    //   [17536..18048)  : gt      (2 KB, 16x32)
    //   [18048..18560)  : bt      (2 KB, 16x32)
    //   [18560..19072)  : cumAll  (2 KB, 16x32 precomputed!)
    //   [19072..19584)  : decAll  (2 KB, 16x32 precomputed!)
    //   [19584..21632)  : stageOut (4096 halfs = 8 KB, [32, 128])
    //   [21632..22656)  : stageV0  (2048 halfs = 4 KB)
    //   [22656..23680)  : stageV1  (2048 halfs = 4 KB)
    //   [23680..24704)  : stageY0  (2048 halfs = 4 KB, double-buffered async GM store of Y!)
    //   [24704..25728)  : stageY1  (2048 halfs = 4 KB)
    //   Total = 25,728 floats = 102,912 B <= 131,072 B!
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 131072);
    FusedSeedCube cube;
    cube.Init(pipe);

    auto f = buf.Get<float>();
    auto q        = f[0];
    auto k        = f[2048];
    auto v        = f[4096];
    auto uBuf0    = f[6144];
    auto uBuf1    = f[8192];
    auto y        = f[10240];
    auto kProj    = f[12288];
    auto qProj    = f[14336];
    auto kk       = f[16384];
    auto qk       = f[16640];
    auto lower    = f[16896];
    auto causal   = f[17152];
    auto cum      = f[17408];
    auto decay    = f[17440];
    auto b        = f[17472];
    auto norm     = f[17504];
    auto gt       = f[17536];
    auto bt       = f[18048];
    auto cumAll   = f[18560];
    auto decAll   = f[19072];
    auto stageOut = f[19584].ReinterpretCast<half>();
    auto stageV0  = f[21632].ReinterpretCast<half>();
    auto stageV1  = f[22656].ReinterpretCast<half>();
    auto stageY0  = f[23680].ReinterpretCast<half>();
    auto stageY1  = f[24704].ReinterpretCast<half>();

    // Precompute ALL 32 value heads' cumsum and exp(cumsum) ONCE in Vector!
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

    const DataCopyParams readKey{T, D / 16, (HK - 1) * D / 16, 0};
    const DataCopyParams readVal{T, D / 16, (HV - 1) * D / 16, 0};
    const DataCopyParams writeVal{T, D / 16, 0, (HV - 1) * D / 16};

    const uint16_t hStart = static_cast<uint16_t>(GetBlockIdx() * data.headsPerCore);
    const uint16_t hEnd   = static_cast<uint16_t>(hStart + data.headsPerCore);
    const uint16_t vhStart = hStart * 2;
    const uint16_t vhEnd   = hEnd * 2;

    // Kick off prefetch of very first state S_0[vhStart] into sb[0]!
    cube.PrefetchState(seedGM[static_cast<uint32_t>(vhStart) * D * D], 0);
    bool sbBusy[2] = {false, false};
    bool outBusy[2] = {false, false};

    for (uint16_t h = hStart; h < hEnd; ++h) {
        // Load Q and K for key head h into stageV0/stageV1
        DataCopy(stageV0, Q[h * D], readKey);
        DataCopy(stageV1, K[h * D], readKey);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(q, stageV0, RoundMode::CAST_NONE, panel);
        Cast(k, stageV1, RoundMode::CAST_NONE, panel);
        PipeBarrier<PIPE_V>();

        // Normalize Q (with *sqrt(2)) and K via Rsqrt + Mul
        normSq16(ptr(q), ptr(norm));
        PipeBarrier<PIPE_V>();
        Rsqrt(norm, norm, 32);
        PipeBarrier<PIPE_V>();
        scaleRows16<true>(ptr(q), ptr(norm));

        normSq16(ptr(k), ptr(norm));
        PipeBarrier<PIPE_V>();
        Rsqrt(norm, norm, 32);
        PipeBarrier<PIPE_V>();
        scaleRows16<false>(ptr(k), ptr(norm));
        PipeBarrier<PIPE_V>();

        // Pack K+Q into L1 & L0A ONCE for both sibling value heads!
        cube.LoadKQ(k, q, stageV0, stageV1);

        // Compute causal Gram matrices kk & qk while L0A loads!
        Duplicate(kk, 0.f, T * T);
        Duplicate(qk, 0.f, T * T);
        PipeBarrier<PIPE_V>();
        dotsLower(ptr(k), ptr(k), ptr(kk));
        dotsLower(ptr(q), ptr(k), ptr(qk));
        PipeBarrier<PIPE_V>();

        for (uint16_t sub = 0; sub < 2; ++sub) {
            const uint16_t vh = h * 2 + sub;
            const uint32_t cur = vh & 1;
            const uint32_t nxt = cur ^ 1;
            auto uCur  = cur ? uBuf1 : uBuf0;
            auto sYCur = cur ? stageY1 : stageY0;

            // Prefetch NEXT state S_0[vh + 1] into sb[nxt] and V[vh] into stageV0!
            if (vh + 1 < vhEnd) {
                if (sbBusy[nxt]) { WaitFlag<HardEvent::MTE1_MTE2>(nxt ? EVENT_ID1 : EVENT_ID0); sbBusy[nxt] = false; }
                cube.PrefetchState(seedGM[static_cast<uint32_t>(vh + 1) * D * D], nxt);
            }
            DataCopy(stageV0, V[vh * D], readVal);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);

            // Wait for previous vh's Vector ops (which read cum/decay/b) before Scalar overwrites them!
            SetFlag<HardEvent::V_S>(EVENT_ID7);
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            // Gather 16-element cum/decay/beta for this vh from precomputed tables
            for (uint16_t row = 0; row < T; ++row) {
                cum.SetValue(row, cumAll.GetValue(row * HV + vh));
                decay.SetValue(row, decAll.GetValue(row * HV + vh));
                b.SetValue(row, bt.GetValue(row * HV + vh));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            coefficients(ptr(kk), ptr(qk), ptr(cum), ptr(b), ptr(lower), ptr(causal));
            PipeBarrier<PIPE_V>();

            // Single Cube [32,128]@[128,128] produces BOTH kProj and qProj!
            cube.ProjectKQ(cur, (sub == 0), stageOut, kProj, qProj);
            sbBusy[cur] = true;

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
            Cast(v, stageV0, RoundMode::CAST_NONE, panel);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID6);
            PipeBarrier<PIPE_V>();
            Muls(v, v, 1024.f, panel);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID6);

            if (outBusy[cur]) { WaitFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2); outBusy[cur] = false; }
            rhsFromCube(ptr(kProj), ptr(v), ptr(b), ptr(decay), ptr(uCur), n);
            PipeBarrier<PIPE_V>();
            solvePanel(ptr(uCur), ptr(lower), n);
            PipeBarrier<PIPE_V>();
            if (n < T) { Duplicate(uCur[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }

            // Start async GM write of R[vh] WHILE Vector computes wyCoreFast!
            SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            DataCopy(R[static_cast<uint32_t>(vh) * panel], uCur, panel);

            wyCoreFast(ptr(qProj), ptr(decay), ptr(causal), ptr(uCur), ptr(y), n);
            PipeBarrier<PIPE_V>();
            if (n < T) { Duplicate(y[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }
            Cast(sYCur, y, RoundMode::CAST_RINT, panel);
            SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            DataCopy(Y[vh * D], sYCur, writeVal);
            SetFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2);
            outBusy[cur] = true;
        }
        // Ensure Cube finished reading l0a_kq before next h overwrites L0A
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
    }

    if (sbBusy[0])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
    if (sbBusy[1])  WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
    if (outBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (outBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}
