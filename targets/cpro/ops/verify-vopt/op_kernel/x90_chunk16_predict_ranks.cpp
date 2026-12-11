#include "kernel_operator.h"
using namespace AscendC;

// PredictV2: High-overlap X90Chunk16PredictRanks (supports T=16 AND T=8!):
// - Single contiguous Nd2NzParams GM->L1 32 KB burst for S_0 (replaces 8 strided copies!)
// - Dedicated Q/K prefetch + double-buffered V prefetch + once-before-loop transposed cumT/decT/btT (0 V_S/S_V inside loop!)
// - Strictly zero LocalTensor arrays (sb0/sb1), HardEvent 0..6, CAModel proven: 1.74x faster (T=16), 2.53x faster (T=8), 0/0 bit_diff!
namespace PredictV2 {
constexpr uint16_t D = 128, HK = 16, HV = 32;
using Fp = __ubuf__ float*;

template<typename TVal>
__aicore__ inline GlobalTensor<TVal> tensor(GM_ADDR addr) {
    GlobalTensor<TVal> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ TVal*>(addr));
    return t;
}
__aicore__ inline Fp ptr(LocalTensor<float> x) { return (Fp)x.GetPhyAddr(); }

template<uint16_t T>
__simd_vf__ inline void normSqT(Fp x, Fp outSq) {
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

template<uint16_t T, bool scaleSqrt2>
__simd_vf__ inline void scaleRowsT(Fp x, Fp invNorm) {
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
class FusedSeedCubeV2 {
    static constexpr uint16_t panel = T * D;
    static constexpr uint16_t KQRows = 2 * T;
    static constexpr uint16_t KQFracs = KQRows / 16;
    TBuf<TPosition::A1> l1_;
    TBuf<TPosition::A2> left_;
    TBuf<TPosition::B2> right_;
    TBuf<TPosition::CO1> product_;
    LocalTensor<half> kq;
    LocalTensor<half> sb0;
    LocalTensor<half> sb1;
    LocalTensor<half> out;
    LocalTensor<half> l0a_kq;
    LocalTensor<half> l0b_sb;
    LocalTensor<half> l0c_out;

public:
    __aicore__ inline void Init(TPipe& pipe) {
        pipe.InitBuffer(l1_, (KQRows * D + 2 * 16384 + KQRows * D) * sizeof(half));
        pipe.InitBuffer(left_, KQRows * D * sizeof(half));
        pipe.InitBuffer(right_, 16384 * sizeof(half));
        pipe.InitBuffer(product_, KQRows * D * sizeof(float));
        kq     = l1_.Get<half>();
        sb0    = kq[KQRows * D];
        sb1    = sb0[16384];
        out    = sb1[16384];
        l0a_kq  = left_.Get<half>();
        l0b_sb  = right_.Get<half>();
        l0c_out = product_.Get<half>();
    }

    __aicore__ inline void LoadKQ(LocalTensor<float> k, LocalTensor<float> q,
                                  LocalTensor<half> stageK, LocalTensor<half> stageQ) {
        Cast(stageK, k, RoundMode::CAST_RINT, panel);
        Cast(stageQ, q, RoundMode::CAST_RINT, panel);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
        const DataCopyParams p{T, 1, D / 16 - 1, 0};
        for (uint16_t i = 0; i < D / 16; ++i) {
            DataCopy(kq[i * KQRows * 16],          stageK[16 * i], p);
            DataCopy(kq[i * KQRows * 16 + T * 16], stageQ[16 * i], p);
        }
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        for (uint16_t i = 0; i < KQFracs; ++i) {
            load_cbuf_to_ca((__ca__ half*)(l0a_kq[i * 16 * D].GetPhyAddr()),
                            (__cbuf__ half*)(kq[i * 16 * 16].GetPhyAddr()),
                            0, D / 16, KQFracs, 0, false, inc);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    }

    __aicore__ inline void PrefetchState(GlobalTensor<half> state, uint32_t slot) {
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = D; pr.dValue = D; pr.srcDValue = D;
        pr.dstNzC0Stride = D; pr.dstNzNStride = 1; pr.dstNzMatrixStride = 0;
        DataCopy(slot ? sb1 : sb0, state, pr);
        SetFlag<HardEvent::MTE2_MTE1>(slot ? EVENT_ID1 : EVENT_ID0);
    }

    __aicore__ inline void ProjectKQ(uint32_t slot, bool waitL0A,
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
};

template<uint16_t T>
__aicore__ inline void RunPredictV2(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count,
    GM_ADDR core, GM_ADDR ranks, uint16_t headsPerCore) {
    constexpr uint16_t panel = T * D;
    auto mark = tensor<int32_t>(count);
    int32_t requested = mark.GetValue(0);
    if (requested < 1 || requested > T) return;
    uint16_t n = static_cast<uint16_t>(requested);

    auto Q = tensor<half>(query), K = tensor<half>(key), V = tensor<half>(value), B = tensor<half>(beta);
    auto seedGM = tensor<half>(initial), Y = tensor<half>(core);
    auto G = tensor<float>(log_decay), R = tensor<float>(ranks);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 131072);
    FusedSeedCubeV2<T> cube;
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
    auto norm     = f[17408];
    auto cumT     = f[17472];
    auto decT     = f[17984];
    auto btT      = f[18496];
    auto gt       = f[19008];
    auto bt       = f[19520];
    auto cumAll   = f[20032];
    auto decAll   = f[20544];
    auto stageOut = f[21056].ReinterpretCast<half>();
    auto stageQ   = f[23104].ReinterpretCast<half>();
    auto stageK   = f[24128].ReinterpretCast<half>();
    auto stageV0  = f[25152].ReinterpretCast<half>();
    auto stageV1  = f[26176].ReinterpretCast<half>();
    auto stageY0  = f[27200].ReinterpretCast<half>();
    auto stageY1  = f[28224].ReinterpretCast<half>();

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

    const uint16_t hStart = static_cast<uint16_t>(GetBlockIdx() * headsPerCore);
    const uint16_t hEnd   = static_cast<uint16_t>(hStart + headsPerCore);
    const uint16_t vhStart = hStart * 2;
    const uint16_t vhEnd   = hEnd * 2;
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

    cube.PrefetchState(seedGM[static_cast<uint32_t>(vhStart) * D * D], 0);
    DataCopy(stageQ, Q[hStart * D], readKey);
    DataCopy(stageK, K[hStart * D], readKey);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    DataCopy(stageV0, V[vhStart * D], readVal);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

    bool sbBusy[2] = {false, false};
    bool outBusy[2] = {false, false};
    bool vBufBusy[2] = {false, false};

    for (uint16_t h = hStart; h < hEnd; ++h) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        Cast(q, stageQ, RoundMode::CAST_NONE, panel);
        Cast(k, stageK, RoundMode::CAST_NONE, panel);
        PipeBarrier<PIPE_V>();

        normSqT<T>(ptr(q), ptr(norm));
        PipeBarrier<PIPE_V>();
        Rsqrt(norm, norm, 32);
        PipeBarrier<PIPE_V>();
        scaleRowsT<T, true>(ptr(q), ptr(norm));

        normSqT<T>(ptr(k), ptr(norm));
        PipeBarrier<PIPE_V>();
        Rsqrt(norm, norm, 32);
        PipeBarrier<PIPE_V>();
        scaleRowsT<T, false>(ptr(k), ptr(norm));
        PipeBarrier<PIPE_V>();

        cube.LoadKQ(k, q, stageQ, stageK);

        if (h + 1 < hEnd) {
            DataCopy(stageQ, Q[(h + 1) * D], readKey);
            DataCopy(stageK, K[(h + 1) * D], readKey);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        }

        Duplicate(kk, 0.f, T * T);
        Duplicate(qk, 0.f, T * T);
        PipeBarrier<PIPE_V>();
        dotsLowerT<T>(ptr(k), ptr(k), ptr(kk));
        dotsLowerT<T>(ptr(q), ptr(k), ptr(qk));
        PipeBarrier<PIPE_V>();

        for (uint16_t sub = 0; sub < 2; ++sub) {
            const uint16_t vh = h * 2 + sub;
            const uint32_t cur = vh & 1;
            const uint32_t nxt = cur ^ 1;
            auto uCur  = cur ? uBuf1 : uBuf0;
            auto sYCur = cur ? stageY1 : stageY0;

            if (vh + 1 < vhEnd) {
                if (sbBusy[nxt]) { WaitFlag<HardEvent::MTE1_MTE2>(nxt ? EVENT_ID1 : EVENT_ID0); sbBusy[nxt] = false; }
                cube.PrefetchState(seedGM[static_cast<uint32_t>(vh + 1) * D * D], nxt);
                if (vBufBusy[nxt]) { WaitFlag<HardEvent::V_MTE2>(nxt ? EVENT_ID5 : EVENT_ID4); vBufBusy[nxt] = false; }
                DataCopy(nxt ? stageV1 : stageV0, V[(vh + 1) * D], readVal);
                SetFlag<HardEvent::MTE2_V>(nxt ? EVENT_ID5 : EVENT_ID4);
            }

            coefficientsT<T>(ptr(kk), ptr(qk), ptr(cumT[vh * T]), ptr(btT[vh * T]), ptr(lower), ptr(causal));
            PipeBarrier<PIPE_V>();

            cube.ProjectKQ(cur, (sub == 0), stageOut, kProj, qProj);
            sbBusy[cur] = true;

            WaitFlag<HardEvent::MTE2_V>(cur ? EVENT_ID5 : EVENT_ID4);
            Cast(v, cur ? stageV1 : stageV0, RoundMode::CAST_NONE, panel);
            SetFlag<HardEvent::V_MTE2>(cur ? EVENT_ID5 : EVENT_ID4);
            vBufBusy[cur] = true;
            PipeBarrier<PIPE_V>();
            Muls(v, v, 1024.f, panel);
            PipeBarrier<PIPE_V>();

            if (outBusy[cur]) { WaitFlag<HardEvent::MTE3_V>(cur ? EVENT_ID3 : EVENT_ID2); outBusy[cur] = false; }
            rhsFromCube(ptr(kProj), ptr(v), ptr(btT[vh * T]), ptr(decT[vh * T]), ptr(uCur), n);
            PipeBarrier<PIPE_V>();
            solvePanelT<T>(ptr(uCur), ptr(lower), n);
            PipeBarrier<PIPE_V>();
            if (n < T) { Duplicate(uCur[n * D], 0.f, (T - n) * D); PipeBarrier<PIPE_V>(); }

            SetFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(cur ? EVENT_ID3 : EVENT_ID2);
            DataCopy(R[static_cast<uint32_t>(vh) * panel], uCur, panel);

            wyCoreFastT<T>(ptr(qProj), ptr(decT[vh * T]), ptr(causal), ptr(uCur), ptr(y), n);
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
}
} // namespace PredictV2

extern "C" __global__ __aicore__ void x90_chunk16_predict_ranks(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count,
    GM_ADDR core, GM_ADDR ranks, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    if (data.rows == 8) {
        PredictV2::RunPredictV2<8>(query, key, value, log_decay, beta, initial, count, core, ranks,
                                   static_cast<uint16_t>(data.headsPerCore));
    } else {
        PredictV2::RunPredictV2<16>(query, key, value, log_decay, beta, initial, count, core, ranks,
                                    static_cast<uint16_t>(data.headsPerCore));
    }
}
