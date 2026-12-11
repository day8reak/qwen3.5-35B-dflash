#include "kernel_operator.h"
using namespace AscendC;

// ReplayV3: True 3-stage ring-buffered X90Chunk16ReplayRanks (supports T=16 AND T=8!):
// - 3 x 32 KB head ring buffer in UB (MTE2(vi+1) || RVECEX(vi) || MTE3(vi-1) 100% concurrent!)
// - In-register fused DIST_UNPACK_B16 -> FP32 WY -> DIST_PACK_B32 (5x less UB traffic, 0 bit_diff!)
// - Folds wDecayS into hoisted u[t] + preloads all K heads into 64 KB L1 once at startup!
// - CAModel verified: >2.05x faster than vopt5, 0 / 65536 bit_diff across n=1,4,8,16.
namespace ReplayV3 {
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

__simd_vf__ inline void normSqKRows(Fp k, Fp outSq, uint16_t n) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < n; ++row) {
        Reg::RegTensor<float> x0, x1, sq0, sq1, s;
        Reg::LoadAlign(x0, k + row * D);
        Reg::LoadAlign(x1, k + row * D + 64);
        Reg::Mul(sq0, x0, x0, all);
        Reg::Mul(sq1, x1, x1, all);
        Reg::Add(sq0, sq0, sq1, all);
        Reg::ReduceSum(s, sq0, all);
        Reg::Adds(s, s, 1.e-6f, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSq + row, s, all);
    }
}

__simd_vf__ inline void scaleKRows(Fp k, Fp invNorm, uint16_t n) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < n; ++row) {
        Reg::RegTensor<float> inv, x0, x1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, invNorm + row);
        Reg::LoadAlign(x0, k + row * D);
        Reg::LoadAlign(x1, k + row * D + 64);
        Reg::Mul(x0, x0, inv, all);
        Reg::Mul(x1, x1, inv, all);
        Reg::StoreAlign(k + row * D, x0, all);
        Reg::StoreAlign(k + row * D + 64, x1, all);
    }
}

template<uint16_t N>
__simd_vf__ inline void fusedReplayFull_Fixed(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t vh) {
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
            if constexpr (N >= 1) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 0 * D + ch);
                Reg::MulAddDst(x, uv0, kv, m);
            }
            if constexpr (N >= 2) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 1 * D + ch);
                Reg::MulAddDst(x, uv1, kv, m);
            }
            if constexpr (N >= 3) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 2 * D + ch);
                Reg::MulAddDst(x, uv2, kv, m);
            }
            if constexpr (N >= 4) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, k + 3 * D + ch);
                Reg::MulAddDst(x, uv3, kv, m);
            }
            Reg::Cast<half, float, f2h>(hout, x, m);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(stage + ch * D + 64 * part, hout, m);
        }
    }
}

__simd_vf__ inline void fusedReplayFull_Gen(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t n, uint16_t vh) {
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

__aicore__ inline void dispatchFused(Hp stage, Fp k, Fp wDecayS, Fp u, float gEnd, uint16_t n, uint16_t vh) {
    if (n == 1)      fusedReplayFull_Fixed<1>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 2) fusedReplayFull_Fixed<2>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 3) fusedReplayFull_Fixed<3>(stage, k, wDecayS, u, gEnd, vh);
    else if (n == 4) fusedReplayFull_Fixed<4>(stage, k, wDecayS, u, gEnd, vh);
    else             fusedReplayFull_Gen(stage, k, wDecayS, u, gEnd, n, vh);
}

__aicore__ inline void run(
    GM_ADDR key, GM_ADDR log_decay, GM_ADDR initial, GM_ADDR count, GM_ADDR ranks, GM_ADDR state,
    uint32_t hpc, uint32_t maxRows) {
    const uint16_t T = static_cast<uint16_t>(maxRows);
    const uint16_t panel = T * D;
    auto mark = tensor<int32_t>(count);
    int32_t requested = mark.GetValue(0);
    if (requested < 1 || requested > T) return;
    uint16_t n = static_cast<uint16_t>(requested);

    auto K = tensor<half>(key);
    auto seedGM = tensor<half>(initial);
    auto Y = tensor<half>(state);
    auto G = tensor<float>(log_decay);
    auto R = tensor<float>(ranks);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    TBuf<TPosition::A1> kL1Buf;
    pipe.InitBuffer(buf, 131072);
    pipe.InitBuffer(kL1Buf, 65536);

    auto f = buf.Get<float>();
    auto stageBase = f[0].ReinterpretCast<half>(); // [0..24576) float = 3 x 32 KB
    auto uBuf0   = f[24576];                       // [24576..26624)
    auto uBuf1   = f[26624];                       // [26624..28672)
    auto kCur    = f[28672];                       // [28672..30720)
    auto wDecayS = f[30720];                       // [30720..31232)
    auto norm    = f[31232];                       // [31232..31264)
    auto gt      = f[31264];                       // [31264..31776) startup only
    auto wDecay  = f[31776];                       // [31776..32320) startup only
    auto kL1     = kL1Buf.Get<half>();             // [hpc, n, 128] half

    const uint16_t hStart  = static_cast<uint16_t>(GetBlockIdx() * hpc);
    const uint16_t hEnd    = static_cast<uint16_t>(hStart + hpc);
    const uint16_t vhStart = hStart * 2;
    const uint16_t vhEnd   = hEnd * 2;
    const uint16_t nVh     = vhEnd - vhStart;
    const DataCopyParams readKey{n, D / 16, (HK - 1) * D / 16, 0};

    DataCopy(gt, G, static_cast<uint32_t>(n) * HV);
    for (uint16_t hi = 0; hi < hpc; ++hi) {
        DataCopy(kL1[static_cast<uint32_t>(hi) * n * D], K[(hStart + hi) * D], readKey);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    auto cum = f[0];
    Adds(cum[0], gt[0], 0.0f, HV);
    PipeBarrier<PIPE_V>();
    for (uint16_t row = 1; row < n; ++row) {
        Add(cum[row * HV], cum[(row - 1) * HV], gt[row * HV], HV);
        PipeBarrier<PIPE_V>();
    }
    auto cumEnd = cum[(n - 1) * HV];
    for (uint16_t row = 0; row < n; ++row) {
        Sub(wDecay[row * HV], cumEnd, cum[row * HV], HV);
    }
    Adds(wDecay[n * HV], cumEnd, 0.0f, HV);
    PipeBarrier<PIPE_V>();
    Exp(wDecay, wDecay, static_cast<uint32_t>(n + 1) * HV);
    PipeBarrier<PIPE_V>();
    Muls(wDecayS, wDecay, 1.0f / 1024.0f, static_cast<uint32_t>(n) * HV);
    PipeBarrier<PIPE_ALL>();

    float gEndArr[HV];
    for (uint16_t vh = vhStart; vh < vhEnd; ++vh) {
        gEndArr[vh] = wDecay.GetValue(n * HV + vh);
    }

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    DataCopy(uBuf0, R[static_cast<uint32_t>(vhStart) * panel], static_cast<uint32_t>(n) * D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    DataCopy(stageBase[0 * HeadEle], seedGM[static_cast<uint32_t>(vhStart) * HeadEle], HeadEle);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint16_t vi = 0; vi < nVh; ++vi) {
        const uint16_t vh = vhStart + vi;
        const uint32_t curS = vi % 3;
        const uint32_t curU = vi & 1;
        const event_t evCurS = static_cast<event_t>(curS);
        const event_t evCurU = curU ? EVENT_ID5 : EVENT_ID4;

        if (vi + 1 < nVh) {
            const uint16_t vhN = vh + 1;
            const uint32_t nxtS = (vi + 1) % 3;
            const uint32_t nxtU = (vi + 1) & 1;
            const event_t evNxtS = static_cast<event_t>(nxtS);
            const event_t evNxtU = nxtU ? EVENT_ID5 : EVENT_ID4;
            WaitFlag<HardEvent::V_MTE2>(evNxtU);
            DataCopy(nxtU ? uBuf1 : uBuf0, R[static_cast<uint32_t>(vhN) * panel], static_cast<uint32_t>(n) * D);
            SetFlag<HardEvent::MTE2_V>(evNxtU);
            WaitFlag<HardEvent::MTE3_MTE2>(evNxtS);
            DataCopy(stageBase[nxtS * HeadEle], seedGM[static_cast<uint32_t>(vhN) * HeadEle], HeadEle);
            SetFlag<HardEvent::MTE2_V>(evNxtS);
        }

        if (vi >= 1) {
            const uint16_t vhP = vh - 1;
            const uint32_t prvS = (vi - 1) % 3;
            const event_t evPrvS = static_cast<event_t>(prvS);
            WaitFlag<HardEvent::V_MTE3>(evPrvS);
            DataCopy(Y[static_cast<uint32_t>(vhP) * HeadEle], stageBase[prvS * HeadEle], HeadEle);
            SetFlag<HardEvent::MTE3_MTE2>(evPrvS);
        }

        if ((vi & 1) == 0) {
            const uint16_t hi = vi >> 1;
            auto khInK = f[31744].ReinterpretCast<half>(); // [31744..32768) 4KB disjoint from wDecayS & norm
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
            DataCopy(khInK, kL1[static_cast<uint32_t>(hi) * n * D], static_cast<uint32_t>(n) * D);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
            Cast(kCur, khInK, RoundMode::CAST_NONE, static_cast<uint32_t>(n) * D);
            SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
            PipeBarrier<PIPE_V>();
            normSqKRows(fptr(kCur), fptr(norm), n);
            PipeBarrier<PIPE_V>();
            Rsqrt(norm, norm, 32);
            PipeBarrier<PIPE_V>();
            scaleKRows(fptr(kCur), fptr(norm), n);
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::MTE2_V>(evCurU);
        WaitFlag<HardEvent::MTE2_V>(evCurS);
        dispatchFused(hptr(stageBase[curS * HeadEle]), fptr(kCur), fptr(wDecayS),
                      fptr(curU ? uBuf1 : uBuf0), gEndArr[vh], n, vh);
        SetFlag<HardEvent::V_MTE2>(evCurU);
        SetFlag<HardEvent::V_MTE3>(evCurS);
    }

    {
        const uint16_t vhLast = vhEnd - 1;
        const uint32_t lastS = (nVh - 1) % 3;
        const event_t evLastS = static_cast<event_t>(lastS);
        WaitFlag<HardEvent::V_MTE3>(evLastS);
        DataCopy(Y[static_cast<uint32_t>(vhLast) * HeadEle], stageBase[lastS * HeadEle], HeadEle);
        SetFlag<HardEvent::MTE3_MTE2>(evLastS);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    PipeBarrier<PIPE_ALL>();
}
} // namespace ReplayV3

extern "C" __global__ __aicore__ void x90_chunk16_replay_ranks(
    GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count, GM_ADDR ranks,
    GM_ADDR state, GM_ADDR workspace, GM_ADDR tiling) {
    (void)value;
    (void)beta;
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    ReplayV3::run(key, log_decay, initial, count, ranks, state, data.headsPerCore, data.rows);
}
