#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint16_t T = 16, D = 128, HK = 16, HV = 32, panel = T * D;
constexpr uint16_t HalfRows = 64, HalfEle = HalfRows * D; // 8192 elems = 16 KB FP16 / 32 KB FP32
using Fp = __ubuf__ float*;

template<typename TVal>
__aicore__ inline GlobalTensor<TVal> tensor(GM_ADDR addr) {
    GlobalTensor<TVal> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ TVal*>(addr));
    return t;
}
__aicore__ inline Fp ptr(LocalTensor<float> x) { return (Fp)x.GetPhyAddr(); }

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

__simd_vf__ inline void makeKScaledVh(Fp k, Fp wDecayScaled, Fp kScaled, uint16_t n, uint16_t vh) {
    auto all = Reg::CreateMask<float>();
    for (uint16_t row = 0; row < n; ++row) {
        Reg::RegTensor<float> sc, x0, x1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc, wDecayScaled + row * HV + vh);
        Reg::LoadAlign(x0, k + row * D);
        Reg::LoadAlign(x1, k + row * D + 64);
        Reg::Mul(x0, x0, sc, all);
        Reg::Mul(x1, x1, sc, all);
        Reg::StoreAlign(kScaled + row * D, x0, all);
        Reg::StoreAlign(kScaled + row * D + 64, x1, all);
    }
}

// Branchless single-pass WY state update for 64 rows [chBase..chBase+63]
template<uint16_t N>
__simd_vf__ inline void replayStateWY64_Fixed(Fp seed, Fp kScaled, Fp u, float gEnd, uint16_t chBase) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t part = 0; part < 2; ++part) {
        Reg::RegTensor<float> uv0, uv1, uv2, uv3;
        if constexpr (N >= 1) Reg::LoadAlign(uv0, u + 0 * D + 64 * part);
        if constexpr (N >= 2) Reg::LoadAlign(uv1, u + 1 * D + 64 * part);
        if constexpr (N >= 3) Reg::LoadAlign(uv2, u + 2 * D + 64 * part);
        if constexpr (N >= 4) Reg::LoadAlign(uv3, u + 3 * D + 64 * part);
        for (uint16_t ch = 0; ch < HalfRows; ++ch) {
            uint16_t cAbs = chBase + ch;
            Reg::RegTensor<float> x, kv;
            Reg::LoadAlign(x, seed + ch * D + 64 * part);
            Reg::Muls(x, x, gEnd, m);
            if constexpr (N >= 1) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 0 * D + cAbs);
                Reg::MulAddDst(x, uv0, kv, m);
            }
            if constexpr (N >= 2) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 1 * D + cAbs);
                Reg::MulAddDst(x, uv1, kv, m);
            }
            if constexpr (N >= 3) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 2 * D + cAbs);
                Reg::MulAddDst(x, uv2, kv, m);
            }
            if constexpr (N >= 4) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 3 * D + cAbs);
                Reg::MulAddDst(x, uv3, kv, m);
            }
            Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
        }
    }
}

// 4-row hoisted WY state update for n=5..16 (cuts UB loads of u by 64x vs un-hoisted loop, bit-exact FP32!)
__simd_vf__ inline void replayStateWY64_Gen(Fp seed, Fp kScaled, Fp u, float gEnd, uint16_t n, uint16_t chBase) {
    auto m = Reg::CreateMask<float>();
    for (uint16_t part = 0; part < 2; ++part) {
        // First 4 rows (t = 0..3): combine gEnd scaling with 4 hoisted u vectors!
        {
            Reg::RegTensor<float> uv0, uv1, uv2, uv3;
            Reg::LoadAlign(uv0, u + 0 * D + 64 * part);
            Reg::LoadAlign(uv1, u + 1 * D + 64 * part);
            Reg::LoadAlign(uv2, u + 2 * D + 64 * part);
            Reg::LoadAlign(uv3, u + 3 * D + 64 * part);
            for (uint16_t ch = 0; ch < HalfRows; ++ch) {
                uint16_t cAbs = chBase + ch;
                Reg::RegTensor<float> x, kv;
                Reg::LoadAlign(x, seed + ch * D + 64 * part);
                Reg::Muls(x, x, gEnd, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 0 * D + cAbs);
                Reg::MulAddDst(x, uv0, kv, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 1 * D + cAbs);
                Reg::MulAddDst(x, uv1, kv, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 2 * D + cAbs);
                Reg::MulAddDst(x, uv2, kv, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + 3 * D + cAbs);
                Reg::MulAddDst(x, uv3, kv, m);
                Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
            }
        }
        // Remaining rows (t = 4..n-1) in hoisted chunks of 4!
        for (uint16_t t0 = 4; t0 < n; t0 += 4) {
            uint16_t rem = n - t0;
            if (rem >= 4) {
                Reg::RegTensor<float> uv0, uv1, uv2, uv3;
                Reg::LoadAlign(uv0, u + (t0 + 0) * D + 64 * part);
                Reg::LoadAlign(uv1, u + (t0 + 1) * D + 64 * part);
                Reg::LoadAlign(uv2, u + (t0 + 2) * D + 64 * part);
                Reg::LoadAlign(uv3, u + (t0 + 3) * D + 64 * part);
                for (uint16_t ch = 0; ch < HalfRows; ++ch) {
                    uint16_t cAbs = chBase + ch;
                    Reg::RegTensor<float> x, kv;
                    Reg::LoadAlign(x, seed + ch * D + 64 * part);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 0) * D + cAbs);
                    Reg::MulAddDst(x, uv0, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 1) * D + cAbs);
                    Reg::MulAddDst(x, uv1, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 2) * D + cAbs);
                    Reg::MulAddDst(x, uv2, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 3) * D + cAbs);
                    Reg::MulAddDst(x, uv3, kv, m);
                    Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
                }
            } else if (rem == 3) {
                Reg::RegTensor<float> uv0, uv1, uv2;
                Reg::LoadAlign(uv0, u + (t0 + 0) * D + 64 * part);
                Reg::LoadAlign(uv1, u + (t0 + 1) * D + 64 * part);
                Reg::LoadAlign(uv2, u + (t0 + 2) * D + 64 * part);
                for (uint16_t ch = 0; ch < HalfRows; ++ch) {
                    uint16_t cAbs = chBase + ch;
                    Reg::RegTensor<float> x, kv;
                    Reg::LoadAlign(x, seed + ch * D + 64 * part);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 0) * D + cAbs);
                    Reg::MulAddDst(x, uv0, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 1) * D + cAbs);
                    Reg::MulAddDst(x, uv1, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 2) * D + cAbs);
                    Reg::MulAddDst(x, uv2, kv, m);
                    Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
                }
            } else if (rem == 2) {
                Reg::RegTensor<float> uv0, uv1;
                Reg::LoadAlign(uv0, u + (t0 + 0) * D + 64 * part);
                Reg::LoadAlign(uv1, u + (t0 + 1) * D + 64 * part);
                for (uint16_t ch = 0; ch < HalfRows; ++ch) {
                    uint16_t cAbs = chBase + ch;
                    Reg::RegTensor<float> x, kv;
                    Reg::LoadAlign(x, seed + ch * D + 64 * part);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 0) * D + cAbs);
                    Reg::MulAddDst(x, uv0, kv, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + (t0 + 1) * D + cAbs);
                    Reg::MulAddDst(x, uv1, kv, m);
                    Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
                }
            } else {
                Reg::RegTensor<float> uv0;
                Reg::LoadAlign(uv0, u + t0 * D + 64 * part);
                for (uint16_t ch = 0; ch < HalfRows; ++ch) {
                    uint16_t cAbs = chBase + ch;
                    Reg::RegTensor<float> x, kv;
                    Reg::LoadAlign(x, seed + ch * D + 64 * part);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(kv, kScaled + t0 * D + cAbs);
                    Reg::MulAddDst(x, uv0, kv, m);
                    Reg::StoreAlign(seed + ch * D + 64 * part, x, m);
                }
            }
        }
    }
}

__aicore__ inline void dispatchReplay64(Fp seed, Fp kScaled, Fp u, float gEnd, uint16_t n, uint16_t chBase) {
    if (n == 1)      replayStateWY64_Fixed<1>(seed, kScaled, u, gEnd, chBase);
    else if (n == 2) replayStateWY64_Fixed<2>(seed, kScaled, u, gEnd, chBase);
    else if (n == 3) replayStateWY64_Fixed<3>(seed, kScaled, u, gEnd, chBase);
    else if (n == 4) replayStateWY64_Fixed<4>(seed, kScaled, u, gEnd, chBase);
    else             replayStateWY64_Gen(seed, kScaled, u, gEnd, n, chBase);
}
} // namespace

extern "C" __global__ __aicore__ void x90_chunk16_replay_ranks(
    GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count,
    GM_ADDR ranks, GM_ADDR state, GM_ADDR workspace, GM_ADDR tiling) {
    (void)value; (void)beta; (void)workspace;
    GET_TILING_DATA(data, tiling);
    auto mark = tensor<int32_t>(count);
    int32_t requested = mark.GetValue(0);
    if (requested < 1 || requested > T) return;
    uint16_t n = static_cast<uint16_t>(requested);

    auto K = tensor<half>(key);
    auto seedGM = tensor<half>(initial);
    auto Y = tensor<half>(state);
    auto G = tensor<float>(log_decay);
    auto R = tensor<float>(ranks);

    // Total UB = 128 KB (32768 floats):
    //   [0..2048)       : kScaled (8 KB)
    //   [2048..4096)    : k       (8 KB)
    //   [4096..6144)    : u       (8 KB)
    //   [6144..6656)    : gt      (2 KB, 16x32)
    //   [6656..7232)    : wDecay  (17x32 = 544 floats, pad to 576)
    //   [7232..7744)    : wDecayS (16x32 = 512 floats, wDecay / 1024)
    //   [7744..7776)    : norm    (32 floats)
    //   [7808..11904)   : stage0  (8192 halfs = 16 KB)
    //   [11904..16000)  : stage1  (8192 halfs = 16 KB)
    //   [16000..24192)  : seed0   (8192 floats = 32 KB)
    //   [24192..32384)  : seed1   (8192 floats = 32 KB)
    //   Total = 32384 floats = 129,536 B <= 131,072 B
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 131072);
    auto f = buf.Get<float>();
    auto kScaled = f[0];
    auto k       = f[2048];
    auto u       = f[4096];
    auto gt      = f[6144];
    auto wDecay  = f[6656]; // [n+1, 32]
    auto wDecayS = f[7232]; // [n, 32]
    auto norm    = f[7744];
    auto stage0  = f[7808].ReinterpretCast<half>();
    auto stage1  = f[11904].ReinterpretCast<half>();
    auto seed0   = f[16000];
    auto seed1   = f[24192];

    // Precompute ALL 32 value heads' step decays and gEnd ONCE in Vector! (0 PipeBarrier inside 32-head loop!)
    DataCopy(gt, G, static_cast<uint32_t>(n) * HV);
    PipeBarrier<PIPE_ALL>();
    // Use seed0[0..544) as temp cumsum buffer before head loop
    auto cum = seed0;
    // cum[0] = gt[0]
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

    const DataCopyParams readKey{n, D / 16, (HK - 1) * D / 16, 0};
    bool active0 = false, active1 = false;
    bool uBusy = false;

    const uint16_t hStart = static_cast<uint16_t>(GetBlockIdx() * data.headsPerCore);
    const uint16_t hEnd   = static_cast<uint16_t>(hStart + data.headsPerCore);

    for (uint16_t h = hStart; h < hEnd; ++h) {
        if (active0) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); active0 = false; }
        DataCopy(stage0, K[h * D], readKey);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Cast(k, stage0, RoundMode::CAST_NONE, static_cast<uint32_t>(n) * D);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        PipeBarrier<PIPE_V>();
        normSqKRows(ptr(k), ptr(norm), n);
        PipeBarrier<PIPE_V>();
        Rsqrt(norm, norm, 32);
        PipeBarrier<PIPE_V>();
        scaleKRows(ptr(k), ptr(norm), n);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);

        for (uint16_t vh = h * 2; vh < h * 2 + 2; ++vh) {
            float gEnd = wDecay.GetValue(n * HV + vh);
            makeKScaledVh(ptr(k), ptr(wDecayS), ptr(kScaled), n, vh);

            if (uBusy)   { WaitFlag<HardEvent::V_MTE2>(EVENT_ID2); uBusy = false; }
            if (active0) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); active0 = false; }
            DataCopy(u, R[static_cast<uint32_t>(vh) * panel], static_cast<uint32_t>(n) * D);
            DataCopy(stage0, seedGM[static_cast<uint32_t>(vh) * D * D], HalfEle);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (active1) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); active1 = false; }
            DataCopy(stage1, seedGM[static_cast<uint32_t>(vh) * D * D + HalfEle], HalfEle);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            // Half 0 (rows 0..63)
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(seed0, stage0, RoundMode::CAST_NONE, HalfEle);
            PipeBarrier<PIPE_V>();
            dispatchReplay64(ptr(seed0), ptr(kScaled), ptr(u), gEnd, n, 0);
            PipeBarrier<PIPE_V>();
            Cast(stage0, seed0, RoundMode::CAST_RINT, HalfEle);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(Y[static_cast<uint32_t>(vh) * D * D], stage0, HalfEle);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            active0 = true;

            // Half 1 (rows 64..127)
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(seed1, stage1, RoundMode::CAST_NONE, HalfEle);
            PipeBarrier<PIPE_V>();
            dispatchReplay64(ptr(seed1), ptr(kScaled), ptr(u), gEnd, n, HalfRows);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            uBusy = true;
            PipeBarrier<PIPE_V>();
            Cast(stage1, seed1, RoundMode::CAST_RINT, HalfEle);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(Y[static_cast<uint32_t>(vh) * D * D + HalfEle], stage1, HalfEle);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            active1 = true;
        }
    }

    if (uBusy)   WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    if (active0) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if (active1) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}
