#include "kernel_operator.h"
using namespace AscendC;

// Fused X90VerifyConv16 + X90TargetSilu8192 + X90VerifyQkv16 (supports M=16 AND M=8!).
// Double-buffered over 64 channel tiles of kTile=128 channels -> eliminates 60 ops + 30 MB/round DDR!
namespace VerifyConvSiluQkv {

constexpr uint32_t kChannels = 8192;
constexpr uint32_t kHistory = 4;
constexpr uint32_t kTile = 128;

template<uint32_t kRows>
__simd_vf__ inline void FourTapsSilu(__ubuf__ float* joined, __ubuf__ float* weights, __ubuf__ half* result) {
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait pack = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    for (uint16_t col = 0; col < kTile; col += 64) {
        Reg::RegTensor<float> f0, f1, f2, f3;
        Reg::DataCopy(f0, weights + 0 * kTile + col);
        Reg::DataCopy(f1, weights + 1 * kTile + col);
        Reg::DataCopy(f2, weights + 2 * kTile + col);
        Reg::DataCopy(f3, weights + 3 * kTile + col);
        for (uint16_t row = 0; row < static_cast<uint16_t>(kRows); ++row) {
            Reg::RegTensor<float> acc, sample, term, x, denom, act;
            Reg::RegTensor<half> hConv, hOut;
            Reg::DataCopy(sample, joined + (row + 1) * kTile + col);
            Reg::Mul(acc, sample, f0, mask);
            Reg::DataCopy(sample, joined + (row + 2) * kTile + col);
            Reg::Mul(term, sample, f1, mask);
            Reg::Add(acc, acc, term, mask);
            Reg::DataCopy(sample, joined + (row + 3) * kTile + col);
            Reg::Mul(term, sample, f2, mask);
            Reg::Add(acc, acc, term, mask);
            Reg::DataCopy(sample, joined + (row + 4) * kTile + col);
            Reg::Mul(term, sample, f3, mask);
            Reg::Add(acc, acc, term, mask);
            // Match standalone X90VerifyConv16 FP16 rounding before SiLU bit-exact
            Reg::Cast<half, float, pack>(hConv, acc, mask);
            Reg::Cast<float, half, promote>(x, hConv, mask);
            Reg::Muls(denom, x, -1.0f, mask);
            Reg::Exp(denom, denom, mask);
            Reg::Adds(denom, denom, 1.0f, mask);
            Reg::Div(act, x, denom, mask);
            Reg::Cast<half, float, pack>(hOut, act, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(result + row * kTile + col, hOut, mask);
        }
    }
}

template<uint32_t kRows>
__aicore__ inline void Run(GM_ADDR projected, GM_ADDR prior, GM_ADDR filter,
                           GM_ADDR query, GM_ADDR key, GM_ADDR value) {
    constexpr uint32_t historyWords = kHistory * kTile;  // 512
    constexpr uint32_t blockWords = kRows * kTile;       // 2048 or 1024
    constexpr uint32_t joinedWords = historyWords + blockWords; // 2560 or 1536
    constexpr uint32_t inSlotWords = joinedWords + historyWords; // 3072 or 2048

    GlobalTensor<half> x, seed, weight, qOut, kOut, vOut;
    x.SetGlobalBuffer((__gm__ half*)projected, kRows * kChannels);
    seed.SetGlobalBuffer((__gm__ half*)prior, kChannels * kHistory);
    weight.SetGlobalBuffer((__gm__ half*)filter, kChannels * kHistory);
    qOut.SetGlobalBuffer((__gm__ half*)query, kRows * 2048);
    kOut.SetGlobalBuffer((__gm__ half*)key, kRows * 2048);
    vOut.SetGlobalBuffer((__gm__ half*)value, kRows * 4096);

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 64 * 1024);

    auto inBase  = arena.Get<half>();                             // 2 * inSlotWords half <= 12 KB
    auto outBase = inBase[2 * inSlotWords];                       // 2 * blockWords half  <= 8 KB
    auto seedF   = outBase[2 * blockWords].ReinterpretCast<float>(); // 512 float = 2 KB
    auto fltF    = seedF[historyWords];                           // 512 float = 2 KB
    auto byTap   = fltF[historyWords];                            // 512 float = 2 KB
    auto joined  = byTap[historyWords];                           // 2560 float = 10 KB
    auto xpose   = joined[joinedWords].ReinterpretCast<uint32_t>(); // 512 uint32 = 2 KB

    for (uint32_t channel = 0; channel < kTile; ++channel) {
        for (uint32_t tap = 0; tap < kHistory; ++tap) {
            xpose.SetValue(tap * kTile + channel, sizeof(float) * (channel * kHistory + tap));
        }
    }
    PipeBarrier<PIPE_ALL>();

    const DataCopyParams readRows{static_cast<uint16_t>(kRows), kTile / 16, (kChannels - kTile) / 16, 0};
    const DataCopyParams writeQK{static_cast<uint16_t>(kRows), kTile / 16, 0, (2048 - kTile) / 16};
    const DataCopyParams writeV{static_cast<uint16_t>(kRows), kTile / 16, 0, (4096 - kTile) / 16};

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    // Prefetch tile 0
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(inBase[0], seed[0], historyWords);
    DataCopy(inBase[historyWords], x[0], readRows);
    DataCopy(inBase[joinedWords], weight[0], historyWords);
    SetFlag<HardEvent::MTE2_V>(0);

    constexpr uint32_t numTiles = kChannels / kTile; // 64
    for (uint32_t t = 0; t < numTiles; ++t) {
        const uint32_t slot = t & 1;
        const uint32_t ch = t * kTile;
        if (t + 1 < numTiles) {
            const uint32_t nxt = (t + 1) & 1;
            const uint32_t nCh = (t + 1) * kTile;
            WaitFlag<HardEvent::V_MTE2>(nxt);
            DataCopy(inBase[nxt * inSlotWords], seed[nCh * kHistory], historyWords);
            DataCopy(inBase[nxt * inSlotWords + historyWords], x[nCh], readRows);
            DataCopy(inBase[nxt * inSlotWords + joinedWords], weight[nCh * kHistory], historyWords);
            SetFlag<HardEvent::MTE2_V>(nxt);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        auto inCur  = inBase[slot * inSlotWords];
        auto fltCur = inCur[joinedWords];
        auto outCur = outBase[slot * blockWords];

        Cast(seedF, inCur, RoundMode::CAST_NONE, historyWords);
        Cast(fltF, fltCur, RoundMode::CAST_NONE, historyWords);
        Cast(joined[historyWords], inCur[historyWords], RoundMode::CAST_NONE, blockWords);
        PipeBarrier<PIPE_V>();
        Gather(joined, seedF, xpose, 0, historyWords);
        Gather(byTap, fltF, xpose, 0, historyWords);
        PipeBarrier<PIPE_V>();

        FourTapsSilu<kRows>((__ubuf__ float*)joined.GetPhyAddr(), (__ubuf__ float*)byTap.GetPhyAddr(),
                            (__ubuf__ half*)outCur.GetPhyAddr());

        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        if (ch < 2048) {
            DataCopy(qOut[ch], outCur, writeQK);
        } else if (ch < 4096) {
            DataCopy(kOut[ch - 2048], outCur, writeQK);
        } else {
            DataCopy(vOut[ch - 4096], outCur, writeV);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}
} // namespace VerifyConvSiluQkv

extern "C" __global__ __aicore__ void x90_verify_conv_silu_qkv(
    GM_ADDR projected, GM_ADDR prior, GM_ADDR filter,
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        VerifyConvSiluQkv::Run<8>(projected, prior, filter, query, key, value);
    } else {
        VerifyConvSiluQkv::Run<16>(projected, prior, filter, query, key, value);
    }
}
