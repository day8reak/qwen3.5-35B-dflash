#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 16;
constexpr uint32_t kChannels = 8192;
constexpr uint32_t kHistory = 4;
constexpr uint32_t kTile = 128;
constexpr uint32_t kArenaBytes = 32768;

// Derived from X90PrefillConvState. The position within a tile changes
// neither the four products nor their FP32 addition order.
__simd_vf__ inline void FourTaps(__ubuf__ float* joined, __ubuf__ float* weights, __ubuf__ half* result)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait pack = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t col = 0; col < kTile; col += 64) {
        Reg::RegTensor<float> filter[4];
        for (uint16_t tap = 0; tap < 4; ++tap) {
            Reg::DataCopy(filter[tap], weights + tap * kTile + col);
        }
        for (uint16_t row = 0; row < kRows; ++row) {
            Reg::RegTensor<float> acc, sample, term;
            Reg::Duplicate(acc, 0.0f, mask);
            #pragma unroll
            for (uint16_t tap = 0; tap < 4; ++tap) {
                Reg::DataCopy(sample, joined + (row + 1 + tap) * kTile + col);
                Reg::Mul(term, sample, filter[tap], mask);
                Reg::Add(acc, acc, term, mask);
            }
            Reg::RegTensor<half> packed;
            Reg::Cast<half, float, pack>(packed, acc, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(result + row * kTile + col, packed, mask);
        }
    }
}
}

extern "C" __global__ __aicore__ void x90_verify_conv16(
    GM_ADDR projected, GM_ADDR prior, GM_ADDR filter, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    constexpr uint32_t historyWords = kHistory * kTile;
    constexpr uint32_t blockWords = kRows * kTile;
    constexpr uint32_t joinedWords = historyWords + blockWords;
    constexpr uint32_t usedBytes = (joinedWords + historyWords + blockWords) * sizeof(half) +
        (3 * historyWords + joinedWords) * sizeof(float) + historyWords * sizeof(uint32_t);
    static_assert(usedBytes <= kArenaBytes);

    GlobalTensor<half> x, seed, weight, y;
    x.SetGlobalBuffer((__gm__ half*)projected, kRows * kChannels);
    seed.SetGlobalBuffer((__gm__ half*)prior, kChannels * kHistory);
    weight.SetGlobalBuffer((__gm__ half*)filter, kChannels * kHistory);
    y.SetGlobalBuffer((__gm__ half*)output, kRows * kChannels);

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, kArenaBytes);
    auto input = arena.Get<half>();
    auto filterHalf = input[joinedWords];
    auto outputHalf = filterHalf[historyWords];
    auto seedFloat = outputHalf[blockWords].ReinterpretCast<float>();
    auto filterFloat = seedFloat[historyWords];
    auto byTap = filterFloat[historyWords];
    auto joined = byTap[historyWords];
    auto transpose = joined[joinedWords].ReinterpretCast<uint32_t>();

    for (uint32_t channel = 0; channel < kTile; ++channel) {
        for (uint32_t tap = 0; tap < kHistory; ++tap) {
            transpose.SetValue(tap * kTile + channel, sizeof(float) * (channel * kHistory + tap));
        }
    }
    PipeBarrier<PIPE_ALL>();
    const DataCopyParams readRows{kRows, kTile / 16, (kChannels - kTile) / 16, 0};
    const DataCopyParams writeRows{kRows, kTile / 16, 0, (kChannels - kTile) / 16};

    for (uint32_t ch = 0; ch < kChannels; ch += kTile) {
        DataCopy(input, seed[ch * kHistory], historyWords);
        DataCopy(input[historyWords], x[ch], readRows);
        DataCopy(filterHalf, weight[ch * kHistory], historyWords);
        PipeBarrier<PIPE_ALL>();

        Cast(seedFloat, input, RoundMode::CAST_NONE, historyWords);
        Cast(filterFloat, filterHalf, RoundMode::CAST_NONE, historyWords);
        Cast(joined[historyWords], input[historyWords], RoundMode::CAST_NONE, blockWords);
        PipeBarrier<PIPE_V>();
        Gather(joined, seedFloat, transpose, 0, historyWords);
        Gather(byTap, filterFloat, transpose, 0, historyWords);
        PipeBarrier<PIPE_V>();

        FourTaps((__ubuf__ float*)joined.GetPhyAddr(), (__ubuf__ float*)byTap.GetPhyAddr(),
                 (__ubuf__ half*)outputHalf.GetPhyAddr());
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[ch], outputHalf, writeRows);
        PipeBarrier<PIPE_ALL>();
    }
}
