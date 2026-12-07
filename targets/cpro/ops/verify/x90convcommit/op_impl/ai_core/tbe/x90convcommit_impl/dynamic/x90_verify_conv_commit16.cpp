#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 16;
constexpr uint32_t kChannels = 8192;
constexpr uint32_t kHistory = 4;
constexpr uint32_t kTileChannels = 256;
constexpr uint32_t kTileWords = kTileChannels * kHistory;
constexpr uint32_t kArenaBytes = kTileWords * (3 * sizeof(half) + sizeof(uint32_t));
}

extern "C" __global__ __aicore__ void x90_verify_conv_commit16(
    GM_ADDR projected, GM_ADDR prior, GM_ADDR accepted, GM_ADDR committed, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    GlobalTensor<int32_t> count;
    count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accepted), 1);
    const int32_t acceptedRows = count.GetValue(0);
    // Valid Verify results are in [0, 16]. Preserve the prior state on a bad count.
    const uint32_t prefix = acceptedRows >= 0 && acceptedRows <= static_cast<int32_t>(kRows) ?
        static_cast<uint32_t>(acceptedRows) : 0;
    const uint32_t newRows = prefix < kHistory ? prefix : kHistory;
    const uint32_t priorRows = kHistory - newRows;
    const uint32_t firstNew = prefix - newRows;

    GlobalTensor<half> x, history, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(projected), kRows * kChannels);
    history.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(prior), kChannels * kHistory);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(committed), kChannels * kHistory);

    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, kArenaBytes);
    auto tile = arena.Get<half>();
    auto result = tile[2 * kTileWords];
    auto offsets = tile[3 * kTileWords].ReinterpretCast<uint32_t>();
    for (uint32_t channel = 0; channel < kTileChannels; ++channel) {
        for (uint32_t slot = 0; slot < kHistory; ++slot) {
            const uint32_t word = slot < priorRows ? channel * kHistory + prefix + slot :
                kTileWords + (slot - priorRows) * kTileChannels + channel;
            offsets.SetValue(channel * kHistory + slot, word * sizeof(half));
        }
    }
    PipeBarrier<PIPE_ALL>();
    const DataCopyParams rowReads{static_cast<uint16_t>(newRows), kTileChannels / 16,
                                  (kChannels - kTileChannels) / 16, 0};
    for (uint32_t ch = 0; ch < kChannels; ch += kTileChannels) {
        if (priorRows != 0) {
            DataCopy(tile, history[ch * kHistory], kTileWords);
        }
        if (newRows != 0) {
            DataCopy(tile[kTileWords], x[firstNew * kChannels + ch], rowReads);
        }
        PipeBarrier<PIPE_ALL>();
        Gather(result, tile, offsets, 0, kTileWords);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[ch * kHistory], result, kTileWords);
        PipeBarrier<PIPE_ALL>();
    }
}
