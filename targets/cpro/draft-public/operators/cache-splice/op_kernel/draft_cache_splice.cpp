#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr unsigned kHeads = 8, kCapacity = 192, kBlock = 16, kDim = 128;

__aicore__ inline int scalar(GM_ADDR address) {
    GlobalTensor<int32_t> value;
    value.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address), 1);
    return value.GetValue(0);
}
__aicore__ inline void copy_rows(LocalTensor<half> out, GlobalTensor<half> src,
                                  unsigned dst_row, unsigned src_row, unsigned count) {
    if (count) DataCopy(out[dst_row * kDim], src[src_row * kDim], count * kDim);
}
}
extern "C" __global__ __aicore__ void draft_cache_splice(
        GM_ADDR previous, GM_ADDR rows, GM_ADDR start, GM_ADDR valid, GM_ADDR present,
        GM_ADDR attention, GM_ADDR workspace, GM_ADDR tiling) {
    const unsigned h = GetBlockIdx();
    if (h >= kHeads) return;
    const int s = scalar(start), v = scalar(valid);
    // The runtime ABI allows 0..192 committed rows and up to 16 new rows.
    const unsigned first = s < 0 ? 0U : (s > int(kCapacity) ? kCapacity : unsigned(s));
    const unsigned requested = v < 0 ? 0U : (v > int(kBlock) ? kBlock : unsigned(v));
    const unsigned replaced = requested < kCapacity - first ? requested : kCapacity - first;
    GlobalTensor<half> prior, input, state, joined;
    prior.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(previous) + h * kCapacity * kDim, kCapacity * kDim);
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rows) + h * (2 * kBlock) * kDim, 2 * kBlock * kDim);
    state.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(present) + h * kCapacity * kDim, kCapacity * kDim);
    joined.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attention) + h * (kCapacity + kBlock) * kDim, (kCapacity + kBlock) * kDim);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, (kCapacity + kBlock) * kDim * sizeof(half));
    auto tile = buf.Get<half>();
    copy_rows(tile, prior, 0, 0, first);
    copy_rows(tile, input, first, 0, replaced);
    copy_rows(tile, prior, first + replaced, first + replaced, kCapacity - first - replaced);
    copy_rows(tile, input, kCapacity, kBlock, kBlock);
    SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopy(state, tile, kCapacity * kDim);
    DataCopy(joined, tile, (kCapacity + kBlock) * kDim);
    PipeBarrier<PIPE_ALL>();
}
