#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHeads = 16;
constexpr uint32_t kTile = 16;
constexpr uint32_t kHeadWords = kTile * kTile * kTile;
constexpr uint32_t kVectorWords = 128;

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// The same 16-by-16 block gather is used to unpack KV in the qualified attention kernel.
__simd_vf__ inline void Exchange(__ubuf__ uint16_t *dst, __ubuf__ uint16_t *src,
                                __ubuf__ uint16_t *offsets)
{
    Reg::RegTensor<uint16_t> index, laneValues;
    auto mask = Reg::CreateMask<uint16_t>();
    Reg::LoadAlign(index, offsets);
    for (uint16_t row = 0; row < kTile; ++row) {
        for (uint16_t half = 0; half < 2; ++half) {
            Reg::Gather(laneValues, src + (half * kVectorWords + row) * kTile, index, mask);
            Reg::StoreAlign(dst + row * kTile * kTile + half * kVectorWords, laneValues, mask);
        }
    }
}
}

extern "C" __global__ __aicore__ void x90_verify_tile_layout16(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    GlobalTensor<uint16_t> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(input), kHeads * kHeadWords);
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(output), kHeads * kHeadWords);

    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (2 * kHeadWords + kVectorWords) * sizeof(uint16_t));
    auto src = storage.Get<uint16_t>();
    auto dst = src[kHeadWords];
    auto offsets = src[2 * kHeadWords];
    for (uint32_t i = 0; i < kVectorWords; ++i) {
        offsets.SetValue(i, i / kTile * kTile * kTile + i % kTile);
    }
    Fence<HardEvent::S_V>();
    for (uint32_t head = 0; head < kHeads; ++head) {
        const uint32_t base = head * kHeadWords;
        DataCopy(src, source[base], kHeadWords);
        Fence<HardEvent::MTE2_V>();
        Exchange((__ubuf__ uint16_t *)dst.GetPhyAddr(), (__ubuf__ uint16_t *)src.GetPhyAddr(),
                 (__ubuf__ uint16_t *)offsets.GetPhyAddr());
        Fence<HardEvent::V_MTE3>();
        DataCopy(destination[base], dst, kHeadWords);
        Fence<HardEvent::MTE3_MTE2>();
    }
}
