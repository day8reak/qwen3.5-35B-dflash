#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kTokens=64, kWidth=2048, kTopK=8, kExperts=256;
constexpr uint32_t kExpanded=kTokens*kTopK, kTile=24;
}
extern "C" __global__ __aicore__ void x90_route_quantized_rows(
    GM_ADDR codes, GM_ADDR scales, GM_ADDR expert_ids, GM_ADDR expanded, GM_ADDR mapping,
    GM_ADDR counts, GM_ADDR expanded_scales, GM_ADDR workspace, GM_ADDR tiling) {
    GlobalTensor<int8_t> src, dst;
    GlobalTensor<int32_t> idsGM, inverseGM, countsGM;
    GlobalTensor<float> scalesGM, expandedScalesGM;
    src.SetGlobalBuffer((__gm__ int8_t*)codes);
    dst.SetGlobalBuffer((__gm__ int8_t*)expanded);
    idsGM.SetGlobalBuffer((__gm__ int32_t*)expert_ids);
    inverseGM.SetGlobalBuffer((__gm__ int32_t*)mapping);
    countsGM.SetGlobalBuffer((__gm__ int32_t*)counts);
    scalesGM.SetGlobalBuffer((__gm__ float*)scales);
    expandedScalesGM.SetGlobalBuffer((__gm__ float*)expanded_scales);

    TPipe pipe;
    TBuf<TPosition::VECCALC> idsBuf, countsBuf, cursorBuf, inverseBuf, scaleBuf, outScaleBuf, rowBuf;
    pipe.InitBuffer(idsBuf,kExpanded*4);
    pipe.InitBuffer(countsBuf,kExperts*4);
    pipe.InitBuffer(cursorBuf,kExperts*4);
    pipe.InitBuffer(inverseBuf,kExpanded*4);
    pipe.InitBuffer(scaleBuf,kTokens*4);
    pipe.InitBuffer(outScaleBuf,kExpanded*4);
    // Double-buffer 24-row tiles (2 * 48 KiB = 96 KiB; total UB = 104 KiB <= 128 KiB).
    pipe.InitBuffer(rowBuf, 2 * kTile * kWidth);
    auto ids=idsBuf.Get<int32_t>();
    auto histogram=countsBuf.Get<int32_t>();
    auto cursor=cursorBuf.Get<int32_t>();
    auto inverse=inverseBuf.Get<int32_t>();
    auto scale=scaleBuf.Get<float>();
    auto outScale=outScaleBuf.Get<float>();
    auto rowBase=rowBuf.Get<int8_t>();
    LocalTensor<int8_t> rows[2] = {rowBase[0], rowBase[kTile * kWidth]};
    DataCopy(ids,idsGM,kExpanded);
    DataCopy(scale,scalesGM,kTokens);
    // Prefetch first 24-row tile immediately while computing histogram on scalar.
    DataCopy(rows[0], src[0], kTile * kWidth);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);
    for (uint32_t e=0;e<kExperts;++e) histogram.SetValue(e,0);
    for (uint32_t i=0;i<kExpanded;++i) {
        const uint32_t e=ids.GetValue(i);
        if (e>=kExperts) return;
        histogram.SetValue(e,histogram.GetValue(e)+1);
    }
    uint32_t offset=0;
    for (uint32_t e=0;e<kExperts;++e) {
        cursor.SetValue(e,offset);
        offset+=histogram.GetValue(e);
    }
    // Traversal in original token/slot order preserves stable per-expert row order.
    SetFlag<HardEvent::MTE2_MTE3>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint32_t tileIdx = 0;
    for (uint32_t start = 0; start < kTokens; start += kTile, ++tileIdx) {
        const uint32_t slot = tileIdx & 1;
        const uint32_t count = (kTokens - start < kTile) ? (kTokens - start) : kTile;
        const uint32_t nextStart = start + kTile;
        if (nextStart < kTokens) {
            const uint32_t nextSlot = (tileIdx + 1) & 1;
            const uint32_t nextCount = (kTokens - nextStart < kTile) ? (kTokens - nextStart) : kTile;
            WaitFlag<HardEvent::MTE3_MTE2>(nextSlot);
            DataCopy(rows[nextSlot], src[nextStart * kWidth], nextCount * kWidth);
            SetFlag<HardEvent::MTE2_MTE3>(nextSlot);
        }
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t token = start + row;
            const float tokenScale = scale.GetValue(token);
            for (uint32_t slotK = 0; slotK < kTopK; ++slotK) {
                const uint32_t i = token * kTopK + slotK;
                const uint32_t e = ids.GetValue(i);
                const uint32_t sorted = cursor.GetValue(e);
                cursor.SetValue(e, sorted + 1);
                inverse.SetValue(i, sorted);
                outScale.SetValue(sorted, tokenScale);
                DataCopy(dst[sorted * kWidth], rows[slot][row * kWidth], kWidth);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(inverseGM,inverse,kExpanded);
    DataCopy(countsGM,histogram,kExperts);
    DataCopy(expandedScalesGM,outScale,kExpanded);
    PipeBarrier<PIPE_ALL>();
}
