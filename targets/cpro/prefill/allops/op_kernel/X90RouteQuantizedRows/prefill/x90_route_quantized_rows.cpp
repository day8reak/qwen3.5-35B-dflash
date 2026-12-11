#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kMaxTokens=256, kWidth=2048, kTopK=8, kExperts=256;
constexpr uint32_t kMaxExpanded=kMaxTokens*kTopK, kTile=24;
}
extern "C" __global__ __aicore__ void x90_route_quantized_rows(
    GM_ADDR codes, GM_ADDR scales, GM_ADDR expert_ids, GM_ADDR expanded, GM_ADDR mapping,
    GM_ADDR counts, GM_ADDR expanded_scales, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    const uint32_t tokens = cfg.tokens;
    const uint32_t expandedRows = tokens * kTopK;
    if (tokens == 0 || tokens > kMaxTokens) return;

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

    // UB layout (122 KiB <= 128 KiB, fits up to T=256):
    // ids(8K) + inverse(8K) + outScale(8K) + counts(1K) + scale(1K) + rowBase[2*24*2048](96K).
    TPipe pipe;
    TBuf<TPosition::VECCALC> metaBuf, rowBuf;
    pipe.InitBuffer(metaBuf, (3 * kMaxExpanded + kExperts + kMaxTokens) * 4);
    pipe.InitBuffer(rowBuf, 2 * kTile * kWidth);
    auto ids = metaBuf.Get<int32_t>();
    auto inverse = ids[kMaxExpanded];
    auto outScale = inverse[kMaxExpanded].ReinterpretCast<float>();
    auto countsOut = outScale[kMaxExpanded].ReinterpretCast<int32_t>();
    auto scaleIn = countsOut[kExperts].ReinterpretCast<float>();
    auto rowBase = rowBuf.Get<int8_t>();

    DataCopy(ids, idsGM, expandedRows);
    DataCopy(scaleIn, scalesGM, tokens);
    // Prefetch first tile immediately while computing histogram on scalar stack.
    const uint32_t firstCount = tokens < kTile ? tokens : kTile;
    DataCopy(rowBase[0], src[0], firstCount * kWidth);
    SetFlag<HardEvent::MTE2_S>(0);
    WaitFlag<HardEvent::MTE2_S>(0);

    uint32_t hist[kExperts];
    uint32_t cur[kExperts];
    float tokScale[kMaxTokens];
    for (uint32_t e = 0; e < kExperts; ++e) hist[e] = 0;
    for (uint32_t t = 0; t < tokens; ++t) tokScale[t] = scaleIn.GetValue(t);
    for (uint32_t i = 0; i < expandedRows; ++i) {
        const uint32_t e = static_cast<uint32_t>(ids.GetValue(i));
        if (e >= kExperts) return;
        ++hist[e];
    }
    uint32_t offset = 0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        cur[e] = offset;
        countsOut.SetValue(e, static_cast<int32_t>(hist[e]));
        offset += hist[e];
    }

    // Traversal in original token/slot order preserves stable per-expert row order.
    SetFlag<HardEvent::MTE2_MTE3>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint32_t tileIdx = 0;
    for (uint32_t start = 0; start < tokens; start += kTile, ++tileIdx) {
        const uint32_t slot = tileIdx & 1;
        const uint32_t count = (tokens - start < kTile) ? (tokens - start) : kTile;
        const uint32_t nextStart = start + kTile;
        if (nextStart < tokens) {
            const uint32_t nextSlot = (tileIdx + 1) & 1;
            const uint32_t nextCount = (tokens - nextStart < kTile) ? (tokens - nextStart) : kTile;
            WaitFlag<HardEvent::MTE3_MTE2>(nextSlot);
            DataCopy(rowBase[nextSlot * kTile * kWidth], src[nextStart * kWidth], nextCount * kWidth);
            SetFlag<HardEvent::MTE2_MTE3>(nextSlot);
        }
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        const uint32_t slotBase = slot * kTile * kWidth;
        for (uint32_t row = 0; row < count; ++row) {
            const uint32_t token = start + row;
            const float ts = tokScale[token];
            const uint32_t srcRowOff = slotBase + row * kWidth;
            for (uint32_t slotK = 0; slotK < kTopK; ++slotK) {
                const uint32_t i = token * kTopK + slotK;
                const uint32_t e = static_cast<uint32_t>(ids.GetValue(i));
                const uint32_t sorted = cur[e]++;
                inverse.SetValue(i, static_cast<int32_t>(sorted));
                outScale.SetValue(sorted, ts);
                DataCopy(dst[sorted * kWidth], rowBase[srcRowOff], kWidth);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(inverseGM, inverse, expandedRows);
    DataCopy(countsGM, countsOut, kExperts);
    DataCopy(expandedScalesGM, outScale, expandedRows);
    PipeBarrier<PIPE_ALL>();
}
