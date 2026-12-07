#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHeadRows = 16 * 16;
constexpr uint32_t kWidth = 256;
constexpr uint32_t kTileRows = 64;
constexpr uint32_t kTileWords = kTileRows * kWidth;
constexpr uint32_t kBurstBlocks = kWidth * sizeof(half) / 32;
}

// Every projected head stores 256 query words immediately before 256 gate words.
extern "C" __global__ __aicore__ void x90_verify_query_gate16(
    GM_ADDR projected, GM_ADDR query, GM_ADDR gate, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    GlobalTensor<half> input, queryGm, gateGm;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(projected), 2 * kHeadRows * kWidth);
    queryGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), kHeadRows * kWidth);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), kHeadRows * kWidth);

    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 2 * kTileWords * sizeof(half));
    auto queryLocal = storage.Get<half>();
    auto gateLocal = queryLocal[kTileWords];
    const DataCopyParams extract{kTileRows, kBurstBlocks, kBurstBlocks, 0};
    for (uint32_t row = 0; row < kHeadRows; row += kTileRows) {
        const uint32_t dst = row * kWidth;
        DataCopy(queryLocal, input[2 * dst], extract);
        DataCopy(gateLocal, input[2 * dst + kWidth], extract);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(queryGm[dst], queryLocal, kTileWords);
        DataCopy(gateGm[dst], gateLocal, kTileWords);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
