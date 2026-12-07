#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kRows = 16;
constexpr uint32_t kTile = 4;
constexpr uint32_t kKey = 2048;
constexpr uint32_t kValue = 4096;
constexpr uint32_t kWidth = kKey * 2 + kValue;
constexpr uint32_t kWordsPerBlock = 32 / sizeof(half);
}

// Each post-convolution token stores Q, K and V as adjacent contiguous panels.
extern "C" __global__ __aicore__ void x90_verify_qkv16(
    GM_ADDR projected, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    GlobalTensor<half> input, qOut, kOut, vOut;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(projected), kRows * kWidth);
    qOut.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), kRows * kKey);
    kOut.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(key), kRows * kKey);
    vOut.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(value), kRows * kValue);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, kTile * kWidth * sizeof(half));
    auto q = buffer.Get<half>();
    auto k = q[kTile * kKey];
    auto v = q[2 * kTile * kKey];
    const DataCopyParams keyPanel{kTile, kKey / kWordsPerBlock, (kWidth - kKey) / kWordsPerBlock, 0};
    const DataCopyParams valuePanel{kTile, kValue / kWordsPerBlock, (kWidth - kValue) / kWordsPerBlock, 0};
    for (uint32_t row = 0; row < kRows; row += kTile) {
        DataCopy(q, input[row * kWidth], keyPanel);
        DataCopy(k, input[row * kWidth + kKey], keyPanel);
        DataCopy(v, input[row * kWidth + 2 * kKey], valuePanel);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(qOut[row * kKey], q, kTile * kKey);
        DataCopy(kOut[row * kKey], k, kTile * kKey);
        DataCopy(vOut[row * kValue], v, kTile * kValue);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
