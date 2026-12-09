#include "kernel_operator.h"
using namespace AscendC;

// 8-core disjoint-page double-buffered [64, 32, 32, 16] paged KV commit.
// Each core owns 8 pages ([blkId*8 .. blkId*8 + 7]), copies its 256 KB slice,
// and patches only rows whose page belongs to this core -> zero cross-core races!
extern "C" __global__ __aicore__ void x90_verify_paged_commit16(
    GM_ADDR prior, GM_ADDR updates, GM_ADDR start, GM_ADDR count, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    (void)tiling;
    const uint32_t blkId = GetBlockIdx();
    const uint32_t blkNum = GetBlockNum();
    const uint32_t pagesPerCore = 64 / blkNum;
    const uint32_t pageBeg = blkId * pagesPerCore;
    const uint32_t pageEnd = pageBeg + pagesPerCore;

    GlobalTensor<half> src, x, y;
    GlobalTensor<int32_t> pos, len;
    src.SetGlobalBuffer((__gm__ half*)prior);
    x.SetGlobalBuffer((__gm__ half*)updates);
    y.SetGlobalBuffer((__gm__ half*)output);
    pos.SetGlobalBuffer((__gm__ int32_t*)start, 1);
    len.SetGlobalBuffer((__gm__ int32_t*)count, 1);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // 2 x 16384 halfs = 2 x 32 KB (1 full page per buffer!)
    pipe.InitBuffer(buf, 2 * 16384 * sizeof(half));
    auto t0 = buf.Get<half>();
    auto t1 = t0[16384];

    if (prior != output) {
        // Double-buffered page copy for [pageBeg, pageEnd)
        DataCopy(t0, src[pageBeg * 16384], 16384);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        for (uint32_t pg = pageBeg; pg < pageEnd; ++pg) {
            const uint32_t cur = (pg - pageBeg) & 1;
            const uint32_t nxt = cur ^ 1;
            if (pg + 1 < pageEnd) {
                if (pg > pageBeg) {
                    WaitFlag<HardEvent::MTE3_MTE2>(nxt ? EVENT_ID1 : EVENT_ID0);
                }
                DataCopy(nxt ? t1 : t0, src[(pg + 1) * 16384], 16384);
                SetFlag<HardEvent::MTE2_MTE3>(nxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_MTE3>(cur ? EVENT_ID1 : EVENT_ID0);
            DataCopy(y[pg * 16384], cur ? t1 : t0, 16384);
            SetFlag<HardEvent::MTE3_MTE2>(cur ? EVENT_ID1 : EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (pagesPerCore >= 2) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }

    int32_t p = pos.GetValue(0), n = len.GetValue(0);
    if (n < 0 || n > 16 || p < 0 || p > 2048 - n) return;
    for (int32_t row = 0; row < n; ++row) {
        uint32_t token = static_cast<uint32_t>(p + row);
        uint32_t page = token >> 5;
        if (page < pageBeg || page >= pageEnd) continue;
        uint32_t slot = token & 31u;
        DataCopy(t0, x[row * 512], 512);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(y[page * 16384 + slot * 16], t0, DataCopyParams{32, 1, 0, 31});
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
