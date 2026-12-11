#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t CAP = 2048;
constexpr uint32_t HEADS = 8;
constexpr uint32_t D = 128;
constexpr uint32_t ROW_ELEMS = HEADS * D; // 1024
constexpr uint32_t CHUNK_ROWS = 30;

__aicore__ inline void copyFull(GlobalTensor<half>& src, GlobalTensor<half>& dst,
                                LocalTensor<half>& t0, LocalTensor<half>& t1) {
    uint32_t idx = 0;
    for (uint32_t r = 0; r < CAP; r += CHUNK_ROWS, ++idx) {
        const uint32_t cur = idx & 1;
        const uint32_t n = (CAP - r < CHUNK_ROWS) ? (CAP - r) : CHUNK_ROWS;
        auto slot = cur ? t1 : t0;
        const event_t ev = cur ? EVENT_ID1 : EVENT_ID0;
        if (idx >= 2) WaitFlag<HardEvent::MTE3_MTE2>(ev);
        DataCopy(slot, src[static_cast<uint64_t>(r) * ROW_ELEMS], n * ROW_ELEMS);
        SetFlag<HardEvent::MTE2_MTE3>(ev);
        WaitFlag<HardEvent::MTE2_MTE3>(ev);
        DataCopy(dst[static_cast<uint64_t>(r) * ROW_ELEMS], slot, n * ROW_ELEMS);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
    }
    if (idx >= 1) WaitFlag<HardEvent::MTE3_MTE2>(((idx - 1) & 1) ? EVENT_ID1 : EVENT_ID0);
    if (idx >= 2) WaitFlag<HardEvent::MTE3_MTE2>(((idx - 2) & 1) ? EVENT_ID1 : EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}
} // namespace

// V2: Stores KV cache in head-major contiguous layout [8, CAP=2048, 128] (exact same 4 MiB buffer!).
// Enables X90DraftIncAttention V2 to load each [64, 128] tile via single contiguous 16 KB GM->L1 Nd2Nz bursts!
extern "C" __global__ __aicore__ void x90_draft_cache_write(
    GM_ADDR k_in, GM_ADDR v_in, GM_ADDR k_new, GM_ADDR v_new,
    GM_ADDR start_gm, GM_ADDR valid_gm, GM_ADDR k_out, GM_ADDR v_out,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace; (void)tiling;
    GlobalTensor<half> Ki, Vi, Kn, Vn, Ko, Vo;
    Ki.SetGlobalBuffer((__gm__ half*)k_in);
    Vi.SetGlobalBuffer((__gm__ half*)v_in);
    Kn.SetGlobalBuffer((__gm__ half*)k_new);
    Vn.SetGlobalBuffer((__gm__ half*)v_new);
    Ko.SetGlobalBuffer((__gm__ half*)k_out);
    Vo.SetGlobalBuffer((__gm__ half*)v_out);
    GlobalTensor<int32_t> Sg, Vg;
    Sg.SetGlobalBuffer((__gm__ int32_t*)start_gm);
    Vg.SetGlobalBuffer((__gm__ int32_t*)valid_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, (2 * CHUNK_ROWS * ROW_ELEMS) * sizeof(half) + 256);
    auto t0 = buf.Get<half>();
    auto t1 = t0[CHUNK_ROWS * ROW_ELEMS];
    auto meta = t1[CHUNK_ROWS * ROW_ELEMS].ReinterpretCast<int32_t>();
    DataCopy(meta, Sg, 8);
    DataCopy(meta[8], Vg, 8);
    PipeBarrier<PIPE_ALL>();
    int32_t st = meta.GetValue(0);
    int32_t vl = meta.GetValue(8);
    if (st < 0) st = 0;
    if (vl < 0) vl = 0;
    if (vl > 16) vl = 16;
    if (st + vl > static_cast<int32_t>(CAP)) vl = static_cast<int32_t>(CAP) - st;
    const uint32_t s0 = static_cast<uint32_t>(st);

    if (k_in != k_out) copyFull(Ki, Ko, t0, t1);
    if (v_in != v_out) copyFull(Vi, Vo, t0, t1);

    if (vl > 0) {
        const uint32_t nElems = static_cast<uint32_t>(vl) * ROW_ELEMS;
        DataCopy(t0, Kn[0], nElems);
        DataCopy(t1, Vn[0], nElems);
        PipeBarrier<PIPE_ALL>();
        const DataCopyParams wrHead{static_cast<uint16_t>(vl), 8, 56, 0};
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint64_t dstOff = (static_cast<uint64_t>(h) * CAP + s0) * D;
            DataCopy(Ko[dstOff], t0[h * D], wrHead);
            DataCopy(Vo[dstOff], t1[h * D], wrHead);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
