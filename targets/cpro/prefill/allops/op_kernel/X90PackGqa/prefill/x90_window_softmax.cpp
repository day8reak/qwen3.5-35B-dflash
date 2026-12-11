#include "ordered_rows.h"

// Hold four mask rows in UB while applying them to all eight query heads.
// A 64-column-aligned local prefix keeps vector reductions independent of the physical KV capacity.
extern "C" __global__ __aicore__ void x90_window_softmax(GM_ADDR scores, GM_ADDR masks, GM_ADDR length,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    GlobalTensor<half> input, mask, out;
    GlobalTensor<int64_t> count;
    input.SetGlobalBuffer((__gm__ half*)scores);
    mask.SetGlobalBuffer((__gm__ half*)masks);
    out.SetGlobalBuffer((__gm__ half*)output);
    count.SetGlobalBuffer((__gm__ int64_t*)length);
    constexpr uint32_t rows = 4, columns = 2048;
    const int64_t logical = count.GetValue(0);
    const uint32_t tok = cfg.tokens;
    if (logical < 0 || logical > columns || (tok != 64 && tok != 128 && tok != 256) || cfg.columns != columns) return;
    const uint32_t live = static_cast<uint32_t>(logical);
    const uint16_t width = static_cast<uint16_t>((live + 63) / 64 * 64);
    const uint32_t words = rows * width;
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    // Double-buffered score & output tiles + pre-converted FP32 maskF + single-row FP32 work:
    // 2*16 KiB out + 2*16 KiB score + 16 KiB maskH + 32 KiB maskF + 8 KiB work = 120 KiB <= 128 KiB.
    pipe.InitBuffer(memory, 122 * 1024);
    auto base = memory.Get<half>();
    if (!live) {
        Duplicate(base, (half)0, rows * 64);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        const DataCopyParams zeroPrefix{rows, 4, 0, static_cast<uint16_t>((columns - 64) / 16)};
        for (uint32_t row = 0; row < 8 * tok; row += rows) {
            DataCopy(out[row * columns], base, zeroPrefix);
        }
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        return;
    }
    auto maskTile = base[4 * words];
    auto maskF = maskTile[words].ReinterpretCast<float>();
    auto work = maskF[words];
    const DataCopyParams readPrefix{rows, static_cast<uint16_t>(width / 16),
        static_cast<uint16_t>((columns - width) / 16), 0};
    const DataCopyParams writePrefix{rows, static_cast<uint16_t>(width / 16),
        0, static_cast<uint16_t>((columns - width) / 16)};
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::V_MTE2>(2);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    uint32_t step = 0;
    for (uint32_t row = 0; row < tok; row += rows) {
        WaitFlag<HardEvent::V_MTE2>(2);
        DataCopy(maskTile, mask[row * columns], readPrefix);
        SetFlag<HardEvent::MTE2_V>(2);
        // Prefetch head 0 score in parallel while converting maskTile -> FP32 maskF!
        {
            const uint32_t slot = step & 1;
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(base[(2 + slot) * words], input[row * columns], readPrefix);
            SetFlag<HardEvent::MTE2_V>(slot);
        }
        WaitFlag<HardEvent::MTE2_V>(2);
        PrepareMaskRowsF32((__ubuf__ float*)maskF.GetPhyAddr(),
                           (__ubuf__ half*)maskTile.GetPhyAddr(),
                           width, static_cast<uint16_t>(live));
        SetFlag<HardEvent::V_MTE2>(2);
        PipeBarrier<PIPE_V>();
        for (uint32_t head = 0; head < 8; ++head) {
            const uint32_t slot = step & 1;
            const uint32_t offset = (head * tok + row) * columns;
            if (head + 1 < 8) {
                const uint32_t nextSlot = (step + 1) & 1;
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(base[(2 + nextSlot) * words], input[((head + 1) * tok + row) * columns], readPrefix);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);
            SoftmaxWindowRows((__ubuf__ half*)base[slot * words].GetPhyAddr(),
                (__ubuf__ half*)base[(2 + slot) * words].GetPhyAddr(),
                (__ubuf__ float*)maskF.GetPhyAddr(),
                (__ubuf__ float*)work.GetPhyAddr(), width);
            SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(out[offset], base[slot * words], writePrefix);
            SetFlag<HardEvent::MTE3_V>(slot);
            ++step;
        }
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
