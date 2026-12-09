#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void x90_main_router(
    GM_ADDR input, GM_ADDR scores, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    const uint32_t blk = GetBlockIdx();
    const uint32_t nblk = GetBlockNum();
    const uint32_t rowsPerCore = (config.rows + nblk - 1) / nblk;
    const uint32_t r0 = blk * rowsPerCore;
    if (r0 >= config.rows) return;
    const uint32_t r1 = (r0 + rowsPerCore < config.rows) ? (r0 + rowsPerCore) : config.rows;

    GlobalTensor<half> x, yh;
    GlobalTensor<int32_t> indexes;
    x.SetGlobalBuffer((__gm__ half*)input);
    yh.SetGlobalBuffer((__gm__ half*)scores);
    indexes.SetGlobalBuffer((__gm__ int32_t*)indices);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8192);
    auto fp = buf.Get<float>();                         // [0..255]
    auto row_exp = fp[256];                             // [256..511]
    auto tmp = fp[512];                                 // [512..767]
    auto work = fp[768];                                // [768..1023]
    auto res_buf = fp[1024];                            // [1024..1031]
    auto norm = fp[1056];                               // [1056..1063]
    auto hx = fp[1088].ReinterpretCast<half>();         // 256 half = 512B
    auto half_tmp = fp[1216].ReinterpretCast<half>();   // 16 halfs = 32B -> ends at fp[1224]
    auto out_scores = fp[1280].ReinterpretCast<half>(); // 128 halfs (16*8) = 256B -> ends at fp[1344]
    auto out_ids = fp[1408].ReinterpretCast<int32_t>(); // 128 int32s (16*8) = 512B -> ends at fp[1536] <= 2048
    auto res_u32 = res_buf.ReinterpretCast<uint32_t>();

    for (uint32_t local = 0; local < (r1 - r0); ++local) {
        const uint32_t row = r0 + local;
        DataCopy(hx, x[row * 256], 256);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(fp, hx, RoundMode::CAST_NONE, 256);
        PipeBarrier<PIPE_V>();

        // 1. Hardware vector ReduceMax for Top-8 (8 iterations, ~3 us total!)
        Adds(work, fp, 0.0f, 256);
        PipeBarrier<PIPE_V>();
        float mx = 0.0f;
        int32_t top_ids[8];
        for (int i = 0; i < 8; ++i) {
            ReduceMax<float>(res_buf, work, tmp, 256, true);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if (i == 0) mx = res_buf.GetValue(0);
            uint32_t eid = res_u32.GetValue(1) & 255u;
            top_ids[i] = static_cast<int32_t>(eid);
            out_ids.SetValue(local * 8 + i, top_ids[i]);
            work.SetValue(eid, -1e30f);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        // 2. Hardware vector softmax over all 256 logits + renormalize Top-8
        Adds(row_exp, fp, -mx, 256);
        PipeBarrier<PIPE_V>();
        Exp(row_exp, row_exp, 256);
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(res_buf, row_exp, tmp, 256);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float inv_mass = 1.0f / res_buf.GetValue(0);
        float sel_sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            float p = row_exp.GetValue(top_ids[i]) * inv_mass;
            norm.SetValue(i, p);
            sel_sum += p;
        }
        float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Muls(norm, norm, inv_sel, 8);
        PipeBarrier<PIPE_V>();
        Cast(half_tmp, norm, RoundMode::CAST_RINT, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int i = 0; i < 8; ++i) out_scores.SetValue(local * 8 + i, half_tmp.GetValue(i));
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    const uint32_t cnt = r1 - r0;
    PipeBarrier<PIPE_ALL>();
    DataCopy(indexes[r0 * 8], out_ids, cnt * 8);
    if ((cnt * 8) % 16 == 0) {
        DataCopy(yh[r0 * 8], out_scores, cnt * 8);
    } else {
        auto packed = out_scores.ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> y32;
        y32.SetGlobalBuffer((__gm__ uint32_t*)scores);
        for (uint32_t i = 0; i < cnt * 4; ++i) y32.SetValue(r0 * 4 + i, packed.GetValue(i));
    }
    PipeBarrier<PIPE_ALL>();
}
