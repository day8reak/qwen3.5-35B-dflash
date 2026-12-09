#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void x90_weighted_expert_sum(
    GM_ADDR expanded, GM_ADDR mapping, GM_ADDR scales, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    GlobalTensor<half> x, s, y;
    GlobalTensor<int32_t> ids;
    x.SetGlobalBuffer((__gm__ half*)expanded);
    ids.SetGlobalBuffer((__gm__ int32_t*)mapping);
    s.SetGlobalBuffer((__gm__ half*)scales);
    y.SetGlobalBuffer((__gm__ half*)output);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    // 2 x 2048 halfs (8KB) + 2048 f32 term (8KB) + 2048 f32 sum (8KB) + 128B small staging = 26 KB
    pipe.InitBuffer(buffer, 28 * 1024);
    auto raw0 = buffer.Get<half>();
    auto raw1 = raw0[2048];
    auto term = raw0[4096].ReinterpretCast<float>();
    auto sum  = term[2048];
    auto score = term[4096].ReinterpretCast<half>();
    auto scoreFloat = score[32].ReinterpretCast<float>();
    auto pos = scoreFloat[32].ReinterpretCast<int32_t>();

    const uint32_t blkId = GetBlockIdx();
    const uint32_t blkNum = GetBlockNum();
    for (uint32_t row = blkId; row < config.rows; row += blkNum) {
        DataCopy(pos, ids[row * 8], 8);
        for (uint32_t j = 0; j < 8; ++j) score.SetValue(j, s.GetValue(row * 8 + j));
        PipeBarrier<PIPE_ALL>();
        Cast(scoreFloat, score, RoundMode::CAST_NONE, 8);
        PipeBarrier<PIPE_ALL>();

        int32_t srcIdx[8];
        float scVal[8];
        for (uint32_t j = 0; j < 8; ++j) {
            srcIdx[j] = pos.GetValue(j);
            scVal[j] = scoreFloat.GetValue(j);
        }

        // Prefetch j=0 into raw0
        DataCopy(raw0, x[srcIdx[0] * 2048], 2048);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t cur = j & 1;
            const uint32_t nxt = cur ^ 1;
            if (j + 1 < 8) {
                if (j >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(nxt ? EVENT_ID1 : EVENT_ID0);
                }
                DataCopy(nxt ? raw1 : raw0, x[srcIdx[j + 1] * 2048], 2048);
                SetFlag<HardEvent::MTE2_V>(nxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_V>(cur ? EVENT_ID1 : EVENT_ID0);
            Cast(term, cur ? raw1 : raw0, RoundMode::CAST_NONE, 2048);
            SetFlag<HardEvent::V_MTE2>(cur ? EVENT_ID1 : EVENT_ID0);
            PipeBarrier<PIPE_V>();
            if (j == 0) {
                Muls(sum, term, scVal[0], 2048);
            } else {
                Axpy(sum, term, scVal[j], 2048);
            }
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

        Cast(raw0, sum, RoundMode::CAST_RINT, 2048);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(y[row * 2048], raw0, 2048);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        PipeBarrier<PIPE_ALL>();
    }
}
