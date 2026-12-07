#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_weighted_expert_sum(GM_ADDR expanded, GM_ADDR mapping, GM_ADDR scales, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    GlobalTensor<half> x, s, y;
    GlobalTensor<int32_t> ids;
    x.SetGlobalBuffer((__gm__ half*)expanded);
    ids.SetGlobalBuffer((__gm__ int32_t*)mapping);
    s.SetGlobalBuffer((__gm__ half*)scales);
    y.SetGlobalBuffer((__gm__ half*)output);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 26*1024);
    auto raw=buffer.Get<half>();
    auto term=raw[2048].ReinterpretCast<float>();
    auto sum=term[2048];
    auto score=raw[10560];
    auto scoreFloat=score[32].ReinterpretCast<float>();
    auto pos=scoreFloat[32].ReinterpretCast<int32_t>();
    for (uint32_t row=0; row<config.rows; ++row) {
        DataCopy(pos, ids[row*8], 8);
        // Each token has eight half scores, below the GM DMA granularity.
        for(uint32_t j=0;j<8;++j) score.SetValue(j,s.GetValue(row*8+j));
        PipeBarrier<PIPE_ALL>();
        Cast(scoreFloat,score,RoundMode::CAST_NONE,8);
        PipeBarrier<PIPE_ALL>();
        for(uint32_t j=0;j<8;++j){
            int32_t source=pos.GetValue(j);
            DataCopy(raw,x[source*2048],2048);
            PipeBarrier<PIPE_ALL>();
            Cast(term,raw,RoundMode::CAST_NONE,2048);
            PipeBarrier<PIPE_V>();
            Muls(term,term,scoreFloat.GetValue(j),2048);
            PipeBarrier<PIPE_V>();
            if(j==0) Muls(sum,term,1.0f,2048); else Add(sum,sum,term,2048);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(raw,sum,RoundMode::CAST_RINT,2048);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[row*2048],raw,2048);
        PipeBarrier<PIPE_ALL>();
    }
}
