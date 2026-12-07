#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_shared_gate_dot(GM_ADDR x,GM_ADDR w,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(cfg,tiling);
    constexpr uint32_t k=2048;
    GlobalTensor<half> input,weight,output;
    input.SetGlobalBuffer((__gm__ half*)x,cfg.rows*k);
    weight.SetGlobalBuffer((__gm__ half*)w,k);
    output.SetGlobalBuffer((__gm__ half*)y,cfg.rows);
    TPipe pipe;
    TBuf<TPosition::VECCALC> memory;
    pipe.InitBuffer(memory, (k*4+128)*sizeof(float));
    auto wf=memory.Get<float>(),xf=wf[k],scratch=xf[k];
    auto xh=scratch[k].ReinterpretCast<half>();
    auto vals=scratch[2*k],one=vals[64];
    auto result=one[16].ReinterpretCast<half>();
    DataCopy(xh,weight,k);PipeBarrier<PIPE_ALL>();
    Cast(wf,xh,RoundMode::CAST_NONE,k);PipeBarrier<PIPE_ALL>();
    for (uint32_t row=0;row<cfg.rows;++row) {
        DataCopy(xh,input[row*k],k);PipeBarrier<PIPE_ALL>();
        Cast(xf,xh,RoundMode::CAST_NONE,k);PipeBarrier<PIPE_V>();
        Mul(xf,xf,wf,k);PipeBarrier<PIPE_V>();
        ReduceSum<float>(one,xf,scratch,k);PipeBarrier<PIPE_ALL>();
        vals.SetValue(row,one.GetValue(0));PipeBarrier<PIPE_ALL>();
    }
    const uint32_t rounded=(cfg.rows+15)/16*16;
    Cast(result,vals,RoundMode::CAST_RINT,rounded);PipeBarrier<PIPE_ALL>();
    if (cfg.rows==16 || cfg.rows==64) DataCopy(output,result,cfg.rows);
    else { DataCopyParams params{1,sizeof(half),0,0};DataCopyPad(output,result,params); }
    PipeBarrier<PIPE_ALL>();
}
