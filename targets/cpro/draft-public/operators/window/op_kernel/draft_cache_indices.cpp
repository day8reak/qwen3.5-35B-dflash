#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void draft_cache_indices(GM_ADDR st, GM_ADDR va, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    GlobalTensor<int32_t> start,valid,output;
    start.SetGlobalBuffer((__gm__ int32_t*)st,1);
    valid.SetGlobalBuffer((__gm__ int32_t*)va,1);
    output.SetGlobalBuffer((__gm__ int32_t*)out,192);
    const int32_t first=start.GetValue(0),end=first+valid.GetValue(0);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,192*sizeof(int32_t));
    auto indices=buffer.Get<int32_t>();
    for(int32_t j=0;j<192;++j)
        indices.SetValue(j,(j>=first && j<end)?192+j-first:j);
    SetFlag<HardEvent::S_MTE3>(0);WaitFlag<HardEvent::S_MTE3>(0);
    DataCopy(output,indices,192);
    PipeBarrier<PIPE_ALL>();
}
