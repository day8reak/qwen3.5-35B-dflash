#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void Bitcast(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    GlobalTensor<uint8_t> xGm;
    xGm.SetGlobalBuffer((__gm__ uint8_t *)x);
    GlobalTensor<uint8_t> outGm;
    outGm.SetGlobalBuffer((__gm__ uint8_t *)y);
    TPipe pipe;
    TBuf<uint8_t> ub;
    pipe.InitBuffer(ub, tiling_data.length);
    DataCopy(ub, xGm, tiling_data.length);
    PipeBarrier<PIPE_ALL>();
    DataCopy(outGm, ub, tiling_data.length);
    PipeBarrier<PIPE_ALL>();
}