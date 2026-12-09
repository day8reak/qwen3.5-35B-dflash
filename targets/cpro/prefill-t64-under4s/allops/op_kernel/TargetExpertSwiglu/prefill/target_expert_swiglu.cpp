#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void target_expert_swiglu(GM_ADDR gate_up, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data,tiling);
    constexpr uint32_t columns=512;
    constexpr uint32_t packRows=8;
    constexpr uint32_t tile=columns*packRows;
    GlobalTensor<half> src,dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate_up),data.rows*2*columns);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output),data.rows*columns);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf,5*tile*sizeof(float));
    auto gate=buf.Get<float>();auto up=gate[tile];auto silu=up[tile];
    auto gateHalf=silu[tile].ReinterpretCast<half>();auto upHalf=gateHalf[tile];
    for (uint32_t row=0;row<data.rows;row+=packRows) {
        const uint32_t rows=data.rows-row<packRows?data.rows-row:packRows;
        const uint32_t count=rows*columns;
        PipeBarrier<PIPE_ALL>();
        for (uint32_t sub=0;sub<rows;++sub) {
            const uint32_t sourceOffset=2*(row+sub)*columns;
            DataCopy(gateHalf[sub*columns],src[sourceOffset],columns);
            DataCopy(upHalf[sub*columns],src[sourceOffset+columns],columns);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(gate,gateHalf,RoundMode::CAST_NONE,count);
        Cast(up,upHalf,RoundMode::CAST_NONE,count);
        Muls(silu,gate,-1.0f,count);
        Exp(silu,silu,count);
        Adds(silu,silu,1.0f,count);
        Div(silu,gate,silu,count);
        Mul(silu,silu,up,count);
        Cast(gateHalf,silu,RoundMode::CAST_RINT,count);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[row*columns],gateHalf,count);
    }
    PipeBarrier<PIPE_ALL>();
}
