#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void target_gdn_gate_table(GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR silu_table, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data,tiling);
    constexpr uint32_t H=128, tile=1024;
    const uint32_t words=data.rows*H;
    GlobalTensor<half> xg,zg,gg,yg;
    GlobalTensor<float> table;
    table.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(silu_table),65536);
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(core),words);
    zg.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate),words);
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma),H);
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output),words);
    TPipe pipe;TBuf<TPosition::VECCALC> mem;pipe.InitBuffer(mem,tile*10*sizeof(float));
    auto x=mem.Get<float>();auto z=x[tile];auto sq=z[tile];auto sum=sq[tile];auto tmp=sum[tile];
    auto gain=tmp[tile];auto silu=gain[tile];auto xf=silu[tile].ReinterpretCast<half>();
    auto zf=xf[tile];auto gf=zf[tile];auto yf=gf[H];
    DataCopy(gf,gg,H);PipeBarrier<PIPE_ALL>();
    Cast(gain,gf,RoundMode::CAST_NONE,H);
    for(uint32_t off=0;off<words;off+=tile) {
        const uint32_t n=(words-off<tile)?words-off:tile;
        PipeBarrier<PIPE_ALL>();
        DataCopy(xf,xg[off],n);DataCopy(zf,zg[off],n);PipeBarrier<PIPE_ALL>();
        Cast(x,xf,RoundMode::CAST_NONE,n);
        Mul(sq,x,x,n);
        // The gate is FP16. Use its bit pattern to look up the reference FP32 SiLU.
        auto bits=zf.ReinterpretCast<uint16_t>();
        for(uint32_t i=0;i<n;++i) silu.SetValue(i,table.GetValue(bits.GetValue(i)));
        PipeBarrier<PIPE_ALL>();
        for(uint32_t i=0;i<n;i+=H) {
            ReduceSum<float>(sum,sq[i],tmp,H);
            Muls(sum,sum,1.0f/H,8);Adds(sum,sum,1e-6f,8);Sqrt(sum,sum,8);
            Duplicate(tmp,1.0f,8);Div(sum,tmp,sum,8);PipeBarrier<PIPE_ALL>();
            float inv=sum.GetValue(0);Muls(x[i],x[i],inv,H);Mul(x[i],x[i],gain,H);
        }
        Mul(x,x,silu,n);Cast(yf,x,RoundMode::CAST_RINT,n);
        PipeBarrier<PIPE_ALL>();DataCopy(yg[off],yf,n);
    }
    PipeBarrier<PIPE_ALL>();
}
