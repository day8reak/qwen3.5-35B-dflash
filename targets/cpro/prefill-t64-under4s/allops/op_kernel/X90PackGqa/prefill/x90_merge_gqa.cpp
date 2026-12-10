#include "transpose.h"
extern "C" __global__ __aicore__ void x90_merge_gqa(GM_ADDR a,GM_ADDR b,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(cfg,tiling);
    GlobalTensor<half> first,second,out;
    first.SetGlobalBuffer((__gm__ half*)a);
    second.SetGlobalBuffer((__gm__ half*)b);
    out.SetGlobalBuffer((__gm__ half*)y);
    TPipe pipe;TBuf<TPosition::VECCALC> arena;pipe.InitBuffer(arena,32*1024);
    auto base=arena.Get<half>();
    LocalTensor<half> buf[2] = {base[0], base[8192]};
    const uint32_t t=cfg.tokens;
    if(t==1){
        for(uint32_t group=0;group<2;++group){
            auto src=group==0?first:second;
            DataCopy(buf[0],src,2048);PipeBarrier<PIPE_ALL>();DataCopy(out[group*2048],buf[0],2048);PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    // Output directly in ND [1, 64, 16, 256] (token-major) without NZ repack or Transpose.
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    uint32_t step = 0;
    for(uint32_t group=0;group<2;++group){
        auto src=group==0?first:second;
        for(uint32_t h=0;h<8;++h){
            for(uint32_t tok0=0;tok0<t;tok0+=32){
                const uint32_t slot = step & 1;
                WaitFlag<HardEvent::MTE3_MTE2>(slot);
                DataCopy(buf[slot], src[(h * t + tok0) * 256], 8192);
                SetFlag<HardEvent::MTE2_MTE3>(slot);
                WaitFlag<HardEvent::MTE2_MTE3>(slot);
                DataCopy(out[(tok0 * 16 + group * 8 + h) * 256], buf[slot], DataCopyParams{32, 16, 0, 240});
                SetFlag<HardEvent::MTE3_MTE2>(slot);
                ++step;
            }
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
}
