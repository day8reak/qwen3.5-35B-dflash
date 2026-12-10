#include "kernel_operator.h"
using namespace AscendC;

// Physical [head,A,B,16] -> [head,B,A,16]. 16 half lanes are a full 32-byte DMA block.
extern "C" __global__ __aicore__ void KERNEL_NAME(GM_ADDR inputAddress, GM_ADDR permAddress,
        GM_ADDR outputAddress, GM_ADDR workspace, GM_ADDR tiling) {
    constexpr uint32_t heads=16, a=AXIS_A, b=AXIS_B, lanes=16, plane=a*b*lanes;
    static_assert(a*b==1024 && (a==16 || b==16));
    GlobalTensor<uint16_t> input,output;
    input.SetGlobalBuffer((__gm__ uint16_t*)inputAddress);
    output.SetGlobalBuffer((__gm__ uint16_t*)outputAddress);
    TPipe pipe;
    TBuf<TPosition::VECCALC> tile;
    pipe.InitBuffer(tile,plane*sizeof(uint16_t));
    auto local=tile.Get<uint16_t>();
    for(uint32_t h=0;h<heads;++h) {
        DataCopy(local,input[h*plane],plane);
        SetFlag<HardEvent::MTE2_MTE3>(0);WaitFlag<HardEvent::MTE2_MTE3>(0);
        if constexpr(a>=b) {
            for(uint32_t j=0;j<b;++j)
                DataCopy(output[h*plane+j*a*lanes],local[j*lanes],DataCopyParams{a,1,b-1,0});
        } else {
            for(uint32_t i=0;i<a;++i)
                DataCopy(output[h*plane+i*lanes],local[i*b*lanes],DataCopyParams{b,1,0,a-1});
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}
