#include "kernel_operator.h"
using namespace AscendC;

// The original mobile kernel launches one block. Its first four pointers are
// X, int32 indices, int32 axis and Y. The graph contract checks every index
// before accepting a site; one shared ELF may serve both halves of a split.
extern "C" __global__ __aicore__ void KERNEL_NAME(GM_ADDR x, GM_ADDR indices,
                                                   GM_ADDR axis, GM_ADDR y, GM_ADDR workspace) {
    constexpr uint32_t rowWidth=INPUT_WIDTH, sliceWidth=OUTPUT_WIDTH, rowCount=ROWS;
    constexpr uint32_t paddedWidth=(sliceWidth+15)/16*16;
    constexpr uint32_t tileRows=(16384/paddedWidth < rowCount ? 16384/paddedWidth : rowCount);
    static_assert(tileRows>0 && tileRows<=4095, "unsupported DMA geometry");
    GlobalTensor<uint16_t> input,output;
    GlobalTensor<int32_t> starts;
    input.SetGlobalBuffer((__gm__ uint16_t*)x);
    output.SetGlobalBuffer((__gm__ uint16_t*)y);
    starts.SetGlobalBuffer((__gm__ int32_t*)indices);
    const uint32_t start=starts.GetValue(0);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,tileRows*paddedWidth*sizeof(uint16_t));
    auto ub=buffer.Get<uint16_t>();
    for (uint32_t row=0;row<rowCount;row+=tileRows) {
        const uint32_t count=rowCount-row<tileRows?rowCount-row:tileRows;
        if constexpr ((sliceWidth%16)==0 && (rowWidth%16)==0) {
            DataCopyParams fetch{static_cast<uint16_t>(count),static_cast<uint16_t>(sliceWidth/16),
                                 static_cast<uint16_t>((rowWidth-sliceWidth)/16),0};
            DataCopy(ub,input[row*rowWidth+start],fetch);
            SetFlag<HardEvent::MTE2_MTE3>(0);WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(output[row*sliceWidth],ub,count*sliceWidth);
        } else {
            DataCopyExtParams fetch{static_cast<uint16_t>(count),sliceWidth*2,(rowWidth-sliceWidth)*2,0,0};
            DataCopyPadExtParams<uint16_t> pad{false,0,0,0};
            DataCopyPad(ub,input[row*rowWidth+start],fetch,pad);
            SetFlag<HardEvent::MTE2_MTE3>(0);WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopyExtParams write{static_cast<uint16_t>(count),sliceWidth*2,0,0,0};
            DataCopyPad(output[row*sliceWidth],ub,write);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}
