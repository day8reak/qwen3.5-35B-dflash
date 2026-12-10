#pragma once
#include "kernel_operator.h"
using namespace AscendC;

// Copy raw words for either registered dtype. No rounding or arithmetic is needed.
__aicore__ inline void CopyLastDim(GM_ADDR x, GM_ADDR y, uint32_t rows, uint32_t inputWords,
                                   uint32_t firstWord, uint32_t outputWords) {
    constexpr uint32_t bufferWords = 16384;
    GlobalTensor<uint16_t> source, target;
    source.SetGlobalBuffer((__gm__ uint16_t*)x);
    target.SetGlobalBuffer((__gm__ uint16_t*)y);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, bufferWords * 2);
    auto local = buffer.Get<uint16_t>();
    for (uint32_t col = 0; col < outputWords;) {
        const uint32_t width = outputWords-col < bufferWords ? outputWords-col : bufferWords;
        const uint32_t padded = (width + 15) / 16 * 16;
        const uint32_t capacity = bufferWords / padded;
        const uint32_t batch = capacity < 4095 ? capacity : 4095;
        for (uint32_t row = 0; row < rows;) {
            const uint16_t count = rows-row < batch ? rows-row : batch;
            const uint64_t src = (uint64_t)row*inputWords + firstWord + col;
            const uint64_t dst = (uint64_t)row*outputWords + col;
            const uint32_t sourceGap = inputWords-width;
            const uint32_t targetGap = outputWords-width;
            const bool aligned = (src % 16 == 0 && dst % 16 == 0 && width % 16 == 0 &&
                                  sourceGap % 16 == 0 && targetGap % 16 == 0 &&
                                  sourceGap / 16 <= 65535 && targetGap / 16 <= 65535);
            if (aligned) {
                DataCopy(local,source[src],{count,static_cast<uint16_t>(width/16),static_cast<uint16_t>(sourceGap/16),0});
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(target[dst],local,{count,static_cast<uint16_t>(width/16),0,static_cast<uint16_t>(targetGap/16)});
            } else {
                DataCopyExtParams fetch{count,width*2,sourceGap*2,0,0};
                DataCopyPadExtParams<uint16_t> pad{false,0,0,0};
                DataCopyPad(local,source[src],fetch,pad);
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopyExtParams write{count,width*2,0,targetGap*2,0};
                DataCopyPad(target[dst],local,write);
            }
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            row += count;
        }
        col += width;
    }
}
