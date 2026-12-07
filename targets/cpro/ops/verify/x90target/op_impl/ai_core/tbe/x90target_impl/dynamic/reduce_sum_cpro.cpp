#include "kernel_operator.h"

using namespace AscendC;
#define UB_SIZE 131072
#define HALF_BANK_SIZE 16
#define BLOCK_SIZE 2048
const bool use_high_precision = true;

class ReduceSumKernel {
public:
    __aicore__ inline ReduceSumKernel() {
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y,
                                const ReduceSumCproTilingData &tilingIn,
                                TPipe *pipeIn);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessBlock(GlobalTensor<half> xGlobal, GlobalTensor<half> yGlobal, uint32_t outerSize_, uint32_t outerSizeAlign_);

private:
    GlobalTensor<half> xG;
    GlobalTensor<half> yG;

    uint32_t block_id;
    uint32_t innerSize;
    uint32_t innerSizeAlign;
    uint32_t outerSize;
    uint32_t outerSizeAlign;

    LocalTensor<half> ubBuf;
    LocalTensor<float> ubBufFp32;
    LocalTensor<half> ubBuf2;

    uint64_t inputPtr[16];
    uint64_t outputPtr[16];

    TPipe *pipe;
};

__aicore__ inline void ReduceSumKernel::Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y, const ReduceSumCproTilingData &tilingIn, TPipe *pipeIn) {
    pipe = pipeIn;
    innerSize = tilingIn.innerSize;
    outerSize = tilingIn.outerSize;
    innerSizeAlign = (innerSize + HALF_BANK_SIZE - 1) / HALF_BANK_SIZE * HALF_BANK_SIZE;
    outerSizeAlign = (outerSize + HALF_BANK_SIZE - 1) / HALF_BANK_SIZE * HALF_BANK_SIZE;
    block_id = GetBlockIdx();

    TBuf<TPosition::VECCALC> ubBufTemp;
    pipe->InitBuffer(ubBufTemp, UB_SIZE);
    ubBuf = ubBufTemp.Get<half>();
    ubBufFp32 = ubBuf.ReinterpretCast<float>();
    ubBuf2 = ubBuf[UB_SIZE / sizeof(half) / 2];

    xG.SetGlobalBuffer((__gm__ half *)x);
    yG.SetGlobalBuffer((__gm__ half *)y);

    inputPtr[0] = reinterpret_cast<uint64_t>(ubBuf.GetPhyAddr());
    for (int i = 1; i < 16; i++) {
        inputPtr[i] = inputPtr[i - 1] + 32;
    }

    outputPtr[0] = reinterpret_cast<uint64_t>(ubBuf2.GetPhyAddr());
    for (int i = 1; i < 16; i++) {
        outputPtr[i] = outputPtr[i - 1] + 32 * (BLOCK_SIZE / HALF_BANK_SIZE);
    }
}
__aicore__ inline void ReduceSumKernel::Process() {
    uint32_t nloop = outerSize / BLOCK_SIZE;
    for (int i = 0; i < nloop; i++) {
        ProcessBlock(xG[i * BLOCK_SIZE * innerSize], yG[i * BLOCK_SIZE], BLOCK_SIZE, BLOCK_SIZE);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    if (nloop * BLOCK_SIZE < outerSize) {
        ProcessBlock(xG[nloop * BLOCK_SIZE * innerSize], yG[nloop * BLOCK_SIZE], outerSize - nloop * BLOCK_SIZE, outerSizeAlign - nloop * BLOCK_SIZE);
    }
}
__aicore__ inline void ReduceSumKernel::ProcessBlock(GlobalTensor<half> xG_, GlobalTensor<half> yG_, uint32_t outerSize_, uint32_t outerSizeAlign_) {
    for (int i = 0; i < outerSize_; i++) {
        DataCopy(ubBuf[innerSizeAlign * i], xG_[i * innerSize], innerSizeAlign);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    TransDataTo5HDParams nchwconvParams;
    nchwconvParams.repeatTimes = outerSizeAlign_ / HALF_BANK_SIZE;
    nchwconvParams.srcRepStride = HALF_BANK_SIZE;
    nchwconvParams.dstRepStride = 1;
    if (nchwconvParams.repeatTimes == 1) {
        nchwconvParams.srcRepStride = 0;
        nchwconvParams.dstRepStride = 0;
    }
    TransDataTo5HD<half>(outputPtr, inputPtr, nchwconvParams);
    if (use_high_precision == true) {
        Cast(ubBufFp32, ubBuf2, AscendC::RoundMode::CAST_NONE, outerSizeAlign_);
        for (int i = 1; i < innerSize; i++) {
            Cast(ubBufFp32[BLOCK_SIZE], ubBuf2[BLOCK_SIZE * i], AscendC::RoundMode::CAST_NONE, outerSizeAlign_);
            Add(ubBufFp32, ubBufFp32, ubBufFp32[BLOCK_SIZE], outerSizeAlign_);
        }
        Cast(ubBuf2, ubBufFp32, AscendC::RoundMode::CAST_ODD, outerSizeAlign_);
    } else {
        for (int i = 1; i < innerSize; i++) {
            Add(ubBuf2, ubBuf2, ubBuf2[BLOCK_SIZE * i], outerSizeAlign_);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);

    if (outerSize_ == outerSizeAlign_) {
        DataCopy(yG_, ubBuf2, outerSizeAlign_);
    } else {
        if (outerSizeAlign_ > HALF_BANK_SIZE) {
            DataCopy(yG_, ubBuf2, outerSizeAlign_ - HALF_BANK_SIZE);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        DataCopy(ubBuf, yG_[outerSizeAlign_ - HALF_BANK_SIZE], HALF_BANK_SIZE);
        uint32_t tail_size = outerSizeAlign_ - outerSize_;
        PipeBarrier<PIPE_ALL>();
        if (tail_size <= 8) {
            for (int i = outerSize_ + HALF_BANK_SIZE - outerSizeAlign_; i < HALF_BANK_SIZE; i++) {
                ubBuf2[outerSizeAlign_ - HALF_BANK_SIZE].SetValue(i,ubBuf.GetValue(i));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yG_[outerSizeAlign_ - HALF_BANK_SIZE], ubBuf2[outerSizeAlign_ - HALF_BANK_SIZE], HALF_BANK_SIZE);
        } else {
            for (int i = 0; i < outerSize_ + HALF_BANK_SIZE - outerSizeAlign_; i++) {
                ubBuf.SetValue(i,ubBuf2[outerSizeAlign_ - HALF_BANK_SIZE].GetValue(i));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(yG_[outerSizeAlign_ - HALF_BANK_SIZE], ubBuf, HALF_BANK_SIZE);            
        }
    }
}

extern "C" __global__ __aicore__ void reduce_sum_cpro(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    ReduceSumKernel kernel;
    AscendC::TPipe pipe;
    kernel.Init(x, axes, y, tiling_data, &pipe);
    kernel.Process();
    PipeBarrier<PIPE_ALL>();
}