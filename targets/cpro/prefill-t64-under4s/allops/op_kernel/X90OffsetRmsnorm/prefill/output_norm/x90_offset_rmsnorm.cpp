#include "kernel_operator.h"
#define UB_SIZE 131072
#define ceil_div(a, b) ((a)+(b)-1)/(b)

extern "C" __global__ __aicore__ void x90_offset_rmsnorm(GM_ADDR x, GM_ADDR gamma, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    using namespace AscendC;
    TPipe pipe;
    uint32_t data_size = tiling_data.size;
    uint32_t last_dim = tiling_data.lastDim;

    GlobalTensor<half> xGm;
    GlobalTensor<half> gammaGm;
    GlobalTensor<half> zGm;
    
    LocalTensor<float> ub_temp0;
    LocalTensor<float> ub_temp1;
    LocalTensor<float> ub_temp2;
    LocalTensor<float> ub_temp3;
    LocalTensor<float> ub_temp4;
    LocalTensor<float> ub_temp5;
    LocalTensor<float> ub_temp6;
    LocalTensor<float> ub_temp7;
    LocalTensor<half> ub_temp_half_0;
    LocalTensor<half> ub_temp_half_6;
    TBuf<TPosition::VECCALC> UbBuf;

    pipe.InitBuffer(UbBuf, UB_SIZE);

    uint32_t BLOCK_SIZE= 4096;
    uint32_t BLOCK_LEN = ceil_div(data_size, BLOCK_SIZE);
    uint32_t BLOCK_TAIL = data_size % BLOCK_SIZE;
    uint32_t block_size = BLOCK_SIZE;

    ub_temp0 = UbBuf.Get<float>();
    ub_temp1 = ub_temp0[BLOCK_SIZE];
    ub_temp2 = ub_temp1[BLOCK_SIZE];
    ub_temp3 = ub_temp2[BLOCK_SIZE];
    ub_temp4 = ub_temp3[BLOCK_SIZE];
    ub_temp5 = ub_temp4[BLOCK_SIZE];
    ub_temp6 = ub_temp5[BLOCK_SIZE];
    ub_temp7 = ub_temp6[BLOCK_SIZE];

    ub_temp_half_0 = ub_temp0.ReinterpretCast<half>();
    ub_temp_half_6 = ub_temp6.ReinterpretCast<half>();

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), data_size); 
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma), last_dim); 
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), data_size);
    
    float lastDimfp32;

    LocalTensor<int32_t> ub_temp0_int32_t = ub_temp0.ReinterpretCast<int32_t>();
    PipeBarrier<PIPE_ALL>();
    ub_temp0_int32_t.SetValue(0, last_dim);
    PipeBarrier<PIPE_ALL>();
    Cast(ub_temp1, ub_temp0_int32_t, RoundMode::CAST_NONE, 8);
    PipeBarrier<PIPE_ALL>();
    lastDimfp32 = ub_temp1.GetValue(0);

    float lastDim_inverse = ((float)1.0) / lastDimfp32;
    
    DataCopy<half>(ub_temp_half_6, gammaGm, last_dim);
    SetFlag<HardEvent::MTE2_V>(0);
    
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(ub_temp5, ub_temp_half_6, RoundMode::CAST_NONE, last_dim);
    // Zero-centered Target RMS stores delta in FP16. Build 1 + delta in FP32 before multiplication.
    PipeBarrier<PIPE_V>();
    Adds(ub_temp5, ub_temp5, 1.0f, last_dim);
    PipeBarrier<PIPE_V>();

    Duplicate<float>(ub_temp5[last_dim], (float) 1, last_dim);

    for (int i=0; i<BLOCK_LEN; i++){
        if ((i == (BLOCK_LEN - 1)) && (BLOCK_TAIL != 0)){
            block_size = BLOCK_TAIL;
        }
        DataCopy<half>(ub_temp_half_0, xGm[BLOCK_SIZE * i], block_size);
        SetFlag<HardEvent::MTE2_V>(0);
        
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(ub_temp1, ub_temp_half_0, RoundMode::CAST_NONE, block_size);
        // x * x
        DataCopy<float>(ub_temp2, ub_temp1, block_size);    
        Mul<float>(ub_temp2, ub_temp2, ub_temp1, block_size);

        uint32_t dim_length = block_size / last_dim;
        for(int j = 0; j < dim_length; j++){
            uint32_t index = last_dim * j;
            // mean(x*x)
            ReduceSum<float>(ub_temp3[index], ub_temp2[index], ub_temp7, last_dim);
            Muls<float>(ub_temp3[index], ub_temp3[index], lastDim_inverse, last_dim);
            Adds<float>(ub_temp3[index], ub_temp3[index], (float)0.000001, last_dim);
            Sqrt<float>(ub_temp3[index], ub_temp3[index], last_dim);
            Div<float>(ub_temp3[index], ub_temp5[last_dim], ub_temp3[index], last_dim);
            SetFlag<HardEvent::V_S>(0);

            WaitFlag<HardEvent::V_S>(0);
            float scale_temp = ub_temp3[index].GetValue(0);
            SetFlag<HardEvent::S_V>(0);

            WaitFlag<HardEvent::S_V>(0);
            Muls<float>(ub_temp4[index], ub_temp1[index], scale_temp, last_dim);
            Mul<float>(ub_temp4[index], ub_temp4[index], ub_temp5, last_dim);
        }

        Cast(ub_temp_half_0[block_size], ub_temp4, RoundMode::CAST_RINT, block_size);
        SetFlag<HardEvent::V_MTE3>(0);

        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy<half>(zGm[BLOCK_SIZE * i], ub_temp_half_0[block_size], block_size);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_MTE2>(0);

        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_V>(0);

    }   
   
}