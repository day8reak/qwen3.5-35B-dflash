#include "kernel_operator.h"
#define UB_SIZE 131072
#define ceil_div(a, b) ((a)+(b)-1)/(b)

extern "C" __global__ __aicore__ void silu_patch(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
    using namespace AscendC;
    TPipe pipe;
    uint32_t data_size = tiling_data.size;
    
    GlobalTensor<half> xGm;
    GlobalTensor<half> zGm;
    
    LocalTensor<float> ub_temp0;
    LocalTensor<float> ub_temp1;
    LocalTensor<float> ub_temp2;
    LocalTensor<float> ub_temp3;
    LocalTensor<float> ub_temp4;
    LocalTensor<float> ub_temp5;
    LocalTensor<float> ub_temp6;
    LocalTensor<half> ub_temp_half_0;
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

    ub_temp_half_0 = ub_temp0.ReinterpretCast<half>();

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), data_size);  
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(z), data_size);
    
    Duplicate<float>(ub_temp4, (float) 1, BLOCK_SIZE);
    
    for (int i=0; i<BLOCK_LEN; i++){
        if ((i == (BLOCK_LEN - 1)) && (BLOCK_TAIL != 0)){
            block_size = BLOCK_TAIL;
        }
        DataCopy<half>(ub_temp_half_0, xGm[BLOCK_SIZE * i], block_size);
        SetFlag<HardEvent::MTE2_V>(0);
        
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(ub_temp1, ub_temp_half_0, RoundMode::CAST_NONE, block_size);
        // silu(x) = x / (1 + exp(-x))
        // 数值稳定写法: exp(-x) 对大 x 只会下溢到 0(结果精确等于 x),
        // 而原写法 x*exp(x) 在 x>84.1 时会溢出成 inf -> inf/inf = NaN
        Muls<float>(ub_temp2, ub_temp1, (float)-1.0, block_size);   // -x
        Exp<float>(ub_temp2, ub_temp2, block_size);                 // exp(-x)
        Add<float>(ub_temp5, ub_temp4, ub_temp2, block_size);       // 1 + exp(-x)
        Div<float>(ub_temp6, ub_temp1, ub_temp5, block_size);       // x / (1 + exp(-x))

        Cast(ub_temp_half_0[block_size], ub_temp6, RoundMode::CAST_RINT, block_size);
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