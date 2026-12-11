#include "kernel_operator.h"
#define UB_SIZE 131072
#define ceil_div(a, b) ((a)+(b)-1)/(b)

__aicore__ inline void LegacyRms(GM_ADDR x, GM_ADDR gamma, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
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
namespace MainRms {
using namespace AscendC;
template<uint32_t width>
__aicore__ inline void Run(GM_ADDR x,GM_ADDR delta,GM_ADDR y,uint32_t rows) {
    GlobalTensor<half> input,offset,dest;
    input.SetGlobalBuffer((__gm__ half*)x);
    offset.SetGlobalBuffer((__gm__ half*)delta);
    dest.SetGlobalBuffer((__gm__ half*)y);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,(4*width+128)*sizeof(float));
    auto value=storage.Get<float>();
    auto square=value[width];
    auto gamma=square[width];
    auto partial=gamma[width];
    auto acc=partial[32];
    auto inv=acc[32];
    auto one=inv[8];
    auto halfBuf=one[8].template ReinterpretCast<half>();
    DataCopy(halfBuf,offset,width);
    PipeBarrier<PIPE_ALL>();
    Cast(gamma,halfBuf,RoundMode::CAST_NONE,width);
    Adds(gamma,gamma,1.0f,width);
    Duplicate(one,1.0f,8);
    PipeBarrier<PIPE_ALL>();
    for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()) {
        DataCopy(halfBuf,input[row*width],width);
        PipeBarrier<PIPE_ALL>();
        Cast(value,halfBuf,RoundMode::CAST_NONE,width);
        Mul(square,value,value,width);
        PipeBarrier<PIPE_V>();
        // PyTorch's contiguous AVX2 row sum has four vectors of eight lanes.
        // Blocks of 16 such vectors accumulate on the next cascade level.
        Duplicate(acc,0.0f,32);
        for(uint32_t base=0;base<width;base+=512) {
            Duplicate(partial,0.0f,32);
            const uint32_t stop=base+512<width?base+512:width;
            for(uint32_t i=base;i<stop;i+=32) Add(partial,partial,square[i],32);
            Add(acc,acc,partial,32);
        }
        for(uint32_t off=8;off<32;off+=8) Add(acc,acc,acc[off],8);
        PipeBarrier<PIPE_ALL>();
        float sum=0.0f;
        for(uint32_t lane=0;lane<8;++lane) sum+=acc.GetValue(lane);
        Duplicate(inv,sum,8);
        PipeBarrier<PIPE_ALL>();
        Muls(inv,inv,1.0f/static_cast<float>(width),8);
        Adds(inv,inv,0.000001f,8);
        Sqrt(inv,inv,8);
        Div(inv,one,inv,8);
        PipeBarrier<PIPE_ALL>();
        const float scale=inv.GetValue(0);
        Muls(square,value,scale,width);
        Mul(square,square,gamma,width);
        Cast(halfBuf,square,RoundMode::CAST_RINT,width);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dest[row*width],halfBuf,width);
        PipeBarrier<PIPE_ALL>();
    }
}
}
extern "C" __global__ __aicore__ void x90_offset_rmsnorm(GM_ADDR x,GM_ADDR gamma,GM_ADDR z,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(config,tiling);
    if(config.lastDim==256) MainRms::Run<256>(x,gamma,z,config.size/256);
    else if(config.lastDim==2048) MainRms::Run<2048>(x,gamma,z,config.size/2048);
    else LegacyRms(x,gamma,z,workspace,tiling);
}
