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
__aicore__ inline void VectorRows(GM_ADDR x, GM_ADDR delta, GM_ADDR y, uint32_t rows) {
    // Double-buffered FP16 I/O + register-fused FP32 norm (no FP32 tile buffer in UB, no PIPE_ALL).
    // width=2048: 6 rows = 24 KiB/slot -> 4*24 + 8 = 104 KiB <= 128 KiB.
    // width=256:  32 rows = 16 KiB/slot -> 4*16 + 1 = 65 KiB <= 128 KiB.
    constexpr uint32_t tileRows = width == 2048 ? 6 : 32;
    constexpr uint32_t capacity = tileRows * width;
    GlobalTensor<half> input, weight, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));

    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();
    const uint32_t strideRows = blockNum * tileRows;
    if (blockIdx * tileRows >= rows) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 4 * capacity * sizeof(half) + width * sizeof(float));
    auto hBase = buffer.Get<half>();
    LocalTensor<half> inBuf[2] = {hBase[0], hBase[capacity]};
    LocalTensor<half> outBuf[2] = {hBase[2 * capacity], hBase[3 * capacity]};
    auto gamma = hBase[4 * capacity].template ReinterpretCast<float>();

    DataCopy(inBuf[0], weight, width);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(gamma, inBuf[0], RoundMode::CAST_NONE, width);
    PipeBarrier<PIPE_V>();
    Adds(gamma, gamma, 1.0f, width);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    auto gammaPtr = (__ubuf__ float*)gamma.GetPhyAddr();
    const uint32_t firstStart = blockIdx * tileRows;
    {
        const uint32_t c0 = (rows - firstStart < tileRows) ? (rows - firstStart) : tileRows;
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(inBuf[0], input[firstStart * width], c0 * width);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    uint32_t iter = 0;
    for (uint32_t start = firstStart; start < rows; start += strideRows, ++iter) {
        const uint32_t slot = iter & 1;
        const uint32_t count = (rows - start < tileRows) ? (rows - start) : tileRows;
        const uint32_t nextStart = start + strideRows;
        if (nextStart < rows) {
            const uint32_t nextSlot = (iter + 1) & 1;
            const uint32_t nextCount = (rows - nextStart < tileRows) ? (rows - nextStart) : tileRows;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            DataCopy(inBuf[nextSlot], input[nextStart * width], nextCount * width);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        auto inPtr = (__ubuf__ half*)inBuf[slot].GetPhyAddr();
        auto outPtr = (__ubuf__ half*)outBuf[slot].GetPhyAddr();
        const uint16_t count16 = static_cast<uint16_t>(count);
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> invWidth, eps, one;
            Reg::Duplicate(invWidth, 1.0f / static_cast<float>(width), all);
            Reg::Duplicate(eps, 0.000001f, all);
            Reg::Duplicate(one, 1.0f, all);
            if constexpr (width == 256) {
                Reg::RegTensor<float> g0, g1, g2, g3;
                Reg::LoadAlign(g0, gammaPtr + 0);
                Reg::LoadAlign(g1, gammaPtr + 64);
                Reg::LoadAlign(g2, gammaPtr + 128);
                Reg::LoadAlign(g3, gammaPtr + 192);
                for (uint16_t row = 0; row < count16; ++row) {
                    const uint32_t off = static_cast<uint32_t>(row) * 256;
                    Reg::RegTensor<half> h;
                    Reg::RegTensor<float> v0, v1, v2, v3, sq, part, sum, scale;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + 0);
                    Reg::Cast<float, half, h2f>(v0, h, all);
                    Reg::Mul(part, v0, v0, all);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + 64);
                    Reg::Cast<float, half, h2f>(v1, h, all);
                    Reg::Mul(sq, v1, v1, all); Reg::Add(part, part, sq, all);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + 128);
                    Reg::Cast<float, half, h2f>(v2, h, all);
                    Reg::Mul(sq, v2, v2, all); Reg::Add(part, part, sq, all);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + 192);
                    Reg::Cast<float, half, h2f>(v3, h, all);
                    Reg::Mul(sq, v3, v3, all); Reg::Add(part, part, sq, all);

                    Reg::ReduceSum(sum, part, all);
                    Reg::Duplicate(scale, sum, all);
                    Reg::Mul(scale, scale, invWidth, all);
                    Reg::Add(scale, scale, eps, all);
                    Reg::Sqrt(scale, scale, all);
                    Reg::Div(scale, one, scale, all);

                    Reg::Mul(v0, v0, scale, all); Reg::Mul(v0, v0, g0, all);
                    Reg::Cast<half, float, f2h>(h, v0, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + off + 0, h, all);
                    Reg::Mul(v1, v1, scale, all); Reg::Mul(v1, v1, g1, all);
                    Reg::Cast<half, float, f2h>(h, v1, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + off + 64, h, all);
                    Reg::Mul(v2, v2, scale, all); Reg::Mul(v2, v2, g2, all);
                    Reg::Cast<half, float, f2h>(h, v2, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + off + 128, h, all);
                    Reg::Mul(v3, v3, scale, all); Reg::Mul(v3, v3, g3, all);
                    Reg::Cast<half, float, f2h>(h, v3, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + off + 192, h, all);
                }
            } else {
                for (uint16_t row = 0; row < count16; ++row) {
                    const uint32_t off = static_cast<uint32_t>(row) * width;
                    Reg::RegTensor<half> h;
                    Reg::RegTensor<float> val, sq, part, sum, scale, g;
                    Reg::Duplicate(part, 0.0f, all);
                    for (uint16_t col = 0; col < static_cast<uint16_t>(width); col += 64) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + col);
                        Reg::Cast<float, half, h2f>(val, h, all);
                        Reg::Mul(sq, val, val, all);
                        Reg::Add(part, part, sq, all);
                    }
                    Reg::ReduceSum(sum, part, all);
                    Reg::Duplicate(scale, sum, all);
                    Reg::Mul(scale, scale, invWidth, all);
                    Reg::Add(scale, scale, eps, all);
                    Reg::Sqrt(scale, scale, all);
                    Reg::Div(scale, one, scale, all);
                    for (uint16_t col = 0; col < static_cast<uint16_t>(width); col += 64) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, inPtr + off + col);
                        Reg::Cast<float, half, h2f>(val, h, all);
                        Reg::LoadAlign(g, gammaPtr + col);
                        Reg::Mul(val, val, scale, all);
                        Reg::Mul(val, val, g, all);
                        Reg::Cast<half, float, f2h>(h, val, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outPtr + off + col, h, all);
                    }
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(output[start * width], outBuf[slot], count * width);
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}

}
extern "C" __global__ __aicore__ void x90_offset_rmsnorm(GM_ADDR x,GM_ADDR gamma,GM_ADDR z,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(config,tiling);
    if(config.lastDim==256) MainRms::VectorRows<256>(x,gamma,z,config.size/256);
    else if(config.lastDim==2048) MainRms::VectorRows<2048>(x,gamma,z,config.size/2048);
    else LegacyRms(x,gamma,z,workspace,tiling);
}
