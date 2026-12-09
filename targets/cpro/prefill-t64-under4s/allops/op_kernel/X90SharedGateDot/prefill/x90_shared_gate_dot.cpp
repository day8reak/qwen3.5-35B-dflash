#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_shared_gate_dot(GM_ADDR x,GM_ADDR w,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(cfg,tiling);
    constexpr uint32_t k=2048;
    GlobalTensor<half> input,weight,output;
    input.SetGlobalBuffer((__gm__ half*)x,cfg.rows*k);
    weight.SetGlobalBuffer((__gm__ half*)w,k);
    output.SetGlobalBuffer((__gm__ half*)y,cfg.rows);
    TPipe pipe;
    if (cfg.rows == 64) {
        // Double-buffer 8 rows (32 KiB x 2 = 64 KiB) + weight FP32 (8 KiB) + vals/out = ~73 KiB <= 128 KiB.
        constexpr uint32_t tileRows = 8;
        constexpr uint32_t tileElems = tileRows * k;
        TBuf<TPosition::VECCALC> memory;
        pipe.InitBuffer(memory, k * sizeof(float) + 2 * tileElems * sizeof(half) + 512);
        auto wf = memory.Get<float>();
        auto xBase = wf[k].ReinterpretCast<half>();
        LocalTensor<half> xBuf[2] = {xBase[0], xBase[tileElems]};
        auto vals = xBase[2 * tileElems].ReinterpretCast<float>();
        auto result = vals[64].ReinterpretCast<half>();
        DataCopy(xBuf[0], weight, k);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(wf, xBuf[0], RoundMode::CAST_NONE, k);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        auto wp = (__ubuf__ float*)wf.GetPhyAddr();
        auto vp = (__ubuf__ float*)vals.GetPhyAddr();
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(xBuf[0], input[0], tileElems);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t t = 0; t < 64 / tileRows; ++t) {
            const uint32_t slot = t & 1;
            if (t + 1 < 64 / tileRows) {
                const uint32_t nextSlot = (t + 1) & 1;
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(xBuf[nextSlot], input[(t + 1) * tileElems], tileElems);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            auto xp = (__ubuf__ half*)xBuf[slot].GetPhyAddr();
            auto outp = vp + t * tileRows;
            __VEC_SCOPE__ {
                auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                      Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                for (uint16_t r = 0; r < static_cast<uint16_t>(tileRows); ++r) {
                    Reg::RegTensor<float> sum, val, wv, prod, red;
                    Reg::RegTensor<half> hv;
                    Reg::Duplicate(sum, 0.0f, all);
                    for (uint16_t col = 0; col < static_cast<uint16_t>(k); col += 64) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, xp + r * k + col);
                        Reg::Cast<float, half, up>(val, hv, all);
                        Reg::DataCopy(wv, wp + col);
                        Reg::Mul(prod, val, wv, all);
                        Reg::Add(sum, sum, prod, all);
                    }
                    Reg::ReduceSum(red, sum, all);
                    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outp + r, red, all);
                }
            }
            SetFlag<HardEvent::V_MTE2>(slot);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        PipeBarrier<PIPE_V>();
        Cast(result, vals, RoundMode::CAST_RINT, 64);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(output, result, 64);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    TBuf<TPosition::VECCALC> memory;
    pipe.InitBuffer(memory, (k*4+128)*sizeof(float));
    auto wf=memory.Get<float>(),xf=wf[k],scratch=xf[k];
    auto xh=scratch[k].ReinterpretCast<half>();
    auto vals=scratch[2*k],one=vals[64];
    auto result=one[16].ReinterpretCast<half>();
    DataCopy(xh,weight,k);PipeBarrier<PIPE_ALL>();
    Cast(wf,xh,RoundMode::CAST_NONE,k);PipeBarrier<PIPE_ALL>();
    for (uint32_t row=0;row<cfg.rows;++row) {
        DataCopy(xh,input[row*k],k);PipeBarrier<PIPE_ALL>();
        Cast(xf,xh,RoundMode::CAST_NONE,k);PipeBarrier<PIPE_V>();
        Mul(xf,xf,wf,k);PipeBarrier<PIPE_V>();
        ReduceSum<float>(one,xf,scratch,k);PipeBarrier<PIPE_ALL>();
        vals.SetValue(row,one.GetValue(0));PipeBarrier<PIPE_ALL>();
    }
    const uint32_t rounded=(cfg.rows+15)/16*16;
    Cast(result,vals,RoundMode::CAST_RINT,rounded);PipeBarrier<PIPE_ALL>();
    if (cfg.rows==64) DataCopy(output,result,64);
    else { DataCopyParams params{1,sizeof(half),0,0};DataCopyPad(output,result,params); }
    PipeBarrier<PIPE_ALL>();
}
