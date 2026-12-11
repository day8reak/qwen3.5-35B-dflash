#ifndef X90_QKV8K_MIXED_S8S4_H
#define X90_QKV8K_MIXED_S8S4_H
#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
template<uint32_t K, uint32_t N>
class Qkv {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ float*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        pipe.InitBuffer(work_, 20480);
        pipe.InitBuffer(lhs_, k_ * 16);
        
        pipe.InitBuffer(relay_, 8*1024*4);
        pipe.InitBuffer(a_, K * 16);
        pipe.InitBuffer(b_, 65536);
        pipe.InitBuffer(c_, 131072);
        PackActivation();
        LoadData(a_.Get<int8_t>(), lhs_.Get<int8_t>(), {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
        tokenValue_ = tokenScale_.GetValue(0);
        for (uint32_t col = GetBlockIdx() * 1024; col < n_; col += GetBlockNum() * 1024) {
            Tile(0, 0, 1, col, n_ - col < 1024 ? n_ - col : 1024);
        }
    }
private:
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::A1> lhs_, relay_;
    TBuf<TPosition::B1> rhs_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<half> scale_;
    GlobalTensor<float> tokenScale_;
    float tokenValue_;
    GlobalTensor<half> y_;
    static constexpr uint32_t k_ = K, n_ = N, groups_ = K / 256;
    __aicore__ inline void PackActivation() {
        Nd2NzParams change{};change.ndNum=1;change.nValue=1;change.dValue=K;
        change.srcDValue=K;change.dstNzC0Stride=16;change.dstNzNStride=1;
        DataCopy(lhs_.Get<int8_t>(),x_,change);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Stream(uint32_t col,uint32_t cols) {
        constexpr uint32_t steps=K/64;
        auto ca=a_.Get<int8_t>();auto cb=b_.Get<uint8_t>();auto cc=c_.Get<int32_t>();
        auto relay=relay_.Get<int32_t>();
        FixpipeParamsV220 fix{};fix.mSize=1;fix.nSize=cols;fix.srcStride=16;fix.dstStride=cols;
        fix.quantPre=QuantMode_t::NoQuant;
        for(uint32_t t=0;t<=steps;++t){
            if(t<steps){
                uint32_t slot=t%2;
                if(t>=2)WaitFlag<HardEvent::M_MTE2>(slot+4);
                uint64_t offset=(uint64_t)t*N*32+col*32;
                LoadData(cb[slot*32768],w_[offset],{0,static_cast<uint8_t>(cols/16),1,0,0,false,0});
                SetFlag<HardEvent::MTE2_M>(slot+4);
            }
            if(t){
                uint32_t step=t-1,slot=step%2,g=step/4,bank=g%2;
                if(step%4==0 && g>=2)WaitFlag<HardEvent::FIX_M>(bank+2);
                WaitFlag<HardEvent::MTE2_M>(slot+4);
                mad_s8s4((__cc__ int32_t*)cc[bank*16*1024].GetPhyAddr(),
                    (__ca__ int8_t*)ca[step*64*16].GetPhyAddr(),(__cb__ void*)cb[slot*32768].GetPhyAddr(),
                    0,16,64,cols,0,false,false,step%4==0);
                SetFlag<HardEvent::M_MTE2>(slot+4);
                if(step%4==3){
                    SetFlag<HardEvent::M_FIX>(bank+2);WaitFlag<HardEvent::M_FIX>(bank+2);
                    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay[g*1024],cc[bank*16*1024],fix);
                    SetFlag<HardEvent::FIX_M>(bank+2);
                }
            }
        }
        WaitFlag<HardEvent::M_MTE2>(4);WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);WaitFlag<HardEvent::FIX_M>(3);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Tile(uint32_t expert, uint32_t row, uint32_t valid,
                                uint32_t col, uint32_t cols) {
        auto work = work_.Get<float>();
        auto dots = work[0].ReinterpretCast<int32_t>();
        auto dotFloat = work[1024];
        auto acc = work[2048];
        auto scaleFloat = work[3072];
        auto scaleHalf = work[4096].ReinterpretCast<half>();
        auto outputHalf = work[4608].ReinterpretCast<half>();
        Stream(col,cols);
        for (uint32_t g = 0; g < groups_; ++g) {
            DataCopy(dots,relay_.Get<int32_t>()[g*1024],cols);
            DataCopy(scaleHalf, scale_[g * n_ + col], cols);
            PipeBarrier<PIPE_ALL>();
            Cast(scaleFloat, scaleHalf, RoundMode::CAST_NONE, cols);
            Cast(dotFloat, dots, RoundMode::CAST_RINT, cols);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t m = 0; m < valid; ++m) {
                Mul(dotFloat[m * cols], dotFloat[m * cols], scaleFloat, cols);
            }
            PipeBarrier<PIPE_ALL>();
            if (g == 0) {
                Muls(acc, dotFloat, 1.0f, cols);
            } else {
                Add(acc, acc, dotFloat, cols);
            }
            PipeBarrier<PIPE_ALL>();
        }
        float ts=tokenValue_;
        Muls(acc,acc,ts,cols);
        PipeBarrier<PIPE_ALL>();
        Cast(outputHalf, acc, RoundMode::CAST_RINT, cols);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < valid; ++m) {
            DataCopy(y_[static_cast<uint64_t>(row + m) * n_ + col], outputHalf[m * cols], cols);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
}
#endif


extern "C" __global__ __aicore__ void x90_exact_lm_head(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if(t.k==2048 && t.n==248320) {
        QkvX90::Qkv<2048,248320> op;
        op.Run(x,w,scale,tokens,y);
    }
}
