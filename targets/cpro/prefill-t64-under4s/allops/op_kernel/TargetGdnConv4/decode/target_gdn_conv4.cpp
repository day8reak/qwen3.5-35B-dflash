#include "kernel_operator.h"
using namespace AscendC;
template <uint32_t T, uint32_t ROWS>
__aicore__ inline void Conv(GM_ADDR xa, GM_ADDR wa, GM_ADDR ya) {
    constexpr uint32_t N=ROWS*T, X=ROWS*(T+3), W=ROWS*4;
    GlobalTensor<half> x,w,y;
    x.SetGlobalBuffer((__gm__ half*)xa);
    w.SetGlobalBuffer((__gm__ half*)wa);
    y.SetGlobalBuffer((__gm__ half*)ya);
    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem, 88*1024);
    auto base=mem.Get<float>();
    auto hx=base.ReinterpretCast<half>();
    auto hw=base[1024].ReinterpretCast<half>();
    auto fx=base[2048], fw=base[4096], xx=base[6144], ww=base[7168], acc=base[8192];
    auto ix=base[9216].ReinterpretCast<uint32_t>(), iw=base[13312].ReinterpretCast<uint32_t>();
    for(uint32_t tap=0;tap<4;++tap) for(uint32_t n=0;n<N;++n){
        ix.SetValue(tap*N+n,4*((n/T)*(T+3)+(n%T)+tap));
        iw.SetValue(tap*N+n,4*((n/T)*4+tap));
    }
    PipeBarrier<PIPE_ALL>();
    for(uint32_t ch=0;ch<8192;ch+=ROWS){
        DataCopy(hx,x[ch*(T+3)],X); DataCopy(hw,w[ch*4],W);
        PipeBarrier<PIPE_ALL>();
        Cast(fx,hx,RoundMode::CAST_NONE,X); Cast(fw,hw,RoundMode::CAST_NONE,W);
        Duplicate(acc,0.0f,N);
        PipeBarrier<PIPE_V>();
        for(uint32_t tap=0;tap<4;++tap){
            Gather(xx,fx,ix[tap*N],0,N); Gather(ww,fw,iw[tap*N],0,N);
            PipeBarrier<PIPE_V>();
            Mul(xx,xx,ww,N); PipeBarrier<PIPE_V>(); Add(acc,acc,xx,N); PipeBarrier<PIPE_V>();
        }
        Cast(hx,acc,RoundMode::CAST_RINT,N); PipeBarrier<PIPE_ALL>();
        DataCopy(y[ch*T],hx,N); PipeBarrier<PIPE_ALL>();
    }
}
// One vector covers all 64 time positions for a channel. The four taps
// accumulate in reference order, with one conversion at the output.
__simd_vf__ inline void AccumulateChannels(__ubuf__ float* inputs,__ubuf__ float* weights,__ubuf__ half* outputs,uint16_t channels) {
    auto all=Reg::CreateMask<float>();
    static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    for(uint16_t ch=0;ch<channels;++ch){
        Reg::RegTensor<float> acc,value,weight,product;
        Reg::RegTensor<half> result;
        Reg::Duplicate(acc,0.f,all);
        #pragma unroll
        for(uint16_t tap=0;tap<4;++tap){
            auto p=inputs+ch*67+tap;
            Reg::UnalignRegForLoad align;
            Reg::LoadUnAlignPre(align,p);
            Reg::LoadUnAlign(value,align,p);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(weight,weights+ch*4+tap);
            Reg::Mul(product,value,weight,all);
            Reg::Add(acc,acc,product,all);
        }
        Reg::Cast<half,float,pack>(result,acc,all);
        Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(outputs+ch*64,result,all);
    }
}
__aicore__ inline void PrefillConv(GM_ADDR xa, GM_ADDR wa, GM_ADDR ya) {
    constexpr uint32_t channels=128, elems=channels*67, taps=channels*4;
    GlobalTensor<half> x,w,y;
    x.SetGlobalBuffer((__gm__ half*)xa);w.SetGlobalBuffer((__gm__ half*)wa);y.SetGlobalBuffer((__gm__ half*)ya);
    TPipe pipe;TBuf<TPosition::VECCALC> mem;pipe.InitBuffer(mem,80*1024);
    auto xHalf=mem.Get<half>();auto wHalf=xHalf[elems];
    auto xFloat=xHalf[elems+taps].ReinterpretCast<float>();auto wFloat=xFloat[elems+64];
    auto out=wFloat[taps].ReinterpretCast<half>();
    for(uint32_t start=0;start<8192;start+=channels){
        DataCopy(xHalf,x[start*67],elems);DataCopy(wHalf,w[start*4],taps);PipeBarrier<PIPE_ALL>();
        Cast(xFloat,xHalf,RoundMode::CAST_NONE,elems);Cast(wFloat,wHalf,RoundMode::CAST_NONE,taps);PipeBarrier<PIPE_V>();
        AccumulateChannels((__ubuf__ float*)xFloat.GetPhyAddr(),(__ubuf__ float*)wFloat.GetPhyAddr(),(__ubuf__ half*)out.GetPhyAddr(),channels);
        PipeBarrier<PIPE_ALL>();DataCopy(y[start*64],out,channels*64);PipeBarrier<PIPE_ALL>();
    }
}
__simd_vf__ inline void SumTaps(__ubuf__ float* product,__ubuf__ uint32_t* strides,__ubuf__ half* dest,uint16_t blocks){
    Reg::RegTensor<uint32_t> index;Reg::LoadAlign(index,strides);
    auto mask=Reg::CreateMask<float>();
    static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    for(uint16_t b=0;b<blocks;b++){
        auto p=product+b*256;Reg::RegTensor<float> value,acc;Reg::RegTensor<half> halfOut;
        Reg::Gather(value,p,index,mask);Reg::Duplicate(acc,0.0f);Reg::Add(acc,acc,value,mask);
        for(uint16_t j=1;j<4;j++){Reg::Gather(value,p+j,index,mask);Reg::Add(acc,acc,value,mask);}
        Reg::Cast<half,float,pack>(halfOut,acc,mask);Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(dest+b*64,halfOut,mask);
    }
}
__aicore__ inline void DecodeConv(GM_ADDR xa,GM_ADDR wa,GM_ADDR ya){
    constexpr uint32_t ch=1024, width=ch*4;
    GlobalTensor<half> x,w,y;x.SetGlobalBuffer((__gm__ half*)xa);w.SetGlobalBuffer((__gm__ half*)wa);y.SetGlobalBuffer((__gm__ half*)ya);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf,width*12+ch*2+256);
    auto hx=buf.Get<half>(),hw=hx[width];auto fx=hw[width].ReinterpretCast<float>(),fw=fx[width];auto result=fw[width].ReinterpretCast<half>();
    auto strides=result[ch].ReinterpretCast<uint32_t>();for(uint32_t j=0;j<64;j++)strides.SetValue(j,j*4);PipeBarrier<PIPE_ALL>();
    for(uint32_t addr=0;addr<8192;addr+=ch){
        DataCopy(hx,x[addr*4],width);DataCopy(hw,w[addr*4],width);PipeBarrier<PIPE_ALL>();
        Cast(fx,hx,RoundMode::CAST_NONE,width);Cast(fw,hw,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
        Mul(fx,fx,fw,width);PipeBarrier<PIPE_V>();
        SumTaps((__ubuf__ float*)fx.GetPhyAddr(),(__ubuf__ uint32_t*)strides.GetPhyAddr(),(__ubuf__ half*)result.GetPhyAddr(),ch/64);
        PipeBarrier<PIPE_ALL>();DataCopy(y[addr],result,ch);PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void target_gdn_conv4(GM_ADDR x, GM_ADDR filter, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config,tiling);
    if(config.tokens==64) PrefillConv(x,filter,y); else DecodeConv(x,filter,y);
}
