#include "kernel_operator.h"
using namespace AscendC;
__simd_vf__ inline void Normalize(__ubuf__ half* act,__ubuf__ int8_t* codes,__ubuf__ float* scales,uint16_t rows) {
    auto allH=Reg::CreateMask<uint16_t>();auto all=Reg::CreateMask<float>();
    uint32_t lanes=64;auto bytes=Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait promote={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest={Reg::RegLayout::UNKNOWN,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    Reg::RegTensor<uint16_t> clean;Reg::Duplicate(clean,uint16_t(0x7fff),allH);
    for(uint16_t r=0;r<rows;r++){
        Reg::RegTensor<uint16_t> bits,maximum,reduced;
        Reg::Duplicate(maximum,uint16_t(0),allH);
        for(uint16_t j=0;j<512;j+=128){
            Reg::DataCopy(bits,(__ubuf__ uint16_t*)act+r*512+j);Reg::And(bits,bits,clean,allH);Reg::Max(maximum,maximum,bits,allH);
        }
        Reg::ReduceMax(reduced,maximum,allH);
        Reg::RegTensor<half> v;Reg::RegTensor<float> a,scale,inv,one,limit,zero,den,fp,val;Reg::MaskReg positive;
        Reg::Duplicate((Reg::RegTensor<half>&)maximum,(Reg::RegTensor<half>&)reduced,allH);
        Reg::Cast<float,half,promote>(a,(Reg::RegTensor<half>&)maximum,all);
        Reg::Duplicate(one,1.f,all);Reg::Duplicate(zero,0.f,all);Reg::Duplicate(limit,127.f,all);
        Reg::Muls(scale,a,1.f/127.f,all);Reg::DataCopy<float,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scales+r,scale,all);
        Reg::Compare<float,CMPMODE::GT>(positive,a,zero,all);Reg::Select(den,a,one,positive);Reg::Div(inv,limit,den,all);
        for(uint16_t j=0;j<512;j+=64){
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(v,act+r*512+j);
            Reg::Cast<float,half,promote>(fp,v,all);Reg::Mul(val,fp,inv,all);
            Reg::RegTensor<int32_t> q;Reg::Cast<int32_t,float,nearest>(q,val,all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q,(Reg::RegTensor<uint32_t>&)q);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q,(Reg::RegTensor<uint16_t>&)q);
            Reg::DataCopy(codes+r*512+j,(Reg::RegTensor<int8_t>&)q,bytes);
        }
    }
}
extern "C" __global__ __aicore__ void x90_swiglu_quant(GM_ADDR input,GM_ADDR output,GM_ADDR scaling,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(config,tiling);const uint32_t cols=512,rows=8,tile=cols*rows;
    GlobalTensor<half> x;GlobalTensor<int8_t> y;GlobalTensor<float> scales;
    x.SetGlobalBuffer((__gm__ half*)input);y.SetGlobalBuffer((__gm__ int8_t*)output);scales.SetGlobalBuffer((__gm__ float*)scaling);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf,17*tile+32);
    auto gate=buf.Get<float>(),up=gate[tile],act=up[tile];auto gh=act[tile].ReinterpretCast<half>(),uh=gh[tile];
    auto codes=uh[tile].ReinterpretCast<int8_t>();auto localSc=codes[tile].ReinterpretCast<float>();
    for(uint32_t t=0;t<config.rows;t+=rows){
        uint32_t r=config.rows-t<rows?config.rows-t:rows;uint32_t n=r*cols;
        DataCopyParams planar{(uint16_t)r,(uint16_t)(cols/16),(uint16_t)(cols/16),0};
        DataCopy(gh,x[t*cols*2],planar);DataCopy(uh,x[t*cols*2+cols],planar);PipeBarrier<PIPE_ALL>();
        Cast(gate,gh,RoundMode::CAST_NONE,n);Cast(up,uh,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
        Muls(act,gate,-1.f,n);Exp(act,act,n);Adds(act,act,1.f,n);Div(act,gate,act,n);Mul(act,act,up,n);
        Cast(gh,act,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
        Normalize((__ubuf__ half*)gh.GetPhyAddr(),(__ubuf__ int8_t*)codes.GetPhyAddr(),(__ubuf__ float*)localSc.GetPhyAddr(),r);
        PipeBarrier<PIPE_ALL>();DataCopy(y[t*cols],codes,n);DataCopyExtParams sp{1,r*4,0,0,0};DataCopyPad(scales[t],localSc,sp);PipeBarrier<PIPE_ALL>();
    }
}
