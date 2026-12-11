#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
template<uint32_t K,uint32_t N>
class Qkv {
    static constexpr uint32_t W=N<1024?N:1024, G=K/256, Span=W<=512?256:128;
    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> lhs,relay;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weight;
    GlobalTensor<half> scale,y;
    GlobalTensor<float> token;
    __aicore__ inline void Group(uint32_t g,uint32_t col) {
        auto ca=a.Get<int8_t>();auto cb=b.Get<uint8_t>();auto cc=c.Get<int32_t>();
        for(uint32_t j=0;j<256;j+=Span){
            uint32_t k=g*256+j;
            // Each I4ZN K64 x N16 fragment is 512 bytes.
            if constexpr(false && N==8192){
                uint32_t off=((col/W)*(K/64)+k/64)*W*32;
                LoadData(cb,weight[off],{0,static_cast<uint8_t>(Span*W/1024),1,0,0,false,0});
            }else if constexpr(W==N){
                LoadData(cb,weight[(k/64)*N*32],{0,static_cast<uint8_t>(Span*W/1024),1,0,0,false,0});
            }else{
                for(uint32_t f=0;f<Span/64;++f)
                    LoadData(cb[f*W*32],weight[((k/64+f)*N+col)*32],{0,static_cast<uint8_t>(W/16),1,0,0,false,0});
            }
            PipeBarrier<PIPE_ALL>();
            mad_s8s4((__cc__ int32_t*)cc.GetPhyAddr(),(__ca__ int8_t*)ca[k*16].GetPhyAddr(),
                (__cb__ void*)cb.GetPhyAddr(),0,16,Span,W,0,false,false,j==0);
            PipeBarrier<PIPE_ALL>();
        }
        FixpipeParamsV220 fix{};fix.mSize=1;fix.nSize=W;fix.srcStride=16;fix.dstStride=W;fix.quantPre=QuantMode_t::NoQuant;
        Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay.Get<int32_t>()[g*W],cc,fix);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Tile(uint32_t col){
        auto dots=ub.Get<int32_t>();auto scales=dots[G*W].template ReinterpretCast<half>();
        auto out=scales[G*W];auto t=out[W].template ReinterpretCast<float>();
        DataCopy(scales,scale[col],{static_cast<uint16_t>(G),static_cast<uint16_t>(W/16),static_cast<uint16_t>((N-W)/16),0});
        for(uint32_t g=0;g<G;++g)Group(g,col);
        DataCopy(dots,relay.Get<int32_t>(),{static_cast<uint16_t>(G),static_cast<uint16_t>(W/8),0,0});
        PipeBarrier<PIPE_ALL>();
        auto dp=(__ubuf__ int32_t*)dots.GetPhyAddr();auto sp=(__ubuf__ half*)scales.GetPhyAddr();
        auto yp=(__ubuf__ half*)out.GetPhyAddr();auto tp=(__ubuf__ float*)t.GetPhyAddr();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait cvt={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait up={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            auto mask=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
            Reg::RegTensor<int32_t> dot;Reg::RegTensor<float> val,gs,prod,acc,ts;
            Reg::RegTensor<half> raw,res;Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(ts,tp);
            for(uint16_t j=0;j<W;j+=64){
                for(uint16_t g=0;g<G;++g){
                    Reg::DataCopy(dot,dp+g*W+j);Reg::Cast<float,int32_t,cvt>(val,dot,mask);
                    Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,sp+g*W+j);Reg::Cast<float,half,up>(gs,raw,mask);
                    if(g){Reg::Mul(prod,val,gs,mask);Reg::Add(acc,acc,prod,mask);}else{Reg::Mul(acc,val,gs,mask);}
                }
                Reg::Mul(prod,acc,ts,mask);Reg::Cast<half,float,pack>(res,prod,mask);
                Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(yp+j,res,mask);
            }
        }
        PipeBarrier<PIPE_ALL>();DataCopy(y[col],out,W);PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR xx,GM_ADDR ww,GM_ADDR ss,GM_ADDR tt,GM_ADDR yy){
        x.SetGlobalBuffer((__gm__ int8_t*)xx);weight.SetGlobalBuffer((__gm__ uint8_t*)ww);
        scale.SetGlobalBuffer((__gm__ half*)ss);token.SetGlobalBuffer((__gm__ float*)tt);y.SetGlobalBuffer((__gm__ half*)yy);
        TPipe pipe;pipe.InitBuffer(ub,6*G*W+2*W+32);pipe.InitBuffer(lhs,K*16);pipe.InitBuffer(relay,G*W*4);
        pipe.InitBuffer(a,K*16);pipe.InitBuffer(b,65536);pipe.InitBuffer(c,W*64);
        DataCopy(lhs.Get<int8_t>(),x,{static_cast<uint16_t>(K/32),1,0,15});PipeBarrier<PIPE_ALL>();
        LoadData(a.Get<int8_t>(),lhs.Get<int8_t>(),{0,static_cast<uint8_t>(K/32),1,0,0,false,0});
        auto ts=ub.Get<int32_t>()[G*W].template ReinterpretCast<half>()[G*W+W].template ReinterpretCast<float>();
        ts.SetValue(0,token.GetValue(0));PipeBarrier<PIPE_ALL>();
        for(uint32_t col=GetBlockIdx()*W;col<N;col+=GetBlockNum()*W)Tile(col);
    }
};
}

extern "C" __global__ __aicore__ void x90_decode_q_linear(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if(t.k==2048 && t.n==8192){
        QkvX90::Qkv<2048,8192> op;op.Run(x,w,scale,tokens,y);
    } else if(t.k==2048 && t.n==4096){
        QkvX90::Qkv<2048,4096> op;op.Run(x,w,scale,tokens,y);
    } else if(t.k==4096 && t.n==2048){
        QkvX90::Qkv<4096,2048> op;op.Run(x,w,scale,tokens,y);
    } else if(t.k==2048 && t.n==256){
        QkvX90::Qkv<2048,256> op;op.Run(x,w,scale,tokens,y);
    } else if(t.k==2048 && t.n==512){
        QkvX90::Qkv<2048,512> op;op.Run(x,w,scale,tokens,y);
    }
}
