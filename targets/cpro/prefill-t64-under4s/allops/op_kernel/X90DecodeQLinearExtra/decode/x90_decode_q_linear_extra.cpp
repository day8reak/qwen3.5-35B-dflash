#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
template<uint32_t K,uint32_t N>
class Qkv {
    static constexpr uint32_t W = N < 1024 ? N : 1024;
    static constexpr uint32_t G = K/256;
    static constexpr uint32_t Batch = G*W*128<=262144 ? G : 262144/(W*128);
    static constexpr uint32_t Span=W>512 ? 128 : 256;
    static constexpr uint32_t H=G<8?G:8;
    static constexpr uint32_t Bytes=(G+H+1)*W*4;
    static_assert(Bytes<=131072,"KirinX90 128 KiB Unified Buffer");
    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> weights;
    TBuf<TPosition::A2> aa;
    TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cc;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> w;
    GlobalTensor<half> scale,y;
    GlobalTensor<float> tokens;
    __aicore__ inline void Project(uint32_t col,float token){
        auto a=aa.Get<int8_t>(); auto b=bb.Get<uint8_t>(); auto c=cc.Get<int32_t>();
        auto w1=weights.Get<uint8_t>(); auto c1=relay.Get<int32_t>();
        auto rows=work.Get<float>();auto scales=rows[H*W];auto acc=rows[(H+G)*W];
        auto halfscale=rows.template ReinterpretCast<half>();auto output=halfscale;
        DataCopy(halfscale,scale[col],{static_cast<uint16_t>(G),static_cast<uint16_t>(W/16),static_cast<uint16_t>((N-W)/16),0});
        PipeBarrier<PIPE_ALL>();Cast(scales,halfscale,RoundMode::CAST_NONE,G*W);
        FixpipeParamsV220 fp{};fp.nSize=W;fp.mSize=1;fp.srcStride=16;fp.dstStride=W;fp.quantPre=QuantMode_t::NoQuant;
        for(uint32_t group=0;group<G;group+=Batch){
            DataCopy(w1,w[(group*4*N+col)*32],{static_cast<uint16_t>(Batch*4),static_cast<uint16_t>(W),static_cast<uint16_t>(N-W),0});PipeBarrier<PIPE_ALL>();
            if constexpr(N==32){
                LoadData(b,w1,{0,static_cast<uint8_t>(G*W/4),1,0,0,false,0});PipeBarrier<PIPE_ALL>();
            }
            for(uint32_t g=group;g<group+Batch;++g){
                for(uint32_t sub=0;sub<256;sub+=Span){
                    if constexpr(N!=32)LoadData(b,w1[((g-group)*256+sub)*W/2],{0,static_cast<uint8_t>((Span/64)*(W/16)),1,0,0,false,0});PipeBarrier<PIPE_ALL>();
                    mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(),(__ca__ int8_t*)a[(g*256+sub)*16].GetPhyAddr(),(__cb__ void*)b[N==32 ? g*W*128 : 0].GetPhyAddr(),0,16,Span,W,0,false,false,sub==0);PipeBarrier<PIPE_ALL>();
                }
                Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(c1[g*W],c,fp);PipeBarrier<PIPE_ALL>();
            }
        }
        auto dots=rows.template ReinterpretCast<int32_t>();
        for(uint32_t start=0;start<G;start+=H){
            DataCopy(dots,c1[start*W],H*W);PipeBarrier<PIPE_ALL>();
            Cast(rows,dots,RoundMode::CAST_RINT,H*W);PipeBarrier<PIPE_V>();Mul(rows,rows,scales[start*W],H*W);PipeBarrier<PIPE_V>();
            for(uint32_t h=0;h<H;++h){
                if(start+h==0)Muls(acc,rows,1.0f,W);else Add(acc,acc,rows[h*W],W);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
        Muls(acc,acc,token,W);PipeBarrier<PIPE_V>();Cast(output,acc,RoundMode::CAST_RINT,W);PipeBarrier<PIPE_ALL>();
        DataCopy(y[col],output,W);PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void Run(GM_ADDR xp,GM_ADDR wp,GM_ADDR sp,GM_ADDR tp,GM_ADDR yp) {
        x.SetGlobalBuffer((__gm__ int8_t*)xp);w.SetGlobalBuffer((__gm__ uint8_t*)wp);
        scale.SetGlobalBuffer((__gm__ half*)sp);tokens.SetGlobalBuffer((__gm__ float*)tp);y.SetGlobalBuffer((__gm__ half*)yp);
        TPipe pipe;pipe.InitBuffer(lhs,K*16);pipe.InitBuffer(weights,Batch*W*128);pipe.InitBuffer(relay,G*W*4);
        pipe.InitBuffer(aa,K*16);pipe.InitBuffer(bb,N==32 ? K*W/2 : Span*W/2);pipe.InitBuffer(cc,W*64);pipe.InitBuffer(work,Bytes);
        auto l1=lhs.Get<int8_t>();DataCopy(l1,x,{static_cast<uint16_t>(K/32),1,0,15});PipeBarrier<PIPE_ALL>();
        LoadData(aa.Get<int8_t>(),l1,{0,static_cast<uint8_t>(K/32),1,0,0,false,0});PipeBarrier<PIPE_ALL>();
        float token=tokens.GetValue(0);
        for(uint32_t col=0;col<N;col+=W)Project(col,token);
    }
};
}
extern "C" __global__ __aicore__ void x90_decode_q_linear_extra(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 32) {
        QkvX90::Qkv<2048, 32> op;
        op.Run(x, w, scale, tokens, y);
    } else if (t.k == 2048 && t.n == 512) {
        QkvX90::Qkv<2048, 512> op;
        op.Run(x, w, scale, tokens, y);
    } else if (t.k == 512 && t.n == 2048) {
        QkvX90::Qkv<512, 2048> op;
        op.Run(x, w, scale, tokens, y);
    } else if (t.k == 4096 && t.n == 2048) {
        QkvX90::Qkv<4096, 2048> op;
        op.Run(x, w, scale, tokens, y);
    }
}
