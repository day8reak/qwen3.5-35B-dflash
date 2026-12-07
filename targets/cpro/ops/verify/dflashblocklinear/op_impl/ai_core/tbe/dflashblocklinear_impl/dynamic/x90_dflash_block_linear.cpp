#define COLUMN_TILE 512
#include "kernel_operator.h"
using namespace AscendC;
#ifndef COLUMN_TILE
#define COLUMN_TILE 512
#endif

template<uint32_t K,uint32_t N,uint32_t W=COLUMN_TILE> class Projection {
    static constexpr uint32_t M=16,G=K/256,Rows=16,Ele=Rows*W;
    static constexpr uint32_t Acc=M*W,Dots=Acc,Temp=Dots+Ele,SFloat=Dots+Ele,SHalf=SFloat+G*W,Token=SHalf+G*W/2,End=Token+M;
    TBuf<TPosition::A1> lhs,relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x; GlobalTensor<uint8_t> weight; GlobalTensor<half> scale,y;GlobalTensor<float> ts;
    __aicore__ inline void PackA() {
        auto a=lhs.template Get<int8_t>();
        // L0A uses [M1,K1,16,32]. Pack each group's four M1 planes in that order.
        Nd2NzParams pr{};pr.ndNum=1;pr.nValue=16;pr.dValue=256;pr.srcDValue=K;pr.dstNzC0Stride=16;pr.dstNzNStride=1;
        for(uint32_t g=0;g<G;++g)for(uint32_t m=0;m<M/16;++m)
            DataCopy(a[g*M*256+m*4096],x[(m*16)*K+g*256],pr);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Produce(uint32_t g,LocalTensor<int8_t> a,LocalTensor<uint8_t> b,LocalTensor<int32_t> c,LocalTensor<uint8_t> w1,LocalTensor<int8_t> a1,LocalTensor<int32_t> c1) {
            LoadData(a,a1[g*M*256],{0,M*256/512,1,0,0,false,0});
            LoadData(b,w1[g*128*W],{0,4*(W/16),1,0,0,false,0});
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(),(__ca__ int8_t*)a.GetPhyAddr(),(__cb__ void*)b.GetPhyAddr(),0,M,256,W,0,false,false,true);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            FixpipeParamsV220 fp{};fp.mSize=M;fp.nSize=W;fp.srcStride=M;fp.dstStride=W;fp.quantPre=QuantMode_t::NoQuant;
            Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(c1[(g%2)*M*W],c,fp);
    }
    __aicore__ inline void Project(uint32_t col) {
        auto buf=work.template Get<float>();auto a=a0.template Get<int8_t>();auto b=b0.template Get<uint8_t>();auto c=c0.template Get<int32_t>();
        auto w1=rhs.template Get<uint8_t>();auto a1=lhs.template Get<int8_t>();auto c1=relay.template Get<int32_t>();
        auto sc=buf[SFloat];auto sh=buf[SHalf].template ReinterpretCast<half>();auto dots=buf[Dots].template ReinterpretCast<int32_t>();auto tmp=buf[Dots];
        // K-major I4ZN blocks, each 64 K channels contains N*32 raw bytes.
        for(uint32_t chunk=0;chunk<K/64;++chunk){
            DataCopy(w1[chunk*W*32],weight[(static_cast<uint64_t>(chunk)*N+col)*32],W*32);
        }
        DataCopy(sh,scale[col],{G,W/16,static_cast<uint16_t>((N-W)/16),0});
        PipeBarrier<PIPE_ALL>();Cast(sc,sh,RoundMode::CAST_NONE,G*W);PipeBarrier<PIPE_ALL>();
        Produce(0,a,b,c,w1,a1,c1);PipeBarrier<PIPE_ALL>();
        for(uint32_t g=0;g<G;++g){
            // The next cube/FIX writes the other L1 slot while VECTOR consumes this group.
            if(g+1<G)Produce(g+1,a,b,c,w1,a1,c1);
            for(uint32_t m=0;m<M;m+=Rows){
                auto acc=buf[m*W];if(m){SetFlag<HardEvent::V_MTE1>(EVENT_ID2);WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);SetFlag<HardEvent::V_MTE2>(EVENT_ID2);WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);}DataCopy(dots,c1[(g%2)*M*W+m*W],Ele);
                SetFlag<HardEvent::MTE1_V>(EVENT_ID1);WaitFlag<HardEvent::MTE1_V>(EVENT_ID1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                Cast(tmp,dots,RoundMode::CAST_RINT,Ele);PipeBarrier<PIPE_V>();
                auto product=(g==0)?acc:tmp;
                for(uint32_t j=0;j<W;j+=64)Mul(product[j],tmp[j],sc[g*W+j],64,Rows,{1,1,1,W/8,W/8,0});
                PipeBarrier<PIPE_V>();if(g!=0)Add(acc,acc,tmp,Ele);PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
        auto oh=dots.template ReinterpretCast<half>();auto tokens=buf[Token];
        for(uint32_t m=0;m<M;m+=Rows){auto acc=buf[m*W];
            for(uint32_t j=0;j<Rows;++j)Muls(acc[j*W],acc[j*W],tokens.GetValue(m+j),W);
            PipeBarrier<PIPE_ALL>();Cast(oh,acc,RoundMode::CAST_RINT,Ele);PipeBarrier<PIPE_ALL>();
            DataCopy(y[static_cast<uint64_t>(m)*N+col],oh,{Rows,W/16,0,static_cast<uint16_t>((N-W)/16)});PipeBarrier<PIPE_ALL>();
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR q,GM_ADDR w,GM_ADDR s,GM_ADDR t,GM_ADDR out){
        x.SetGlobalBuffer((__gm__ int8_t*)q);weight.SetGlobalBuffer((__gm__ uint8_t*)w);scale.SetGlobalBuffer((__gm__ half*)s);ts.SetGlobalBuffer((__gm__ float*)t);y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;pipe.InitBuffer(lhs,M*K);pipe.InitBuffer(rhs,K*W/2);pipe.InitBuffer(relay,2*M*W*4);
        pipe.InitBuffer(a0,M*256);pipe.InitBuffer(b0,128*W);pipe.InitBuffer(c0,M*W*4);pipe.InitBuffer(work,End*4);
        auto buf=work.template Get<float>();DataCopy(buf[Token],ts,M);PackA();
        for(uint32_t col=GetBlockIdx()*W;col<N;col+=GetBlockNum()*W)Project(col);
    }
};
extern "C" __global__ __aicore__ void x90_dflash_block_linear(GM_ADDR x,GM_ADDR w,GM_ADDR s,GM_ADDR tok,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(t,tiling);
    if(t.k==2048 && t.n==8192) {
        Projection<2048,8192,256> op;op.Run(x,w,s,tok,y);
    }
    else if(t.k==2048 && t.n==4096) {
        Projection<2048,4096,256> op;op.Run(x,w,s,tok,y);
    }
    else if(t.k==2048 && t.n==256) {
        Projection<2048,256,256> op;op.Run(x,w,s,tok,y);
    }
    else if(t.k==2048 && t.n==512) {
        Projection<2048,512,256> op;op.Run(x,w,s,tok,y);
    }
    else if(t.k==4096 && t.n==2048) {
        Projection<4096,2048,128> op;op.Run(x,w,s,tok,y);
    }

}
