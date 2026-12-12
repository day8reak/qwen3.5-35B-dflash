#include "kernel_operator.h"
using namespace AscendC;
namespace {
template<uint32_t K,uint32_t N,bool Reuse>
class EightExperts {
    static constexpr uint32_t W=1024, G=K/256, Rows=Reuse?8:1;
    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> al1,relay;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weight;
    GlobalTensor<float> scale;
    GlobalTensor<int32_t> counts;
    GlobalTensor<float> ts;
    GlobalTensor<half> y;
    __aicore__ inline void loadA(uint32_t row) {
        Nd2NzParams param{};param.ndNum=1;param.nValue=Rows;param.dValue=K;
        param.srcDValue=K;param.dstNzC0Stride=16;param.dstNzNStride=1;
        auto l1=al1.Get<int8_t>();DataCopy(l1,x[row*K],param);PipeBarrier<PIPE_ALL>();
        LoadData(a.Get<int8_t>(),l1,{0,static_cast<uint8_t>(K/32),1,0,0,false,0});PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void product(uint32_t expert,uint32_t g,uint32_t col,uint32_t rowIn){
        auto ca=a.Get<int8_t>();auto cb=b.Get<uint8_t>();auto cc=c.Get<int32_t>();
        for(uint32_t j=0;j<256;j+=128){
            uint32_t kk=g*256+j;uint64_t off=(uint64_t)expert*K*N/2+(uint64_t)(kk/64)*N*32+col*32;
            if constexpr(W==N)LoadData(cb,weight[off],{0,128,1,0,0,false,0});
            else{
                LoadData(cb,weight[off],{0,64,1,0,0,false,0});
                LoadData(cb[32768],weight[off+N*32],{0,64,1,0,0,false,0});
            }
            PipeBarrier<PIPE_ALL>();
            mad_s8s4((__cc__ int32_t*)cc.GetPhyAddr(),(__ca__ int8_t*)ca[kk*16].GetPhyAddr(),(__cb__ void*)cb.GetPhyAddr(),0,16,128,W,0,false,false,j==0);
            PipeBarrier<PIPE_ALL>();
        }
        FixpipeParamsV220 fix{};fix.mSize=rowIn+1;fix.nSize=W;fix.srcStride=16;fix.dstStride=W;fix.quantPre=QuantMode_t::NoQuant;
        Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay.Get<int32_t>()[g*Rows*W],cc,fix);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void runTile(uint32_t expert,uint32_t row,uint32_t col){
        auto dots = ub.Get<int32_t>();
        auto scales = dots[G * W].template ReinterpretCast<float>();
        auto halfOut = dots[2 * G * W].template ReinterpretCast<half>();
        auto tokens = dots[2 * G * W + W].template ReinterpretCast<float>();
        uint32_t rowIn=Reuse?row:0;
        DataCopy(scales, scale[static_cast<uint64_t>(expert) * G * N + col],
                 {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                  static_cast<uint16_t>((N - W) / 8), 0});
        for(uint32_t g=0;g<G;++g)product(expert,g,col,rowIn);
        DataCopy(dots,relay.Get<int32_t>()[rowIn*W],{static_cast<uint16_t>(G),static_cast<uint16_t>(W/8),static_cast<uint16_t>((Rows-1)*W/8),0});
        PipeBarrier<PIPE_ALL>();
        auto dp = (__ubuf__ int32_t*)dots.GetPhyAddr();
        auto sp = (__ubuf__ float*)scales.GetPhyAddr();
        auto yp = (__ubuf__ half*)halfOut.GetPhyAddr();
        auto tp = (__ubuf__ float*)tokens[row].GetPhyAddr();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait cvt={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();Reg::RegTensor<int32_t> dot;Reg::RegTensor<float> tokens,value,ss,prod,acc;Reg::RegTensor<half> out;
            Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(tokens,tp);
            for(uint16_t j=0;j<W;j+=64){
                for(uint16_t g=0;g<G;++g){
                    Reg::DataCopy(dot, dp + g * W + j);
                    Reg::Cast<float,int32_t,cvt>(value, dot, all);
                    Reg::DataCopy(ss, sp + g * W + j);
                    if(g){Reg::Mul(prod,value,ss,all);Reg::Add(acc,acc,prod,all);}else{Reg::Mul(acc,value,ss,all);}
                }
                Reg::Mul(prod,acc,tokens,all);Reg::Cast<half,float,pack>(out,prod,all);Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(yp+j,out,all);
            }
        }
        PipeBarrier<PIPE_ALL>();DataCopy(y[(uint64_t)row*N+col],halfOut,W);PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void run(GM_ADDR xx, GM_ADDR ww,GM_ADDR ss,GM_ADDR count,GM_ADDR token,GM_ADDR yy){
        x.SetGlobalBuffer((__gm__ int8_t*)xx);weight.SetGlobalBuffer((__gm__ uint8_t*)ww);scale.SetGlobalBuffer((__gm__ float*)ss);counts.SetGlobalBuffer((__gm__ int32_t*)count);ts.SetGlobalBuffer((__gm__ float*)token);y.SetGlobalBuffer((__gm__ half*)yy);
        TPipe pipe;pipe.InitBuffer(ub,(2*G*W+W+8+256)*4);pipe.InitBuffer(al1,K*16);pipe.InitBuffer(relay,Rows*W*G*4);pipe.InitBuffer(a,K*16);pipe.InitBuffer(b,65536);pipe.InitBuffer(c,65536);
        auto header=ub.Get<int32_t>()[2*G*W+W];auto countsLocal=header[8];DataCopy(header.template ReinterpretCast<float>(),ts,8);DataCopy(countsLocal,counts,256);PipeBarrier<PIPE_ALL>();
        if constexpr(Reuse)loadA(0);
        uint32_t base=0;
        for(uint32_t i=0;i<256 && base<8;++i){uint32_t n=countsLocal.GetValue(i);
            for(uint32_t row=base;row<base+n;++row){if constexpr(!Reuse)loadA(row);
                for(uint32_t col=0;col<N;col+=W)runTile(i,row,col);
            }
            base+=n;
        }
    }
};
}
extern "C" __global__ __aicore__ void x90_decode_routed_gmm_fp32(GM_ADDR x,GM_ADDR w,GM_ADDR scale,GM_ADDR counts,GM_ADDR tokens,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(t,tiling);
    if(t.k==2048){EightExperts<2048,1024,false> op;op.run(x,w,scale,counts,tokens,y);}
    else{EightExperts<512,2048,false> op;op.run(x,w,scale,counts,tokens,y);}
}
