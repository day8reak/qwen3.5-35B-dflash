#include "kernel_operator.h"
using namespace AscendC;
namespace {
// Row 8*token+rank retains the router's original score order. W13 reads
// a shared source row per token while W2 reads the routed rows produced after Swiglu.
template<uint32_t K, uint32_t N>
class RoutedBlock {
    static constexpr uint32_t G = K / 256, Slice = 131072 / N;
    static constexpr uint32_t Lanes = 8;
    static constexpr uint32_t Tokens = 16, Choices = 8, Experts = 256;
    static constexpr uint32_t Slots = Tokens * Choices;
    static constexpr uint32_t SourceRows = K == 2048 ? Tokens : Slots;

    __aicore__ static inline uint32_t sourceRow(uint32_t slot) {
        return K == 2048 ? slot / Choices : slot;
    }
    static constexpr uint32_t Header = 3 * G * N + N;
    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weights;
    GlobalTensor<uint64_t> scales;
    GlobalTensor<int32_t> experts;
    GlobalTensor<float> tokens;
    GlobalTensor<half> y;

    __aicore__ inline void pack(uint32_t lane, uint32_t row) {
        // Each 32-byte C0 lives in one M lane of the native 16-row tile.
        DataCopy(lhs.Get<int8_t>()[lane * 32], x[sourceRow(row)*K],
                 {static_cast<uint16_t>(K/32), 1, 0, 15});
    }
    __aicore__ inline void loadA() {
        PipeBarrier<PIPE_ALL>();
        LoadData(a.Get<int8_t>(),lhs.Get<int8_t>(),{0,static_cast<uint8_t>(K/32),1,0,0,false,0});
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void products(uint32_t expert, uint32_t lanes) {
        auto ca=a.Get<int8_t>(); auto cb=b.Get<uint8_t>(); auto cc=c.Get<int32_t>();
        for (uint32_t g=0; g<G; ++g) {
            for (uint32_t j=0; j<256; j+=Slice) {
                uint32_t kk=256*g+j;
                uint64_t off=(uint64_t)expert*K*N/2 + (uint64_t)(kk/64)*N*32;
                LoadData(cb,weights[off],{0,128,1,0,0,false,0});
                PipeBarrier<PIPE_ALL>();
                mad_s8s4((__cc__ int32_t*)cc.GetPhyAddr(),(__ca__ int8_t*)ca[kk*16].GetPhyAddr(),
                         (__cb__ void*)cb.GetPhyAddr(),0,16,Slice,N,0,false,false,j==0);
                PipeBarrier<PIPE_ALL>();
            }
            FixpipeParamsV220 fix{}; fix.mSize=lanes; fix.nSize=N; fix.srcStride=16;
            fix.dstStride=N; fix.quantPre=QuantMode_t::NoQuant;
            Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay.Get<int32_t>()[g*Lanes*N],cc,fix);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void finish(uint32_t lane, uint32_t row) {
        auto dots=ub.Get<int32_t>();
        auto packed=dots[G*N].template ReinterpretCast<uint64_t>();
        auto out=dots[3*G*N].template ReinterpretCast<half>();
        auto header=dots[Header].template ReinterpretCast<float>();
        DataCopy(dots,relay.Get<int32_t>()[lane*N],
                 {static_cast<uint16_t>(G),static_cast<uint16_t>(N/8),static_cast<uint16_t>((Lanes-1)*N/8),0});
        PipeBarrier<PIPE_ALL>();
        auto dp=(__ubuf__ int32_t*)dots.GetPhyAddr(); auto sp=(__ubuf__ float*)packed.GetPhyAddr();
        auto yp=(__ubuf__ half*)out.GetPhyAddr(); auto tp=(__ubuf__ float*)header[sourceRow(row)].GetPhyAddr();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait cvt={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait packHalf={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
            Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> ts,val,scale,discard,prd,acc;
            Reg::RegTensor<half> result;
            Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(ts,tp);
            for(uint16_t j=0;j<N;j+=64) {
                for(uint16_t g=0;g<G;++g) {
                    Reg::DataCopy(dot,dp+g*N+j);
                    Reg::Cast<float,int32_t,cvt>(val,dot,all);
                    Reg::DataCopy<float,Reg::LoadDist::DIST_DINTLV_B32>(scale,discard,sp+2*(g*N+j));
                    if(g) {Reg::Mul(prd,val,scale,all); Reg::Add(acc,acc,prd,all);}
                    else {Reg::Mul(acc,val,scale,all);}
                }
                Reg::Mul(prd,acc,ts,all); Reg::Cast<half,float,packHalf>(result,prd,all);
                Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(yp+j,result,all);
            }
        }
        PipeBarrier<PIPE_ALL>(); DataCopy(y[row*N],out,N); PipeBarrier<PIPE_ALL>();
    }
public:
    __aicore__ inline void run(GM_ADDR xx,GM_ADDR w,GM_ADDR s,GM_ADDR cc,GM_ADDR tt,GM_ADDR yy) {
        x.SetGlobalBuffer((__gm__ int8_t*)xx); weights.SetGlobalBuffer((__gm__ uint8_t*)w);
        scales.SetGlobalBuffer((__gm__ uint64_t*)s); experts.SetGlobalBuffer((__gm__ int32_t*)cc);
        tokens.SetGlobalBuffer((__gm__ float*)tt); y.SetGlobalBuffer((__gm__ half*)yy);
        TPipe pipe; pipe.InitBuffer(ub,(Header+SourceRows+Slots+Experts+Slots)*sizeof(int32_t)); pipe.InitBuffer(lhs,K*16);
        pipe.InitBuffer(relay,Lanes*N*G*4); pipe.InitBuffer(a,K*16); pipe.InitBuffer(b,65536);
        pipe.InitBuffer(c,16*N*4);
        auto tokenScale=ub.Get<int32_t>()[Header];
        auto ids=tokenScale[SourceRows];
        auto heads=ids[Slots];
        auto links=heads[Experts];
        DataCopy(tokenScale.template ReinterpretCast<float>(),tokens,SourceRows);
        DataCopy(ids,experts,Slots);
        Duplicate(heads,static_cast<int32_t>(0),Experts);
        PipeBarrier<PIPE_ALL>();
        // Reverse insertion gives each expert ascending token order just like the
        // original dense occupancy table, with the same eight-lane Cube tile groups.
        for (int32_t slot=Slots-1; slot>=0; --slot) {
            uint32_t expert=static_cast<uint32_t>(ids.GetValue(slot));
            if (expert>=Experts) return;
            links.SetValue(slot,heads.GetValue(expert));
            heads.SetValue(expert,slot+1);
        }
        uint32_t slots[Tokens];
        for (uint32_t expert=0; expert<Experts; ++expert) {
            uint32_t size=0;
            for (int32_t link=heads.GetValue(expert); link; link=links.GetValue(link-1)) {
                if (size==Tokens) return;
                slots[size++]=link-1;
            }
            if (!size) continue;
            auto scale=ub.Get<int32_t>()[G*N].template ReinterpretCast<uint64_t>();
            DataCopy(scale,scales[(uint64_t)expert*G*N],G*N);
            for (uint32_t i=0; i<size; i+=Lanes) {
                const uint32_t active=size-i<Lanes ? size-i : Lanes;
                for(uint32_t lane=0;lane<active;++lane) pack(lane,slots[i+lane]);
                loadA(); products(expert,active);
                for(uint32_t lane=0;lane<active;++lane) finish(lane,slots[i+lane]);
            }
        }
    }
};
}
extern "C" __global__ __aicore__ void x90_verify_routed_top8(
    GM_ADDR x,GM_ADDR w,GM_ADDR s,GM_ADDR c,GM_ADDR t,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(shape,tiling);
    if(shape.k==2048) {RoutedBlock<2048,1024> op; op.run(x,w,s,c,t,y);}
    else {RoutedBlock<512,2048> op; op.run(x,w,s,c,t,y);}
}
