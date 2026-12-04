#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr unsigned kHistory=192,kColumns=208,kPitch=256,kRows=64,kGroup=4,kBlockRows=16;
__aicore__ inline unsigned control(GM_ADDR address) {
    GlobalTensor<int32_t> tensor;
    tensor.SetGlobalBuffer((__gm__ int32_t*)address,1);
    return static_cast<unsigned>(tensor.GetValue(0));
}
// Adapt the Target WindowRows register reduction to the two disjoint Draft key ranges.
// Four 64-lane register loads use a padded UB row. GM has exactly 208 real columns.
__simd_vf__ inline void normalize(__ubuf__ half *score,__ubuf__ float *work,uint16_t context,
                                  uint16_t candidates,uint16_t causal,uint16_t first) {
    static constexpr Reg::CastTrait widen={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    auto all=Reg::CreateMask<float>();
    Reg::RegTensor<float> floor,zero,one;
    Reg::Duplicate(floor,-3.402823466e38f,all);
    Reg::Duplicate(zero,0.f,all);
    Reg::Duplicate(one,1.f,all);
    for(uint16_t r=0;r<kGroup;++r) {
        uint16_t query=(first+r)%kBlockRows;
        uint16_t last=(causal && query<candidates)?query:candidates;
        Reg::RegTensor<float> peak=floor,sum=zero;
        for(uint16_t col=0;col<kPitch;col+=64) {
            uint32_t n=col==kHistory?static_cast<uint32_t>(last+1):
                       context>col?static_cast<uint32_t>(context-col):0;
            if(n>64)n=64;
            auto visible=Reg::UpdateMask<float>(n);
            Reg::RegTensor<half> raw;
            Reg::RegTensor<float> f;
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,score+r*kPitch+col);
            Reg::Cast<float,half,widen>(f,raw,all);
            Reg::Muls(f,f,0.08838834764831845f,all);
            Reg::Select(f,f,floor,visible);
            Reg::Max(peak,peak,f,all);
            Reg::DataCopy(work+r*kPitch+col,f,all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE,Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> mx;
        Reg::ReduceMax(mx,peak,all);Reg::Duplicate(mx,mx,all);
        for(uint16_t col=0;col<kPitch;col+=64) {
            Reg::RegTensor<float> f;
            Reg::DataCopy(f,work+r*kPitch+col);
            Reg::Sub(f,f,mx,all);Reg::Exp(f,f,all);
            Reg::Add(sum,sum,f,all);
            Reg::DataCopy(work+r*kPitch+col,f,all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE,Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> den,inv;
        Reg::ReduceSum(den,sum,all);Reg::Duplicate(den,den,all);
        Reg::Div(inv,one,den,all);
        for(uint16_t col=0;col<kPitch;col+=64) {
            Reg::RegTensor<float> f;
            Reg::RegTensor<half> prob;
            Reg::DataCopy(f,work+r*kPitch+col);Reg::Mul(f,f,inv,all);
            Reg::Cast<half,float,narrow>(prob,f,all);
            Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(score+r*kPitch+col,prob,all);
        }
    }
}
}
extern "C" __global__ __aicore__ void draft_window_softmax(GM_ADDR in,GM_ADDR st,GM_ADDR va,GM_ADDR co,GM_ADDR ca,
                                                           GM_ADDR out,GM_ADDR workspace,GM_ADDR tiling) {
    const uint16_t context=control(st)+control(va),candidates=control(co),causal=control(ca);
    GlobalTensor<half> scores,probs;
    scores.SetGlobalBuffer((__gm__ half*)in,8*kRows*kColumns);
    probs.SetGlobalBuffer((__gm__ half*)out,8*kRows*kColumns);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena,kGroup*kPitch*(sizeof(half)+sizeof(float)));
    auto tile=arena.Get<half>();
    auto work=tile[kGroup*kPitch].ReinterpretCast<float>();
    const DataCopyParams from_gm{kGroup,kColumns/16,0,(kPitch-kColumns)/16};
    const DataCopyParams to_gm{kGroup,kColumns/16,(kPitch-kColumns)/16,0};
    for(uint16_t r=0;r<kRows;r+=kGroup) {
        const unsigned offset=(GetBlockIdx()*kRows+r)*kColumns;
        DataCopy(tile,scores[offset],from_gm);PipeBarrier<PIPE_ALL>();
        normalize((__ubuf__ half*)tile.GetPhyAddr(),(__ubuf__ float*)work.GetPhyAddr(),context,candidates,causal,r);
        PipeBarrier<PIPE_ALL>();DataCopy(probs[offset],tile,to_gm);PipeBarrier<PIPE_ALL>();
    }
}
