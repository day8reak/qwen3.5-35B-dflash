#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t channels=8192, tile=128, tokens=64, history=4;

// Tile consecutive channels. Each projected input and result stays in the original
// [token, channel] order, including the four taps that cross a request block boundary.
__simd_vf__ inline void FourTaps(__ubuf__ float* joined, __ubuf__ float* filter, __ubuf__ half* output) {
    auto mask=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,
                                         Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    for (uint16_t col=0; col<tile; col+=64) {
        Reg::RegTensor<float> weights[4];
        for (uint16_t tap=0; tap<4; ++tap) Reg::DataCopy(weights[tap],filter+tap*tile+col);
        for (uint16_t t=0; t<tokens; ++t) {
            Reg::RegTensor<float> acc, sample, term;
            Reg::Duplicate(acc,0.0f,mask);
            #pragma unroll
            for (uint16_t tap=0; tap<4; ++tap) {
                Reg::DataCopy(sample,joined+(t+1+tap)*tile+col);
                Reg::Mul(term,sample,weights[tap],mask);
                Reg::Add(acc,acc,term,mask);
            }
            Reg::RegTensor<half> result;
            Reg::Cast<half,float,pack>(result,acc,mask);
            Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(output+t*tile+col,result,mask);
        }
    }
}
}
extern "C" __global__ __aicore__ void x90_prefill_conv_state(GM_ADDR projected,GM_ADDR prior,
    GM_ADDR filter,GM_ADDR length,GM_ADDR result,GM_ADDR state,GM_ADDR workspace,GM_ADDR tiling) {
    GlobalTensor<half> x,prev,w,y,next;
    GlobalTensor<int16_t> validLength;
    x.SetGlobalBuffer((__gm__ half*)projected); prev.SetGlobalBuffer((__gm__ half*)prior);
    w.SetGlobalBuffer((__gm__ half*)filter); y.SetGlobalBuffer((__gm__ half*)result);
    next.SetGlobalBuffer((__gm__ half*)state); validLength.SetGlobalBuffer((__gm__ int16_t*)length);
    const int32_t valid=validLength.GetValue(0);
    if (valid<0 || valid>static_cast<int32_t>(tokens)) return;
    TPipe pipe; TBuf<TPosition::VECCALC> mem; pipe.InitBuffer(mem,96*1024);
    auto input=mem.Get<half>();
    auto filterHalf=input[(tokens+history)*tile], saveHalf=filterHalf[history*tile];
    auto resultHalf=saveHalf[history*tile];
    auto prevFloat=resultHalf[tokens*tile].ReinterpretCast<float>();
    auto weightFloat=prevFloat[history*tile], byTap=weightFloat[history*tile], joined=byTap[history*tile];
    auto deinterleave=joined[(tokens+history)*tile].ReinterpretCast<uint32_t>();
    auto commit=deinterleave[history*tile];
    for (uint32_t c=0;c<tile;++c) {
        for (uint32_t j=0;j<history;++j) {
            deinterleave.SetValue(j*tile+c,4*(history*c+j));
            const auto time=static_cast<uint32_t>(valid)+j;
            const uint32_t from=time<history ? c*history+time : history*tile+(time-history)*tile+c;
            commit.SetValue(c*history+j,2*from);
        }
    }
    PipeBarrier<PIPE_ALL>();
    const DataCopyParams readRows{tokens,tile/16,(channels-tile)/16,0};
    const DataCopyParams writeRows{tokens,tile/16,0,(channels-tile)/16};
    for (uint32_t c=0;c<channels;c+=tile) {
        DataCopy(input,prev[c*history],tile*history);
        DataCopy(input[history*tile],x[c],readRows);
        DataCopy(filterHalf,w[c*history],tile*history);
        PipeBarrier<PIPE_ALL>();
        Gather(saveHalf,input,commit,0,tile*history);
        Cast(prevFloat,input,RoundMode::CAST_NONE,tile*history);
        Cast(weightFloat,filterHalf,RoundMode::CAST_NONE,tile*history);
        Cast(joined[history*tile],input[history*tile],RoundMode::CAST_NONE,tile*tokens);
        PipeBarrier<PIPE_V>();
        Gather(joined,prevFloat,deinterleave,0,tile*history);
        Gather(byTap,weightFloat,deinterleave,0,tile*history);
        PipeBarrier<PIPE_V>();
        FourTaps((__ubuf__ float*)joined.GetPhyAddr(),(__ubuf__ float*)byTap.GetPhyAddr(),
                 (__ubuf__ half*)resultHalf.GetPhyAddr());
        PipeBarrier<PIPE_ALL>();
        DataCopy(next[c*history],saveHalf,tile*history);
        DataCopy(y[c],resultHalf,writeRows);
        PipeBarrier<PIPE_ALL>();
    }
}
