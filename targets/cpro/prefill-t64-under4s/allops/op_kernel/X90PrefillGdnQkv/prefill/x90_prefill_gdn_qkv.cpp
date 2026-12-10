#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t channels=8192, tile=128, tokens=64, history=4;

// Fused 4-tap depthwise conv + SiLU with sliding 4-row register window.
// Rounds conv output to FP16 in registers before SiLU to match FourTaps + SiluPatch bit-for-bit.
__simd_vf__ inline void FourTapsSilu(__ubuf__ float* histFloat, __ubuf__ half* curHalf,
                                     __ubuf__ float* filter, __ubuf__ half* output) {
    auto mask=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait promote={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,
                                             Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait pack={Reg::RegLayout::ZERO,Reg::SatMode::SAT,
                                          Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    for (uint16_t col = 0; col < static_cast<uint16_t>(tile); col += 64) {
        Reg::RegTensor<float> w0, w1, w2, w3;
        Reg::DataCopy(w0, filter + 0*tile + col);
        Reg::DataCopy(w1, filter + 1*tile + col);
        Reg::DataCopy(w2, filter + 2*tile + col);
        Reg::DataCopy(w3, filter + 3*tile + col);
        // Prime sliding window with history taps 1, 2, 3 (t=0 uses hist[1], hist[2], hist[3], cur[0]).
        Reg::RegTensor<float> s0, s1, s2, s3;
        Reg::DataCopy(s0, histFloat + 1*tile + col);
        Reg::DataCopy(s1, histFloat + 2*tile + col);
        Reg::DataCopy(s2, histFloat + 3*tile + col);
        for (uint16_t t = 0; t < static_cast<uint16_t>(tokens); ++t) {
            Reg::RegTensor<half> hIn, hConv, hOut;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hIn, curHalf + t*tile + col);
            Reg::Cast<float, half, promote>(s3, hIn, mask);
            Reg::RegTensor<float> acc, term, denom;
            Reg::Mul(acc, s0, w0, mask);
            Reg::Mul(term, s1, w1, mask); Reg::Add(acc, acc, term, mask);
            Reg::Mul(term, s2, w2, mask); Reg::Add(acc, acc, term, mask);
            Reg::Mul(term, s3, w3, mask); Reg::Add(acc, acc, term, mask);
            // Match exact FP16 conv rounding boundary before SiLU.
            Reg::Cast<half, float, pack>(hConv, acc, mask);
            Reg::Cast<float, half, promote>(acc, hConv, mask);
            Reg::Muls(denom, acc, -1.0f, mask);
            Reg::Exp(denom, denom, mask);
            Reg::Adds(denom, denom, 1.0f, mask);
            Reg::Div(acc, acc, denom, mask);
            Reg::Cast<half, float, pack>(hOut, acc, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(output + t*tile + col, hOut, mask);
            s0 = s1;
            s1 = s2;
            s2 = s3;
        }
    }
}

__aicore__ inline void FetchGdnQkvTile(uint32_t c, uint32_t slot, uint32_t histElems,
                                       const DataCopyParams& readRows,
                                       LocalTensor<half> (&input)[2], LocalTensor<half> (&filterHalf)[2],
                                       GlobalTensor<half> prev, GlobalTensor<half> x, GlobalTensor<half> w) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    DataCopy(input[slot], prev[c * history], histElems);
    DataCopy(input[slot][histElems], x[c], readRows);
    DataCopy(filterHalf[slot], w[c * history], histElems);
    SetFlag<HardEvent::MTE2_V>(slot);
}
}
extern "C" __global__ __aicore__ void x90_prefill_gdn_qkv(GM_ADDR projected,GM_ADDR prior,
    GM_ADDR filter,GM_ADDR length,GM_ADDR query,GM_ADDR key,GM_ADDR value,GM_ADDR state,GM_ADDR workspace,GM_ADDR tiling) {
    GlobalTensor<half> x,prev,w,q,k,v,next;
    GlobalTensor<int16_t> validLength;
    x.SetGlobalBuffer((__gm__ half*)projected); prev.SetGlobalBuffer((__gm__ half*)prior);
    w.SetGlobalBuffer((__gm__ half*)filter); q.SetGlobalBuffer((__gm__ half*)query);
    k.SetGlobalBuffer((__gm__ half*)key); v.SetGlobalBuffer((__gm__ half*)value);
    next.SetGlobalBuffer((__gm__ half*)state); validLength.SetGlobalBuffer((__gm__ int16_t*)length);
    const int32_t valid=validLength.GetValue(0);
    if (valid<0 || valid>static_cast<int32_t>(tokens)) return;
    // Double-buffered UB layout (~84 KiB <= 128 KiB):
    // 2 * input[(64+4)*128 half] = 34,816 B
    // 2 * filterHalf[4*128 half] = 2,048 B
    // 2 * saveHalf[4*128 half]   = 2,048 B
    // 2 * resultHalf[64*128 half]= 32,768 B
    // V-private scratch: prevFloat(2K) + weightFloat(2K) + byTap(2K) + histFloat(2K) + deinterleave(2K) + commit(2K) = 12,288 B
    // Total = 83,968 B (82 KiB)
    constexpr uint32_t inElems = (tokens + history) * tile;
    constexpr uint32_t histElems = history * tile;
    constexpr uint32_t outElems = tokens * tile;
    TPipe pipe; TBuf<TPosition::VECCALC> mem; pipe.InitBuffer(mem, 86 * 1024);
    auto base = mem.Get<half>();
    LocalTensor<half> input[2] = {base[0], base[inElems]};
    LocalTensor<half> filterHalf[2] = {base[2 * inElems], base[2 * inElems + histElems]};
    LocalTensor<half> saveHalf[2] = {base[2 * inElems + 2 * histElems], base[2 * inElems + 3 * histElems]};
    LocalTensor<half> resultHalf[2] = {base[2 * inElems + 4 * histElems], base[2 * inElems + 4 * histElems + outElems]};
    auto prevFloat = resultHalf[1][outElems].ReinterpretCast<float>();
    auto weightFloat = prevFloat[histElems];
    auto byTap = weightFloat[histElems];
    auto histFloat = byTap[histElems];
    auto deinterleave = histFloat[histElems].ReinterpretCast<uint32_t>();
    auto commit = deinterleave[histElems];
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
    constexpr uint32_t keyWidth=2048, valueWidth=4096;
    const DataCopyParams keyRows{tokens,tile/16,0,(keyWidth-tile)/16};
    const DataCopyParams valueRows{tokens,tile/16,0,(valueWidth-tile)/16};

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    FetchGdnQkvTile(0, 0, histElems, readRows, input, filterHalf, prev, x, w);
    for (uint32_t tIdx = 0; tIdx < channels / tile; ++tIdx) {
        const uint32_t c = tIdx * tile;
        const uint32_t slot = tIdx & 1;
        if (tIdx + 1 < channels / tile) {
            FetchGdnQkvTile((tIdx + 1) * tile, (tIdx + 1) & 1, histElems, readRows, input, filterHalf, prev, x, w);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        Gather(saveHalf[slot], input[slot], commit, 0, histElems);
        Cast(prevFloat, input[slot], RoundMode::CAST_NONE, histElems);
        Cast(weightFloat, filterHalf[slot], RoundMode::CAST_NONE, histElems);
        PipeBarrier<PIPE_V>();
        Gather(histFloat, prevFloat, deinterleave, 0, histElems);
        Gather(byTap, weightFloat, deinterleave, 0, histElems);
        PipeBarrier<PIPE_V>();
        FourTapsSilu((__ubuf__ float*)histFloat.GetPhyAddr(),
                     (__ubuf__ half*)input[slot][histElems].GetPhyAddr(),
                     (__ubuf__ float*)byTap.GetPhyAddr(),
                     (__ubuf__ half*)resultHalf[slot].GetPhyAddr());
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(next[c*history], saveHalf[slot], histElems);
        if (c < keyWidth) {
            DataCopy(q[c], resultHalf[slot], keyRows);
        } else if (c < 2 * keyWidth) {
            DataCopy(k[c - keyWidth], resultHalf[slot], keyRows);
        } else {
            DataCopy(v[c - 2 * keyWidth], resultHalf[slot], valueRows);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
