#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t kChannels = 8192, kTile = 256, kStepTok = 32, kHistory = 4;

// Vector-build deinterleave/interleave gather tables (zero scalar UB SetValue loops).
__simd_vf__ inline void BuildGatherTables(__ubuf__ uint32_t* deintF,
                                          __ubuf__ uint32_t* deintH,
                                          __ubuf__ uint32_t* interH) {
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> base, c, tmp, idx, ch, tap;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(base), 0);
    // deintF[j*256 + c] = 4 * (4*c + j) = 16*c + 4*j; deintH = 8*c + 2*j.
    for (uint16_t j = 0; j < 4; ++j) {
        const uint32_t j4 = static_cast<uint32_t>(j) * 4u;
        const uint32_t j2 = static_cast<uint32_t>(j) * 2u;
        for (uint16_t b = 0; b < 4; ++b) {
            Reg::Adds(c, base, static_cast<uint32_t>(b) * 64u, all);
            Reg::ShiftLefts(tmp, c, static_cast<int16_t>(4), all);
            Reg::Adds(tmp, tmp, j4, all);
            Reg::DataCopy(deintF + j * 256 + b * 64, tmp, all);
            Reg::ShiftLefts(tmp, c, static_cast<int16_t>(3), all);
            Reg::Adds(tmp, tmp, j2, all);
            Reg::DataCopy(deintH + j * 256 + b * 64, tmp, all);
        }
    }
    // interH[c*4 + j] = 2 * (j*256 + c) = (j << 9) + (c << 1), where idx = c*4 + j.
    Reg::RegTensor<uint32_t> mask3;
    Reg::Duplicate(mask3, 3u, all);
    for (uint16_t b = 0; b < 16; ++b) {
        Reg::Adds(idx, base, static_cast<uint32_t>(b) * 64u, all);
        Reg::ShiftRights(ch, idx, static_cast<int16_t>(2), all);
        Reg::And(tap, idx, mask3, all);
        Reg::ShiftLefts(tap, tap, static_cast<int16_t>(9), all);
        Reg::ShiftLefts(ch, ch, static_cast<int16_t>(1), all);
        Reg::Add(tmp, tap, ch, all);
        Reg::DataCopy(interH + b * 64, tmp, all);
    }
}

// Fused 4-tap depthwise conv + SiLU over kStepTok=32 rows x kTile=256 channels using FMA.
// Reads sliding window taps from stateS[1..3] and writes updated taps back to stateS[1..3].
__simd_vf__ inline void FourTapsSiluStep(__ubuf__ float* stateS, __ubuf__ half* curHalf,
                                         __ubuf__ float* filter, __ubuf__ half* output) {
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait pack = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < static_cast<uint16_t>(kTile); col += 64) {
        Reg::RegTensor<float> w0, w1, w2, w3, s0, s1, s2, s3;
        Reg::DataCopy(w0, filter + 0 * kTile + col);
        Reg::DataCopy(w1, filter + 1 * kTile + col);
        Reg::DataCopy(w2, filter + 2 * kTile + col);
        Reg::DataCopy(w3, filter + 3 * kTile + col);
        Reg::DataCopy(s0, stateS + 1 * kTile + col);
        Reg::DataCopy(s1, stateS + 2 * kTile + col);
        Reg::DataCopy(s2, stateS + 3 * kTile + col);
        __ubuf__ half* inCur = curHalf + col;
        __ubuf__ half* outCur = output + col;
        #pragma clang loop unroll(disable)
        for (uint16_t t = 0; t < static_cast<uint16_t>(kStepTok); t += 4) {
            Reg::RegTensor<half> h0, h1, h2, h3;
            Reg::RegTensor<float> s4, s5, s6, a0, a1, a2, a3, d0, d1, d2, d3;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, inCur + 0 * kTile);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, inCur + 1 * kTile);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, inCur + 2 * kTile);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, inCur + 3 * kTile);
            inCur += 4 * kTile;
            Reg::Cast<float, half, promote>(s3, h0, mask);
            Reg::Cast<float, half, promote>(s4, h1, mask);
            Reg::Cast<float, half, promote>(s5, h2, mask);
            Reg::Cast<float, half, promote>(s6, h3, mask);

            Reg::Mul(a0, s0, w0, mask);
            Reg::Mul(a1, s1, w0, mask);
            Reg::Mul(a2, s2, w0, mask);
            Reg::Mul(a3, s3, w0, mask);
            Reg::MulAddDst(a0, s1, w1, mask);
            Reg::MulAddDst(a1, s2, w1, mask);
            Reg::MulAddDst(a2, s3, w1, mask);
            Reg::MulAddDst(a3, s4, w1, mask);
            Reg::MulAddDst(a0, s2, w2, mask);
            Reg::MulAddDst(a1, s3, w2, mask);
            Reg::MulAddDst(a2, s4, w2, mask);
            Reg::MulAddDst(a3, s5, w2, mask);
            Reg::MulAddDst(a0, s3, w3, mask);
            Reg::MulAddDst(a1, s4, w3, mask);
            Reg::MulAddDst(a2, s5, w3, mask);
            Reg::MulAddDst(a3, s6, w3, mask);

            // Match exact FP16 conv rounding boundary before SiLU (4-way interleaved).
            Reg::Cast<half, float, pack>(h0, a0, mask);
            Reg::Cast<half, float, pack>(h1, a1, mask);
            Reg::Cast<half, float, pack>(h2, a2, mask);
            Reg::Cast<half, float, pack>(h3, a3, mask);
            Reg::Cast<float, half, promote>(a0, h0, mask);
            Reg::Cast<float, half, promote>(a1, h1, mask);
            Reg::Cast<float, half, promote>(a2, h2, mask);
            Reg::Cast<float, half, promote>(a3, h3, mask);

            Reg::Muls(d0, a0, -1.0f, mask);
            Reg::Muls(d1, a1, -1.0f, mask);
            Reg::Muls(d2, a2, -1.0f, mask);
            Reg::Muls(d3, a3, -1.0f, mask);
            Reg::Exp(d0, d0, mask);
            Reg::Exp(d1, d1, mask);
            Reg::Exp(d2, d2, mask);
            Reg::Exp(d3, d3, mask);
            Reg::Adds(d0, d0, 1.0f, mask);
            Reg::Adds(d1, d1, 1.0f, mask);
            Reg::Adds(d2, d2, 1.0f, mask);
            Reg::Adds(d3, d3, 1.0f, mask);
            Reg::Div(a0, a0, d0, mask);
            Reg::Div(a1, a1, d1, mask);
            Reg::Div(a2, a2, d2, mask);
            Reg::Div(a3, a3, d3, mask);

            Reg::Cast<half, float, pack>(h0, a0, mask);
            Reg::Cast<half, float, pack>(h1, a1, mask);
            Reg::Cast<half, float, pack>(h2, a2, mask);
            Reg::Cast<half, float, pack>(h3, a3, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outCur + 0 * kTile, h0, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outCur + 1 * kTile, h1, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outCur + 2 * kTile, h2, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(outCur + 3 * kTile, h3, mask);
            outCur += 4 * kTile;
            s0 = s4;
            s1 = s5;
            s2 = s6;
        }
        Reg::DataCopy(stateS + 1 * kTile + col, s0, mask);
        Reg::DataCopy(stateS + 2 * kTile + col, s1, mask);
        Reg::DataCopy(stateS + 3 * kTile + col, s2, mask);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void x90_prefill_gdn_qkv(GM_ADDR projected, GM_ADDR prior,
    GM_ADDR filter, GM_ADDR length, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR state,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    const uint32_t tokens = cfg.tokens;
    if (tokens == 0 || (tokens % kStepTok) != 0) return;

    GlobalTensor<half> x, prev, w, q, k, v, next;
    GlobalTensor<int16_t> validLength;
    x.SetGlobalBuffer((__gm__ half*)projected);
    prev.SetGlobalBuffer((__gm__ half*)prior);
    w.SetGlobalBuffer((__gm__ half*)filter);
    q.SetGlobalBuffer((__gm__ half*)query);
    k.SetGlobalBuffer((__gm__ half*)key);
    v.SetGlobalBuffer((__gm__ half*)value);
    next.SetGlobalBuffer((__gm__ half*)state);
    validLength.SetGlobalBuffer((__gm__ int16_t*)length);
    const int32_t valid = validLength.GetValue(0);
    if (valid < 0 || valid > static_cast<int32_t>(tokens)) return;
    const uint32_t validU = static_cast<uint32_t>(valid);

    // Double-buffered UB layout (~106 KiB <= 128 KiB, works for T=64/128/256):
    // inBase[2 * 32*256 half] (32K) | outBase[2 * 32*256 half] (32K)
    // priorBase[2 * 4*256 half] (4K) | filtBase[2 * 4*256 half] (4K) | saveBase[2 * 4*256 half] (4K)
    // wTap[4*256 f32] (4K) | stateS[4*256 f32] (4K) | prevF[4*256 f32] (4K) | filtF[4*256 f32] (4K)
    // deintF[1024 u32] (4K) | deintH[1024 u32] (4K) | interH[1024 u32] (4K) | histHalf[4*256 half] (2K)
    constexpr uint32_t stepElems = kStepTok * kTile;   // 8192 halfs = 16 KiB
    constexpr uint32_t histElems = kHistory * kTile;   // 1024 halfs = 2 KiB
    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem, 108 * 1024);

    auto inBase = mem.Get<half>();
    auto outBase = inBase[2 * stepElems];
    auto priorBase = outBase[2 * stepElems];
    auto filtBase = priorBase[2 * histElems];
    auto saveBase = filtBase[2 * histElems];
    auto histHalf = saveBase[2 * histElems];
    auto wTap = histHalf[histElems].ReinterpretCast<float>();
    auto stateS = wTap[histElems];
    auto prevF = stateS[histElems];
    auto filtF = prevF[histElems];
    auto deintF = filtF[histElems].ReinterpretCast<uint32_t>();
    auto deintH = deintF[histElems];
    auto interH = deintH[histElems];

    BuildGatherTables((__ubuf__ uint32_t*)deintF.GetPhyAddr(),
                      (__ubuf__ uint32_t*)deintH.GetPhyAddr(),
                      (__ubuf__ uint32_t*)interH.GetPhyAddr());
    PipeBarrier<PIPE_V>();

    const uint32_t numSteps = tokens / kStepTok;
    const uint32_t numChanTiles = kChannels / kTile;   // 32
    const uint32_t totalTasks = numChanTiles * numSteps;
    const DataCopyParams readRows{kStepTok, kTile / 16, (kChannels - kTile) / 16, 0};
    constexpr uint32_t keyWidth = 2048, valueWidth = 4096;
    const DataCopyParams keyRows{kStepTok, kTile / 16, 0, (keyWidth - kTile) / 16};
    const DataCopyParams valueRows{kStepTok, kTile / 16, 0, (valueWidth - kTile) / 16};

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    if (totalTasks > 0) {
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(priorBase[0], prev[0], histElems);
        DataCopy(filtBase[0], w[0], histElems);
        DataCopy(inBase[0], x[0], readRows);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t taskIdx = 0; taskIdx < totalTasks; ++taskIdx) {
        const uint32_t cTile = taskIdx / numSteps;
        const uint32_t s = taskIdx % numSteps;
        const uint32_t c = cTile * kTile;
        const uint32_t tok0 = s * kStepTok;
        const uint32_t slot = taskIdx & 1;

        if (taskIdx + 1 < totalTasks) {
            const uint32_t nextIdx = taskIdx + 1;
            const uint32_t nextSlot = nextIdx & 1;
            const uint32_t nextCTile = nextIdx / numSteps;
            const uint32_t nextS = nextIdx % numSteps;
            const uint32_t nextC = nextCTile * kTile;
            const uint32_t nextTok0 = nextS * kStepTok;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            if (nextS == 0) {
                DataCopy(priorBase[nextSlot * histElems], prev[nextC * kHistory], histElems);
                DataCopy(filtBase[nextSlot * histElems], w[nextC * kHistory], histElems);
            }
            DataCopy(inBase[nextSlot * stepElems], x[nextTok0 * kChannels + nextC], readRows);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        if (s == 0) {
            if (validU < kHistory) {
                // Unpack prior[256, 4] -> tmpPrior[4, 256] (aliasing prevF before Cast) to retain old taps.
                auto tmpPrior = prevF.ReinterpretCast<half>();
                Gather(tmpPrior, priorBase[slot * histElems], deintH, 0, histElems);
                PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < kHistory; ++j) {
                    const uint32_t time = validU + j;
                    if (time < kHistory) {
                        DataCopy(histHalf[j * kTile], tmpPrior[time * kTile], kTile);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            Cast(prevF, priorBase[slot * histElems], RoundMode::CAST_NONE, histElems);
            Cast(filtF, filtBase[slot * histElems], RoundMode::CAST_NONE, histElems);
            PipeBarrier<PIPE_V>();
            Gather(stateS, prevF, deintF, 0, histElems);
            Gather(wTap, filtF, deintF, 0, histElems);
            PipeBarrier<PIPE_V>();
        } else {
            PipeBarrier<PIPE_V>();
        }

        // Capture any committed history rows that fall in [tok0 .. tok0 + kStepTok - 1].
        for (uint32_t j = 0; j < kHistory; ++j) {
            const uint32_t time = validU + j;
            if (time >= kHistory) {
                const uint32_t tok = time - kHistory;
                if (tok >= tok0 && tok < tok0 + kStepTok) {
                    DataCopy(histHalf[j * kTile], inBase[slot * stepElems + (tok - tok0) * kTile], kTile);
                }
            }
        }

        FourTapsSiluStep((__ubuf__ float*)stateS.GetPhyAddr(),
                         (__ubuf__ half*)inBase[slot * stepElems].GetPhyAddr(),
                         (__ubuf__ float*)wTap.GetPhyAddr(),
                         (__ubuf__ half*)outBase[slot * stepElems].GetPhyAddr());

        if (s == numSteps - 1) {
            PipeBarrier<PIPE_V>();
            Gather(saveBase[slot * histElems], histHalf, interH, 0, histElems);
        }

        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        if (s == numSteps - 1) {
            DataCopy(next[c * kHistory], saveBase[slot * histElems], histElems);
        }
        if (c < keyWidth) {
            DataCopy(q[tok0 * keyWidth + c], outBase[slot * stepElems], keyRows);
        } else if (c < 2 * keyWidth) {
            DataCopy(k[tok0 * keyWidth + (c - keyWidth)], outBase[slot * stepElems], keyRows);
        } else {
            DataCopy(v[tok0 * valueWidth + (c - 2 * keyWidth)], outBase[slot * stepElems], valueRows);
        }
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}
