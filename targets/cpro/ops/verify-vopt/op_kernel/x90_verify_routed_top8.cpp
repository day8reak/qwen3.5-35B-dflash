#include "kernel_operator.h"
using namespace AscendC;

namespace {
template<uint32_t K, uint32_t N>
class RoutedBlockPipelined {
    static constexpr uint32_t G = K / 256;
    static constexpr uint32_t NT = 1024;
    static constexpr uint32_t NTiles = N / NT; // 1 for W13 (N=1024), 2 for W2 (N=2048)
    static constexpr uint32_t TotalSteps = NTiles * G * 4;
    static constexpr uint32_t Lanes = (K == 512) ? 16 : 8;
    static constexpr uint32_t Tokens = 16, Choices = 8, Experts = 256;
    static constexpr uint32_t Slots = Tokens * Choices;
    static constexpr uint32_t SourceRows = (K == 2048) ? Tokens : Slots;
    static constexpr uint32_t RelayEle = Lanes * N * G; // 65536 int32s = 256 KB (indexed as [nt][g][lane][NT])
    static constexpr uint32_t ScaleEle = G * N;         // uint64s: 8192 (64 KB) for W13, 4096 (32 KB) for W2
    static constexpr uint32_t Header = G * NT + 2 * G * N + NT; // dots(G*NT) + packed(2*G*N) + out[2](NT i32s)

    struct Batch {
        uint16_t expert;
        uint8_t active;
        uint8_t pad;
        uint8_t rows[16];
    };

    __aicore__ static inline uint32_t sourceRow(uint32_t slot) {
        return (K == 2048) ? (slot / Choices) : slot;
    }

    TBuf<TPosition::VECCALC> ub;
    TBuf<TPosition::A1> lhsBuf, relayBuf, scaleL1Buf;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weights;
    GlobalTensor<uint64_t> scales;
    GlobalTensor<int32_t> experts;
    GlobalTensor<float> tokens;
    GlobalTensor<half> y;

    // Streaming batch iterator reading heads/links directly from UB (zero large stack arrays!)
    uint32_t curExpert;
    uint32_t curSize;
    uint32_t curOffset;
    uint8_t curSlots[Tokens];

    __aicore__ inline bool nextBatch(LocalTensor<int32_t>& heads, LocalTensor<int32_t>& links, Batch& bt) {
        while (curOffset >= curSize) {
            if (curExpert >= Experts) return false;
            int32_t link = heads.GetValue(curExpert);
            if (!link) {
                ++curExpert;
                continue;
            }
            curSize = 0;
            for (; link; link = links.GetValue(link - 1)) {
                if (curSize == Tokens) return false;
                curSlots[curSize++] = static_cast<uint8_t>(link - 1);
            }
            curOffset = 0;
            break;
        }
        bt.expert = static_cast<uint16_t>(curExpert);
        const uint32_t rem = curSize - curOffset;
        bt.active = static_cast<uint8_t>((rem < Lanes) ? rem : Lanes);
        for (uint32_t l = 0; l < bt.active; ++l) {
            bt.rows[l] = curSlots[curOffset + l];
        }
        curOffset += bt.active;
        if (curOffset >= curSize) {
            ++curExpert;
        }
        return true;
    }

    __aicore__ inline void produceBatch(const Batch& bt, uint32_t bIdx, uint32_t slot) {
        const event_t evLhs   = slot ? EVENT_ID1 : EVENT_ID0;
        const event_t evSc    = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel   = slot ? EVENT_ID1 : EVENT_ID0;
        auto lhsCur = lhsBuf.Get<int8_t>()[slot * K * 16];
        auto scL1   = scaleL1Buf.Get<uint64_t>()[slot * ScaleEle];
        auto relCur = relayBuf.Get<int32_t>()[slot * RelayEle];
        auto ca = a.Get<int8_t>();
        auto cb = b.Get<uint8_t>();
        auto cc = c.Get<int32_t>();

        // 1. Wait for previous use of lhs[slot] and l1_scales[slot] to finish MTE1
        if (bIdx >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(evLhs);
            WaitFlag<HardEvent::MTE1_MTE2>(evSc);
        }
        // Pack active rows into lhs[slot] + load scales into l1_scales[slot]
        for (uint32_t lane = 0; lane < bt.active; ++lane) {
            DataCopy(lhsCur[lane * 32], x[sourceRow(bt.rows[lane]) * K],
                     {static_cast<uint16_t>(K / 32), 1, 0, 15});
        }
        SetFlag<HardEvent::MTE2_MTE1>(evLhs);
        // Use explicit G-burst DataCopyParams (blockLen = N/4 = 256/512 32B-blocks, avoids 64KB single-burst edge)
        DataCopy(scL1, scales[static_cast<uint64_t>(bt.expert) * ScaleEle],
                 {static_cast<uint16_t>(G), static_cast<uint16_t>(N / 4), 0, 0});
        SetFlag<HardEvent::MTE2_MTE1>(evSc);

        // 2. Load lhs[slot] -> L0A (wait for previous batch's Cube to finish reading L0A)
        if (bIdx >= 1) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(evLhs);
        LoadData(ca, lhsCur, {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(evLhs);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

        // 3. Non-stop 2x32KB L0B + 2x64KB L0C Cube pipeline into relay[slot]
        constexpr uint32_t BStride = 32768;
        constexpr uint32_t CStride = 16 * NT;
        const uint64_t expBase = static_cast<uint64_t>(bt.expert) * K * N / 2;

        LoadData(cb[0], weights[expBase], {0, 64, 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(EVENT_ID0);

        if (bIdx >= 2) {
            WaitFlag<HardEvent::MTE1_FIX>(evRel);
        }
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);

        for (uint32_t s = 0; s < TotalSteps; ++s) {
            const uint32_t bCur = s & 1;
            const uint32_t bNxt = bCur ^ 1;
            const uint32_t tileIdx = s >> 2;
            const uint32_t step = s & 3;
            const uint32_t nt = tileIdx / G;
            const uint32_t g = tileIdx % G;
            const uint32_t cSlot = tileIdx & 1;
            auto ccCur = cc[cSlot * CStride];

            if (step == 0 && tileIdx >= 2) {
                WaitFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
            if (s + 1 < TotalSteps) {
                if (s >= 1) {
                    WaitFlag<HardEvent::M_MTE2>(bNxt ? EVENT_ID1 : EVENT_ID0);
                }
                const uint32_t sN = s + 1;
                const uint32_t tN = sN >> 2;
                const uint32_t ntN = tN / G;
                const uint32_t gN = tN % G;
                const uint32_t stN = sN & 3;
                const uint64_t offN = expBase + static_cast<uint64_t>(4 * gN + stN) * N * 32
                                              + static_cast<uint64_t>(ntN) * (NT * 32);
                LoadData(cb[bNxt * BStride], weights[offN], {0, 64, 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(bNxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_M>(bCur ? EVENT_ID1 : EVENT_ID0);
            const uint32_t kk = 256 * g + step * 64;
            mad_s8s4((__cc__ int32_t*)ccCur.GetPhyAddr(),
                     (__ca__ int8_t*)ca[kk * 16].GetPhyAddr(),
                     (__cb__ void*)cb[bCur * BStride].GetPhyAddr(),
                     0, 16, 64, NT, 0, false, false, step == 0);
            SetFlag<HardEvent::M_MTE2>(bCur ? EVENT_ID1 : EVENT_ID0);

            if (step == 3) {
                SetFlag<HardEvent::M_FIX>(cSlot ? EVENT_ID1 : EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(cSlot ? EVENT_ID1 : EVENT_ID0);
                FixpipeParamsV220 fix{};
                fix.mSize = bt.active;
                fix.nSize = NT;
                fix.srcStride = 16;
                fix.dstStride = NT; // ALWAYS contiguous (dstStride == nSize == 1024)!
                fix.quantPre = QuantMode_t::NoQuant;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relCur[(nt * G + g) * Lanes * NT], ccCur, fix);
                SetFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
        }
        SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_MTE1>(evRel);
    }

    __aicore__ inline void finishBatch(const Batch& bt, uint32_t bIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        auto dots    = ub.Get<int32_t>();                                  // [0 .. G*NT)
        auto packed  = dots[G * NT].template ReinterpretCast<uint64_t>();  // [G*NT .. G*NT + 2*G*N)
        auto outBase = dots[G * NT + 2 * G * N].template ReinterpretCast<half>(); // [.. + NT i32s = 2*NT halfs]
        auto header  = dots[Header].template ReinterpretCast<float>();
        auto scL1    = scaleL1Buf.Get<uint64_t>()[slot * ScaleEle];
        auto relCur  = relayBuf.Get<int32_t>()[slot * RelayEle];
        auto dp = (__ubuf__ int32_t*)dots.GetPhyAddr();
        auto sp = (__ubuf__ float*)packed.GetPhyAddr();

        // Copy l1_scales[slot] -> UB packed scales
        if (bIdx >= 1) {
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(evSc);
        DataCopy(packed, scL1, {static_cast<uint16_t>(G), static_cast<uint16_t>(N / 4), 0, 0});
        SetFlag<HardEvent::MTE1_MTE2>(evSc);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID3);

        WaitFlag<HardEvent::FIX_MTE1>(evRel);
        uint32_t stepIdx = 0;
        for (uint32_t lane = 0; lane < bt.active; ++lane) {
            const uint32_t row = bt.rows[lane];
            auto tp = (__ubuf__ float*)header[sourceRow(row)].GetPhyAddr();
            for (uint32_t nt = 0; nt < NTiles; ++nt, ++stepIdx) {
                const uint32_t oSlot = stepIdx & 1;
                auto out = outBase[oSlot * NT];
                if (stepIdx >= 1) {
                    WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
                }
                DataCopy(dots, relCur[nt * G * Lanes * NT + lane * NT],
                         {static_cast<uint16_t>(G), static_cast<uint16_t>(NT / 8),
                          static_cast<uint16_t>((Lanes - 1) * NT / 8), 0});
                SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
                if (stepIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(oSlot ? EVENT_ID1 : EVENT_ID0);
                }
                if (stepIdx == 0) {
                    WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
                }
                WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
                auto yp = (__ubuf__ half*)out.GetPhyAddr();
                const uint32_t colBase = nt * NT;
                __VEC_SCOPE__ {
                    static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr Reg::CastTrait packHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> ts, val, scale, discard, prd, acc;
                    Reg::RegTensor<half> result;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(ts, tp);
                    for (uint16_t j = 0; j < NT; j += 64) {
                        Reg::DataCopy(dot, dp + j);
                        Reg::Cast<float, int32_t, cvt>(val, dot, all);
                        Reg::DataCopy<float, Reg::LoadDist::DIST_DINTLV_B32>(scale, discard, sp + 2 * (colBase + j));
                        Reg::Mul(acc, val, scale, all);
                        #pragma unroll
                        for (uint16_t g = 1; g < G; ++g) {
                            Reg::DataCopy(dot, dp + g * NT + j);
                            Reg::Cast<float, int32_t, cvt>(val, dot, all);
                            Reg::DataCopy<float, Reg::LoadDist::DIST_DINTLV_B32>(scale, discard, sp + 2 * (g * N + colBase + j));
                            Reg::MulAddDst(acc, val, scale, all);
                        }
                        Reg::Mul(prd, acc, ts, all);
                        Reg::Cast<half, float, packHalf>(result, prd, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp + j, result, all);
                    }
                }
                SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
                SetFlag<HardEvent::V_MTE3>(oSlot ? EVENT_ID1 : EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(oSlot ? EVENT_ID1 : EVENT_ID0);
                DataCopy(y[row * N + colBase], out, NT);
                SetFlag<HardEvent::MTE3_V>(oSlot ? EVENT_ID1 : EVENT_ID0);
            }
        }
        SetFlag<HardEvent::MTE1_FIX>(evRel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
        if (stepIdx >= 1) {
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>((stepIdx - 1) & 1 ? EVENT_ID1 : EVENT_ID0);
        }
        if (stepIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>((stepIdx - 2) & 1 ? EVENT_ID1 : EVENT_ID0);
        }
    }

public:
    __aicore__ inline void run(GM_ADDR xx, GM_ADDR w, GM_ADDR s, GM_ADDR cc, GM_ADDR tt, GM_ADDR yy) {
        x.SetGlobalBuffer((__gm__ int8_t*)xx); weights.SetGlobalBuffer((__gm__ uint8_t*)w);
        scales.SetGlobalBuffer((__gm__ uint64_t*)s); experts.SetGlobalBuffer((__gm__ int32_t*)cc);
        tokens.SetGlobalBuffer((__gm__ float*)tt); y.SetGlobalBuffer((__gm__ half*)yy);
        TPipe pipe;
        pipe.InitBuffer(ub, (Header + SourceRows + Slots + Experts + Slots) * sizeof(int32_t));
        pipe.InitBuffer(lhsBuf, 2 * K * 16);
        pipe.InitBuffer(relayBuf, 2 * RelayEle * 4);
        pipe.InitBuffer(scaleL1Buf, 2 * ScaleEle * 8);
        pipe.InitBuffer(a, K * 16);
        pipe.InitBuffer(b, 65536);
        pipe.InitBuffer(c, 131072);

        auto tokenScale = ub.Get<int32_t>()[Header];
        auto ids   = tokenScale[SourceRows];
        auto heads = ids[Slots];
        auto links = heads[Experts];
        DataCopy(tokenScale.template ReinterpretCast<float>(), tokens, SourceRows);
        DataCopy(ids, experts, Slots);
        Duplicate(heads, static_cast<int32_t>(0), Experts);
        PipeBarrier<PIPE_ALL>();

        for (int32_t slot = Slots - 1; slot >= 0; --slot) {
            uint32_t expert = static_cast<uint32_t>(ids.GetValue(slot));
            if (expert >= Experts) return;
            links.SetValue(slot, heads.GetValue(expert));
            heads.SetValue(expert, static_cast<int32_t>(slot + 1));
        }

        curExpert = 0; curSize = 0; curOffset = 0;
        Batch bCur, bNxt;
        if (!nextBatch(heads, links, bCur)) return;

        uint32_t bi = 0;
        produceBatch(bCur, 0, 0);
        bool hasNext = nextBatch(heads, links, bNxt);
        while (true) {
            const uint32_t cur = bi & 1;
            const uint32_t nxt = cur ^ 1;
            if (hasNext) {
                produceBatch(bNxt, bi + 1, nxt);
            }
            finishBatch(bCur, bi, cur);
            if (!hasNext) break;
            bCur = bNxt;
            ++bi;
            hasNext = nextBatch(heads, links, bNxt);
        }
        const uint32_t nBatches = bi + 1;
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        const uint32_t last = (nBatches - 1) & 1;
        WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID1 : EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::MTE1_FIX>(last ? EVENT_ID1 : EVENT_ID0);
        if (nBatches >= 2) {
            const uint32_t prev = last ^ 1;
            WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID1 : EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::MTE1_FIX>(prev ? EVENT_ID1 : EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_verify_routed_top8(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR c, GM_ADDR t, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(shape, tiling);
    if (shape.k == 2048) { RoutedBlockPipelined<2048, 1024> op; op.run(x, w, s, c, t, y); }
    else { RoutedBlockPipelined<512, 2048> op; op.run(x, w, s, c, t, y); }
}
