#include "kernel_operator.h"
using namespace AscendC;

// Fused W13 + TargetExpertSwiglu + DynamicQuant (supports M=16 AND M=8!):
//   Input:  x[M, 2048] INT8, w[256, 32, 1024*32] INT8(packed INT4),
//           scales[256, 8, 1024] FP32 (compact!), experts[M, 8] INT32, tokSc[M] FP32
//   Output: outCodes[M*8, 512] INT8, outScales[M*8] FP32
namespace RoutedUpFused {

__simd_vf__ inline void FusedUpSwigluQuantRow(
    __ubuf__ int32_t* dp, __ubuf__ float* sp, __ubuf__ float* tokenPtr,
    __ubuf__ half* roundedTmp, __ubuf__ int8_t* outCodes, __ubuf__ float* outScale) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> token, maxFp, zero;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tokenPtr);
    Reg::Duplicate(maxFp, 0.0f, all);
    Reg::Duplicate(zero, 0.0f, all);
    for (uint16_t j = 0; j < 512; j += 64) {
        Reg::RegTensor<float> scale, term, gateSum, upSum, gate, up, denom, act, actF, absAct;
        Reg::RegTensor<int32_t> dot;
        Reg::RegTensor<half> hGate, hUp, hAct;
        // Gate cols 0..511
        Reg::DataCopy(scale, sp + j);
        Reg::DataCopy(dot, dp + j);
        Reg::Cast<float, int32_t, i2f>(term, dot, all);
        Reg::Mul(gateSum, term, scale, all);
        #pragma unroll
        for (uint16_t g = 1; g < 8; ++g) {
            Reg::DataCopy(scale, sp + g * 1024 + j);
            Reg::DataCopy(dot, dp + g * 1024 + j);
            Reg::Cast<float, int32_t, i2f>(term, dot, all);
            Reg::MulAddDst(gateSum, term, scale, all);
        }
        Reg::Mul(gateSum, gateSum, token, all);
        Reg::Cast<half, float, f2h>(hGate, gateSum, all);
        Reg::Cast<float, half, promote>(gate, hGate, all);
        // Up cols 512..1023
        Reg::DataCopy(scale, sp + 512 + j);
        Reg::DataCopy(dot, dp + 512 + j);
        Reg::Cast<float, int32_t, i2f>(term, dot, all);
        Reg::Mul(upSum, term, scale, all);
        #pragma unroll
        for (uint16_t g = 1; g < 8; ++g) {
            Reg::DataCopy(scale, sp + g * 1024 + 512 + j);
            Reg::DataCopy(dot, dp + g * 1024 + 512 + j);
            Reg::Cast<float, int32_t, i2f>(term, dot, all);
            Reg::MulAddDst(upSum, term, scale, all);
        }
        Reg::Mul(upSum, upSum, token, all);
        Reg::Cast<half, float, f2h>(hUp, upSum, all);
        Reg::Cast<float, half, promote>(up, hUp, all);
        // FP16-rounded SwiGLU(gate) * up + running absmax
        Reg::Muls(denom, gate, -1.0f, all);
        Reg::Exp(denom, denom, all);
        Reg::Adds(denom, denom, 1.0f, all);
        Reg::Div(act, gate, denom, all);
        Reg::Mul(act, act, up, all);
        Reg::Cast<half, float, f2h>(hAct, act, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(roundedTmp + j, hAct, all);
        Reg::Cast<float, half, promote>(actF, hAct, all);
        Reg::Abs(absAct, actF, all);
        Reg::Max(maxFp, maxFp, absAct, all);
    }
    Reg::RegTensor<float> redMax, a, scOut, one, limit, den, inv;
    Reg::MaskReg positive;
    Reg::ReduceMax(redMax, maxFp, all);
    Reg::Duplicate(a, redMax, all);
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(limit, 127.0f, all);
    Reg::Muls(scOut, a, 1.0f / 127.0f, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outScale, scOut, all);
    Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
    Reg::Select(den, a, one, positive);
    Reg::Div(inv, limit, den, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t j = 0; j < 512; j += 64) {
        Reg::RegTensor<half> v;
        Reg::RegTensor<float> fp, val;
        Reg::RegTensor<int32_t> q;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(v, roundedTmp + j);
        Reg::Cast<float, half, promote>(fp, v, all);
        Reg::Mul(val, fp, inv, all);
        Reg::Cast<int32_t, float, nearest>(q, val, all);
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint16_t>&>(q), reinterpret_cast<Reg::RegTensor<uint32_t>&>(q));
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint8_t>&>(q), reinterpret_cast<Reg::RegTensor<uint16_t>&>(q));
        Reg::DataCopy(outCodes + j, reinterpret_cast<Reg::RegTensor<int8_t>&>(q), bytes);
    }
}

template<uint32_t M>
class RoutedUpQuantKernel {
    static constexpr uint32_t K = 2048, N = 1024, G = 8, NT = 1024;
    static constexpr uint32_t Choices = 8, Experts = 256, Slots = M * Choices;
    static constexpr uint32_t Lanes = 8;
    static constexpr uint32_t Steps = K / 64;
    static constexpr uint32_t BSlotBytes = 32768;
    static constexpr uint32_t CStride = 16 * NT;
    static constexpr uint32_t RelayEle = G * Lanes * NT;
    static constexpr uint32_t ScaleEle = G * NT;
    static constexpr uint32_t DotEle   = G * NT;

    struct Batch {
        uint16_t expert;
        uint8_t active;
        uint8_t pad;
        uint8_t rows[8];
    };

    TBuf<TPosition::A1> lhsBuf_, relayBuf_, scaleL1Buf_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    TBuf<TPosition::VECCALC> ub_;

    GlobalTensor<int8_t> x_, outCodes_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<float> scales_, tokSc_, outScales_;
    GlobalTensor<int32_t> experts_;

    uint32_t curExpert_, curSize_, curOffset_;
    uint8_t curSlots_[16];

    __aicore__ inline bool nextBatch(LocalTensor<int32_t>& heads, LocalTensor<int32_t>& links, Batch& bt) {
        auto headsU64 = heads.ReinterpretCast<uint64_t>();
        while (curOffset_ >= curSize_) {
            if (curExpert_ >= Experts) return false;
            if ((curExpert_ & 1) == 0 && headsU64.GetValue(curExpert_ >> 1) == 0ULL) {
                curExpert_ += 2;
                continue;
            }
            int32_t link = heads.GetValue(curExpert_);
            if (!link) { ++curExpert_; continue; }
            curSize_ = 0;
            for (; link && curSize_ < M; link = links.GetValue(link - 1)) {
                curSlots_[curSize_++] = static_cast<uint8_t>(link - 1);
            }
            curOffset_ = 0;
            break;
        }
        bt.expert = static_cast<uint16_t>(curExpert_);
        const uint32_t rem = curSize_ - curOffset_;
        bt.active = static_cast<uint8_t>((rem < Lanes) ? rem : Lanes);
        for (uint32_t l = 0; l < bt.active; ++l) bt.rows[l] = curSlots_[curOffset_ + l];
        curOffset_ += bt.active;
        if (curOffset_ >= curSize_) ++curExpert_;
        return true;
    }

    __aicore__ inline void ReduceLane(
        const Batch& bt, uint32_t pSlot, uint32_t pScS, uint32_t lane,
        LocalTensor<int32_t>& relBase, LocalTensor<float>& scL1Base,
        LocalTensor<int32_t>& dotBase, LocalTensor<float>& scUB,
        LocalTensor<half>& roundTmp, LocalTensor<int8_t>& codeOutBase,
        LocalTensor<float>& scOutBase, LocalTensor<float>& tokSc) {
        const uint32_t vSlot = lane & 1;
        const uint32_t slotIdx = bt.rows[lane];
        const uint32_t tokIdx  = slotIdx >> 3;

        if (lane == 0) {
            WaitFlag<HardEvent::MTE2_MTE1>(2 + pScS);
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
            DataCopy(scUB, scL1Base[pScS * ScaleEle], ScaleEle);
            SetFlag<HardEvent::MTE1_MTE2>(2 + pScS);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
        }

        auto dotDst   = dotBase[vSlot * DotEle];
        auto codeDst  = codeOutBase[vSlot * 512];
        auto scOutDst = scOutBase[vSlot * 8];

        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dotDst, relBase[pSlot * RelayEle + lane * NT],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(NT / 8),
                                static_cast<uint16_t>((Lanes - 1) * NT / 8), 0});
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (lane == 0) WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(vSlot);

        FusedUpSwigluQuantRow(
            (__ubuf__ int32_t*)dotDst.GetPhyAddr(),
            (__ubuf__ float*)scUB.GetPhyAddr(),
            (__ubuf__ float*)tokSc[tokIdx].GetPhyAddr(),
            (__ubuf__ half*)roundTmp.GetPhyAddr(),
            (__ubuf__ int8_t*)codeDst.GetPhyAddr(),
            (__ubuf__ float*)scOutDst.GetPhyAddr());

        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (lane == bt.active - 1) SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
        SetFlag<HardEvent::V_MTE3>(vSlot);
        WaitFlag<HardEvent::V_MTE3>(vSlot);
        DataCopy(outCodes_[static_cast<uint64_t>(slotIdx) * 512], codeDst, 512);
        DataCopyExtParams scPad{1, 4, 0, 0, 0};
        DataCopyPad(outScales_[slotIdx], scOutDst, scPad);
        SetFlag<HardEvent::MTE3_V>(vSlot);
    }

public:
    __aicore__ inline void Run(
        GM_ADDR xx, GM_ADDR ww, GM_ADDR sc, GM_ADDR expIds, GM_ADDR tokSc,
        GM_ADDR outCodes, GM_ADDR outScales) {
        x_.SetGlobalBuffer((__gm__ int8_t*)xx);
        w_.SetGlobalBuffer((__gm__ uint8_t*)ww);
        scales_.SetGlobalBuffer((__gm__ float*)sc);
        experts_.SetGlobalBuffer((__gm__ int32_t*)expIds);
        tokSc_.SetGlobalBuffer((__gm__ float*)tokSc);
        outCodes_.SetGlobalBuffer((__gm__ int8_t*)outCodes);
        outScales_.SetGlobalBuffer((__gm__ float*)outScales);

        TPipe pipe;
        pipe.InitBuffer(lhsBuf_, 2 * 16 * K);
        pipe.InitBuffer(relayBuf_, 2 * RelayEle * sizeof(int32_t));
        pipe.InitBuffer(scaleL1Buf_, 3 * ScaleEle * sizeof(float));
        pipe.InitBuffer(a_, 16 * K);
        pipe.InitBuffer(b_, 2 * BSlotBytes);
        pipe.InitBuffer(c_, 2 * CStride * sizeof(int32_t));
        pipe.InitBuffer(ub_, 112 * 1024);

        auto ubI = ub_.Get<int32_t>();
        auto dotBase     = ubI[0];
        auto scUB        = ubI[2 * DotEle].ReinterpretCast<float>();
        auto roundTmp    = scUB[ScaleEle].ReinterpretCast<half>();
        auto codeOutBase = roundTmp[512].ReinterpretCast<int8_t>();
        auto scOutBase   = codeOutBase[1024].ReinterpretCast<float>();
        auto tokUB       = scOutBase[16];
        auto ids         = tokUB[16].ReinterpretCast<int32_t>();
        auto heads       = ids[Slots];
        auto links       = heads[Experts];

        auto lhsBase  = lhsBuf_.Get<int8_t>();
        auto relBase  = relayBuf_.Get<int32_t>();
        auto scL1Base = scaleL1Buf_.Get<float>();
        auto ca       = a_.Get<int8_t>();
        auto cb       = b_.Get<uint8_t>();
        auto cc       = c_.Get<int32_t>();

        DataCopy(tokUB, tokSc_, M);
        DataCopy(ids, experts_, Slots);
        Duplicate(heads, static_cast<int32_t>(0), Experts);
        PipeBarrier<PIPE_ALL>();

        for (int32_t slot = static_cast<int32_t>(Slots) - 1; slot >= 0; --slot) {
            uint32_t ex = static_cast<uint32_t>(ids.GetValue(slot));
            if (ex >= Experts) return;
            links.SetValue(slot, heads.GetValue(ex));
            heads.SetValue(ex, slot + 1);
        }

        curExpert_ = 0; curSize_ = 0; curOffset_ = 0;
        Batch bCur, bNxt;
        if (!nextBatch(heads, links, bCur)) return;
        bool hasNext = nextBatch(heads, links, bNxt);

        SetFlag<HardEvent::M_MTE2>(0);
        SetFlag<HardEvent::M_MTE2>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::MTE1_FIX>(0);
        SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::MTE1_MTE2>(2);
        SetFlag<HardEvent::MTE1_MTE2>(3);
        SetFlag<HardEvent::MTE1_MTE2>(4);
        SetFlag<HardEvent::M_MTE1>(4);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        for (uint32_t l = 0; l < bCur.active; ++l) {
            DataCopy(lhsBase[l * 32], x_[static_cast<uint64_t>(bCur.rows[l] >> 3) * K], {static_cast<uint16_t>(K / 32), 1, 0, 15});
        }
        SetFlag<HardEvent::MTE2_MTE1>(0);

        WaitFlag<HardEvent::MTE1_MTE2>(2);
        DataCopy(scL1Base[0], scales_[static_cast<uint64_t>(bCur.expert) * ScaleEle], ScaleEle);
        SetFlag<HardEvent::MTE2_MTE1>(2);

        WaitFlag<HardEvent::M_MTE2>(0);
        LoadData(cb[0], w_[static_cast<uint64_t>(bCur.expert) * K * N / 2], {0, 64, 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(0);

        Batch bPrev{};
        uint32_t bi = 0;
        uint32_t globalStep = 0;
        while (true) {
            const uint32_t curSlot  = bi & 1;
            const uint32_t nxtSlot  = curSlot ^ 1;
            const uint32_t nxtScS   = (bi + 1) % 3;
            const bool hasPrev      = (bi > 0);
            const uint32_t prevSlot = (bi - 1) & 1;
            const uint32_t prevScS  = (bi - 1) % 3;

            WaitFlag<HardEvent::M_MTE1>(4);
            WaitFlag<HardEvent::MTE2_MTE1>(curSlot);
            LoadData(ca, lhsBase[curSlot * 16 * K], {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE1_MTE2>(curSlot);
            SetFlag<HardEvent::MTE1_M>(4);

            if (hasNext) {
                WaitFlag<HardEvent::MTE1_MTE2>(nxtSlot);
                for (uint32_t l = 0; l < bNxt.active; ++l) {
                    DataCopy(lhsBase[nxtSlot * 16 * K + l * 32], x_[static_cast<uint64_t>(bNxt.rows[l] >> 3) * K],
                             {static_cast<uint16_t>(K / 32), 1, 0, 15});
                }
                SetFlag<HardEvent::MTE2_MTE1>(nxtSlot);

                WaitFlag<HardEvent::MTE1_MTE2>(2 + nxtScS);
                DataCopy(scL1Base[nxtScS * ScaleEle], scales_[static_cast<uint64_t>(bNxt.expert) * ScaleEle], ScaleEle);
                SetFlag<HardEvent::MTE2_MTE1>(2 + nxtScS);
            }

            WaitFlag<HardEvent::MTE1_FIX>(curSlot);
            WaitFlag<HardEvent::MTE1_M>(4);
            if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

            const uint64_t expBase    = static_cast<uint64_t>(bCur.expert) * K * N / 2;
            const uint64_t nxtExpBase = hasNext ? (static_cast<uint64_t>(bNxt.expert) * K * N / 2) : 0ULL;
            uint32_t prevLane = 0;

            FixpipeParamsV220 fix{};
            fix.mSize = bCur.active; fix.nSize = NT; fix.srcStride = 16; fix.dstStride = NT;
            fix.quantPre = QuantMode_t::NoQuant;

            for (uint32_t s = 0; s < Steps; ++s) {
                const uint32_t bSlot    = globalStep & 1;
                const uint32_t nxtBSlot = (globalStep + 1) & 1;
                if (s + 1 < Steps) {
                    const uint64_t offN = expBase + static_cast<uint64_t>(s + 1) * N * 32;
                    WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                    LoadData(cb[nxtBSlot * BSlotBytes], w_[offN], {0, 64, 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                } else if (hasNext) {
                    WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                    LoadData(cb[nxtBSlot * BSlotBytes], w_[nxtExpBase], {0, 64, 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                }

                const uint32_t g     = s >> 2;
                const uint32_t step  = s & 3;
                const uint32_t cSlot = g & 1;

                if (step == 0) WaitFlag<HardEvent::FIX_M>(cSlot);
                WaitFlag<HardEvent::MTE2_M>(bSlot);
                mad_s8s4((__cc__ int32_t*)cc[cSlot * CStride].GetPhyAddr(),
                         (__ca__ int8_t*)ca[s * 64 * 16].GetPhyAddr(),
                         (__cb__ void*)cb[bSlot * BSlotBytes].GetPhyAddr(),
                         0, 16, 64, NT, 0, false, false, step == 0);
                SetFlag<HardEvent::M_MTE2>(bSlot);

                if (step == 3) {
                    SetFlag<HardEvent::M_FIX>(cSlot);
                    WaitFlag<HardEvent::M_FIX>(cSlot);
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[curSlot * RelayEle + g * Lanes * NT],
                                                             cc[cSlot * CStride], fix);
                    SetFlag<HardEvent::FIX_M>(cSlot);
                }

                if (hasPrev && prevLane < bPrev.active) {
                    const uint32_t target = ((s + 1) * bPrev.active) / Steps;
                    while (prevLane < target) {
                        ReduceLane(bPrev, prevSlot, prevScS, prevLane, relBase, scL1Base, dotBase, scUB,
                                   roundTmp, codeOutBase, scOutBase, tokUB);
                        ++prevLane;
                    }
                }
                ++globalStep;
            }
            SetFlag<HardEvent::M_MTE1>(4);
            SetFlag<HardEvent::FIX_MTE1>(curSlot);
            if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevSlot);

            if (!hasNext) break;
            bPrev = bCur;
            bCur  = bNxt;
            ++bi;
            hasNext = nextBatch(heads, links, bNxt);
        }

        {
            const uint32_t lastSlot = bi & 1;
            const uint32_t lastScS  = bi % 3;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t l = 0; l < bCur.active; ++l) {
                ReduceLane(bCur, lastSlot, lastScS, l, relBase, scL1Base, dotBase, scUB,
                           roundTmp, codeOutBase, scOutBase, tokUB);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::M_MTE2>(0); WaitFlag<HardEvent::M_MTE2>(1);
        WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(3); WaitFlag<HardEvent::MTE1_MTE2>(4);
        WaitFlag<HardEvent::M_MTE1>(4);
        WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1); WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace RoutedUpFused

extern "C" __global__ __aicore__ void x90_verify_routed_up_quant(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR expert_ids, GM_ADDR per_token_scale,
    GM_ADDR out_codes, GM_ADDR out_scales, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        RoutedUpFused::RoutedUpQuantKernel<8> op;
        op.Run(x, w, scale, expert_ids, per_token_scale, out_codes, out_scales);
    } else {
        RoutedUpFused::RoutedUpQuantKernel<16> op;
        op.Run(x, w, scale, expert_ids, per_token_scale, out_codes, out_scales);
    }
}
