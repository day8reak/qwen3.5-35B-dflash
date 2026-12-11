#include "kernel_operator.h"
using namespace AscendC;

// Fused W2 + WeightedExpertSum + SharedGatedResidual (supports M=16 AND M=8!):
//   y[M, 2048] (FP16) = residual[M, 2048] + sharedGate[M] * sharedOut[M, 2048]
//                       + sum_{c=0..7} routerScore[M, c] * expert_W2(x[m*8+c], experts[m, c])
namespace RoutedDownFused {

template<uint32_t M>
class RoutedDownSumKernel {
    static constexpr uint32_t K = 512, N = 2048, G = 2, NT = 1024, NTiles = 2;
    static constexpr uint32_t Choices = 8, Experts = 256, Slots = M * Choices;
    static constexpr uint32_t Lanes = M;
    static constexpr uint32_t Steps = NTiles * G * 4;
    static constexpr uint32_t BSlotBytes = 32768;
    static constexpr uint32_t CStride = 16 * NT;
    static constexpr uint32_t RelayEle = NTiles * G * Lanes * NT;
    static constexpr uint32_t ScaleEle = G * N;
    static constexpr uint32_t DotEle = G * NT;

    struct Batch {
        uint16_t expert;
        uint8_t active;
        uint8_t pad;
        uint8_t rows[16];
    };

    TBuf<TPosition::A1> lhsBuf_, relayBuf_, accL1Buf_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    TBuf<TPosition::VECCALC> ub_;

    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<float> scales_, tokSc_;
    GlobalTensor<int32_t> experts_;
    GlobalTensor<half> rScore_, shOut_, shGate_, resid_, y_;

    uint32_t curExpert_;
    __aicore__ inline bool nextBatch(LocalTensor<int32_t>& heads, LocalTensor<int32_t>& links, Batch& bt) {
        auto headsU64 = heads.ReinterpretCast<uint64_t>();
        while (curExpert_ < Experts) {
            if ((curExpert_ & 1) == 0 && headsU64.GetValue(curExpert_ >> 1) == 0ULL) {
                curExpert_ += 2;
                continue;
            }
            int32_t link = heads.GetValue(curExpert_);
            if (!link) { ++curExpert_; continue; }
            uint32_t cnt = 0;
            for (; link && cnt < M; link = links.GetValue(link - 1)) {
                bt.rows[cnt++] = static_cast<uint8_t>(link - 1);
            }
            bt.expert = static_cast<uint16_t>(curExpert_);
            bt.active = static_cast<uint8_t>(cnt);
            ++curExpert_;
            return true;
        }
        return false;
    }

    __aicore__ inline void ReduceStep(
        const Batch& bt, uint32_t pSlot, uint32_t pScS, uint32_t lane, uint32_t nt, uint32_t vSlot,
        LocalTensor<int32_t>& relBase, LocalTensor<float>& accL1,
        LocalTensor<int32_t>& dotBase, LocalTensor<float>& scBase, LocalTensor<float>& accUBase,
        LocalTensor<float>& combinedW) {
        const uint32_t slot = bt.rows[lane];
        const uint32_t tok  = slot >> 3;
        const uint32_t colBase = nt * NT;
        auto dotDst = dotBase[vSlot * DotEle];
        auto accDst = accUBase[vSlot * NT];

        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dotDst, relBase[pSlot * RelayEle + nt * G * Lanes * NT + lane * NT],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(NT / 8),
                                static_cast<uint16_t>((Lanes - 1) * NT / 8), 0});
        DataCopy(accDst, accL1[tok * N + colBase], NT);
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (lane == 0 && nt == 0) WaitFlag<HardEvent::MTE2_V>(2 + pScS);
        WaitFlag<HardEvent::MTE3_V>(vSlot);

        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto sp = (__ubuf__ float*)scBase[pScS * ScaleEle].GetPhyAddr();
        auto ap = (__ubuf__ float*)accDst.GetPhyAddr();
        auto wp = (__ubuf__ float*)combinedW[slot].GetPhyAddr();

        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> cw;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(cw, wp);
            for (uint16_t j = 0; j < NT; j += 64) {
                Reg::RegTensor<int32_t> d0, d1;
                Reg::RegTensor<float> v0, v1, s0, s1, sum, prev;
                Reg::DataCopy(d0, dp + j);
                Reg::Cast<float, int32_t, i2f>(v0, d0, all);
                Reg::DataCopy(s0, sp + colBase + j);
                Reg::Mul(sum, v0, s0, all);
                Reg::DataCopy(d1, dp + NT + j);
                Reg::Cast<float, int32_t, i2f>(v1, d1, all);
                Reg::DataCopy(s1, sp + N + colBase + j);
                Reg::MulAddDst(sum, v1, s1, all);
                Reg::DataCopy(prev, ap + j);
                Reg::MulAddDst(prev, sum, cw, all);
                Reg::DataCopy(ap + j, prev, all);
            }
        }
        SetFlag<HardEvent::V_MTE1>(vSlot);
        SetFlag<HardEvent::V_MTE3>(vSlot);
        WaitFlag<HardEvent::V_MTE3>(vSlot);
        DataCopy(accL1[tok * N + colBase], accDst, NT);
        SetFlag<HardEvent::MTE3_V>(vSlot);
    }

public:
    __aicore__ inline void Run(
        GM_ADDR xx, GM_ADDR ww, GM_ADDR sc, GM_ADDR expIds, GM_ADDR tokSc,
        GM_ADDR routerSc, GM_ADDR shOut, GM_ADDR shGate, GM_ADDR resid, GM_ADDR yy) {
        x_.SetGlobalBuffer((__gm__ int8_t*)xx);
        w_.SetGlobalBuffer((__gm__ uint8_t*)ww);
        scales_.SetGlobalBuffer((__gm__ float*)sc);
        experts_.SetGlobalBuffer((__gm__ int32_t*)expIds);
        tokSc_.SetGlobalBuffer((__gm__ float*)tokSc);
        rScore_.SetGlobalBuffer((__gm__ half*)routerSc);
        shOut_.SetGlobalBuffer((__gm__ half*)shOut);
        shGate_.SetGlobalBuffer((__gm__ half*)shGate);
        resid_.SetGlobalBuffer((__gm__ half*)resid);
        y_.SetGlobalBuffer((__gm__ half*)yy);

        TPipe pipe;
        pipe.InitBuffer(lhsBuf_, 2 * 16 * K);
        pipe.InitBuffer(relayBuf_, 2 * RelayEle * sizeof(int32_t));
        pipe.InitBuffer(accL1Buf_, M * N * sizeof(float));
        pipe.InitBuffer(a_, 16 * K);
        pipe.InitBuffer(b_, 2 * BSlotBytes);
        pipe.InitBuffer(c_, 2 * CStride * sizeof(int32_t));
        pipe.InitBuffer(ub_, 128 * 1024);

        auto ubF       = ub_.Get<float>();
        auto dotBase   = ubF[0].ReinterpretCast<int32_t>();
        auto scBase    = ubF[2 * DotEle];
        auto accUBase  = ubF[2 * DotEle + 3 * ScaleEle];
        auto combinedW = ubF[2 * DotEle + 3 * ScaleEle + 2 * NT];
        auto ids       = combinedW[Slots].ReinterpretCast<int32_t>();
        auto heads     = ids[Slots];
        auto links     = heads[Experts];
        auto rScoreH   = links[Slots].ReinterpretCast<half>();

        auto lhsBase = lhsBuf_.Get<int8_t>();
        auto relBase = relayBuf_.Get<int32_t>();
        auto accL1   = accL1Buf_.Get<float>();
        auto ca      = a_.Get<int8_t>();
        auto cb      = b_.Get<uint8_t>();
        auto cc      = c_.Get<int32_t>();

        Duplicate(accUBase, 0.0f, N);
        DataCopy(combinedW, tokSc_, Slots);
        DataCopy(rScoreH, rScore_, Slots);
        DataCopy(ids, experts_, Slots);
        Duplicate(heads, static_cast<int32_t>(0), Experts);
        PipeBarrier<PIPE_ALL>();

        for (uint32_t m = 0; m < M; ++m) {
            DataCopy(accL1[m * N], accUBase, N);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(accUBase, rScoreH, RoundMode::CAST_NONE, Slots);
        PipeBarrier<PIPE_V>();
        Mul(combinedW, combinedW, accUBase, Slots);
        PipeBarrier<PIPE_ALL>();

        for (int32_t slot = static_cast<int32_t>(Slots) - 1; slot >= 0; --slot) {
            uint32_t ex = static_cast<uint32_t>(ids.GetValue(slot));
            if (ex >= Experts) return;
            links.SetValue(slot, heads.GetValue(ex));
            heads.SetValue(ex, slot + 1);
        }

        curExpert_ = 0;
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
        SetFlag<HardEvent::M_MTE1>(4);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(3);
        SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_MTE1>(0);

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        for (uint32_t l = 0; l < bCur.active; ++l) {
            DataCopy(lhsBase[l * 32], x_[static_cast<uint64_t>(bCur.rows[l]) * K], {static_cast<uint16_t>(K / 32), 1, 0, 15});
        }
        SetFlag<HardEvent::MTE2_MTE1>(0);

        WaitFlag<HardEvent::V_MTE2>(2);
        DataCopy(scBase[0], scales_[static_cast<uint64_t>(bCur.expert) * ScaleEle], ScaleEle);
        SetFlag<HardEvent::MTE2_V>(2);

        WaitFlag<HardEvent::M_MTE2>(0);
        LoadData(cb[0], w_[static_cast<uint64_t>(bCur.expert) * K * N / 2], {0, 64, 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(0);

        Batch bPrev{};
        uint32_t bi = 0;
        uint32_t globalStep = 0;
        while (true) {
            const uint32_t curSlot = bi & 1;
            const uint32_t nxtSlot = curSlot ^ 1;
            const uint32_t nxtScS  = (bi + 1) % 3;
            const bool hasPrev = (bi > 0);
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
                    DataCopy(lhsBase[nxtSlot * 16 * K + l * 32], x_[static_cast<uint64_t>(bNxt.rows[l]) * K],
                             {static_cast<uint16_t>(K / 32), 1, 0, 15});
                }
                SetFlag<HardEvent::MTE2_MTE1>(nxtSlot);

                WaitFlag<HardEvent::V_MTE2>(2 + nxtScS);
                DataCopy(scBase[nxtScS * ScaleEle], scales_[static_cast<uint64_t>(bNxt.expert) * ScaleEle], ScaleEle);
                SetFlag<HardEvent::MTE2_V>(2 + nxtScS);
            }

            WaitFlag<HardEvent::MTE1_FIX>(curSlot);
            WaitFlag<HardEvent::MTE1_M>(4);
            if (hasPrev) {
                WaitFlag<HardEvent::FIX_MTE1>(prevSlot);
                WaitFlag<HardEvent::MTE3_MTE1>(0);
            }

            const uint64_t expBase = static_cast<uint64_t>(bCur.expert) * K * N / 2;
            const uint64_t nxtExpBase = hasNext ? (static_cast<uint64_t>(bNxt.expert) * K * N / 2) : 0ULL;
            const uint32_t prevTotalOps = hasPrev ? (static_cast<uint32_t>(bPrev.active) * NTiles) : 0u;
            uint32_t prevOp = 0;

            FixpipeParamsV220 fix{};
            fix.mSize = bCur.active; fix.nSize = NT; fix.srcStride = 16; fix.dstStride = NT;
            fix.quantPre = QuantMode_t::NoQuant;

            for (uint32_t s = 0; s < Steps; ++s) {
                const uint32_t bSlot    = globalStep & 1;
                const uint32_t nxtBSlot = (globalStep + 1) & 1;
                if (s + 1 < Steps) {
                    const uint32_t sN = s + 1, tN = sN >> 2, ntN = tN / G, gN = tN % G, stN = sN & 3;
                    const uint64_t offN = expBase + static_cast<uint64_t>(4 * gN + stN) * N * 32 + static_cast<uint64_t>(ntN) * (NT * 32);
                    WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                    LoadData(cb[nxtBSlot * BSlotBytes], w_[offN], {0, 64, 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                } else if (hasNext) {
                    WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                    LoadData(cb[nxtBSlot * BSlotBytes], w_[nxtExpBase], {0, 64, 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                }

                const uint32_t tileIdx = s >> 2;
                const uint32_t step    = s & 3;
                const uint32_t nt      = tileIdx / G;
                const uint32_t g       = tileIdx % G;
                const uint32_t cSlot   = tileIdx & 1;

                if (step == 0) WaitFlag<HardEvent::FIX_M>(cSlot);
                WaitFlag<HardEvent::MTE2_M>(bSlot);
                const uint32_t kk = 256 * g + step * 64;
                mad_s8s4((__cc__ int32_t*)cc[cSlot * CStride].GetPhyAddr(),
                         (__ca__ int8_t*)ca[kk * 16].GetPhyAddr(),
                         (__cb__ void*)cb[bSlot * BSlotBytes].GetPhyAddr(),
                         0, 16, 64, NT, 0, false, false, step == 0);
                SetFlag<HardEvent::M_MTE2>(bSlot);

                if (step == 3) {
                    SetFlag<HardEvent::M_FIX>(cSlot);
                    WaitFlag<HardEvent::M_FIX>(cSlot);
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[curSlot * RelayEle + (nt * G + g) * Lanes * NT],
                                                             cc[cSlot * CStride], fix);
                    SetFlag<HardEvent::FIX_M>(cSlot);
                }

                if (hasPrev && prevOp < prevTotalOps) {
                    const uint32_t target = ((s + 1) * prevTotalOps) / Steps;
                    while (prevOp < target) {
                        ReduceStep(bPrev, prevSlot, prevScS, prevOp >> 1, prevOp & 1, prevOp & 1,
                                   relBase, accL1, dotBase, scBase, accUBase, combinedW);
                        ++prevOp;
                    }
                }
                ++globalStep;
            }
            SetFlag<HardEvent::M_MTE1>(4);
            SetFlag<HardEvent::FIX_MTE1>(curSlot);
            if (hasPrev) {
                SetFlag<HardEvent::V_MTE2>(2 + prevScS);
                SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                SetFlag<HardEvent::MTE3_MTE1>(0);
            }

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
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            uint32_t totalOps = static_cast<uint32_t>(bCur.active) * NTiles;
            for (uint32_t op = 0; op < totalOps; ++op) {
                ReduceStep(bCur, lastSlot, lastScS, op >> 1, op & 1, op & 1,
                           relBase, accL1, dotBase, scBase, accUBase, combinedW);
            }
            SetFlag<HardEvent::V_MTE2>(2 + lastScS);
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::M_MTE2>(0); WaitFlag<HardEvent::M_MTE2>(1);
        WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::M_MTE1>(4);
        WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();

        // Final fused epilogue: y[m] = half(accL1[m]) + shGate[m] * shOut[m] + resid[m]
        auto ubH = ub_.Get<half>();
        auto sgH = ubH[0];
        auto shB = ubH[16];
        auto rsB = ubH[16 + 8192];
        auto rtF = ub_.Get<float>()[16 + 8192];
        auto outH = ubH[33792];

        DataCopyExtParams sgPad{1, static_cast<uint32_t>(M * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> sgPadExt{false, 0, 0, static_cast<half>(0)};
        DataCopyPad(sgH, shGate_, sgPad, sgPadExt);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m0 = 0; m0 < M; m0 += 4) {
            DataCopy(shB, shOut_[m0 * N], 4 * N);
            DataCopy(rsB, resid_[m0 * N], 4 * N);
            DataCopy(rtF, accL1[m0 * N], 4 * N);
            PipeBarrier<PIPE_ALL>();
            auto sgp = (__ubuf__ half*)sgH[m0].GetPhyAddr();
            auto shp = (__ubuf__ half*)shB.GetPhyAddr();
            auto rsp = (__ubuf__ half*)rsB.GetPhyAddr();
            auto rtp = (__ubuf__ float*)rtF.GetPhyAddr();
            auto op  = (__ubuf__ half*)outH.GetPhyAddr();
            __VEC_SCOPE__ {
                auto allF = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                auto allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
                static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                for (uint16_t r = 0; r < 4; ++r) {
                    Reg::RegTensor<half> sgv;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sgv, sgp + r);
                    for (uint16_t j = 0; j < N; j += 128) {
                        Reg::RegTensor<float> rf0, rf1;
                        Reg::RegTensor<half> rh0, rh1, shv, rsv, prod;
                        Reg::DataCopy(rf0, rtp + r * N + j);
                        Reg::DataCopy(rf1, rtp + r * N + j + 64);
                        Reg::Cast<half, float, f2h>(rh0, rf0, allF);
                        Reg::Cast<half, float, f2h>(rh1, rf1, allF);

                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(shv, shp + r * N + j);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(rsv, rsp + r * N + j);
                        Reg::Mul(prod, shv, sgv, allH);
                        Reg::Add(prod, prod, rh0, allH);
                        Reg::Add(prod, prod, rsv, allH);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(op + r * N + j, prod, allF);

                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(shv, shp + r * N + j + 64);
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(rsv, rsp + r * N + j + 64);
                        Reg::Mul(prod, shv, sgv, allH);
                        Reg::Add(prod, prod, rh1, allH);
                        Reg::Add(prod, prod, rsv, allH);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(op + r * N + j + 64, prod, allF);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(y_[m0 * N], outH, 4 * N);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace RoutedDownFused

extern "C" __global__ __aicore__ void x90_verify_routed_down_sum(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR expert_ids, GM_ADDR per_token_scale,
    GM_ADDR router_scores, GM_ADDR shared_out, GM_ADDR shared_gate, GM_ADDR residual,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        RoutedDownFused::RoutedDownSumKernel<8> op;
        op.Run(x, w, scale, expert_ids, per_token_scale, router_scores, shared_out, shared_gate, residual, y);
    } else {
        RoutedDownFused::RoutedDownSumKernel<16> op;
        op.Run(x, w, scale, expert_ids, per_token_scale, router_scores, shared_out, shared_gate, residual, y);
    }
}
