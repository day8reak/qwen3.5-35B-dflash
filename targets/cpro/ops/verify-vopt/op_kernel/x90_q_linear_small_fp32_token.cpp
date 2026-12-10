#include "kernel_operator.h"
using namespace AscendC;

namespace {
// Ultra-fast register-resident __VEC_SCOPE__ + MulAddDst + double-buffered dots[2] small W4A8 linear!
// Covers shared_expert gate/up/down, router, k_proj, v_proj, in_proj_b (190 calls per 40L round!).
// For K=512, N=2048 (shared_expert.down_proj): W=1024 (full 32KB L0B bursts, 2 tiles instead of 4!).
template<uint32_t K, uint32_t N, uint32_t W>
class FastSmallProjV2 {
    static constexpr uint32_t M = 16, G = K / 256, Ele = M * W;
    static constexpr uint32_t TotalSteps = K / 64;
    static constexpr uint32_t BSliceBytes = W * 32;
    static constexpr uint32_t Fractals = W / 16;
    static constexpr uint32_t CStride = M * W;
    static constexpr uint32_t RelayEle = G * M * W; // max 8*16*512 = 65536 i32 (256KB) or 2*16*1024 = 32768 i32 (128KB)
    static constexpr uint32_t ScaleEle = G * W;
    static constexpr uint32_t NumTiles = N / W;

    static constexpr uint32_t DotsStride = G * W;
    static constexpr uint32_t SFloat = 2 * DotsStride;
    static constexpr uint32_t SHalf  = SFloat + G * W;
    static constexpr uint32_t OutOff = SHalf + (G * W) / 2;
    static constexpr uint32_t TokOff = OutOff + W;
    static constexpr uint32_t End    = TokOff + M;

    TBuf<TPosition::A1> lhs, relayBuf, scaleL1Buf;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weight;
    GlobalTensor<half> scale, y;
    GlobalTensor<float> ts;

    __aicore__ inline void PackAndLoadAOnce() {
        auto a1 = lhs.template Get<int8_t>();
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = 16; pr.dValue = 256; pr.srcDValue = K;
        pr.dstNzC0Stride = 16; pr.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) DataCopy(a1[g * M * 256], x[g * 256], pr);
        PipeBarrier<PIPE_ALL>();
        LoadData(a0.template Get<int8_t>(), a1, {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void produceTile(uint32_t col, uint32_t tIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        auto ca = a0.template Get<int8_t>();
        auto cb = b0.template Get<uint8_t>();
        auto cc = c0.template Get<int32_t>();
        auto relCur = relayBuf.template Get<int32_t>()[slot * RelayEle];
        auto scL1   = scaleL1Buf.template Get<half>()[slot * ScaleEle];

        if (tIdx >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(evSc);
            WaitFlag<HardEvent::MTE1_FIX>(evRel);
        }
        DataCopy(scL1, scale[col], {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                    static_cast<uint16_t>((N - W) / 16), 0});
        SetFlag<HardEvent::MTE2_MTE1>(evSc);

        LoadData(cb[0], weight[static_cast<uint64_t>(col) * 32], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(EVENT_ID0);

        for (uint32_t s = 0; s < TotalSteps; ++s) {
            const uint32_t bCur = s & 1, bNxt = bCur ^ 1, g = s >> 2, step = s & 3, cSlot = g & 1;
            auto ccCur = cc[cSlot * CStride];
            if (step == 0 && g >= 2) WaitFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            if (s + 1 < TotalSteps) {
                if (s >= 1) WaitFlag<HardEvent::M_MTE2>(bNxt ? EVENT_ID1 : EVENT_ID0);
                const uint64_t offN = (static_cast<uint64_t>(s + 1) * N + col) * 32;
                LoadData(cb[bNxt * BSliceBytes], weight[offN], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(bNxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_M>(bCur ? EVENT_ID1 : EVENT_ID0);
            mad_s8s4((__cc__ int32_t*)ccCur.GetPhyAddr(), (__ca__ int8_t*)ca[s * 64 * 16].GetPhyAddr(),
                     (__cb__ void*)cb[bCur * BSliceBytes].GetPhyAddr(), 0, M, 64, W, 0, false, false, step == 0);
            SetFlag<HardEvent::M_MTE2>(bCur ? EVENT_ID1 : EVENT_ID0);
            if (step == 3) {
                SetFlag<HardEvent::M_FIX>(cSlot ? EVENT_ID1 : EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(cSlot ? EVENT_ID1 : EVENT_ID0);
                FixpipeParamsV220 fp{};
                fp.mSize = M; fp.nSize = W; fp.srcStride = M; fp.dstStride = W;
                fp.quantPre = QuantMode_t::NoQuant;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relCur[g * Ele], ccCur, fp);
                SetFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID0); WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (G >= 2) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_MTE1>(evRel);
    }

    __aicore__ inline void finishTile(uint32_t col, uint32_t tIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        auto buf      = work.template Get<float>();
        auto dotsBase = buf[0].template ReinterpretCast<int32_t>();
        auto sc       = buf[SFloat];
        auto sh       = buf[SHalf].template ReinterpretCast<half>();
        auto outBase  = buf[OutOff].template ReinterpretCast<half>();
        auto tokens   = buf[TokOff];
        auto scL1     = scaleL1Buf.template Get<half>()[slot * ScaleEle];
        auto relCur   = relayBuf.template Get<int32_t>()[slot * RelayEle];

        if (tIdx >= 1) WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::MTE2_MTE1>(evSc);
        DataCopy(sh, scL1, ScaleEle);
        SetFlag<HardEvent::MTE1_MTE2>(evSc);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
        Cast(sc, sh, RoundMode::CAST_NONE, ScaleEle);
        PipeBarrier<PIPE_V>();

        auto sp     = (__ubuf__ float*)sc.GetPhyAddr();
        auto tpBase = (__ubuf__ float*)tokens.GetPhyAddr();
        const DataCopyParams dotCopy{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                                     static_cast<uint16_t>((M - 1) * W / 8), 0};

        WaitFlag<HardEvent::FIX_MTE1>(evRel);
        DataCopy(dotsBase[0], relCur[0], dotCopy);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t rs = row & 1, rn = rs ^ 1;
            const event_t evMV = rs ? EVENT_ID5 : EVENT_ID4, evMVN = rn ? EVENT_ID5 : EVENT_ID4;
            const event_t evO  = rs ? EVENT_ID1 : EVENT_ID0;

            if (row + 1 < M) {
                if (row >= 1) WaitFlag<HardEvent::V_MTE1>(evMVN);
                DataCopy(dotsBase[rn * DotsStride], relCur[(row + 1) * W], dotCopy);
                SetFlag<HardEvent::MTE1_V>(evMVN);
            }
            if (row >= 2) WaitFlag<HardEvent::MTE3_V>(evO);
            WaitFlag<HardEvent::MTE1_V>(evMV);

            auto dp   = (__ubuf__ int32_t*)dotsBase[rs * DotsStride].GetPhyAddr();
            auto outT = outBase[rs * W];
            auto yp   = (__ubuf__ half*)outT.GetPhyAddr();
            auto tp   = tpBase + row;
            __VEC_SCOPE__ {
                static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr Reg::CastTrait packHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                if constexpr (W >= 64) {
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> tsv, val, scalev, prd, acc;
                    Reg::RegTensor<half> result;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tsv, tp);
                    for (uint16_t j = 0; j < W; j += 64) {
                        Reg::DataCopy(dot, dp + j);
                        Reg::Cast<float, int32_t, cvt>(val, dot, all);
                        Reg::DataCopy(scalev, sp + j);
                        Reg::Mul(acc, val, scalev, all);
                        #pragma unroll
                        for (uint16_t g = 1; g < G; ++g) {
                            Reg::DataCopy(dot, dp + g * W + j);
                            Reg::Cast<float, int32_t, cvt>(val, dot, all);
                            Reg::DataCopy(scalev, sp + g * W + j);
                            Reg::MulAddDst(acc, val, scalev, all);
                        }
                        Reg::Mul(prd, acc, tsv, all);
                        Reg::Cast<half, float, packHalf>(result, prd, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp + j, result, all);
                    }
                } else {
                    uint32_t ww = W;
                    auto mW = Reg::UpdateMask<float>(ww);
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> tsv, val, scalev, prd, acc;
                    Reg::RegTensor<half> result;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tsv, tp);
                    Reg::DataCopy(dot, dp);
                    Reg::Cast<float, int32_t, cvt>(val, dot, mW);
                    Reg::DataCopy(scalev, sp);
                    Reg::Mul(acc, val, scalev, mW);
                    #pragma unroll
                    for (uint16_t g = 1; g < G; ++g) {
                        Reg::DataCopy(dot, dp + g * W);
                        Reg::Cast<float, int32_t, cvt>(val, dot, mW);
                        Reg::DataCopy(scalev, sp + g * W);
                        Reg::MulAddDst(acc, val, scalev, mW);
                    }
                    Reg::Mul(prd, acc, tsv, mW);
                    Reg::Cast<half, float, packHalf>(result, prd, mW);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp, result, mW);
                }
            }
            SetFlag<HardEvent::V_MTE1>(evMV);
            SetFlag<HardEvent::V_MTE3>(evO);
            WaitFlag<HardEvent::V_MTE3>(evO);
            DataCopy(y[static_cast<uint64_t>(row) * N + col], outT, W);
            SetFlag<HardEvent::MTE3_V>(evO);
        }
        SetFlag<HardEvent::MTE1_FIX>(evRel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR out) {
        x.SetGlobalBuffer((__gm__ int8_t*)q); weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s); ts.SetGlobalBuffer((__gm__ float*)t); y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        const uint32_t slots = (NumTiles > 1) ? 2u : 1u;
        pipe.InitBuffer(lhs, M * K);
        pipe.InitBuffer(relayBuf, slots * RelayEle * 4);
        pipe.InitBuffer(scaleL1Buf, slots * ScaleEle * 2);
        pipe.InitBuffer(a0, M * K);
        pipe.InitBuffer(b0, 2 * BSliceBytes);
        pipe.InitBuffer(c0, 2 * Ele * 4);
        pipe.InitBuffer(work, End * 4);

        auto buf = work.template Get<float>();
        DataCopy(buf[TokOff], ts, M);
        PackAndLoadAOnce();

        produceTile(0, 0, 0);
        for (uint32_t ti = 0; ti < NumTiles; ++ti) {
            const uint32_t cur = ti & 1;
            const uint32_t nxt = cur ^ 1;
            if (ti + 1 < NumTiles) produceTile((ti + 1) * W, ti + 1, nxt);
            finishTile(ti * W, ti, cur);
        }
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        const uint32_t last = (NumTiles - 1) & 1;
        WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::MTE1_FIX>(last ? EVENT_ID1 : EVENT_ID0);
        if (NumTiles >= 2) {
            const uint32_t prev = last ^ 1;
            WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::MTE1_FIX>(prev ? EVENT_ID1 : EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_q_linear_small_fp32_token(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 512) {
        FastSmallProjV2<2048, 512, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 512 && t.n == 2048) {
        FastSmallProjV2<512, 2048, 1024> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 256) {
        FastSmallProjV2<2048, 256, 256> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 32) {
        FastSmallProjV2<2048, 32, 32> op; op.Run(x, w, s, tok, y);
    }
}
