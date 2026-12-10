#include "kernel_operator.h"
using namespace AscendC;

namespace {
// Ultra-fast 1 MB L1 ping-pong + direct GM->L0B double-buffered + register __VEC_SCOPE__ W4A8 LM Head!
// Shape: [16, 2048] x [2048, 248320] (I4ZN, G=8 groups of K=256), Tile W=512 (485 tiles on 1 unified core).
// L1 budget: lhs(32KB) + 2*relay(512KB) + 2*scale(16KB) = 560 KB <= 1 MB.
// L0A: 32 KB (loaded ONCE!). L0B: 2*16KB = 32 KB. L0C: 2*32KB = 64 KB. UB: ~42.1 KB <= 128 KB.
class PipelinedLmHead {
    static constexpr uint32_t M = 16, K = 2048, N = 248320, W = 512, G = 8;
    static constexpr uint32_t Ele = M * W;           // 8192
    static constexpr uint32_t TotalSteps = K / 64;   // 32
    static constexpr uint32_t BSliceBytes = W * 32;  // 16384 B
    static constexpr uint32_t Fractals = W / 16;     // 32
    static constexpr uint32_t CStride = M * W;       // 8192 int32s (32 KB)
    static constexpr uint32_t RelayEle = G * M * W;  // 65536 int32s (256 KB)
    static constexpr uint32_t ScaleEle = G * W;      // 4096 halfs (8 KB)
    static constexpr uint32_t DotsStride = G * W;    // 4096 int32s (16 KB)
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
        auto a1 = lhs.Get<int8_t>();
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = M; pr.dValue = 256; pr.srcDValue = K;
        pr.dstNzC0Stride = M; pr.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) {
            DataCopy(a1[g * M * 256], x[g * 256], pr);
        }
        PipeBarrier<PIPE_ALL>();
        LoadData(a0.Get<int8_t>(), a1, {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void produceTile(uint32_t col, uint32_t tIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        auto ca = a0.Get<int8_t>();
        auto cb = b0.Get<uint8_t>();
        auto cc = c0.Get<int32_t>();
        auto relCur = relayBuf.Get<int32_t>()[slot * RelayEle];
        auto scL1   = scaleL1Buf.Get<half>()[slot * ScaleEle];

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
            const uint32_t bCur = s & 1;
            const uint32_t bNxt = bCur ^ 1;
            const uint32_t g = s >> 2;
            const uint32_t step = s & 3;
            const uint32_t cSlot = g & 1;
            auto ccCur = cc[cSlot * CStride];

            if (step == 0 && g >= 2) {
                WaitFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
            if (s + 1 < TotalSteps) {
                if (s >= 1) {
                    WaitFlag<HardEvent::M_MTE2>(bNxt ? EVENT_ID1 : EVENT_ID0);
                }
                const uint64_t offN = (static_cast<uint64_t>(s + 1) * N + col) * 32;
                LoadData(cb[bNxt * BSliceBytes], weight[offN], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(bNxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_M>(bCur ? EVENT_ID1 : EVENT_ID0);
            const uint32_t kk = s * 64;
            mad_s8s4((__cc__ int32_t*)ccCur.GetPhyAddr(),
                     (__ca__ int8_t*)ca[kk * 16].GetPhyAddr(),
                     (__cb__ void*)cb[bCur * BSliceBytes].GetPhyAddr(),
                     0, M, 64, W, 0, false, false, step == 0);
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
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_MTE1>(evRel);
    }

    __aicore__ inline void finishTile(uint32_t col, uint32_t tIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        auto buf     = work.Get<float>();
        auto dotsBase = buf[0].ReinterpretCast<int32_t>();
        auto sc      = buf[SFloat];
        auto sh      = buf[SHalf].ReinterpretCast<half>();
        auto outBase = buf[OutOff].ReinterpretCast<half>();
        auto tokens  = buf[TokOff];
        auto scL1    = scaleL1Buf.Get<half>()[slot * ScaleEle];
        auto relCur  = relayBuf.Get<int32_t>()[slot * RelayEle];

        if (tIdx >= 1) {
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(evSc);
        DataCopy(sh, scL1, ScaleEle);
        SetFlag<HardEvent::MTE1_MTE2>(evSc);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
        Cast(sc, sh, RoundMode::CAST_NONE, ScaleEle);
        PipeBarrier<PIPE_V>();

        auto sp = (__ubuf__ float*)sc.GetPhyAddr();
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
            if (row >= 2) {
                WaitFlag<HardEvent::MTE3_V>(evO);
            }
            WaitFlag<HardEvent::MTE1_V>(evMV);
            auto dp = (__ubuf__ int32_t*)dotsBase[rs * DotsStride].GetPhyAddr();
            auto out = outBase[rs * W];
            auto yp = (__ubuf__ half*)out.GetPhyAddr();
            auto tp = tpBase + row;
            __VEC_SCOPE__ {
                static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr Reg::CastTrait packHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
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
            }
            SetFlag<HardEvent::V_MTE1>(evMV);
            SetFlag<HardEvent::V_MTE3>(evO);
            WaitFlag<HardEvent::V_MTE3>(evO);
            DataCopy(y[static_cast<uint64_t>(row) * N + col], out, W);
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
        x.SetGlobalBuffer((__gm__ int8_t*)q);
        weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s);
        ts.SetGlobalBuffer((__gm__ float*)t);
        y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        pipe.InitBuffer(lhs, M * K);
        pipe.InitBuffer(relayBuf, 2 * RelayEle * 4);
        pipe.InitBuffer(scaleL1Buf, 2 * ScaleEle * 2);
        pipe.InitBuffer(a0, M * K);
        pipe.InitBuffer(b0, 2 * BSliceBytes);
        pipe.InitBuffer(c0, 2 * Ele * 4);
        pipe.InitBuffer(work, End * 4);

        auto buf = work.Get<float>();
        DataCopy(buf[TokOff], ts, M);
        PackAndLoadAOnce();

        constexpr uint32_t NumTiles = N / W; // 485
        produceTile(0, 0, 0);
        for (uint32_t ti = 0; ti < NumTiles; ++ti) {
            const uint32_t cur = ti & 1;
            const uint32_t nxt = cur ^ 1;
            if (ti + 1 < NumTiles) {
                produceTile((ti + 1) * W, ti + 1, nxt);
            }
            finishTile(ti * W, ti, cur);
        }
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        const uint32_t last = (NumTiles - 1) & 1;
        WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::MTE1_FIX>(last ? EVENT_ID1 : EVENT_ID0);
        const uint32_t prev = last ^ 1;
        WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::MTE1_FIX>(prev ? EVENT_ID1 : EVENT_ID0);
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_verify_lm_head(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    (void)tiling;
    PipelinedLmHead op;
    op.Run(x, w, s, tok, y);
}
