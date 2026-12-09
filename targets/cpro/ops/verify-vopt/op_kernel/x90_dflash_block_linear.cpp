#include "kernel_operator.h"
using namespace AscendC;

namespace {
template<uint32_t K, uint32_t N, uint32_t W>
class PipelinedBlockProj {
    static constexpr uint32_t M = 16, G = K / 256, Ele = M * W;
    static constexpr uint32_t TotalSteps = K / 64; // 4 * G
    static constexpr uint32_t BSliceBytes = W * 32;
    static constexpr uint32_t Fractals = W / 16;
    static constexpr uint32_t CStride = M * W;
    static constexpr uint32_t RelayEle = G * M * W; // int32s per slot (max 65536 = 256 KB)
    static constexpr uint32_t ScaleEle = G * W;     // halfs per tile (max 4096 = 8 KB)
    // UB layout (int32 / float units):
    //   [0 .. G*W)              : dots (1 row x G groups of W int32s, max 16 KB)
    //   [G*W .. 2*G*W)          : sc (G*W floats, max 16 KB)
    //   [2*G*W .. 2*G*W+G*W/2)  : sh (G*W halfs, max 8 KB)
    //   [.. + W)                : out[2] (2 * W halfs = W int32s, max 2 KB)
    //   [.. + M)                : tokens (16 floats)
    static constexpr uint32_t SFloat = G * W;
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
        for (uint32_t g = 0; g < G; ++g) {
            DataCopy(a1[g * M * 256], x[g * 256], pr);
        }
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
        auto buf     = work.template Get<float>();
        auto dots    = buf[0].template ReinterpretCast<int32_t>();
        auto sc      = buf[SFloat];
        auto sh      = buf[SHalf].template ReinterpretCast<half>();
        auto outBase = buf[OutOff].template ReinterpretCast<half>();
        auto tokens  = buf[TokOff];
        auto scL1    = scaleL1Buf.template Get<half>()[slot * ScaleEle];
        auto relCur  = relayBuf.template Get<int32_t>()[slot * RelayEle];

        // Load scales from L1 -> UB and cast half -> float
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

        auto dp = (__ubuf__ int32_t*)dots.GetPhyAddr();
        auto sp = (__ubuf__ float*)sc.GetPhyAddr();
        auto tpBase = (__ubuf__ float*)tokens.GetPhyAddr();

        // Register-resident __VEC_SCOPE__ row-by-row epilogue (3x less UB traffic than old Cast+Mul+Add!)
        WaitFlag<HardEvent::FIX_MTE1>(evRel);
        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t oSlot = row & 1;
            auto out = outBase[oSlot * W];
            if (row >= 1) {
                WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
            }
            DataCopy(dots, relCur[row * W],
                     {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                      static_cast<uint16_t>((M - 1) * W / 8), 0});
            SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
            if (row >= 2) {
                WaitFlag<HardEvent::MTE3_V>(oSlot ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
            auto yp = (__ubuf__ half*)out.GetPhyAddr();
            auto tp = tpBase + row;
            __VEC_SCOPE__ {
                static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                static constexpr Reg::CastTrait packHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> ts, val, scalev, prd, acc;
                Reg::RegTensor<half> result;
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(ts, tp);
                for (uint16_t j = 0; j < W; j += 64) {
                    for (uint16_t g = 0; g < G; ++g) {
                        Reg::DataCopy(dot, dp + g * W + j);
                        Reg::Cast<float, int32_t, cvt>(val, dot, all);
                        Reg::DataCopy(scalev, sp + g * W + j);
                        if (g) { Reg::Mul(prd, val, scalev, all); Reg::Add(acc, acc, prd, all); }
                        else { Reg::Mul(acc, val, scalev, all); }
                    }
                    Reg::Mul(prd, acc, ts, all);
                    Reg::Cast<half, float, packHalf>(result, prd, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp + j, result, all);
                }
            }
            SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE3>(oSlot ? EVENT_ID1 : EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(oSlot ? EVENT_ID1 : EVENT_ID0);
            DataCopy(y[static_cast<uint64_t>(row) * N + col], out, W);
            SetFlag<HardEvent::MTE3_V>(oSlot ? EVENT_ID1 : EVENT_ID0);
        }
        SetFlag<HardEvent::MTE1_FIX>(evRel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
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

        auto buf = work.template Get<float>();
        DataCopy(buf[TokOff], ts, M);
        PackAndLoadAOnce();

        constexpr uint32_t NumTiles = N / W;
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
        if (NumTiles >= 2) {
            const uint32_t prev = last ^ 1;
            WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::MTE1_FIX>(prev ? EVENT_ID1 : EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_dflash_block_linear(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 8192) {
        PipelinedBlockProj<2048, 8192, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 4096) {
        PipelinedBlockProj<2048, 4096, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 4096 && t.n == 2048) {
        PipelinedBlockProj<4096, 2048, 256> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 512) {
        PipelinedBlockProj<2048, 512, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 256) {
        PipelinedBlockProj<2048, 256, 256> op; op.Run(x, w, s, tok, y);
    }
}
