#include "kernel_operator.h"
using namespace AscendC;

namespace {

// Ultra-fast W=1024 (full 32KB L0B bursts + full 128KB L0C + 2x-4x Cube utilization) pipelined W4A8 linear!
// Splits K into KChunks = (K/256)/4 chunks of GC=4 groups each, accumulating FP32 in 64KB L1 accL1 across K-chunks,
// with double-buffered UB dots[2], accRow[2], and out[2] for zero MTE1<->V<->MTE3 stalls!
template<uint32_t K, uint32_t N>
class PipelinedBlockProjWide {
    static constexpr uint32_t M = 16, W = 1024, GC = 4, G = K / 256;
    static constexpr uint32_t KChunks = G / GC;       // 2 for K=2048, 4 for K=4096
    static constexpr uint32_t NTiles  = N / W;        // 8 for N=8192, 4 for N=4096, 2 for N=2048
    static constexpr uint32_t TotalChunks = NTiles * KChunks;
    static constexpr uint32_t Ele = M * W;            // 16384
    static constexpr uint32_t ChunkSteps = GC * 4;    // 16
    static constexpr uint32_t BSliceBytes = W * 32;   // 32768 B (100% of 1 L0B slot)
    static constexpr uint32_t Fractals = W / 16;      // 64
    static constexpr uint32_t CStride = M * W;        // 16384 int32s (64 KB = 100% of 1 L0C slot)
    static constexpr uint32_t RelayEle = GC * M * W;  // 65536 int32s (256 KB per slot)
    static constexpr uint32_t ScaleEle = GC * W;      // 4096 halfs (8 KB per slot)

    // UB layout (int32 / float units):
    //   [0 .. 2*GC*W)          : dots[2]   (2 x 16 KB = 32 KB)
    //   [+ GC*W)               : sc        (16 KB)
    //   [+ GC*W/2)             : sh        (8 KB)
    //   [+ 2*W)                : accRow[2] (2 x 4 KB = 8 KB)
    //   [+ W)                  : out[2]    (2 x 2 KB = 4 KB)
    //   [+ M)                  : tokens    (64 B)
    static constexpr uint32_t DotsStride = GC * W;                // 4096
    static constexpr uint32_t SFloat     = 2 * DotsStride;        // 8192
    static constexpr uint32_t SHalf      = SFloat + GC * W;       // 12288
    static constexpr uint32_t AccOff     = SHalf + (GC * W) / 2;  // 14336
    static constexpr uint32_t OutOff     = AccOff + 2 * W;        // 16384
    static constexpr uint32_t TokOff     = OutOff + W;            // 17408
    static constexpr uint32_t End        = TokOff + M;            // 17424 (~68.1 KB << 128 KB)

    TBuf<TPosition::A1> lhs, relayBuf, scaleL1Buf, accL1Buf;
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

    __aicore__ inline void produceChunk(uint32_t col, uint32_t kc, uint32_t cIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        const uint32_t gBase = kc * GC;
        const uint32_t sBase = kc * ChunkSteps;
        auto ca = a0.template Get<int8_t>();
        auto cb = b0.template Get<uint8_t>();
        auto cc = c0.template Get<int32_t>();
        auto relCur = relayBuf.template Get<int32_t>()[slot * RelayEle];
        auto scL1   = scaleL1Buf.template Get<half>()[slot * ScaleEle];

        if (cIdx >= 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(evSc);
            WaitFlag<HardEvent::MTE1_FIX>(evRel);
        }
        DataCopy(scL1, scale[static_cast<uint64_t>(gBase) * N + col],
                 {static_cast<uint16_t>(GC), static_cast<uint16_t>(W / 16),
                  static_cast<uint16_t>((N - W) / 16), 0});
        SetFlag<HardEvent::MTE2_MTE1>(evSc);

        const uint64_t off0 = (static_cast<uint64_t>(sBase) * N + col) * 32;
        LoadData(cb[0], weight[off0], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(EVENT_ID0);

        for (uint32_t ls = 0; ls < ChunkSteps; ++ls) {
            const uint32_t bCur = ls & 1;
            const uint32_t bNxt = bCur ^ 1;
            const uint32_t lg   = ls >> 2;
            const uint32_t step = ls & 3;
            const uint32_t cSlot = lg & 1;
            auto ccCur = cc[cSlot * CStride];

            if (step == 0 && lg >= 2) {
                WaitFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
            if (ls + 1 < ChunkSteps) {
                if (ls >= 1) {
                    WaitFlag<HardEvent::M_MTE2>(bNxt ? EVENT_ID1 : EVENT_ID0);
                }
                const uint64_t offN = (static_cast<uint64_t>(sBase + ls + 1) * N + col) * 32;
                LoadData(cb[bNxt * BSliceBytes], weight[offN], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(bNxt ? EVENT_ID1 : EVENT_ID0);
            }
            WaitFlag<HardEvent::MTE2_M>(bCur ? EVENT_ID1 : EVENT_ID0);
            const uint32_t kk = (sBase + ls) * 64;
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
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relCur[lg * Ele], ccCur, fp);
                SetFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_MTE1>(evRel);
    }

    __aicore__ inline void finishChunk(uint32_t col, uint32_t kc, uint32_t cIdx, uint32_t slot) {
        const event_t evSc  = slot ? EVENT_ID3 : EVENT_ID2;
        const event_t evRel = slot ? EVENT_ID1 : EVENT_ID0;
        const bool isFirst = (kc == 0);
        const bool isLast  = (kc == KChunks - 1);

        auto buf     = work.template Get<float>();
        auto dotsBase= buf[0].template ReinterpretCast<int32_t>();
        auto sc      = buf[SFloat];
        auto sh      = buf[SHalf].template ReinterpretCast<half>();
        auto accBase = buf[AccOff];
        auto outBase = buf[OutOff].template ReinterpretCast<half>();
        auto tokens  = buf[TokOff];
        auto scL1    = scaleL1Buf.template Get<half>()[slot * ScaleEle];
        auto relCur  = relayBuf.template Get<int32_t>()[slot * RelayEle];
        auto accL1   = accL1Buf.template Get<float>();

        if (cIdx >= 1) {
            WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(evSc);
        DataCopy(sh, scL1, ScaleEle);
        SetFlag<HardEvent::MTE1_MTE2>(evSc);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
        Cast(sc, sh, RoundMode::CAST_NONE, ScaleEle);
        PipeBarrier<PIPE_V>();

        auto sp     = (__ubuf__ float*)sc.GetPhyAddr();
        auto tpBase = (__ubuf__ float*)tokens.GetPhyAddr();
        const DataCopyParams dotCopy{static_cast<uint16_t>(GC), static_cast<uint16_t>(W / 8),
                                     static_cast<uint16_t>((M - 1) * W / 8), 0};

        // Wait for previous chunk's MTE3 writes to accL1 before reading accL1 (if !isFirst)
        if (!isFirst) {
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
        }
        WaitFlag<HardEvent::FIX_MTE1>(evRel);

        // Prefetch row 0 into slot 0!
        DataCopy(dotsBase[0], relCur[0], dotCopy);
        if (!isFirst) DataCopy(accBase[0], accL1[0], W);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t rs  = row & 1;
            const uint32_t rn  = rs ^ 1;
            const event_t evMV  = rs ? EVENT_ID5 : EVENT_ID4;
            const event_t evMVN = rn ? EVENT_ID5 : EVENT_ID4;
            const event_t evO   = rs ? EVENT_ID1 : EVENT_ID0;

            // Prefetch row + 1 while Vector processes row!
            if (row + 1 < M) {
                if (row >= 1) WaitFlag<HardEvent::V_MTE1>(evMVN);
                if (!isFirst && !isLast && row >= 1) WaitFlag<HardEvent::MTE3_MTE1>(rn ? EVENT_ID7 : EVENT_ID6);
                DataCopy(dotsBase[rn * DotsStride], relCur[(row + 1) * W], dotCopy);
                if (!isFirst) DataCopy(accBase[rn * W], accL1[(row + 1) * W], W);
                SetFlag<HardEvent::MTE1_V>(evMVN);
            }

            if (row >= 2) {
                WaitFlag<HardEvent::MTE3_V>(evO);
            }
            WaitFlag<HardEvent::MTE1_V>(evMV);

            auto dp = (__ubuf__ int32_t*)dotsBase[rs * DotsStride].GetPhyAddr();
            auto ap = (__ubuf__ float*)accBase[rs * W].GetPhyAddr();
            auto out = outBase[rs * W];
            auto yp = (__ubuf__ half*)out.GetPhyAddr();
            auto tp = tpBase + row;

            if (isFirst) {
                // First K-chunk: accumulate 4 groups -> store FP32 to accRow[rs] -> L1 accL1[row*W]
                __VEC_SCOPE__ {
                    static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> val, scalev, acc;
                    for (uint16_t j = 0; j < W; j += 64) {
                        Reg::DataCopy(dot, dp + j);
                        Reg::Cast<float, int32_t, cvt>(val, dot, all);
                        Reg::DataCopy(scalev, sp + j);
                        Reg::Mul(acc, val, scalev, all);
                        #pragma unroll
                        for (uint16_t g = 1; g < GC; ++g) {
                            Reg::DataCopy(dot, dp + g * W + j);
                            Reg::Cast<float, int32_t, cvt>(val, dot, all);
                            Reg::DataCopy(scalev, sp + g * W + j);
                            Reg::MulAddDst(acc, val, scalev, all);
                        }
                        Reg::StoreAlign(ap + j, acc, all);
                    }
                }
                SetFlag<HardEvent::V_MTE1>(evMV);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);
                DataCopy(accL1[row * W], accBase[rs * W], W);
                SetFlag<HardEvent::MTE3_V>(evO);
            } else if (!isLast) {
                // Middle K-chunk (K=4096, kc=1,2): load prev accRow[rs] + add 4 groups -> store back to L1 accL1[row*W]
                __VEC_SCOPE__ {
                    static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> val, scalev, acc;
                    for (uint16_t j = 0; j < W; j += 64) {
                        Reg::LoadAlign(acc, ap + j);
                        #pragma unroll
                        for (uint16_t g = 0; g < GC; ++g) {
                            Reg::DataCopy(dot, dp + g * W + j);
                            Reg::Cast<float, int32_t, cvt>(val, dot, all);
                            Reg::DataCopy(scalev, sp + g * W + j);
                            Reg::MulAddDst(acc, val, scalev, all);
                        }
                        Reg::StoreAlign(ap + j, acc, all);
                    }
                }
                SetFlag<HardEvent::V_MTE1>(evMV);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);
                DataCopy(accL1[row * W], accBase[rs * W], W);
                SetFlag<HardEvent::MTE3_V>(evO);
                SetFlag<HardEvent::MTE3_MTE1>(rs ? EVENT_ID7 : EVENT_ID6);
            } else {
                // Final K-chunk: load prev accRow[rs] + add 4 groups * tokenScale -> Cast FP16 -> GM y!
                __VEC_SCOPE__ {
                    static constexpr Reg::CastTrait cvt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr Reg::CastTrait packHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<int32_t> dot; Reg::RegTensor<float> tsv, val, scalev, prd, acc;
                    Reg::RegTensor<half> result;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tsv, tp);
                    for (uint16_t j = 0; j < W; j += 64) {
                        Reg::LoadAlign(acc, ap + j);
                        #pragma unroll
                        for (uint16_t g = 0; g < GC; ++g) {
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
        }
        SetFlag<HardEvent::MTE1_FIX>(evRel);
        SetFlag<HardEvent::V_MTE1>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        if (!isFirst && !isLast) {
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID7);
        }
        if (!isLast) {
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
        }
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
        pipe.InitBuffer(accL1Buf, M * W * 4);
        pipe.InitBuffer(a0, M * K);
        pipe.InitBuffer(b0, 2 * BSliceBytes);
        pipe.InitBuffer(c0, 2 * Ele * 4);
        pipe.InitBuffer(work, End * 4);

        auto buf = work.template Get<float>();
        DataCopy(buf[TokOff], ts, M);
        PackAndLoadAOnce();

        produceChunk(0, 0, 0, 0);
        for (uint32_t ci = 0; ci < TotalChunks; ++ci) {
            const uint32_t cur = ci & 1;
            const uint32_t nxt = cur ^ 1;
            const uint32_t ti = ci / KChunks;
            const uint32_t kc = ci % KChunks;
            if (ci + 1 < TotalChunks) {
                const uint32_t tiN = (ci + 1) / KChunks;
                const uint32_t kcN = (ci + 1) % KChunks;
                produceChunk(tiN * W, kcN, ci + 1, nxt);
            }
            finishChunk(ti * W, kc, ci, cur);
        }
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID3);
        const uint32_t last = (TotalChunks - 1) & 1;
        WaitFlag<HardEvent::MTE1_MTE2>(last ? EVENT_ID3 : EVENT_ID2);
        WaitFlag<HardEvent::MTE1_FIX>(last ? EVENT_ID1 : EVENT_ID0);
        if (TotalChunks >= 2) {
            const uint32_t prev = last ^ 1;
            WaitFlag<HardEvent::MTE1_MTE2>(prev ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::MTE1_FIX>(prev ? EVENT_ID1 : EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
};

// Small-N specialization (N=512, N=256) with double-buffered dots[2] + MulAddDst
template<uint32_t K, uint32_t N, uint32_t W>
class PipelinedBlockProjSmall {
    static constexpr uint32_t M = 16, G = K / 256, Ele = M * W;
    static constexpr uint32_t TotalSteps = K / 64;
    static constexpr uint32_t BSliceBytes = W * 32;
    static constexpr uint32_t Fractals = W / 16;
    static constexpr uint32_t CStride = M * W;
    static constexpr uint32_t RelayEle = G * M * W;
    static constexpr uint32_t ScaleEle = G * W;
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

public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR out) {
        x.SetGlobalBuffer((__gm__ int8_t*)q);
        weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s);
        ts.SetGlobalBuffer((__gm__ float*)t);
        y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        pipe.InitBuffer(lhs, M * K);
        pipe.InitBuffer(relayBuf, RelayEle * 4);
        pipe.InitBuffer(scaleL1Buf, ScaleEle * 2);
        pipe.InitBuffer(a0, M * K);
        pipe.InitBuffer(b0, 2 * BSliceBytes);
        pipe.InitBuffer(c0, 2 * Ele * 4);
        pipe.InitBuffer(work, End * 4);

        auto buf = work.template Get<float>();
        DataCopy(buf[TokOff], ts, M);
        auto a1 = lhs.template Get<int8_t>();
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = 16; pr.dValue = 256; pr.srcDValue = K;
        pr.dstNzC0Stride = 16; pr.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) DataCopy(a1[g * M * 256], x[g * 256], pr);
        PipeBarrier<PIPE_ALL>();
        LoadData(a0.template Get<int8_t>(), a1, {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();

        auto ca = a0.template Get<int8_t>();
        auto cb = b0.template Get<uint8_t>();
        auto cc = c0.template Get<int32_t>();
        auto relCur = relayBuf.template Get<int32_t>();
        auto scL1   = scaleL1Buf.template Get<half>();

        DataCopy(scL1, scale, ScaleEle);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        LoadData(cb[0], weight[0], {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(EVENT_ID0);

        for (uint32_t s = 0; s < TotalSteps; ++s) {
            const uint32_t bCur = s & 1, bNxt = bCur ^ 1, g = s >> 2, step = s & 3, cSlot = g & 1;
            auto ccCur = cc[cSlot * CStride];
            if (step == 0 && g >= 2) WaitFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            if (s + 1 < TotalSteps) {
                if (s >= 1) WaitFlag<HardEvent::M_MTE2>(bNxt ? EVENT_ID1 : EVENT_ID0);
                LoadData(cb[bNxt * BSliceBytes], weight[static_cast<uint64_t>(s + 1) * N * 32],
                         {0, static_cast<uint8_t>(Fractals), 1, 0, 0, false, 0});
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
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);  WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);

        auto dotsBase = buf[0].template ReinterpretCast<int32_t>();
        auto sc = buf[SFloat]; auto sh = buf[SHalf].template ReinterpretCast<half>();
        auto outBase = buf[OutOff].template ReinterpretCast<half>(); auto tokens = buf[TokOff];
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        DataCopy(sh, scL1, ScaleEle);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID3);
        Cast(sc, sh, RoundMode::CAST_NONE, ScaleEle);
        PipeBarrier<PIPE_V>();

        auto sp = (__ubuf__ float*)sc.GetPhyAddr();
        auto tpBase = (__ubuf__ float*)tokens.GetPhyAddr();
        const DataCopyParams dotCopy{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                                     static_cast<uint16_t>((M - 1) * W / 8), 0};
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
        DataCopy(dotsBase[0], relCur[0], dotCopy);
        SetFlag<HardEvent::MTE1_V>(EVENT_ID4);

        for (uint32_t row = 0; row < M; ++row) {
            const uint32_t rs = row & 1, rn = rs ^ 1;
            const event_t evMV = rs ? EVENT_ID5 : EVENT_ID4, evMVN = rn ? EVENT_ID5 : EVENT_ID4;
            const event_t evO = rs ? EVENT_ID1 : EVENT_ID0;
            if (row + 1 < M) {
                if (row >= 1) WaitFlag<HardEvent::V_MTE1>(evMVN);
                DataCopy(dotsBase[rn * DotsStride], relCur[(row + 1) * W], dotCopy);
                SetFlag<HardEvent::MTE1_V>(evMVN);
            }
            if (row >= 2) WaitFlag<HardEvent::MTE3_V>(evO);
            WaitFlag<HardEvent::MTE1_V>(evMV);
            auto dp = (__ubuf__ int32_t*)dotsBase[rs * DotsStride].GetPhyAddr();
            auto outT = outBase[rs * W];
            auto yp = (__ubuf__ half*)outT.GetPhyAddr();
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
            DataCopy(y[static_cast<uint64_t>(row) * N], outT, W);
            SetFlag<HardEvent::MTE3_V>(evO);
        }
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID4); WaitFlag<HardEvent::V_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
    }
};

} // namespace

extern "C" __global__ __aicore__ void x90_dflash_block_linear(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 8192) {
        PipelinedBlockProjWide<2048, 8192> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 4096) {
        PipelinedBlockProjWide<2048, 4096> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 4096 && t.n == 2048) {
        PipelinedBlockProjWide<4096, 2048> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 512) {
        PipelinedBlockProjSmall<2048, 512, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 256) {
        PipelinedBlockProjSmall<2048, 256, 256> op; op.Run(x, w, s, tok, y);
    }
}
