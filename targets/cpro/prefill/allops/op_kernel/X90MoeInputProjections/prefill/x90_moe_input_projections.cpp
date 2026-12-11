#include "x90_dynamic_quant_inline.h"

// Separate __simd_vf__ with non-unrolled j loop so bisheng passes ONLY <= 6 base pointers
// via hardware PUSH_PB (zero UB param spill, zero DSB, zero WAIT_FLAGI.V.S #7).
template<uint32_t Kind>
__simd_vf__ inline void ReduceMoe4VF(__ubuf__ int32_t* dp, __ubuf__ half* sp,
                                     __ubuf__ float* tp, __ubuf__ half* ap,
                                     __ubuf__ half* hp) {
    static constexpr uint16_t W16 = 128;
    static constexpr uint16_t G16 = 8;
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto maskH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    #pragma clang loop unroll(disable)
    for (uint16_t j = 0; j < W16; j += 64) {
        Reg::RegTensor<float> sum0, sum1, sum2, sum3;
        Reg::RegTensor<float> s, term0, term1, term2, term3;
        Reg::RegTensor<int32_t> d0, d1, d2, d3;
        Reg::RegTensor<half> hs, p0, p1, p2, p3;

        __ubuf__ int32_t* dpCur = dp + j;
        __ubuf__ half* spCur = sp + j;

        // g = 0: load & promote scale ONCE, reuse across all 4 rows (4-way interleaved).
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, spCur);
        Reg::DataCopy(d0, dpCur + 0 * W16);
        Reg::DataCopy(d1, dpCur + 1 * W16);
        Reg::DataCopy(d2, dpCur + 2 * W16);
        Reg::DataCopy(d3, dpCur + 3 * W16);
        Reg::Cast<float, half, h2f>(s, hs, mask);
        Reg::Cast<float, int32_t, i2f>(term0, d0, mask);
        Reg::Cast<float, int32_t, i2f>(term1, d1, mask);
        Reg::Cast<float, int32_t, i2f>(term2, d2, mask);
        Reg::Cast<float, int32_t, i2f>(term3, d3, mask);
        Reg::Mul(sum0, term0, s, mask);
        Reg::Mul(sum1, term1, s, mask);
        Reg::Mul(sum2, term2, s, mask);
        Reg::Mul(sum3, term3, s, mask);

        #pragma clang loop unroll(disable)
        for (uint16_t g = 1; g < G16; ++g) {
            dpCur += 4 * W16;
            spCur += W16;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, spCur);
            Reg::DataCopy(d0, dpCur + 0 * W16);
            Reg::DataCopy(d1, dpCur + 1 * W16);
            Reg::DataCopy(d2, dpCur + 2 * W16);
            Reg::DataCopy(d3, dpCur + 3 * W16);
            Reg::Cast<float, half, h2f>(s, hs, mask);
            Reg::Cast<float, int32_t, i2f>(term0, d0, mask);
            Reg::Cast<float, int32_t, i2f>(term1, d1, mask);
            Reg::Cast<float, int32_t, i2f>(term2, d2, mask);
            Reg::Cast<float, int32_t, i2f>(term3, d3, mask);
            Reg::MulAddDst(sum0, term0, s, mask);
            Reg::MulAddDst(sum1, term1, s, mask);
            Reg::MulAddDst(sum2, term2, s, mask);
            Reg::MulAddDst(sum3, term3, s, mask);
        }

        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term0, tp + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term1, tp + 1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term2, tp + 2);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term3, tp + 3);
        Reg::Mul(sum0, sum0, term0, mask);
        Reg::Mul(sum1, sum1, term1, mask);
        Reg::Mul(sum2, sum2, term2, mask);
        Reg::Mul(sum3, sum3, term3, mask);
        Reg::Cast<half, float, f2h>(p0, sum0, mask);
        Reg::Cast<half, float, f2h>(p1, sum1, mask);
        Reg::Cast<half, float, f2h>(p2, sum2, mask);
        Reg::Cast<half, float, f2h>(p3, sum3, mask);

        if constexpr (Kind == 0) {
            __ubuf__ half* apCur = ap + j;
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 0 * 512, p0, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 1 * 512, p1, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 2 * 512, p2, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 3 * 512, p3, mask);
        } else if constexpr (Kind == 1) {
            __ubuf__ half* apCur = ap + j;
            Reg::RegTensor<half> gh0, gh1, gh2, gh3, sgh0, sgh1, sgh2, sgh3;
            Reg::RegTensor<float> gf0, gf1, gf2, gf3, dn0, dn1, dn2, dn3;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gh0, apCur + 0 * 512);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gh1, apCur + 1 * 512);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gh2, apCur + 2 * 512);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gh3, apCur + 3 * 512);
            Reg::Cast<float, half, h2f>(gf0, gh0, mask);
            Reg::Cast<float, half, h2f>(gf1, gh1, mask);
            Reg::Cast<float, half, h2f>(gf2, gh2, mask);
            Reg::Cast<float, half, h2f>(gf3, gh3, mask);
            Reg::Muls(dn0, gf0, -1.0f, mask);
            Reg::Muls(dn1, gf1, -1.0f, mask);
            Reg::Muls(dn2, gf2, -1.0f, mask);
            Reg::Muls(dn3, gf3, -1.0f, mask);
            Reg::Exp(dn0, dn0, mask);
            Reg::Exp(dn1, dn1, mask);
            Reg::Exp(dn2, dn2, mask);
            Reg::Exp(dn3, dn3, mask);
            Reg::Adds(dn0, dn0, 1.0f, mask);
            Reg::Adds(dn1, dn1, 1.0f, mask);
            Reg::Adds(dn2, dn2, 1.0f, mask);
            Reg::Adds(dn3, dn3, 1.0f, mask);
            Reg::Div(gf0, gf0, dn0, mask);
            Reg::Div(gf1, gf1, dn1, mask);
            Reg::Div(gf2, gf2, dn2, mask);
            Reg::Div(gf3, gf3, dn3, mask);
            Reg::Cast<half, float, f2h>(sgh0, gf0, mask);
            Reg::Cast<half, float, f2h>(sgh1, gf1, mask);
            Reg::Cast<half, float, f2h>(sgh2, gf2, mask);
            Reg::Cast<half, float, f2h>(sgh3, gf3, mask);
            Reg::Mul(sgh0, sgh0, p0, maskH);
            Reg::Mul(sgh1, sgh1, p1, maskH);
            Reg::Mul(sgh2, sgh2, p2, maskH);
            Reg::Mul(sgh3, sgh3, p3, maskH);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 0 * 512, sgh0, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 1 * 512, sgh1, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 2 * 512, sgh2, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(apCur + 3 * 512, sgh3, mask);
        } else {
            __ubuf__ half* hpCur = hp + j;
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 0 * W16, p0, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 1 * W16, p1, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 2 * W16, p2, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 3 * W16, p3, mask);
        }
    }
    (void)ap; (void)hp; (void)maskH;
}

// Pipelined T64 MoE input projections:
// Stages x[64, 2048] once into L1, pipelines all 10 W=128 tiles (interleaved gate[0..3], up[0..3],
// then router[0..1]), fuses Silu(gate) * up in UB with zero DDR roundtrip, and applies exact
// DynamicQuant to produce shared_codes[64, 512] + shared_scales[64] alongside router[64, 256].
class MoeInputProjectionsFused {
    static constexpr uint32_t M = 64;
    static constexpr uint32_t K = 2048;
    static constexpr uint32_t G = K / 256; // 8
    static constexpr uint32_t W = 128;
    static constexpr uint32_t Rows = 4;
    static constexpr uint32_t Chunks = M / Rows; // 16
    static constexpr uint32_t NumTiles = 10;     // 4*(gate, up) + 2*router
    static constexpr uint32_t dotElems = G * Rows * W; // 4096 int32 = 16 KiB
    static constexpr uint32_t shElems = G * W;         // 1024 half  = 2 KiB
    static constexpr uint32_t outElems = Rows * W;     // 512 half   = 1 KiB
    static constexpr uint32_t actFullElems = M * 512;  // 32768 half = 64 KiB
    // UB (106 KiB <= 128 KiB):
    // 2*16K dot + 3*2K sh + 2*1K out + 2*0.25K tok + 64K actFull + 1.25K quant = 105.75 KiB
    // (gateStrip eliminated: Kind==0 writes directly into actFull and Kind==1 updates actFull in-place!)
    static constexpr uint32_t ubBytes = 2 * dotElems * sizeof(int32_t)
                                      + 3 * shElems * sizeof(half)
                                      + 2 * outElems * sizeof(half)
                                      + 2 * M * sizeof(float)
                                      + actFullElems * sizeof(half)
                                      + 5 * M * sizeof(float);
    static_assert(ubBytes <= 128 * 1024, "KirinX90 UB capacity 128 KiB");

    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;

    GlobalTensor<int8_t> x, sharedCodesGM;
    GlobalTensor<float> ts, sharedScalesGM;
    GlobalTensor<uint8_t> wtGate, wtUp, wtRouter;
    GlobalTensor<half> sgGate, sgUp, sgRouter, yRouter;

    __aicore__ inline void StageA(uint32_t rowBase, uint32_t bSlot, LocalTensor<float>& tokBase) {
        WaitFlag<HardEvent::V_MTE2>(5 + bSlot);
        DataCopy(tokBase[bSlot * M], ts[rowBase], M);
        SetFlag<HardEvent::MTE2_V>(5 + bSlot);

        WaitFlag<HardEvent::MTE1_MTE2>(2);
        auto a = lhs.template Get<int8_t>();
        Nd2NzParams p{};
        p.ndNum = 1; p.nValue = 16; p.dValue = 256; p.srcDValue = K;
        p.dstNzC0Stride = 16; p.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t m = 0; m < 4; ++m) {
                DataCopy(a[g * 16384 + m * 4096], x[(rowBase + m * 16) * K + g * 256], p);
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(2);
    }

    __aicore__ inline void FetchTile(uint32_t globalTile, uint32_t tIdx, LocalTensor<uint8_t>& w1Base,
                                     LocalTensor<half>& shBase) {
        const uint32_t tSlot = globalTile & 1;
        const uint32_t shSlot = globalTile % 3;
        const uint32_t kind = (tIdx < 8) ? (tIdx & 1) : 2;
        const uint32_t col = (tIdx < 8) ? ((tIdx >> 1) * W) : ((tIdx - 8) * W);
        const uint32_t N = (tIdx < 8) ? 512 : 256;
        const DataCopyParams wParams{static_cast<uint16_t>(K / 64), static_cast<uint16_t>(W),
                                     static_cast<uint16_t>(N - W), 0};
        const DataCopyParams sParams{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                     static_cast<uint16_t>((N - W) / 16), 0};
        WaitFlag<HardEvent::MTE1_MTE2>(tSlot);
        if (kind == 0) {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtGate[col * 32], wParams);
        } else if (kind == 1) {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtUp[col * 32], wParams);
        } else {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtRouter[col * 32], wParams);
        }
        SetFlag<HardEvent::MTE2_MTE1>(tSlot);

        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        if (kind == 0) {
            DataCopy(shBase[shSlot * shElems], sgGate[col], sParams);
        } else if (kind == 1) {
            DataCopy(shBase[shSlot * shElems], sgUp[col], sParams);
        } else {
            DataCopy(shBase[shSlot * shElems], sgRouter[col], sParams);
        }
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

    template<uint32_t Kind>
    __aicore__ inline void ReduceChunkImpl(uint32_t rowBase, uint32_t prevCol, uint32_t prevSlot, uint32_t prevShSlot,
                                           uint32_t chunkIdx, LocalTensor<int32_t>& relBase,
                                           LocalTensor<int32_t>& dotBase, LocalTensor<half>& shBase,
                                           LocalTensor<half>& outBase, LocalTensor<float>& tok,
                                           LocalTensor<half>& actFull) {
        const uint32_t vSlot = chunkIdx & 1;
        const uint32_t row = chunkIdx * Rows;
        auto dotDst = dotBase[vSlot * dotElems];
        auto outDst = outBase[vSlot * outElems];

        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dotDst, relBase[(prevSlot * G * M + row) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(Rows * W / 8),
                                static_cast<uint16_t>((M - Rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (chunkIdx == 0) WaitFlag<HardEvent::MTE2_V>(2 + prevShSlot);
        if constexpr (Kind == 1) {
            if (chunkIdx == 0) PipeBarrier<PIPE_V>();
        }
        if constexpr (Kind == 2) {
            WaitFlag<HardEvent::MTE3_V>(vSlot);
        }

        ReduceMoe4VF<Kind>(
            (__ubuf__ int32_t*)dotDst.GetPhyAddr(),
            (__ubuf__ half*)shBase[prevShSlot * shElems].GetPhyAddr(),
            (__ubuf__ float*)tok[row].GetPhyAddr(),
            (__ubuf__ half*)actFull[row * 512 + prevCol].GetPhyAddr(),
            (__ubuf__ half*)outDst.GetPhyAddr());
        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (chunkIdx == Chunks - 1) SetFlag<HardEvent::V_MTE2>(2 + prevShSlot);
        if constexpr (Kind == 2) {
            SetFlag<HardEvent::V_MTE3>(vSlot);
            WaitFlag<HardEvent::V_MTE3>(vSlot);
            DataCopy(yRouter[static_cast<uint64_t>(rowBase + row) * 256 + prevCol], outDst,
                     DataCopyParams{static_cast<uint16_t>(Rows), static_cast<uint16_t>(W / 16), 0,
                                    static_cast<uint16_t>((256 - W) / 16)});
            SetFlag<HardEvent::MTE3_V>(vSlot);
        }
    }

    __aicore__ inline void ReduceChunk(uint32_t rowBase, uint32_t prevIdx, uint32_t prevSlot, uint32_t prevShSlot,
                                       uint32_t chunkIdx, LocalTensor<int32_t>& relBase,
                                       LocalTensor<int32_t>& dotBase, LocalTensor<half>& shBase,
                                       LocalTensor<half>& outBase, LocalTensor<float>& tok,
                                       LocalTensor<half>& actFull) {
        const uint32_t prevCol = (prevIdx < 8) ? ((prevIdx >> 1) * W) : ((prevIdx - 8) * W);
        if (prevIdx < 8) {
            if ((prevIdx & 1) == 0) {
                ReduceChunkImpl<0>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                                   relBase, dotBase, shBase, outBase, tok, actFull);
            } else {
                ReduceChunkImpl<1>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                                   relBase, dotBase, shBase, outBase, tok, actFull);
            }
        } else {
            ReduceChunkImpl<2>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                               relBase, dotBase, shBase, outBase, tok, actFull);
        }
    }

    // Split QuantizeActFull into Step 1 (ReduceMax + ComputeExactScales) and Step 2 (QuantizeRowsExact + MTE3)
    // so both overlap completely with the next block's tIdx==0 Cube+Fixpipe+FetchTile(1)!
    __aicore__ inline void QuantizeActFullStep1(LocalTensor<half>& actFull,
                                                LocalTensor<float>& maxima, LocalTensor<float>& scalesOut,
                                                LocalTensor<float>& half63, LocalTensor<float>& invbuf,
                                                LocalTensor<uint32_t>& selector) {
        constexpr uint16_t width = 512;
        auto xp = (__ubuf__ half*)actFull.GetPhyAddr();
        auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
        auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
        auto scaleP = (__ubuf__ uint32_t*)scalesOut.GetPhyAddr();
        auto cut = (__ubuf__ float*)half63.GetPhyAddr();
        auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
        auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();

        WaitFlag<HardEvent::MTE3_V>(2);
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<uint16_t> mask7fff, raw, largest;
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
            for (uint16_t r = 0; r < static_cast<uint16_t>(M); ++r) {
                Reg::Duplicate(largest, static_cast<uint16_t>(0), allH);
                for (uint16_t j = 0; j < width; j += 128) {
                    Reg::DataCopy(raw, (__ubuf__ uint16_t*)xp + r * width + j);
                    Reg::And(raw, raw, mask7fff, allH);
                    Reg::Max(largest, largest, raw, allH);
                }
                Reg::ReduceMax(raw, largest, allH);
                Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp + r, raw, allH);
            }
        }
        PipeBarrier<PIPE_V>();
        X90DynQuant::ComputeExactScales(M, hmp, mp, scaleP, cut, ip, sflags);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void QuantizeActFullStep2(uint32_t rowBase, LocalTensor<half>& actFull, LocalTensor<int8_t>& codesOut,
                                                LocalTensor<float>& maxima, LocalTensor<float>& scalesOut,
                                                LocalTensor<float>& half63, LocalTensor<float>& invbuf,
                                                LocalTensor<uint32_t>& selector) {
        constexpr uint16_t width = 512;
        auto xp = (__ubuf__ half*)actFull.GetPhyAddr();
        auto op = (__ubuf__ int8_t*)codesOut.GetPhyAddr();
        auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
        auto cut = (__ubuf__ float*)half63.GetPhyAddr();
        auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
        auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();

        X90DynQuant::QuantizeRowsExact<static_cast<uint16_t>(M), width>(xp, op, mp, cut, ip, sflags);
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
        DataCopy(sharedCodesGM[static_cast<uint64_t>(rowBase) * width], codesOut, M * width);
        DataCopy(sharedScalesGM[rowBase], scalesOut, M);
        SetFlag<HardEvent::MTE3_V>(2);
        SetFlag<HardEvent::MTE3_MTE1>(0);
    }

public:
    __aicore__ inline void Run(uint32_t totalRows, GM_ADDR x0, GM_ADDR t,
                               GM_ADDR gateWeight, GM_ADDR gateScale,
                               GM_ADDR upWeight, GM_ADDR upScale,
                               GM_ADDR routerWeight, GM_ADDR routerScale,
                               GM_ADDR sharedCodes, GM_ADDR sharedScales, GM_ADDR router) {
        if (totalRows == 0 || (totalRows % M) != 0) return;
        x.SetGlobalBuffer((__gm__ int8_t*)x0);
        ts.SetGlobalBuffer((__gm__ float*)t);
        wtGate.SetGlobalBuffer((__gm__ uint8_t*)gateWeight);
        sgGate.SetGlobalBuffer((__gm__ half*)gateScale);
        wtUp.SetGlobalBuffer((__gm__ uint8_t*)upWeight);
        sgUp.SetGlobalBuffer((__gm__ half*)upScale);
        wtRouter.SetGlobalBuffer((__gm__ uint8_t*)routerWeight);
        sgRouter.SetGlobalBuffer((__gm__ half*)routerScale);
        sharedCodesGM.SetGlobalBuffer((__gm__ int8_t*)sharedCodes);
        sharedScalesGM.SetGlobalBuffer((__gm__ float*)sharedScales);
        yRouter.SetGlobalBuffer((__gm__ half*)router);

        TPipe p;
        p.InitBuffer(lhs, M * K);
        p.InitBuffer(rhs, 2 * (K * W / 2));
        p.InitBuffer(relay, 2 * G * M * W * sizeof(int32_t));
        p.InitBuffer(a0, 2 * 16384);
        p.InitBuffer(b0, 2 * 128 * W);
        p.InitBuffer(c0, 2 * M * W * sizeof(int32_t));
        p.InitBuffer(work, ubBytes);

        auto dotBase = work.template Get<int32_t>();
        auto codesOut = dotBase.template ReinterpretCast<int8_t>(); // aliases dotBase (32 KiB) safely!
        auto shBase = dotBase[2 * dotElems].template ReinterpretCast<half>();
        auto outBase = shBase[3 * shElems];
        auto tokBase = outBase[2 * outElems].template ReinterpretCast<float>();
        auto actFull = tokBase[2 * M].template ReinterpretCast<half>();
        auto maxima = actFull[actFullElems].template ReinterpretCast<float>();
        auto scalesOut = maxima[M];
        auto half63 = scalesOut[M];
        auto invbuf = half63[M];
        auto selector = invbuf[M].template ReinterpretCast<uint32_t>();

        auto a1 = lhs.template Get<int8_t>();
        auto w1Base = rhs.template Get<uint8_t>();
        auto relBase = relay.template Get<int32_t>();
        auto caBase = a0.template Get<int8_t>();
        auto cbBase = b0.template Get<uint8_t>();
        auto ccBase = c0.template Get<int32_t>();

        FixpipeParamsV220 fp{};
        fp.mSize = M; fp.nSize = W; fp.srcStride = M; fp.dstStride = W; fp.quantPre = QuantMode_t::NoQuant;

        // Continuous multi-block pipeline: zero inter-block PipeBarrier<PIPE_ALL>()!
        // Never use HardEvent::M_MTE1(0,1,2) (reserved by TPipe::Init()) or ID 7 (auto-sync).
        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1); SetFlag<HardEvent::MTE1_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(2);    SetFlag<HardEvent::V_MTE2>(3);    SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::V_MTE2>(5);    SetFlag<HardEvent::V_MTE2>(6);
        SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::FIX_M>(4);     SetFlag<HardEvent::FIX_M>(5);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);    SetFlag<HardEvent::MTE3_V>(2);
        SetFlag<HardEvent::MTE3_MTE1>(0);

        const uint32_t numBlocks = totalRows / M;
        StageA(0, 0, tokBase);
        FetchTile(0, 0, w1Base, shBase);

        for (uint32_t blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
            const uint32_t rowBase = blockIdx * M;
            const uint32_t bSlot = blockIdx & 1;
            const bool hasPrevBlock = (blockIdx > 0);
            const bool hasNextBlock = (blockIdx + 1 < numBlocks);
            auto tok = tokBase[bSlot * M];

            WaitFlag<HardEvent::MTE2_MTE1>(2);
            WaitFlag<HardEvent::MTE2_V>(5 + bSlot);
            for (uint32_t tIdx = 0; tIdx < NumTiles; ++tIdx) {
                const uint32_t globalTile = blockIdx * NumTiles + tIdx;
                const uint32_t tSlot = globalTile & 1;
                if (tIdx + 1 < NumTiles) FetchTile(globalTile + 1, tIdx + 1, w1Base, shBase);
                const bool hasPrev = tIdx > 0;
                const uint32_t prevIdx = tIdx - 1;
                const uint32_t prevGlobalTile = globalTile - 1;
                const uint32_t prevSlot = prevGlobalTile & 1;
                const uint32_t prevShSlot = prevGlobalTile % 3;

                WaitFlag<HardEvent::MTE2_MTE1>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t nextChunk = 0;
                for (uint32_t g = 0; g < G; ++g) {
                    const uint32_t gSlot = g & 1;
                    WaitFlag<HardEvent::M_MTE1>(4 + gSlot);
                    LoadData(caBase[gSlot * 16384], a1[g * 16384], {0, 32, 1, 0, 0, false, 0});
                    LoadData(cbBase[gSlot * 128 * W], w1Base[tSlot * (K * W / 2) + g * 128 * W],
                             {0, static_cast<uint8_t>(4 * (W / 16)), 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE1_M>(4 + gSlot);
                    if (g == G - 1) {
                        SetFlag<HardEvent::MTE1_MTE2>(tSlot);
                        if (tIdx == NumTiles - 1) SetFlag<HardEvent::MTE1_MTE2>(2);
                    }

                    WaitFlag<HardEvent::FIX_M>(4 + gSlot);
                    WaitFlag<HardEvent::MTE1_M>(4 + gSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[gSlot * M * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[gSlot * 16384].GetPhyAddr(),
                             (__cb__ void*)cbBase[gSlot * 128 * W].GetPhyAddr(),
                             0, M, 256, W, 0, false, false, true);
                    SetFlag<HardEvent::M_MTE1>(4 + gSlot);
                    SetFlag<HardEvent::M_FIX>(4 + gSlot);

                    WaitFlag<HardEvent::M_FIX>(4 + gSlot);
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[(tSlot * G + g) * M * W], ccBase[gSlot * M * W], fp);
                    SetFlag<HardEvent::FIX_M>(4 + gSlot);

                    if (hasPrev) {
                        const uint32_t target = ((g + 1) * Chunks) / G;
                        while (nextChunk < target) {
                            if (tIdx == 1 && nextChunk == 0) {
                                WaitFlag<HardEvent::MTE3_MTE1>(0);
                            }
                            ReduceChunk(rowBase, prevIdx, prevSlot, prevShSlot, nextChunk,
                                        relBase, dotBase, shBase, outBase, tok, actFull);
                            ++nextChunk;
                        }
                    } else if (hasPrevBlock) {
                        // Overlap previous block's QuantizeActFull (Vector + 32 KiB MTE3) with tIdx==0 Cube!
                        if (g == 0) {
                            QuantizeActFullStep1(actFull, maxima, scalesOut, half63, invbuf, selector);
                        } else if (g == 4) {
                            QuantizeActFullStep2(rowBase - M, actFull, codesOut,
                                                 maxima, scalesOut, half63, invbuf, selector);
                        }
                    }
                }
                SetFlag<HardEvent::FIX_MTE1>(tSlot);
                if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
            }
            // Prefetch NEXT block's StageA (128 KiB) + tok + FetchTile(0) (128 KiB) BEFORE draining router[1]!
            if (hasNextBlock) {
                StageA(rowBase + M, bSlot ^ 1, tokBase);
                FetchTile((blockIdx + 1) * NumTiles, 0, w1Base, shBase);
            }
            // Drain final tile (router col 128) in parallel with next block's 256 KiB MTE2 prefetch.
            {
                const uint32_t lastIdx = NumTiles - 1;
                const uint32_t lastGlobalTile = blockIdx * NumTiles + lastIdx;
                const uint32_t lastSlot = lastGlobalTile & 1;
                const uint32_t lastShSlot = lastGlobalTile % 3;
                WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
                for (uint32_t c = 0; c < Chunks; ++c) {
                    ReduceChunk(rowBase, lastIdx, lastSlot, lastShSlot, c,
                                relBase, dotBase, shBase, outBase, tok, actFull);
                }
                SetFlag<HardEvent::MTE1_FIX>(lastSlot);
                SetFlag<HardEvent::V_MTE2>(5 + bSlot);
            }
        }
        // Final block's QuantizeActFull.
        QuantizeActFullStep1(actFull, maxima, scalesOut, half63, invbuf, selector);
        QuantizeActFullStep2((numBlocks - 1) * M, actFull, codesOut,
                             maxima, scalesOut, half63, invbuf, selector);

        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(2);    WaitFlag<HardEvent::V_MTE2>(3);    WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::V_MTE2>(5);    WaitFlag<HardEvent::V_MTE2>(6);
        WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::FIX_M>(4);     WaitFlag<HardEvent::FIX_M>(5);
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);    WaitFlag<HardEvent::MTE3_V>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        PipeBarrier<PIPE_ALL>();
    }
};

extern "C" __global__ __aicore__ void x90_moe_input_projections(
    GM_ADDR x, GM_ADDR token_scale,
    GM_ADDR gate_weight, GM_ADDR gate_scale,
    GM_ADDR up_weight, GM_ADDR up_scale,
    GM_ADDR router_weight, GM_ADDR router_scale,
    GM_ADDR shared_codes, GM_ADDR shared_scales, GM_ADDR router,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    MoeInputProjectionsFused projections;
    projections.Run(cfg.rows, x, token_scale, gate_weight, gate_scale, up_weight, up_scale,
                    router_weight, router_scale, shared_codes, shared_scales, router);
}
