#include "kernel_operator.h"
using namespace AscendC;

// Separate __simd_vf__ with non-unrolled rHalf (2x4 rows) so bisheng passes ONLY
// <= 4 base pointers via hardware PUSH_PB (zero UB param spill, zero DSB, zero WAIT_FLAGI.V.S #7).
template<uint16_t W16, uint16_t G16>
__simd_vf__ inline void ReduceSmallChunk8VF(__ubuf__ int32_t* dp, __ubuf__ half* sp,
                                            __ubuf__ float* tp, __ubuf__ half* hp) {
    uint32_t rem = W16 < 64 ? W16 : 64;
    auto mask = Reg::UpdateMask<float>(rem);
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    #pragma clang loop unroll(disable)
    for (uint16_t rHalf = 0; rHalf < 2; ++rHalf) {
        const uint32_t rOff = static_cast<uint32_t>(rHalf) * 4u;
        #pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < W16; j += 64) {
            Reg::RegTensor<float> sum0, sum1, sum2, sum3;
            Reg::RegTensor<float> s, term0, term1, term2, term3;
            Reg::RegTensor<int32_t> d0, d1, d2, d3;
            Reg::RegTensor<half> hs, p0, p1, p2, p3;

            __ubuf__ int32_t* dpCur = dp + rOff * W16 + j;
            __ubuf__ half* spCur = sp + j;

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
                dpCur += 8 * W16;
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

            __ubuf__ float* tpCur = tp + rOff;
            __ubuf__ half* hpCur = hp + rOff * W16 + j;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term0, tpCur + 0);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term1, tpCur + 1);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term2, tpCur + 2);
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(term3, tpCur + 3);
            Reg::Mul(sum0, sum0, term0, mask);
            Reg::Mul(sum1, sum1, term1, mask);
            Reg::Mul(sum2, sum2, term2, mask);
            Reg::Mul(sum3, sum3, term3, mask);
            Reg::Cast<half, float, f2h>(p0, sum0, mask);
            Reg::Cast<half, float, f2h>(p1, sum1, mask);
            Reg::Cast<half, float, f2h>(p2, sum2, mask);
            Reg::Cast<half, float, f2h>(p3, sum3, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 0 * W16, p0, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 1 * W16, p1, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 2 * W16, p2, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hpCur + 3 * W16, p3, mask);
        }
    }
}

// Pipelined all-group L1 relay + register-resident accumulation + single-DDR-read L1 weight reuse
// for small T64/T128/T256 projections.
template<uint32_t K, uint32_t N, uint32_t W, uint32_t MBlk, uint32_t NumMB, uint32_t Rows>
class SmallProjectionOpt {
    static constexpr uint32_t TotalM = MBlk * NumMB;
    static constexpr uint32_t G = K / 256;
    static constexpr uint32_t Chunks = MBlk / Rows;
    static constexpr uint32_t NumTiles = N / W;
    static constexpr uint32_t TotalSteps = NumTiles * NumMB;
    static constexpr uint32_t RhsSlots = NumTiles > 1 ? 2 : 1;
    static constexpr uint32_t RelaySlots = TotalSteps > 1 ? 2 : 1;
    static_assert((TotalM * K) + (RhsSlots * K * W / 2) + (RelaySlots * G * MBlk * W * 4) <= 1024 * 1024,
                  "L1 capacity 1024 KiB");

    static constexpr uint32_t dotElems = G * Rows * W;
    static constexpr uint32_t shElems = G * W;
    static constexpr uint32_t outElems = MBlk * W;
    static constexpr uint32_t ubBytes = 2 * dotElems * sizeof(int32_t) + 3 * shElems * sizeof(half)
                                      + 2 * outElems * sizeof(half) + TotalM * sizeof(float);
    static_assert(ubBytes <= 128 * 1024, "KirinX90 UB capacity 128 KiB");

    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> wt;
    GlobalTensor<half> sg, y;
    GlobalTensor<float> ts;

    __aicore__ inline void StageA() {
        auto a = lhs.template Get<int8_t>();
        Nd2NzParams p{};
        p.ndNum = 1; p.nValue = 16; p.dValue = 256; p.srcDValue = K;
        p.dstNzC0Stride = 16; p.dstNzNStride = 1;
        constexpr uint32_t strips = MBlk / 16;
        for (uint32_t mb = 0; mb < NumMB; ++mb) {
            for (uint32_t g = 0; g < G; ++g) {
                for (uint32_t m = 0; m < strips; ++m) {
                    DataCopy(a[(mb * G + g) * MBlk * 256 + m * 4096],
                             x[static_cast<uint64_t>(mb * MBlk + m * 16) * K + g * 256], p);
                }
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(2);
        SetFlag<HardEvent::MTE2_V>(5);
    }

    __aicore__ inline void ReduceChunk(uint32_t prevMb, uint32_t prevRSlot, uint32_t prevShSlot,
                                       uint32_t prevCol, uint32_t chunkIdx, LocalTensor<int32_t> relBase,
                                       LocalTensor<int32_t> (&dot)[2], LocalTensor<half> (&sh)[3],
                                       LocalTensor<half> (&out)[2], LocalTensor<float> tok) {
        const uint32_t vSlot = chunkIdx & 1;
        const uint32_t localRow = chunkIdx * Rows;
        const uint32_t globalBlockRow = prevMb * MBlk;
        const uint32_t globalRow = globalBlockRow + localRow;
        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dot[vSlot], relBase[(prevRSlot * G * MBlk + localRow) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(Rows * W / 8),
                                static_cast<uint16_t>((MBlk - Rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (prevMb == 0 && chunkIdx == 0) WaitFlag<HardEvent::MTE2_V>(2 + prevShSlot);
        if (chunkIdx == 0) WaitFlag<HardEvent::MTE3_V>(prevRSlot);

        static_assert(Rows == 8, "ReduceSmallChunk8VF expects Rows == 8");
        ReduceSmallChunk8VF<static_cast<uint16_t>(W), static_cast<uint16_t>(G)>(
            (__ubuf__ int32_t*)dot[vSlot].GetPhyAddr(),
            (__ubuf__ half*)sh[prevShSlot].GetPhyAddr(),
            (__ubuf__ float*)tok[globalRow].GetPhyAddr(),
            (__ubuf__ half*)out[prevRSlot][localRow * W].GetPhyAddr());

        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (prevMb == NumMB - 1 && chunkIdx == Chunks - 1) SetFlag<HardEvent::V_MTE2>(2 + prevShSlot);
        if (chunkIdx == Chunks - 1) {
            SetFlag<HardEvent::V_MTE3>(prevRSlot);
            WaitFlag<HardEvent::V_MTE3>(prevRSlot);
            DataCopy(y[static_cast<uint64_t>(globalBlockRow) * N + prevCol], out[prevRSlot],
                     DataCopyParams{static_cast<uint16_t>(MBlk), static_cast<uint16_t>(W / 16), 0,
                                    static_cast<uint16_t>((N - W) / 16)});
            SetFlag<HardEvent::MTE3_V>(prevRSlot);
        }
    }

    __aicore__ inline void FetchTile(uint32_t tIdx, LocalTensor<uint8_t> w1Base, LocalTensor<half> (&sh)[3]) {
        const uint32_t wSlot = NumTiles > 1 ? (tIdx & 1) : 0;
        const uint32_t shSlot = tIdx % 3;
        const uint32_t col = tIdx * W;
        WaitFlag<HardEvent::MTE1_MTE2>(wSlot);
        DataCopy(w1Base[wSlot * (K * W / 2)], wt[static_cast<uint64_t>(col) * 32],
                 DataCopyParams{static_cast<uint16_t>(K / 64), static_cast<uint16_t>(W),
                                static_cast<uint16_t>(N - W), 0});
        SetFlag<HardEvent::MTE2_MTE1>(wSlot);
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(sh[shSlot], sg[col],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                static_cast<uint16_t>((N - W) / 16), 0});
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

public:
    __aicore__ inline void Run(GM_ADDR x0, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR yy) {
        x.SetGlobalBuffer((__gm__ int8_t*)x0);
        wt.SetGlobalBuffer((__gm__ uint8_t*)w);
        sg.SetGlobalBuffer((__gm__ half*)s);
        ts.SetGlobalBuffer((__gm__ float*)t);
        y.SetGlobalBuffer((__gm__ half*)yy);

        TPipe p;
        p.InitBuffer(lhs, TotalM * K);
        p.InitBuffer(rhs, RhsSlots * K * W / 2);
        p.InitBuffer(relay, RelaySlots * G * MBlk * W * 4);
        p.InitBuffer(a0, 2 * MBlk * 256);
        p.InitBuffer(b0, 2 * 128 * W);
        p.InitBuffer(c0, 2 * MBlk * W * 4);
        p.InitBuffer(work, ubBytes);

        auto ubInt = work.template Get<int32_t>();
        LocalTensor<int32_t> dot[2] = {ubInt[0], ubInt[dotElems]};
        auto shBase = ubInt[2 * dotElems].template ReinterpretCast<half>();
        LocalTensor<half> sh[3] = {shBase[0], shBase[shElems], shBase[2 * shElems]};
        auto outBase = shBase[3 * shElems];
        LocalTensor<half> out[2] = {outBase[0], outBase[outElems]};
        auto tok = outBase[2 * outElems].template ReinterpretCast<float>();

        DataCopy(tok, ts, TotalM);
        StageA();

        auto a1 = lhs.template Get<int8_t>();
        auto w1Base = rhs.template Get<uint8_t>();
        auto relBase = relay.template Get<int32_t>();
        auto caBase = a0.template Get<int8_t>();
        auto cbBase = b0.template Get<uint8_t>();
        auto ccBase = c0.template Get<int32_t>();

        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(3);
        SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::MTE1_FIX>(0);
        SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::M_MTE1>(4);
        SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::FIX_M>(4);
        SetFlag<HardEvent::FIX_M>(5);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        FixpipeParamsV220 fp{};
        fp.mSize = MBlk; fp.nSize = W; fp.srcStride = MBlk; fp.dstStride = W; fp.quantPre = QuantMode_t::NoQuant;

        FetchTile(0, w1Base, sh);
        WaitFlag<HardEvent::MTE2_MTE1>(2);
        WaitFlag<HardEvent::MTE2_V>(5);
        for (uint32_t sIdx = 0; sIdx < TotalSteps; ++sIdx) {
            const uint32_t tIdx = sIdx / NumMB;
            const uint32_t mb = sIdx % NumMB;
            const uint32_t wSlot = NumTiles > 1 ? (tIdx & 1) : 0;
            const uint32_t rSlot = TotalSteps > 1 ? (sIdx & 1) : 0;

            if (mb == 0 && tIdx + 1 < NumTiles) FetchTile(tIdx + 1, w1Base, sh);

            const bool hasPrev = sIdx > 0;
            const uint32_t prevTIdx = hasPrev ? ((sIdx - 1) / NumMB) : 0;
            const uint32_t prevMb = hasPrev ? ((sIdx - 1) % NumMB) : 0;
            const uint32_t prevRSlot = (sIdx - 1) & 1;
            const uint32_t prevShSlot = prevTIdx % 3;
            const uint32_t prevCol = prevTIdx * W;

            if (mb == 0) WaitFlag<HardEvent::MTE2_MTE1>(wSlot);
            WaitFlag<HardEvent::MTE1_FIX>(rSlot);
            if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevRSlot);

            uint32_t nextChunk = 0;
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t gSlot = g & 1;
                WaitFlag<HardEvent::M_MTE1>(4 + gSlot);
                LoadData(caBase[gSlot * MBlk * 256], a1[(mb * G + g) * MBlk * 256],
                         {0, static_cast<uint8_t>(MBlk * 256 / 512), 1, 0, 0, false, 0});
                LoadData(cbBase[gSlot * 128 * W], w1Base[wSlot * (K * W / 2) + g * 128 * W],
                         {0, static_cast<uint8_t>(4 * (W / 16)), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE1_M>(4 + gSlot);
                if (mb == NumMB - 1 && g == G - 1) SetFlag<HardEvent::MTE1_MTE2>(wSlot);

                WaitFlag<HardEvent::FIX_M>(4 + gSlot);
                WaitFlag<HardEvent::MTE1_M>(4 + gSlot);
                mad_s8s4((__cc__ int32_t*)ccBase[gSlot * MBlk * W].GetPhyAddr(),
                         (__ca__ int8_t*)caBase[gSlot * MBlk * 256].GetPhyAddr(),
                         (__cb__ void*)cbBase[gSlot * 128 * W].GetPhyAddr(),
                         0, MBlk, 256, W, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(4 + gSlot);
                SetFlag<HardEvent::M_FIX>(4 + gSlot);

                WaitFlag<HardEvent::M_FIX>(4 + gSlot);
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[(rSlot * G + g) * MBlk * W],
                                                         ccBase[gSlot * MBlk * W], fp);
                SetFlag<HardEvent::FIX_M>(4 + gSlot);

                if (hasPrev) {
                    const uint32_t target = ((g + 1) * Chunks) / G;
                    while (nextChunk < target) {
                        ReduceChunk(prevMb, prevRSlot, prevShSlot, prevCol, nextChunk,
                                    relBase, dot, sh, out, tok);
                        ++nextChunk;
                    }
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(rSlot);
            if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevRSlot);
        }
        {
            const uint32_t lastS = TotalSteps - 1;
            const uint32_t lastTIdx = lastS / NumMB;
            const uint32_t lastMb = lastS % NumMB;
            const uint32_t lastRSlot = TotalSteps > 1 ? (lastS & 1) : 0;
            const uint32_t lastShSlot = lastTIdx % 3;
            const uint32_t lastCol = lastTIdx * W;
            WaitFlag<HardEvent::FIX_MTE1>(lastRSlot);
            for (uint32_t c = 0; c < Chunks; ++c) {
                ReduceChunk(lastMb, lastRSlot, lastShSlot, lastCol, c,
                            relBase, dot, sh, out, tok);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastRSlot);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(3);
        WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::MTE1_FIX>(0);
        WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::M_MTE1>(4);
        WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::FIX_M>(4);
        WaitFlag<HardEvent::FIX_M>(5);
        WaitFlag<HardEvent::V_MTE1>(0);
        WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }
};

extern "C" __global__ __aicore__ void x90_q_linear_small_fp32_token(GM_ADDR x,GM_ADDR w,GM_ADDR s,GM_ADDR t,GM_ADDR y,GM_ADDR ws,GM_ADDR tiling){
    GET_TILING_DATA(d,tiling);
    if (d.k == 2048 && d.n == 32) {
        if (d.m == 64)       { SmallProjectionOpt<2048, 32, 32, 64, 1, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 128) { SmallProjectionOpt<2048, 32, 32, 64, 2, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 256) { SmallProjectionOpt<2048, 32, 32, 64, 4, 8> q; q.Run(x, w, s, t, y); }
    } else if (d.k == 2048 && d.n == 256) {
        if (d.m == 64)       { SmallProjectionOpt<2048, 256, 128, 64, 1, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 128) { SmallProjectionOpt<2048, 256, 128, 64, 2, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 256) { SmallProjectionOpt<2048, 256,  64, 64, 4, 8> q; q.Run(x, w, s, t, y); }
    } else if (d.k == 2048 && d.n == 512) {
        if (d.m == 64)       { SmallProjectionOpt<2048, 512, 128, 64, 1, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 128) { SmallProjectionOpt<2048, 512, 128, 64, 2, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 256) { SmallProjectionOpt<2048, 512,  64, 64, 4, 8> q; q.Run(x, w, s, t, y); }
    } else if (d.k == 512 && d.n == 2048) {
        if (d.m == 64)       { SmallProjectionOpt<512, 2048, 128, 64, 1, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 128) { SmallProjectionOpt<512, 2048, 128, 64, 2, 8> q; q.Run(x, w, s, t, y); }
        else if (d.m == 256) { SmallProjectionOpt<512, 2048, 128, 64, 4, 8> q; q.Run(x, w, s, t, y); }
    }
}
