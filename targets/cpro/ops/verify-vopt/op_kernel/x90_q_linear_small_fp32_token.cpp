#include "kernel_operator.h"
using namespace AscendC;

namespace {
// Silicon-safe, bit-exact L1-staged pipelined W4A8 linear supporting M=16 AND M=8 (ZERO LocalTensor arrays!).
template<uint32_t M, uint32_t K, uint32_t N, uint32_t W>
class SmallProjSafe {
    static constexpr uint32_t G = K / 256;
    static constexpr uint32_t Rows = 8;
    static constexpr uint32_t Chunks = M / Rows; // 2 for M=16, 1 for M=8
    static constexpr uint32_t NumTiles = N / W;
    static constexpr uint32_t dotElems = G * Rows * W;
    static constexpr uint32_t shElems = G * W;
    static constexpr uint32_t outElems = Rows * W;
    static constexpr uint32_t ubBytes = 2 * dotElems * sizeof(int32_t) + 3 * shElems * sizeof(half)
                                      + 2 * outElems * sizeof(half) + 16 * sizeof(float);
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
        p.ndNum = 1; p.nValue = M; p.dValue = 256; p.srcDValue = K;
        p.dstNzC0Stride = 16; p.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) {
            DataCopy(a[g * 4096], x[g * 256], p);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ReduceChunk(uint32_t prevSlot, uint32_t prevShSlot, uint32_t prevCol,
                                       uint32_t chunkIdx, LocalTensor<int32_t>& relBase,
                                       LocalTensor<int32_t>& dotBase, LocalTensor<half>& shBase,
                                       LocalTensor<half>& outBase, LocalTensor<float>& tok) {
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
        WaitFlag<HardEvent::MTE3_V>(vSlot);

        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto sp = (__ubuf__ half*)shBase[prevShSlot * shElems].GetPhyAddr();
        auto tp = (__ubuf__ float*)tok[row].GetPhyAddr();
        auto hp = (__ubuf__ half*)outDst.GetPhyAddr();
        __VEC_SCOPE__ {
            uint32_t rem = W < 64 ? W : 64;
            auto mask = Reg::UpdateMask<float>(rem);
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr uint16_t W16 = static_cast<uint16_t>(W);
            static constexpr uint16_t Rows16 = static_cast<uint16_t>(Rows);
            static constexpr uint16_t G16 = static_cast<uint16_t>(G);
            for (uint16_t j = 0; j < W16; j += 64) {
                for (uint16_t rr = 0; rr < Rows16; ++rr) {
                    Reg::RegTensor<int32_t> d;
                    Reg::RegTensor<half> hs, packed;
                    Reg::RegTensor<float> s, term, sum, token;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + j);
                    Reg::Cast<float, half, h2f>(s, hs, mask);
                    Reg::DataCopy(d, dp + rr * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, d, mask);
                    Reg::Mul(sum, term, s, mask);
                    #pragma unroll
                    for (uint16_t g = 1; g < G16; ++g) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + g * W16 + j);
                        Reg::Cast<float, half, h2f>(s, hs, mask);
                        Reg::DataCopy(d, dp + (g * Rows16 + rr) * W16 + j);
                        Reg::Cast<float, int32_t, i2f>(term, d, mask);
                        Reg::MulAddDst(sum, term, s, mask);
                    }
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + rr);
                    Reg::Mul(sum, sum, token, mask);
                    Reg::Cast<half, float, f2h>(packed, sum, mask);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + rr * W16 + j, packed, mask);
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (chunkIdx == Chunks - 1) SetFlag<HardEvent::V_MTE2>(2 + prevShSlot);
        SetFlag<HardEvent::V_MTE3>(vSlot);
        WaitFlag<HardEvent::V_MTE3>(vSlot);
        DataCopy(y[static_cast<uint64_t>(row) * N + prevCol], outDst,
                 DataCopyParams{Rows, static_cast<uint16_t>(W / 16), 0, static_cast<uint16_t>((N - W) / 16)});
        SetFlag<HardEvent::MTE3_V>(vSlot);
    }

    __aicore__ inline void FetchTile(uint32_t tIdx, LocalTensor<uint8_t>& w1Base, LocalTensor<half>& shBase) {
        const uint32_t tSlot = NumTiles > 1 ? (tIdx & 1) : 0;
        const uint32_t shSlot = tIdx % 3;
        const uint32_t col = tIdx * W;
        WaitFlag<HardEvent::MTE1_MTE2>(tSlot);
        DataCopy(w1Base[tSlot * (K * W / 2)], wt[static_cast<uint64_t>(col) * 32],
                 DataCopyParams{static_cast<uint16_t>(K / 64), static_cast<uint16_t>(W),
                                static_cast<uint16_t>(N - W), 0});
        SetFlag<HardEvent::MTE2_MTE1>(tSlot);
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(shBase[shSlot * shElems], sg[col],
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
        p.InitBuffer(lhs, 16 * K);
        p.InitBuffer(rhs, (NumTiles > 1 ? 2 : 1) * K * W / 2);
        p.InitBuffer(relay, (NumTiles > 1 ? 2 : 1) * G * M * W * 4);
        p.InitBuffer(a0, 2 * 4096);
        p.InitBuffer(b0, 2 * 128 * W);
        p.InitBuffer(c0, 2 * 16 * W * 4);
        p.InitBuffer(work, ubBytes);

        auto dotBase = work.template Get<int32_t>();
        auto shBase = dotBase[2 * dotElems].template ReinterpretCast<half>();
        auto outBase = shBase[3 * shElems];
        auto tok = outBase[2 * outElems].template ReinterpretCast<float>();

        DataCopy(tok, ts, M);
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
        fp.mSize = M; fp.nSize = W; fp.srcStride = 16; fp.dstStride = W; fp.quantPre = QuantMode_t::NoQuant;

        FetchTile(0, w1Base, shBase);
        for (uint32_t tIdx = 0; tIdx < NumTiles; ++tIdx) {
            const uint32_t tSlot = NumTiles > 1 ? (tIdx & 1) : 0;
            if (tIdx + 1 < NumTiles) FetchTile(tIdx + 1, w1Base, shBase);
            const bool hasPrev = tIdx > 0;
            const uint32_t prevSlot = (tIdx - 1) & 1;
            const uint32_t prevShSlot = (tIdx - 1) % 3;
            const uint32_t prevCol = (tIdx - 1) * W;

            WaitFlag<HardEvent::MTE2_MTE1>(tSlot);
            WaitFlag<HardEvent::MTE1_FIX>(tSlot);
            if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

            uint32_t nextChunk = 0;
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t gSlot = g & 1;
                WaitFlag<HardEvent::M_MTE1>(4 + gSlot);
                LoadData(caBase[gSlot * 4096], a1[g * 4096], {0, 8, 1, 0, 0, false, 0});
                LoadData(cbBase[gSlot * 128 * W], w1Base[tSlot * (K * W / 2) + g * 128 * W],
                         {0, static_cast<uint8_t>(4 * (W / 16)), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE1_M>(4 + gSlot);
                if (g == G - 1) SetFlag<HardEvent::MTE1_MTE2>(tSlot);

                WaitFlag<HardEvent::FIX_M>(4 + gSlot);
                WaitFlag<HardEvent::MTE1_M>(4 + gSlot);
                mad_s8s4((__cc__ int32_t*)ccBase[gSlot * 16 * W].GetPhyAddr(),
                         (__ca__ int8_t*)caBase[gSlot * 4096].GetPhyAddr(),
                         (__cb__ void*)cbBase[gSlot * 128 * W].GetPhyAddr(),
                         0, 16, 256, W, 0, false, false, true);
                SetFlag<HardEvent::M_MTE1>(4 + gSlot);
                SetFlag<HardEvent::M_FIX>(4 + gSlot);

                WaitFlag<HardEvent::M_FIX>(4 + gSlot);
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[(tSlot * G + g) * M * W], ccBase[gSlot * 16 * W], fp);
                SetFlag<HardEvent::FIX_M>(4 + gSlot);

                if (hasPrev) {
                    const uint32_t target = ((g + 1) * Chunks) / G;
                    while (nextChunk < target) {
                        ReduceChunk(prevSlot, prevShSlot, prevCol, nextChunk, relBase, dotBase, shBase, outBase, tok);
                        ++nextChunk;
                    }
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(tSlot);
            if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
        }
        {
            const uint32_t lastIdx = NumTiles - 1;
            const uint32_t lastSlot = NumTiles > 1 ? (lastIdx & 1) : 0;
            const uint32_t lastShSlot = lastIdx % 3;
            const uint32_t lastCol = lastIdx * W;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t c = 0; c < Chunks; ++c) {
                ReduceChunk(lastSlot, lastShSlot, lastCol, c, relBase, dotBase, shBase, outBase, tok);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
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

template<uint32_t M>
__aicore__ inline void DispatchSmallToken(uint32_t k, uint32_t n, GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y) {
    if (k == 2048 && n == 32) {
        SmallProjSafe<M, 2048, 32, 32> op; op.Run(x, w, s, tok, y);
    } else if (k == 2048 && n == 256) {
        SmallProjSafe<M, 2048, 256, 128> op; op.Run(x, w, s, tok, y);
    } else if (k == 2048 && n == 512) {
        SmallProjSafe<M, 2048, 512, 128> op; op.Run(x, w, s, tok, y);
    } else if (k == 512 && n == 2048) {
        SmallProjSafe<M, 512, 2048, 128> op; op.Run(x, w, s, tok, y);
    }
}
} // namespace

extern "C" __global__ __aicore__ void x90_q_linear_small_fp32_token(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        DispatchSmallToken<8>(t.k, t.n, x, w, s, tok, y);
    } else {
        DispatchSmallToken<16>(t.k, t.n, x, w, s, tok, y);
    }
}
