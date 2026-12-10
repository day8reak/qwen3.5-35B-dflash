#include "kernel_operator.h"
using namespace AscendC;

// Fully pipelined W4A8 projection with all-group L1 relay and register-resident accumulation.
// Overlaps MTE2 (tile t+1), MTE1+Cube+FIX (tile t), and MTE1+Vector+MTE3 (tile t-1) with zero PIPE_ALL stalls.
template<uint32_t K, uint32_t N, uint32_t W>
class ProjectionAllG {
    static constexpr uint32_t M = 64;
    static constexpr uint32_t G = K / 256;
    static constexpr uint32_t Rows = 8;
    static constexpr uint32_t Chunks = M / Rows; // 8 chunks of 8 rows
    static constexpr uint32_t NumTiles = N / W;
    static_assert(N % W == 0 && W % 64 == 0 && W <= 128, "Tile must evenly divide N and be 64 or 128");
    static_assert((M * K) + (2 * K * W / 2) + (2 * G * M * W * 4) <= 1024 * 1024, "L1 capacity 1024 KiB");

    static constexpr uint32_t dotElems = G * Rows * W;
    static constexpr uint32_t shElems = G * W;
    static constexpr uint32_t outElems = Rows * W;
    static constexpr uint32_t ubBytes = 2 * dotElems * sizeof(int32_t) + 3 * shElems * sizeof(half)
                                      + 2 * outElems * sizeof(half) + M * sizeof(float);
    static_assert(ubBytes <= 128 * 1024, "KirinX90 UB capacity 128 KiB");

    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weight;
    GlobalTensor<half> scale, y;
    GlobalTensor<float> ts;

    __aicore__ inline void PackA() {
        auto a = lhs.template Get<int8_t>();
        Nd2NzParams pr{};
        pr.ndNum = 1; pr.nValue = 16; pr.dValue = 256; pr.srcDValue = K;
        pr.dstNzC0Stride = 16; pr.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t m = 0; m < 4; ++m) {
                DataCopy(a[g * M * 256 + m * 4096], x[(m * 16) * K + g * 256], pr);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ReduceChunk(uint32_t prevSlot, uint32_t prevShSlot, uint32_t prevCol,
                                       uint32_t chunkIdx, LocalTensor<int32_t> relBase,
                                       LocalTensor<int32_t> (&dot)[2], LocalTensor<half> (&sh)[3],
                                       LocalTensor<half> (&out)[2], LocalTensor<float> tok) {
        const uint32_t vSlot = chunkIdx & 1;
        const uint32_t row = chunkIdx * Rows;
        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dot[vSlot], relBase[(prevSlot * G * M + row) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(Rows * W / 8),
                                static_cast<uint16_t>((M - Rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (chunkIdx == 0) WaitFlag<HardEvent::MTE2_V>(2 + prevShSlot);
        WaitFlag<HardEvent::MTE3_V>(vSlot);

        auto dp = (__ubuf__ int32_t*)dot[vSlot].GetPhyAddr();
        auto sp = (__ubuf__ half*)sh[prevShSlot].GetPhyAddr();
        auto tp = (__ubuf__ float*)tok[row].GetPhyAddr();
        auto hp = (__ubuf__ half*)out[vSlot].GetPhyAddr();
        __VEC_SCOPE__ {
            auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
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
                    Reg::DataCopy(d, dp + rr * W + j);
                    Reg::Cast<float, int32_t, i2f>(term, d, mask);
                    Reg::Mul(sum, term, s, mask);
                    for (uint16_t g = 1; g < G16; ++g) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + g * W + j);
                        Reg::Cast<float, half, h2f>(s, hs, mask);
                        Reg::DataCopy(d, dp + (g * Rows + rr) * W + j);
                        Reg::Cast<float, int32_t, i2f>(term, d, mask);
                        Reg::Mul(term, term, s, mask);
                        Reg::Add(sum, sum, term, mask);
                    }
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + rr);
                    Reg::Mul(sum, sum, token, mask);
                    Reg::Cast<half, float, f2h>(packed, sum, mask);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + rr * W + j, packed, mask);
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (chunkIdx == Chunks - 1) {
            SetFlag<HardEvent::V_MTE2>(2 + prevShSlot);
        }
        SetFlag<HardEvent::V_MTE3>(vSlot);
        WaitFlag<HardEvent::V_MTE3>(vSlot);
        DataCopy(y[(uint64_t)row * N + prevCol], out[vSlot],
                 DataCopyParams{Rows, static_cast<uint16_t>(W / 16), 0, static_cast<uint16_t>((N - W) / 16)});
        SetFlag<HardEvent::MTE3_V>(vSlot);
    }

    __aicore__ inline void FetchTile(uint32_t tIdx, LocalTensor<uint8_t> w1Base, LocalTensor<half> (&sh)[3]) {
        const uint32_t tSlot = tIdx & 1;
        const uint32_t shSlot = tIdx % 3;
        const uint32_t col = tIdx * W;
        WaitFlag<HardEvent::MTE1_MTE2>(tSlot);
        DataCopy(w1Base[tSlot * (K * W / 2)], weight[(uint64_t)col * 32],
                 DataCopyParams{static_cast<uint16_t>(K / 64), static_cast<uint16_t>(W),
                                static_cast<uint16_t>(N - W), 0});
        SetFlag<HardEvent::MTE2_MTE1>(tSlot);
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(sh[shSlot], scale[col],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                static_cast<uint16_t>((N - W) / 16), 0});
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR outPtr) {
        x.SetGlobalBuffer((__gm__ int8_t*)q);
        weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s);
        ts.SetGlobalBuffer((__gm__ float*)t);
        y.SetGlobalBuffer((__gm__ half*)outPtr);

        TPipe pipe;
        pipe.InitBuffer(lhs, M * K);
        pipe.InitBuffer(rhs, 2 * K * W / 2);
        pipe.InitBuffer(relay, 2 * G * M * W * 4);
        pipe.InitBuffer(a0, 2 * M * 256);
        pipe.InitBuffer(b0, 2 * 128 * W);
        pipe.InitBuffer(c0, 2 * M * W * 4);
        pipe.InitBuffer(work, ubBytes);

        auto ubInt = work.template Get<int32_t>();
        LocalTensor<int32_t> dot[2] = {ubInt[0], ubInt[dotElems]};
        auto shBase = ubInt[2 * dotElems].template ReinterpretCast<half>();
        LocalTensor<half> sh[3] = {shBase[0], shBase[shElems], shBase[2 * shElems]};
        auto outBase = shBase[3 * shElems];
        LocalTensor<half> out[2] = {outBase[0], outBase[outElems]};
        auto tok = outBase[2 * outElems].template ReinterpretCast<float>();

        DataCopy(tok, ts, M);
        PackA();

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
        fp.mSize = M; fp.nSize = W; fp.srcStride = M; fp.dstStride = W; fp.quantPre = QuantMode_t::NoQuant;

        FetchTile(0, w1Base, sh);
        for (uint32_t tIdx = 0; tIdx < NumTiles; ++tIdx) {
            const uint32_t tSlot = tIdx & 1;
            if (tIdx + 1 < NumTiles) {
                FetchTile(tIdx + 1, w1Base, sh);
            }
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
                LoadData(caBase[gSlot * M * 256], a1[g * M * 256], {0, M * 256 / 512, 1, 0, 0, false, 0});
                LoadData(cbBase[gSlot * 128 * W], w1Base[tSlot * (K * W / 2) + g * 128 * W],
                         {0, static_cast<uint8_t>(4 * (W / 16)), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE1_M>(4 + gSlot);
                if (g == G - 1) SetFlag<HardEvent::MTE1_MTE2>(tSlot);

                WaitFlag<HardEvent::FIX_M>(4 + gSlot);
                WaitFlag<HardEvent::MTE1_M>(4 + gSlot);
                mad_s8s4((__cc__ int32_t*)ccBase[gSlot * M * W].GetPhyAddr(),
                         (__ca__ int8_t*)caBase[gSlot * M * 256].GetPhyAddr(),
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
                        ReduceChunk(prevSlot, prevShSlot, prevCol, nextChunk, relBase, dot, sh, out, tok);
                        ++nextChunk;
                    }
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(tSlot);
            if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
        }
        // Drain final tile's Vector + MTE3.
        {
            const uint32_t lastIdx = NumTiles - 1;
            const uint32_t lastSlot = lastIdx & 1;
            const uint32_t lastShSlot = lastIdx % 3;
            const uint32_t lastCol = lastIdx * W;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t c = 0; c < Chunks; ++c) {
                ReduceChunk(lastSlot, lastShSlot, lastCol, c, relBase, dot, sh, out, tok);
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

extern "C" __global__ __aicore__ void x90_q_linear_fp32_token(GM_ADDR x,GM_ADDR w,GM_ADDR s,GM_ADDR tok,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(t,tiling);
    if(t.k==2048 && t.n==8192){ProjectionAllG<2048,8192,128> op;op.Run(x,w,s,tok,y);}
    else if(t.k==2048 && t.n==4096){ProjectionAllG<2048,4096,128> op;op.Run(x,w,s,tok,y);}
    else if(t.k==4096 && t.n==2048){ProjectionAllG<4096,2048,64> op;op.Run(x,w,s,tok,y);}
}


