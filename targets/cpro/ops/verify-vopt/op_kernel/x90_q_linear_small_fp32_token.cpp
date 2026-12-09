#include "kernel_operator.h"
using namespace AscendC;

namespace {
template<uint32_t K, uint32_t N, uint32_t W>
class FastSmallProj {
    static constexpr uint32_t M = 16, G = K / 256, Ele = M * W;
    static constexpr uint32_t TotalSteps = K / 64; // 4 * G
    static constexpr uint32_t BSliceBytes = W * 32;
    static constexpr uint32_t Fractals = W / 16;
    static constexpr uint32_t CStride = M * W;
    static constexpr uint32_t Dots = M * W;
    static constexpr uint32_t SFloat = Dots + Ele;
    static constexpr uint32_t SHalf = SFloat + G * W;
    static constexpr uint32_t Token = SHalf + (G * W) / 2;
    static constexpr uint32_t End = Token + M;

    TBuf<TPosition::A1> lhs, relay;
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

    __aicore__ inline void Project(uint32_t col) {
        auto buf = work.template Get<float>();
        auto ca = a0.template Get<int8_t>();
        auto cb = b0.template Get<uint8_t>();
        auto cc = c0.template Get<int32_t>();
        auto rel = relay.template Get<int32_t>();
        auto sc = buf[SFloat];
        auto sh = buf[SHalf].template ReinterpretCast<half>();
        auto dots = buf[Dots].template ReinterpretCast<int32_t>();
        auto tmp = buf[Dots];

        DataCopy(sh, scale[col], {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                  static_cast<uint16_t>((N - W) / 16), 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

        // Non-stop direct GM -> L0B (2x double buffer) + 2x L0C pipeline!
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
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(rel[g * Ele], ccCur, fp);
                SetFlag<HardEvent::FIX_M>(cSlot ? EVENT_ID1 : EVENT_ID0);
            }
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        Cast(sc, sh, RoundMode::CAST_NONE, G * W);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (G >= 2) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();

        auto acc = buf[0];
        constexpr uint32_t Chunk = (W < 64) ? W : 64;
        for (uint32_t g = 0; g < G; ++g) {
            if (g >= 1) WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);
            DataCopy(dots, rel[g * Ele], Ele);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID2);
            Cast(tmp, dots, RoundMode::CAST_RINT, Ele);
            PipeBarrier<PIPE_V>();
            auto product = (g == 0) ? acc : tmp;
            for (uint32_t j = 0; j < W; j += Chunk) {
                Mul(product[j], tmp[j], sc[g * W + j], Chunk, M,
                    {1, 1, 1, static_cast<uint8_t>(W / 8), static_cast<uint8_t>(W / 8), 0});
            }
            PipeBarrier<PIPE_V>();
            if (g != 0) {
                Add(acc, acc, tmp, Ele);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE1>(EVENT_ID2);
        }
        WaitFlag<HardEvent::V_MTE1>(EVENT_ID2);

        auto oh = dots.template ReinterpretCast<half>();
        auto tokens = buf[Token];
        for (uint32_t j = 0; j < M; ++j) {
            Muls(acc[j * W], acc[j * W], tokens.GetValue(j), W);
        }
        PipeBarrier<PIPE_V>();
        Cast(oh, acc, RoundMode::CAST_RINT, Ele);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(y[col], oh, {M, static_cast<uint16_t>(W / 16), 0, static_cast<uint16_t>((N - W) / 16)});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }

public:
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR out) {
        x.SetGlobalBuffer((__gm__ int8_t*)q); weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s); ts.SetGlobalBuffer((__gm__ float*)t); y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        pipe.InitBuffer(lhs, M * K);
        pipe.InitBuffer(relay, G * Ele * 4);
        pipe.InitBuffer(a0, M * K);
        pipe.InitBuffer(b0, 2 * BSliceBytes);
        pipe.InitBuffer(c0, 2 * Ele * 4);
        pipe.InitBuffer(work, End * 4);
        auto buf = work.template Get<float>();
        DataCopy(buf[Token], ts, M);
        PackAndLoadAOnce();
        for (uint32_t col = GetBlockIdx() * W; col < N; col += GetBlockNum() * W) {
            Project(col);
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_q_linear_small_fp32_token(
    GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if (t.k == 2048 && t.n == 512) {
        FastSmallProj<2048, 512, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 512 && t.n == 2048) {
        FastSmallProj<512, 2048, 512> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 256) {
        FastSmallProj<2048, 256, 256> op; op.Run(x, w, s, tok, y);
    } else if (t.k == 2048 && t.n == 32) {
        FastSmallProj<2048, 32, 32> op; op.Run(x, w, s, tok, y);
    }
}
