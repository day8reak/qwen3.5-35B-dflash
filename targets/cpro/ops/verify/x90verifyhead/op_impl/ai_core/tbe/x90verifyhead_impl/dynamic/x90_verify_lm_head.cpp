#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 16;
constexpr uint32_t K = 2048;
constexpr uint32_t N = 248320;
constexpr uint32_t Tile = 512;
constexpr uint32_t GroupK = 256;
constexpr uint32_t Groups = K / GroupK;
constexpr uint32_t Batch = 4;
constexpr uint32_t VectorWidth = 64;
// Offsets are in 32-bit words. Dots holds four rows of all eight scale groups.
constexpr uint32_t ScaleOffset = Groups * Batch * Tile;
constexpr uint32_t HalfScaleOffset = ScaleOffset + Groups * Tile;
constexpr uint32_t TokenOffset = HalfScaleOffset + Groups * Tile / 2;
constexpr uint32_t OutputOffset = TokenOffset + Rows;
constexpr uint32_t WorkWords = OutputOffset + Batch * Tile / 2;
static_assert(Rows % Batch == 0 && N % Tile == 0 && Tile % VectorWidth == 0);
static_assert(WorkWords * 4 <= 128 * 1024);
static_assert(Rows * K + K * Tile / 2 + Groups * Rows * Tile * 4 <= 1024 * 1024);

class Projection {
    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> weight;
    GlobalTensor<half> scale, y;
    GlobalTensor<float> tokens;

    __aicore__ inline void packInput() {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = Rows;
        p.dValue = GroupK;
        p.srcDValue = K;
        p.dstNzC0Stride = Rows;
        p.dstNzNStride = 1;
        for (uint32_t g = 0; g < Groups; ++g) {
            DataCopy(lhs.Get<int8_t>()[g * Rows * GroupK], x[g * GroupK], p);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void produce(uint32_t group) {
        auto a = a0.Get<int8_t>();
        auto b = b0.Get<uint8_t>();
        auto c = c0.Get<int32_t>();
        LoadData(a, lhs.Get<int8_t>()[group * Rows * GroupK], {0, Rows * GroupK / 512, 1, 0, 0, false, 0});
        LoadData(b, rhs.Get<uint8_t>()[group * 128 * Tile], {0, 4 * (Tile / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        mad_s8s4((__cc__ int32_t*)c.GetPhyAddr(), (__ca__ int8_t*)a.GetPhyAddr(),
                 (__cb__ void*)b.GetPhyAddr(), 0, Rows, GroupK, Tile, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        FixpipeParamsV220 p{};
        p.mSize = Rows;
        p.nSize = Tile;
        p.srcStride = Rows;
        p.dstStride = Tile;
        p.quantPre = QuantMode_t::NoQuant;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relay.Get<int32_t>()[group * Rows * Tile], c, p);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void finish(uint32_t firstRow, uint32_t col) {
        auto dots = work.Get<int32_t>();
        auto buf = work.Get<float>();
        auto output = buf[OutputOffset].ReinterpretCast<half>();
        DataCopy(dots, relay.Get<int32_t>()[firstRow * Tile],
                 {Groups, Batch * Tile / 8, (Rows - Batch) * Tile / 8, 0});
        PipeBarrier<PIPE_ALL>();
        auto dp = (__ubuf__ int32_t*)dots.GetPhyAddr();
        auto sp = (__ubuf__ float*)buf[ScaleOffset].GetPhyAddr();
        auto tp = (__ubuf__ float*)buf[TokenOffset + firstRow].GetPhyAddr();
        auto yp = (__ubuf__ half*)output.GetPhyAddr();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait toHalf = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                      Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<int32_t> dot;
            Reg::RegTensor<float> dotFloat, factor, token, product, sum;
            Reg::RegTensor<half> halfResult;
            for (uint16_t row = 0; row < Batch; ++row) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + row);
                for (uint16_t j = 0; j < Tile; j += VectorWidth) {
                    Reg::DataCopy(dot, dp + row * Tile + j);
                    Reg::Cast<float, int32_t, toFloat>(dotFloat, dot, all);
                    Reg::DataCopy(factor, sp + j);
                    Reg::Mul(sum, dotFloat, factor, all);
                    for (uint16_t g = 1; g < Groups; ++g) {
                        Reg::DataCopy(dot, dp + (g * Batch + row) * Tile + j);
                        Reg::Cast<float, int32_t, toFloat>(dotFloat, dot, all);
                        Reg::DataCopy(factor, sp + g * Tile + j);
                        Reg::Mul(product, dotFloat, factor, all);
                        Reg::Add(sum, sum, product, all);
                    }
                    Reg::Mul(product, sum, token, all);
                    Reg::Cast<half, float, toHalf>(halfResult, product, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yp + row * Tile + j, halfResult, all);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[static_cast<uint64_t>(firstRow) * N + col], output,
                 {Batch, Tile / 16, 0, static_cast<uint16_t>((N - Tile) / 16)});
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void project(uint32_t col) {
        auto packed = rhs.Get<uint8_t>();
        auto buf = work.Get<float>();
        auto halfScale = buf[HalfScaleOffset].ReinterpretCast<half>();
        for (uint32_t chunk = 0; chunk < K / 64; ++chunk) {
            DataCopy(packed[chunk * Tile * 32], weight[(static_cast<uint64_t>(chunk) * N + col) * 32], Tile * 32);
        }
        DataCopy(halfScale, scale[col], {Groups, Tile / 16, static_cast<uint16_t>((N - Tile) / 16), 0});
        PipeBarrier<PIPE_ALL>();
        Cast(buf[ScaleOffset], halfScale, RoundMode::CAST_NONE, Groups * Tile);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t g = 0; g < Groups; ++g) {
            produce(g);
        }
        for (uint32_t row = 0; row < Rows; row += Batch) {
            finish(row, col);
        }
    }

public:
    __aicore__ inline void run(GM_ADDR q, GM_ADDR w, GM_ADDR s, GM_ADDR t, GM_ADDR out) {
        x.SetGlobalBuffer((__gm__ int8_t*)q);
        weight.SetGlobalBuffer((__gm__ uint8_t*)w);
        scale.SetGlobalBuffer((__gm__ half*)s);
        tokens.SetGlobalBuffer((__gm__ float*)t);
        y.SetGlobalBuffer((__gm__ half*)out);
        TPipe pipe;
        pipe.InitBuffer(lhs, Rows * K);
        pipe.InitBuffer(rhs, K * Tile / 2);
        pipe.InitBuffer(relay, Groups * Rows * Tile * 4);
        pipe.InitBuffer(a0, Rows * GroupK);
        pipe.InitBuffer(b0, 128 * Tile);
        pipe.InitBuffer(c0, Rows * Tile * 4);
        pipe.InitBuffer(work, WorkWords * 4);
        DataCopy(work.Get<float>()[TokenOffset], tokens, Rows);
        packInput();
        for (uint32_t col = GetBlockIdx() * Tile; col < N; col += GetBlockNum() * Tile) {
            project(col);
        }
    }
};
}

extern "C" __global__ __aicore__ void x90_verify_lm_head(GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR tok,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    Projection op;
    op.run(x, w, s, tok, y);
}
