#ifndef X90_QKV8K_MIXED_S8S4_H
#define X90_QKV8K_MIXED_S8S4_H
#include "kernel_operator.h"
namespace QkvX90 {
using namespace AscendC;
template<uint32_t K, uint32_t N>
class Qkv {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
        GM_ADDR tokenScale, GM_ADDR y) {
        x_.SetGlobalBuffer((__gm__ int8_t*)x);
        w_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        scale_.SetGlobalBuffer((__gm__ half*)scale);
        tokenScale_.SetGlobalBuffer((__gm__ float*)tokenScale);
        y_.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        // UB layout (64 KiB <= 128 KiB):
        // dots[2]: 2*1024 int32 (8 KiB) | acc: 1024 float (4 KiB)
        // scaleHalf[3]: 3*8*1024 half (48 KiB) | outputHalf[2]: 2*1024 half (4 KiB)
        pipe.InitBuffer(work_, 64 * 1024);
        pipe.InitBuffer(lhs_, k_ * 16);
        pipe.InitBuffer(relay_, 2 * 1024 * sizeof(int32_t));
        pipe.InitBuffer(a_, K * 16);
        pipe.InitBuffer(b_, 65536);
        pipe.InitBuffer(c_, 131072);
        PackActivation();
        LoadData(a_.Get<int8_t>(), lhs_.Get<int8_t>(), {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        PipeBarrier<PIPE_ALL>();
        tokenValue_ = tokenScale_.GetValue(0);

        constexpr uint32_t tileW = 1024;
        constexpr uint32_t stepsPerTile = K / 64;
        constexpr uint32_t numTiles = (N + tileW - 1) / tileW;
        constexpr uint32_t slotBytes = 64 * tileW / 2;

        auto workF = work_.Get<float>();
        LocalTensor<int32_t> dots[2] = {workF[0].ReinterpretCast<int32_t>(), workF[1024].ReinterpretCast<int32_t>()};
        auto acc = workF[2048];
        auto scaleBase = workF[3072].ReinterpretCast<half>();
        LocalTensor<half> scaleHalf[3] = {scaleBase[0], scaleBase[groups_ * tileW], scaleBase[2 * groups_ * tileW]};
        auto outBase = scaleBase[3 * groups_ * tileW];
        LocalTensor<half> outputHalf[2] = {outBase[0], outBase[tileW]};

        auto ca = a_.Get<int8_t>();
        auto cb = b_.Get<uint8_t>();
        auto cc = c_.Get<int32_t>();
        auto rel = relay_.Get<int32_t>();

        SetFlag<HardEvent::M_MTE2>(0);
        SetFlag<HardEvent::M_MTE2>(1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::MTE1_FIX>(0);
        SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(3);
        SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        LoadScaleTile(0, scaleHalf);
        LoadWeightStepTile(0, 0, 0, cb);

        uint32_t globalStep = 0;
        for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const uint32_t tSlot = tIdx & 1;
            const uint32_t shSlot = tIdx % 3;
            const uint32_t col = tIdx * tileW;
            const uint32_t cols = (N - col < tileW) ? (N - col) : tileW;
            if (tIdx + 1 < numTiles) {
                LoadScaleTile(tIdx + 1, scaleHalf);
            }
            FixpipeParamsV220 fp{};
            fp.nSize = cols;
            fp.mSize = 1;
            fp.srcStride = 16;
            fp.dstStride = cols;
            fp.quantPre = QuantMode_t::NoQuant;

            for (uint32_t step = 0; step < stepsPerTile; ++step) {
                const uint32_t bSlot = globalStep & 1;
                const uint32_t nextBSlot = (globalStep + 1) & 1;
                if (step + 1 < stepsPerTile) {
                    LoadWeightStepTile(tIdx, step + 1, nextBSlot, cb);
                } else if (tIdx + 1 < numTiles) {
                    LoadWeightStepTile(tIdx + 1, 0, nextBSlot, cb);
                }

                const uint32_t g = step >> 2;
                const uint32_t bank = g & 1;
                const bool first = (step & 3) == 0;
                const bool last = (step & 3) == 3;

                if (first) WaitFlag<HardEvent::FIX_M>(bank);
                WaitFlag<HardEvent::MTE2_M>(bSlot);
                mad_s8s4((__cc__ int32_t*)cc[bank * 16 * tileW].GetPhyAddr(),
                         (__ca__ int8_t*)ca[step * 64 * 16].GetPhyAddr(),
                         (__cb__ void*)cb[bSlot * slotBytes].GetPhyAddr(),
                         0, 16, 64, cols, 0, false, false, first);
                SetFlag<HardEvent::M_MTE2>(bSlot);

                if (last) {
                    SetFlag<HardEvent::M_FIX>(bank);
                    WaitFlag<HardEvent::M_FIX>(bank);
                    WaitFlag<HardEvent::MTE1_FIX>(bank);
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(rel[bank * tileW], cc[bank * 16 * tileW], fp);
                    SetFlag<HardEvent::FIX_M>(bank);
                    SetFlag<HardEvent::FIX_MTE1>(bank);
                    WaitFlag<HardEvent::FIX_MTE1>(bank);
                    WaitFlag<HardEvent::V_MTE1>(bank);
                    DataCopy(dots[bank], rel[bank * tileW], cols);
                    SetFlag<HardEvent::MTE1_FIX>(bank);
                    SetFlag<HardEvent::MTE1_V>(bank);
                    WaitFlag<HardEvent::MTE1_V>(bank);
                    if (g == 0) WaitFlag<HardEvent::MTE2_V>(2 + shSlot);
                    if (g == groups_ - 1) WaitFlag<HardEvent::MTE3_V>(tSlot);

                    auto dp = (__ubuf__ int32_t*)dots[bank].GetPhyAddr();
                    auto sp = (__ubuf__ half*)scaleHalf[shSlot][g * cols].GetPhyAddr();
                    auto ap = (__ubuf__ float*)acc.GetPhyAddr();
                    auto hp = (__ubuf__ half*)outputHalf[tSlot].GetPhyAddr();
                    const float ts = tokenValue_;
                    const uint16_t cols16 = static_cast<uint16_t>(cols);
                    __VEC_SCOPE__ {
                        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                        static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                        static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                        static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                        Reg::RegTensor<int32_t> d;
                        Reg::RegTensor<half> hs, packed;
                        Reg::RegTensor<float> s, term, sum;
                        for (uint16_t j = 0; j < cols16; j += 64) {
                            Reg::DataCopy(d, dp + j);
                            Reg::Cast<float, int32_t, i2f>(term, d, mask);
                            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + j);
                            Reg::Cast<float, half, h2f>(s, hs, mask);
                            if (g == 0) {
                                Reg::Mul(sum, term, s, mask);
                            } else {
                                Reg::DataCopy(sum, ap + j);
                                Reg::Mul(term, term, s, mask);
                                Reg::Add(sum, sum, term, mask);
                            }
                            if (g == groups_ - 1) {
                                Reg::Muls(sum, sum, ts, mask);
                                Reg::Cast<half, float, f2h>(packed, sum, mask);
                                Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + j, packed, mask);
                            } else {
                                Reg::DataCopy(ap + j, sum, mask);
                            }
                        }
                    }
                    if (g < groups_ - 1) {
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE1>(bank);
                    if (g == groups_ - 1) {
                        SetFlag<HardEvent::V_MTE2>(2 + shSlot);
                        SetFlag<HardEvent::V_MTE3>(tSlot);
                        WaitFlag<HardEvent::V_MTE3>(tSlot);
                        DataCopy(y_[col], outputHalf[tSlot], cols);
                        SetFlag<HardEvent::MTE3_V>(tSlot);
                    }
                }
                ++globalStep;
            }
        }
        WaitFlag<HardEvent::M_MTE2>(0);
        WaitFlag<HardEvent::M_MTE2>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::MTE1_FIX>(0);
        WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::V_MTE1>(0);
        WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(3);
        WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }
private:
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::A1> lhs_, relay_;
    TBuf<TPosition::A2> a_;
    TBuf<TPosition::B2> b_;
    TBuf<TPosition::CO1> c_;
    GlobalTensor<int8_t> x_;
    GlobalTensor<uint8_t> w_;
    GlobalTensor<half> scale_;
    GlobalTensor<float> tokenScale_;
    float tokenValue_;
    GlobalTensor<half> y_;
    static constexpr uint32_t k_ = K, n_ = N, groups_ = K / 256;
    static constexpr uint32_t kTileW = 1024;
    static constexpr uint32_t kSlotBytes = 64 * kTileW / 2;

    __aicore__ inline void LoadScaleTile(uint32_t tIdx, LocalTensor<half> (&scaleHalf)[3]) {
        const uint32_t shSlot = tIdx % 3;
        const uint32_t col = tIdx * kTileW;
        const uint32_t cols = (N - col < kTileW) ? (N - col) : kTileW;
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(scaleHalf[shSlot], scale_[col],
                 DataCopyParams{static_cast<uint16_t>(groups_), static_cast<uint16_t>(cols / 16),
                                static_cast<uint16_t>((N - cols) / 16), 0});
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

    __aicore__ inline void LoadWeightStepTile(uint32_t tIdx, uint32_t step, uint32_t bSlot, LocalTensor<uint8_t> cb) {
        const uint32_t col = tIdx * kTileW;
        const uint32_t cols = (N - col < kTileW) ? (N - col) : kTileW;
        const uint64_t wOff = (static_cast<uint64_t>(step) * (N / 16) + col / 16) * 512;
        WaitFlag<HardEvent::M_MTE2>(bSlot);
        LoadData(cb[bSlot * kSlotBytes], w_[wOff],
                 {0, static_cast<uint8_t>(cols / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(bSlot);
    }
    __aicore__ inline void PackActivation() {
        auto tile=work_.Get<int8_t>();
        auto left=lhs_.Get<int8_t>();
        Duplicate(tile.ReinterpretCast<int16_t>(),static_cast<int16_t>(0),256);
        PipeBarrier<PIPE_ALL>();
        for(uint32_t k=0;k<k_;k+=32){
            DataCopy(tile,x_[k],32);
            PipeBarrier<PIPE_ALL>();
            DataCopy(left[k*16],tile,512);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
}
#endif


extern "C" __global__ __aicore__ void x90_exact_lm_head(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR tokens, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    if(t.k==2048 && t.n==248320) {
        QkvX90::Qkv<2048,248320> op;
        op.Run(x,w,scale,tokens,y);
    }
}
