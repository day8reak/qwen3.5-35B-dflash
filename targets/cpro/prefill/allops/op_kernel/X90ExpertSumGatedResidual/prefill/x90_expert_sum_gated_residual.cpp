#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kRows = 64;
constexpr uint16_t kWidth = 2048;
constexpr uint16_t kExperts = 8;
constexpr uint32_t kMetadata = kRows * kExperts;
constexpr uint32_t kSlotElems = (kExperts + 3) * kWidth;

// Fuse expert weighted sum + FP16 round + (shared_gate * shared) + residual in registers for 1 token row.
// Preserves exact FP16 rounding boundary and addition order: skip + (half(sum) + half(shared * gate)).
// Uses <= 6 UB base pointers (zero PUSH_PB spill, zero DSB, zero WAIT_FLAGI.V.S #7).
__simd_vf__ inline void ReduceAndGatedResidualVF(__ubuf__ half* x, __ubuf__ float* w,
                                                 __ubuf__ half* sh, __ubuf__ half* sg,
                                                 __ubuf__ half* sk, __ubuf__ half* out)
{
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto maskH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait extend = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<half> sgVec;
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sgVec, sg);

    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 128) {
        Reg::RegTensor<half> pLo, pHi, hLo, hHi;
        Reg::RegTensor<float> g, vLo, vHi, sumLo, sumHi;
        __ubuf__ half* xCur = x + col;
        __ubuf__ float* wCur = w;

        // e = 0: initialize sumLo & sumHi interleaved.
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g, wCur);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pLo, xCur);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pHi, xCur + 64);
        Reg::Cast<float, half, extend>(vLo, pLo, mask);
        Reg::Cast<float, half, extend>(vHi, pHi, mask);
        Reg::Mul(sumLo, vLo, g, mask);
        Reg::Mul(sumHi, vHi, g, mask);

        #pragma clang loop unroll(disable)
        for (uint16_t e = 1; e < kExperts; ++e) {
            xCur += kWidth;
            wCur += 1;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g, wCur);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pLo, xCur);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(pHi, xCur + 64);
            Reg::Cast<float, half, extend>(vLo, pLo, mask);
            Reg::Cast<float, half, extend>(vHi, pHi, mask);
            Reg::MulAddDst(sumLo, vLo, g, mask);
            Reg::MulAddDst(sumHi, vHi, g, mask);
        }

        Reg::Cast<half, float, narrow>(hLo, sumLo, mask);
        Reg::Cast<half, float, narrow>(hHi, sumHi, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col, hLo, mask);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col + 64, hHi, mask);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    #pragma clang loop unroll(disable)
    for (uint16_t col = 0; col < kWidth; col += 256) {
        Reg::RegTensor<half> sh0, sh1, sk0, sk1, c0, c1;
        Reg::DataCopy(c0, out + col);
        Reg::DataCopy(c1, out + col + 128);
        Reg::DataCopy(sh0, sh + col);
        Reg::DataCopy(sh1, sh + col + 128);
        Reg::DataCopy(sk0, sk + col);
        Reg::DataCopy(sk1, sk + col + 128);
        Reg::Mul(sh0, sh0, sgVec, maskH);
        Reg::Mul(sh1, sh1, sgVec, maskH);
        Reg::Add(c0, c0, sh0, maskH);
        Reg::Add(c1, c1, sh1, maskH);
        Reg::Add(c0, sk0, c0, maskH);
        Reg::Add(c1, sk1, c1, maskH);
        Reg::DataCopy(out + col, c0, maskH);
        Reg::DataCopy(out + col + 128, c1, maskH);
    }
}

__aicore__ inline void ReduceAndGatedResidualOneRow(LocalTensor<half> expertRows, LocalTensor<float> weights,
                                                    LocalTensor<half> sharedRow, LocalTensor<half> sharedGateScalar,
                                                    LocalTensor<half> skipRow, LocalTensor<half> outputRow)
{
    ReduceAndGatedResidualVF((__ubuf__ half*)expertRows.GetPhyAddr(),
                             (__ubuf__ float*)weights.GetPhyAddr(),
                             (__ubuf__ half*)sharedRow.GetPhyAddr(),
                             (__ubuf__ half*)sharedGateScalar.GetPhyAddr(),
                             (__ubuf__ half*)skipRow.GetPhyAddr(),
                             (__ubuf__ half*)outputRow.GetPhyAddr());
}

__aicore__ inline void FetchExpertRow(uint32_t rowBase, uint32_t row, uint32_t slot, LocalTensor<int32_t>& map,
                                      LocalTensor<half>& base, GlobalTensor<half>& experts,
                                      GlobalTensor<half>& sharedOutput, GlobalTensor<half>& skip) {
    const uint32_t slotOff = slot * kSlotElems;
    WaitFlag<HardEvent::V_MTE2>(slot);
    for (uint32_t e = 0; e < kExperts; ++e) {
        const uint32_t source = static_cast<uint32_t>(map.GetValue(row * kExperts + e));
        DataCopy(base[slotOff + e * kWidth], experts[static_cast<uint64_t>(source) * kWidth], kWidth);
    }
    DataCopy(base[slotOff + kExperts * kWidth], sharedOutput[static_cast<uint64_t>(rowBase + row) * kWidth], kWidth);
    DataCopy(base[slotOff + (kExperts + 1) * kWidth], skip[static_cast<uint64_t>(rowBase + row) * kWidth], kWidth);
    SetFlag<HardEvent::MTE2_V>(slot);
}
} // namespace

extern "C" __global__ __aicore__ void x90_expert_sum_gated_residual(
    GM_ADDR expanded, GM_ADDR mapping, GM_ADDR scales, GM_ADDR shared,
    GM_ADDR shared_gate, GM_ADDR residual, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(cfg, tiling);
    const uint32_t totalRows = cfg.rows;
    if (totalRows == 0 || (totalRows % kRows) != 0) return;

    GlobalTensor<half> experts, weights, sharedOutput, sharedGateGM, skip, result;
    GlobalTensor<int32_t> indices;
    experts.SetGlobalBuffer((__gm__ half*)expanded);
    indices.SetGlobalBuffer((__gm__ int32_t*)mapping);
    weights.SetGlobalBuffer((__gm__ half*)scales);
    sharedOutput.SetGlobalBuffer((__gm__ half*)shared);
    sharedGateGM.SetGlobalBuffer((__gm__ half*)shared_gate);
    skip.SetGlobalBuffer((__gm__ half*)residual);
    result.SetGlobalBuffer((__gm__ half*)output);

    TPipe pipe;
    // Ping-pong UB layout (~93.5 KiB <= 128 KiB):
    // ids(2K) + scores(1K) + gains(2K) + sharedGate(128B) + 2*(rows 32K + shared 4K + skip 4K + out 4K = 88K)
    TBuf<TPosition::VECCALC> ids, scores, gains, sgBuf, pingpong;
    pipe.InitBuffer(ids, kMetadata * sizeof(int32_t));
    pipe.InitBuffer(scores, kMetadata * sizeof(half));
    pipe.InitBuffer(gains, kMetadata * sizeof(float));
    pipe.InitBuffer(sgBuf, kRows * sizeof(half));
    pipe.InitBuffer(pingpong, 2 * kSlotElems * sizeof(half));
    auto map = ids.Get<int32_t>();
    auto score = scores.Get<half>();
    auto gain = gains.Get<float>();
    auto sgLocal = sgBuf.Get<half>();
    auto base = pingpong.Get<half>();

    for (uint32_t rowBase = 0; rowBase < totalRows; rowBase += kRows) {
        DataCopy(map, indices[rowBase * kExperts], kMetadata);
        DataCopy(score, weights[rowBase * kExperts], kMetadata);
        DataCopy(sgLocal, sharedGateGM[rowBase], kRows);
        PipeBarrier<PIPE_ALL>();
        Cast(gain, score, RoundMode::CAST_NONE, kMetadata);
        PipeBarrier<PIPE_ALL>();

        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        FetchExpertRow(rowBase, 0, 0, map, base, experts, sharedOutput, skip);
        for (uint32_t row = 0; row < kRows; ++row) {
            const uint32_t slot = row & 1;
            const uint32_t slotOff = slot * kSlotElems;
            if (row + 1 < kRows) {
                FetchExpertRow(rowBase, row + 1, (row + 1) & 1, map, base, experts, sharedOutput, skip);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);
            ReduceAndGatedResidualOneRow(base[slotOff], gain[row * kExperts],
                                         base[slotOff + kExperts * kWidth], sgLocal[row],
                                         base[slotOff + (kExperts + 1) * kWidth],
                                         base[slotOff + (kExperts + 2) * kWidth]);
            SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(result[static_cast<uint64_t>(rowBase + row) * kWidth],
                     base[slotOff + (kExperts + 2) * kWidth], kWidth);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }
}
