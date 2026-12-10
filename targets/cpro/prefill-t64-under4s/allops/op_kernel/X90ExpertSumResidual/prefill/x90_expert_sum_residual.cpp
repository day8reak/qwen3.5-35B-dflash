#include "kernel_operator.h"
using namespace AscendC;

namespace {
constexpr uint32_t kRows = 64;
constexpr uint16_t kWidth = 2048;
constexpr uint16_t kExperts = 8;
constexpr uint32_t kMetadata = kRows * kExperts;

// Fuse expert weighted sum + FP16 round + add shared + add residual in registers for 1 token row.
// Preserves the exact FP16 rounding boundary and addition order: skip + (half(sum) + shared).
__aicore__ inline void ReduceAndResidualOneRow(LocalTensor<half> expertRows, LocalTensor<float> weights,
                                               LocalTensor<half> sharedRow, LocalTensor<half> skipRow,
                                               LocalTensor<half> outputRow)
{
    auto x = (__ubuf__ half*)expertRows.GetPhyAddr();
    auto w = (__ubuf__ float*)weights.GetPhyAddr();
    auto sh = (__ubuf__ half*)sharedRow.GetPhyAddr();
    auto sk = (__ubuf__ half*)skipRow.GetPhyAddr();
    auto out = (__ubuf__ half*)outputRow.GetPhyAddr();
    __VEC_SCOPE__ {
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        auto maskH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait extend = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        Reg::RegTensor<float> g0, g1, g2, g3, g4, g5, g6, g7;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g0, w + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g1, w + 1);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g2, w + 2);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g3, w + 3);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g4, w + 4);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g5, w + 5);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g6, w + 6);
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(g7, w + 7);
        for (uint16_t col = 0; col < kWidth; col += 128) {
            Reg::RegTensor<half> packed, hLo, hHi;
            Reg::RegTensor<float> value, product, sumLo, sumHi;
            // Low 64 elements
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 0 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(sumLo, value, g0, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 1 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g1, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 2 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g2, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 3 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g3, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 4 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g4, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 5 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g5, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 6 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g6, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 7 * kWidth + col);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g7, mask); Reg::Add(sumLo, sumLo, product, mask);
            Reg::Cast<half, float, narrow>(hLo, sumLo, mask);
            // High 64 elements
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 0 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(sumHi, value, g0, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 1 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g1, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 2 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g2, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 3 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g3, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 4 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g4, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 5 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g5, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 6 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g6, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(packed, x + 7 * kWidth + col + 64);
            Reg::Cast<float, half, extend>(value, packed, mask); Reg::Mul(product, value, g7, mask); Reg::Add(sumHi, sumHi, product, mask);
            Reg::Cast<half, float, narrow>(hHi, sumHi, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col, hLo, mask);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(out + col + 64, hHi, mask);
        }
        // Single LocalMemBar per row (instead of 16) before full-width 128-lane FP16 shared + skip add.
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        for (uint16_t col = 0; col < kWidth; col += 128) {
            Reg::RegTensor<half> shVec, skVec, combined;
            Reg::DataCopy(combined, out + col);
            Reg::DataCopy(shVec, sh + col);
            Reg::DataCopy(skVec, sk + col);
            Reg::Add(combined, combined, shVec, maskH);
            Reg::Add(combined, skVec, combined, maskH);
            Reg::DataCopy(out + col, combined, maskH);
        }
    }
}

__aicore__ inline void FetchExpertRow(uint32_t row, uint32_t slot, LocalTensor<int32_t> map,
                                      LocalTensor<half> (&rowsBuf)[2], LocalTensor<half> (&sharedBuf)[2],
                                      LocalTensor<half> (&skipBuf)[2], GlobalTensor<half> experts,
                                      GlobalTensor<half> sharedOutput, GlobalTensor<half> skip) {
    WaitFlag<HardEvent::V_MTE2>(slot);
    for (uint32_t e = 0; e < kExperts; ++e) {
        const uint32_t source = static_cast<uint32_t>(map.GetValue(row * kExperts + e));
        DataCopy(rowsBuf[slot][e * kWidth], experts[source * kWidth], kWidth);
    }
    DataCopy(sharedBuf[slot], sharedOutput[row * kWidth], kWidth);
    DataCopy(skipBuf[slot], skip[row * kWidth], kWidth);
    SetFlag<HardEvent::MTE2_V>(slot);
}
}

extern "C" __global__ __aicore__ void x90_expert_sum_residual(
    GM_ADDR expanded, GM_ADDR mapping, GM_ADDR scales, GM_ADDR shared,
    GM_ADDR residual, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    GlobalTensor<half> experts, weights, sharedOutput, skip, result;
    GlobalTensor<int32_t> indices;
    experts.SetGlobalBuffer((__gm__ half*)expanded);
    indices.SetGlobalBuffer((__gm__ int32_t*)mapping);
    weights.SetGlobalBuffer((__gm__ half*)scales);
    sharedOutput.SetGlobalBuffer((__gm__ half*)shared);
    skip.SetGlobalBuffer((__gm__ half*)residual);
    result.SetGlobalBuffer((__gm__ half*)output);
    TPipe pipe;
    // Ping-pong UB layout (~93 KiB <= 128 KiB):
    // ids(2K) + scores(1K) + gains(2K) + 2*(rows 32K + shared 4K + skip 4K + out 4K = 88K) = 93 KiB
    TBuf<TPosition::VECCALC> ids, scores, gains, pingpong;
    pipe.InitBuffer(ids, kMetadata * sizeof(int32_t));
    pipe.InitBuffer(scores, kMetadata * sizeof(half));
    pipe.InitBuffer(gains, kMetadata * sizeof(float));
    constexpr uint32_t slotElems = (kExperts + 3) * kWidth;
    pipe.InitBuffer(pingpong, 2 * slotElems * sizeof(half));
    auto map = ids.Get<int32_t>();
    auto score = scores.Get<half>();
    auto gain = gains.Get<float>();
    auto base = pingpong.Get<half>();
    LocalTensor<half> rowsBuf[2] = {base[0], base[slotElems]};
    LocalTensor<half> sharedBuf[2] = {base[kExperts * kWidth], base[slotElems + kExperts * kWidth]};
    LocalTensor<half> skipBuf[2] = {base[(kExperts + 1) * kWidth], base[slotElems + (kExperts + 1) * kWidth]};
    LocalTensor<half> outBuf[2] = {base[(kExperts + 2) * kWidth], base[slotElems + (kExperts + 2) * kWidth]};

    DataCopy(map, indices, kMetadata);
    DataCopy(score, weights, kMetadata);
    PipeBarrier<PIPE_ALL>();
    Cast(gain, score, RoundMode::CAST_NONE, kMetadata);
    PipeBarrier<PIPE_ALL>();

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    FetchExpertRow(0, 0, map, rowsBuf, sharedBuf, skipBuf, experts, sharedOutput, skip);
    for (uint32_t row = 0; row < kRows; ++row) {
        const uint32_t slot = row & 1;
        if (row + 1 < kRows) {
            FetchExpertRow(row + 1, (row + 1) & 1, map, rowsBuf, sharedBuf, skipBuf, experts, sharedOutput, skip);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        ReduceAndResidualOneRow(rowsBuf[slot], gain[row * kExperts], sharedBuf[slot], skipBuf[slot], outBuf[slot]);
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(result[row * kWidth], outBuf[slot], kWidth);
        SetFlag<HardEvent::MTE3_V>(slot);
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
