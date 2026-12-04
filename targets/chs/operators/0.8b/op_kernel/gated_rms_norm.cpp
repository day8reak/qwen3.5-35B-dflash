#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr float kEpsilon = 1.0e-6f;
constexpr uint32_t kRowsPerGroup = 64;
constexpr uint32_t kBufferCount = 2;
constexpr uint32_t kHidden = 128;
constexpr uint32_t kRstdStride = 8;

constexpr MicroAPI::CastTrait kCastHalfToFloatEven = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kCastHalfToFloatOdd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kCastFloatToHalfEven = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr MicroAPI::CastTrait kCastFloatToHalfOdd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

__aicore__ inline void FinishRstd(
    MicroAPI::RegTensor<float> &sumEven,
    MicroAPI::RegTensor<float> &sumOdd,
    float invHidden, MicroAPI::MaskReg &all,
    MicroAPI::MaskReg &one)
{
    MicroAPI::Add(sumEven, sumEven, sumOdd, all);
    MicroAPI::ReduceSum(sumEven, sumEven, all);
    MicroAPI::Muls(sumEven, sumEven, invHidden, one);
    MicroAPI::Adds(sumEven, sumEven, kEpsilon, one);
    MicroAPI::RegTensor<float> variance;
    MicroAPI::RegTensor<float> correction;
    MicroAPI::Duplicate(variance, sumEven, all);
    MicroAPI::Rsqrt(sumEven, sumEven, one);
    MicroAPI::Mul(correction, variance, sumEven, one);
    MicroAPI::Mul(correction, correction, sumEven, one);
    MicroAPI::Muls(correction, correction, -0.5f, one);
    MicroAPI::Adds(correction, correction, 1.5f, one);
    MicroAPI::Mul(sumEven, sumEven, correction, one);
}

__aicore__ inline void GatedRmsNormTwoRows(
    __ubuf__ half *outputA, __ubuf__ half *outputB,
    __ubuf__ half *inputA, __ubuf__ half *inputB,
    __ubuf__ half *gateA, __ubuf__ half *gateB,
    __ubuf__ half *weight, __ubuf__ float *rstdA,
    __ubuf__ float *rstdB, float invHidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<half> inputHalfA;
        MicroAPI::RegTensor<half> inputHalfB;
        MicroAPI::RegTensor<float> evenA;
        MicroAPI::RegTensor<float> oddA;
        MicroAPI::RegTensor<float> evenB;
        MicroAPI::RegTensor<float> oddB;
        MicroAPI::DataCopy(inputHalfA, inputA);
        MicroAPI::DataCopy(inputHalfB, inputB);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(evenA, inputHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(oddA, inputHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(evenB, inputHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(oddB, inputHalfB, halfAll);
        MicroAPI::Mul(evenA, evenA, evenA, floatAll);
        MicroAPI::Mul(evenB, evenB, evenB, floatAll);
        MicroAPI::Mul(oddA, oddA, oddA, floatAll);
        MicroAPI::Mul(oddB, oddB, oddB, floatAll);
        FinishRstd(evenA, oddA, invHidden, floatAll, floatOne);
        FinishRstd(evenB, oddB, invHidden, floatAll, floatOne);
        MicroAPI::DataCopy(rstdA, evenA, floatOne);
        MicroAPI::DataCopy(rstdB, evenB, floatOne);
    }

    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> rstdBroadcastA;
        MicroAPI::RegTensor<float> rstdBroadcastB;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
            rstdBroadcastA, rstdA);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
            rstdBroadcastB, rstdB);
        MicroAPI::RegTensor<half> inputHalfA;
        MicroAPI::RegTensor<half> inputHalfB;
        MicroAPI::RegTensor<half> gateHalfA;
        MicroAPI::RegTensor<half> gateHalfB;
        MicroAPI::RegTensor<half> weightHalf;
        MicroAPI::RegTensor<float> inputEvenA;
        MicroAPI::RegTensor<float> inputOddA;
        MicroAPI::RegTensor<float> inputEvenB;
        MicroAPI::RegTensor<float> inputOddB;
        MicroAPI::RegTensor<float> gateEvenA;
        MicroAPI::RegTensor<float> gateOddA;
        MicroAPI::RegTensor<float> gateEvenB;
        MicroAPI::RegTensor<float> gateOddB;
        MicroAPI::RegTensor<float> weightEven;
        MicroAPI::RegTensor<float> weightOdd;
        MicroAPI::DataCopy(inputHalfA, inputA);
        MicroAPI::DataCopy(inputHalfB, inputB);
        MicroAPI::DataCopy(gateHalfA, gateA);
        MicroAPI::DataCopy(gateHalfB, gateB);
        MicroAPI::DataCopy(weightHalf, weight);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gateEvenA, gateHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gateOddA, gateHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gateEvenB, gateHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gateOddB, gateHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(weightEven, weightHalf, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(weightOdd, weightHalf, halfAll);

        MicroAPI::RegTensor<float> denominatorEvenA;
        MicroAPI::RegTensor<float> denominatorOddA;
        MicroAPI::RegTensor<float> denominatorEvenB;
        MicroAPI::RegTensor<float> denominatorOddB;
        MicroAPI::Muls(gateEvenA, gateEvenA, -1.0f, floatAll);
        MicroAPI::Muls(gateOddA, gateOddA, -1.0f, floatAll);
        MicroAPI::Muls(gateEvenB, gateEvenB, -1.0f, floatAll);
        MicroAPI::Muls(gateOddB, gateOddB, -1.0f, floatAll);
        MicroAPI::Exp(gateEvenA, gateEvenA, floatAll);
        MicroAPI::Exp(gateOddA, gateOddA, floatAll);
        MicroAPI::Exp(gateEvenB, gateEvenB, floatAll);
        MicroAPI::Exp(gateOddB, gateOddB, floatAll);
        MicroAPI::Adds(denominatorEvenA, gateEvenA, 1.0f, floatAll);
        MicroAPI::Adds(denominatorOddA, gateOddA, 1.0f, floatAll);
        MicroAPI::Adds(denominatorEvenB, gateEvenB, 1.0f, floatAll);
        MicroAPI::Adds(denominatorOddB, gateOddB, 1.0f, floatAll);
        MicroAPI::Duplicate(gateEvenA, 1.0f, floatAll);
        MicroAPI::Duplicate(gateOddA, 1.0f, floatAll);
        MicroAPI::Duplicate(gateEvenB, 1.0f, floatAll);
        MicroAPI::Duplicate(gateOddB, 1.0f, floatAll);
        MicroAPI::Div(gateEvenA, gateEvenA, denominatorEvenA, floatAll);
        MicroAPI::Div(gateOddA, gateOddA, denominatorOddA, floatAll);
        MicroAPI::Div(gateEvenB, gateEvenB, denominatorEvenB, floatAll);
        MicroAPI::Div(gateOddB, gateOddB, denominatorOddB, floatAll);

        // Recover the original gate values as sigmoid(g) * g using
        // denominator - 1 = exp(-g), then -log is intentionally avoided.
        // Reloading gate keeps the exact FP32 graph ordering and is UB-local.
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(denominatorEvenA, gateHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(denominatorOddA, gateHalfA, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(denominatorEvenB, gateHalfB, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(denominatorOddB, gateHalfB, halfAll);
        MicroAPI::Mul(gateEvenA, gateEvenA, denominatorEvenA, floatAll);
        MicroAPI::Mul(gateOddA, gateOddA, denominatorOddA, floatAll);
        MicroAPI::Mul(gateEvenB, gateEvenB, denominatorEvenB, floatAll);
        MicroAPI::Mul(gateOddB, gateOddB, denominatorOddB, floatAll);

        MicroAPI::Mul(inputEvenA, inputEvenA, rstdBroadcastA, floatAll);
        MicroAPI::Mul(inputOddA, inputOddA, rstdBroadcastA, floatAll);
        MicroAPI::Mul(inputEvenB, inputEvenB, rstdBroadcastB, floatAll);
        MicroAPI::Mul(inputOddB, inputOddB, rstdBroadcastB, floatAll);
        MicroAPI::Mul(inputEvenA, inputEvenA, weightEven, floatAll);
        MicroAPI::Mul(inputOddA, inputOddA, weightOdd, floatAll);
        MicroAPI::Mul(inputEvenB, inputEvenB, weightEven, floatAll);
        MicroAPI::Mul(inputOddB, inputOddB, weightOdd, floatAll);
        MicroAPI::Mul(inputEvenA, inputEvenA, gateEvenA, floatAll);
        MicroAPI::Mul(inputOddA, inputOddA, gateOddA, floatAll);
        MicroAPI::Mul(inputEvenB, inputEvenB, gateEvenB, floatAll);
        MicroAPI::Mul(inputOddB, inputOddB, gateOddB, floatAll);

        MicroAPI::RegTensor<half> outputEvenA;
        MicroAPI::RegTensor<half> outputOddA;
        MicroAPI::RegTensor<half> outputHalfA;
        MicroAPI::RegTensor<half> outputEvenB;
        MicroAPI::RegTensor<half> outputOddB;
        MicroAPI::RegTensor<half> outputHalfB;
        MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenA, inputEvenA, floatAll);
        MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddA, inputOddA, floatAll);
        MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenB, inputEvenB, floatAll);
        MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddB, inputOddB, floatAll);
        MicroAPI::Add(outputHalfA, outputEvenA, outputOddA, halfAll);
        MicroAPI::Add(outputHalfB, outputEvenB, outputOddB, halfAll);
        MicroAPI::DataCopy(outputA, outputHalfA, halfAll);
        MicroAPI::DataCopy(outputB, outputHalfB, halfAll);
    }
}

__aicore__ inline void Process(
    GM_ADDR x, GM_ADDR gate, GM_ADDR weight, GM_ADDR y,
    uint32_t rows, uint32_t hidden, float invHidden,
    uint32_t blockIdx, uint32_t blockDim)
{
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *gateGm = reinterpret_cast<__gm__ half *>(gate);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    __ubuf__ half *ub = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    constexpr uint32_t slotElements = kRowsPerGroup * kHidden;
    __ubuf__ half *inputBase = ub;
    __ubuf__ half *gateBase = inputBase + kBufferCount * slotElements;
    __ubuf__ half *outputBase = gateBase + kBufferCount * slotElements;
    __ubuf__ half *weightUb = outputBase + kBufferCount * slotElements;
    __ubuf__ float *rstdBase = reinterpret_cast<__ubuf__ float *>(weightUb + kHidden);

    const uint32_t blockRows = rows / blockDim;
    const uint32_t blockFirstRow = blockIdx * blockRows;
    const uint32_t groupCount =
        (blockRows + kRowsPerGroup - 1U) / kRowsPerGroup;
    const uint32_t firstRows = blockRows < kRowsPerGroup ? blockRows : kRowsPerGroup;
    copy_gm_to_ubuf(weightUb, weightGm, 0, 1,
        static_cast<uint16_t>(hidden / 16U), 0, 0);
    copy_gm_to_ubuf(inputBase,
        xGm + static_cast<uint64_t>(blockFirstRow) * hidden,
        0, 1, static_cast<uint16_t>(firstRows * hidden / 16U), 0, 0);
    copy_gm_to_ubuf(gateBase,
        gateGm + static_cast<uint64_t>(blockFirstRow) * hidden,
        0, 1, static_cast<uint16_t>(firstRows * hidden / 16U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t group = 0; group < groupCount; ++group) {
        const uint32_t slot = group & 1U;
        const uint32_t firstRow = group * kRowsPerGroup;
        const uint32_t rowsInGroup = blockRows - firstRow < kRowsPerGroup ?
            blockRows - firstRow : kRowsPerGroup;
        const uint32_t nextGroup = group + 1U;
        if (nextGroup < groupCount) {
            const uint32_t nextSlot = nextGroup & 1U;
            const uint32_t nextFirstRow = nextGroup * kRowsPerGroup;
            const uint32_t nextRows = blockRows - nextFirstRow < kRowsPerGroup ?
                blockRows - nextFirstRow : kRowsPerGroup;
            if (group > 0U) {
                wait_flag(PIPE_V, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            copy_gm_to_ubuf(inputBase + nextSlot * slotElements,
                xGm + static_cast<uint64_t>(blockFirstRow + nextFirstRow) * hidden,
                0, 1, static_cast<uint16_t>(nextRows * hidden / 16U), 0, 0);
            copy_gm_to_ubuf(gateBase + nextSlot * slotElements,
                gateGm + static_cast<uint64_t>(blockFirstRow + nextFirstRow) * hidden,
                0, 1, static_cast<uint16_t>(nextRows * hidden / 16U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        if (group >= kBufferCount) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }
        __ubuf__ half *input = inputBase + slot * slotElements;
        __ubuf__ half *gateInput = gateBase + slot * slotElements;
        __ubuf__ half *output = outputBase + slot * slotElements;
        __ubuf__ float *rstd = rstdBase + slot * kRowsPerGroup * kRstdStride;
        for (uint32_t row = 0; row < rowsInGroup; row += 2U) {
            GatedRmsNormTwoRows(
                output + row * hidden, output + (row + 1U) * hidden,
                input + row * hidden, input + (row + 1U) * hidden,
                gateInput + row * hidden, gateInput + (row + 1U) * hidden,
                weightUb, rstd + row * kRstdStride,
                rstd + (row + 1U) * kRstdStride, invHidden);
        }
        const bool slotWillBeReused = group + kBufferCount < groupCount;
        if (slotWillBeReused) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        copy_ubuf_to_gm(
            yGm + static_cast<uint64_t>(blockFirstRow + firstRow) * hidden,
            output, 0, 1,
            static_cast<uint16_t>(rowsInGroup * hidden / 16U), 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}
}  // namespace

#ifndef QWEN35_LINEAR_ATTENTION_INCLUDE_IMPL
extern "C" __global__ __aicore__ void gated_rms_norm(
    GM_ADDR x, GM_ADDR gate, GM_ADDR weight,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Process(x, gate, weight, y, tilingData.rows,
        tilingData.hidden, tilingData.invHidden,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim);
}
#endif
