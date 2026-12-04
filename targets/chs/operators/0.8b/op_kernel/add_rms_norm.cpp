#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr float kEpsilon = 1.0e-6f;
constexpr uint32_t kDefaultRowsPerGroup = 2;
constexpr uint32_t kSmallHiddenRowsPerGroup = 32;
constexpr uint32_t kGroupBufferCount = 2;
constexpr uint32_t kHalfElementsPerReg = 128;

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

__aicore__ inline void AddFp16(
    __ubuf__ half *output, __ubuf__ half *x,
    __ubuf__ half *residual, uint32_t elementCount)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunkCount = static_cast<uint16_t>(
            elementCount / kHalfElementsPerReg);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> xHalf;
            MicroAPI::RegTensor<half> residualHalf;
            MicroAPI::RegTensor<half> sumHalf;
            const uint32_t offset = chunk * kHalfElementsPerReg;
            MicroAPI::DataCopy(xHalf, x + offset);
            MicroAPI::DataCopy(residualHalf, residual + offset);
            MicroAPI::Add(sumHalf, xHalf, residualHalf, halfAll);
            MicroAPI::DataCopy(output + offset, sumHalf, halfAll);
        }
    }
}

__aicore__ inline void AddOneFp16(
    __ubuf__ half *data, uint32_t elementCount)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunkCount = static_cast<uint16_t>(
            elementCount / kHalfElementsPerReg);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> value;
            const uint32_t offset = chunk * kHalfElementsPerReg;
            MicroAPI::DataCopy(value, data + offset);
            MicroAPI::Adds(value, value, static_cast<half>(1.0f), halfAll);
            MicroAPI::DataCopy(data + offset, value, halfAll);
        }
    }
}

__aicore__ inline void AccumulateSquares(
    MicroAPI::RegTensor<float> &sumEven,
    MicroAPI::RegTensor<float> &sumOdd,
    __ubuf__ half *input, uint16_t chunkCount,
    MicroAPI::MaskReg &halfAll, MicroAPI::MaskReg &floatAll)
{
    for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
        MicroAPI::RegTensor<half> inputHalf;
        MicroAPI::RegTensor<float> inputEven;
        MicroAPI::RegTensor<float> inputOdd;
        MicroAPI::DataCopy(inputHalf, input + chunk * kHalfElementsPerReg);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEven, inputHalf, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOdd, inputHalf, halfAll);
        MicroAPI::MulAddDst(sumEven, inputEven, inputEven, floatAll);
        MicroAPI::MulAddDst(sumOdd, inputOdd, inputOdd, floatAll);
    }
}

__aicore__ inline void FinishRstd(
    MicroAPI::RegTensor<float> &sumEven,
    MicroAPI::RegTensor<float> &sumOdd,
    float invHidden, MicroAPI::MaskReg &floatAll,
    MicroAPI::MaskReg &floatOne)
{
    MicroAPI::Add(sumEven, sumEven, sumOdd, floatAll);
    MicroAPI::ReduceSum(sumEven, sumEven, floatAll);
    MicroAPI::Muls(sumEven, sumEven, invHidden, floatOne);
    MicroAPI::Adds(sumEven, sumEven, kEpsilon, floatOne);
    MicroAPI::RegTensor<float> variance;
    MicroAPI::RegTensor<float> correction;
    MicroAPI::Duplicate(variance, sumEven, floatAll);
    MicroAPI::Rsqrt(sumEven, sumEven, floatOne);
    MicroAPI::Mul(correction, variance, sumEven, floatOne);
    MicroAPI::Mul(correction, correction, sumEven, floatOne);
    MicroAPI::Muls(correction, correction, -0.5f, floatOne);
    MicroAPI::Adds(correction, correction, 1.5f, floatOne);
    MicroAPI::Mul(sumEven, sumEven, correction, floatOne);
}

__aicore__ inline void ApplyRmsNorm(
    __ubuf__ half *output, __ubuf__ half *input,
    __ubuf__ half *weight, MicroAPI::RegTensor<float> &rstdBroadcast,
    uint16_t chunkCount, MicroAPI::MaskReg &halfAll,
    MicroAPI::MaskReg &floatAll)
{
    for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
        MicroAPI::RegTensor<half> inputHalf;
        MicroAPI::RegTensor<half> weightHalf;
        MicroAPI::RegTensor<float> inputEven;
        MicroAPI::RegTensor<float> inputOdd;
        MicroAPI::RegTensor<float> gammaEven;
        MicroAPI::RegTensor<float> gammaOdd;
        MicroAPI::DataCopy(inputHalf, input + chunk * kHalfElementsPerReg);
        MicroAPI::DataCopy(weightHalf, weight + chunk * kHalfElementsPerReg);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEven, inputHalf, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOdd, inputHalf, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gammaEven, weightHalf, halfAll);
        MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gammaOdd, weightHalf, halfAll);
        MicroAPI::Adds(gammaEven, gammaEven, 1.0f, floatAll);
        MicroAPI::Adds(gammaOdd, gammaOdd, 1.0f, floatAll);
        MicroAPI::Mul(inputEven, inputEven, rstdBroadcast, floatAll);
        MicroAPI::Mul(inputOdd, inputOdd, rstdBroadcast, floatAll);
        MicroAPI::Mul(inputEven, inputEven, gammaEven, floatAll);
        MicroAPI::Mul(inputOdd, inputOdd, gammaOdd, floatAll);

        MicroAPI::RegTensor<half> outputEven;
        MicroAPI::RegTensor<half> outputOdd;
        MicroAPI::RegTensor<half> outputHalf;
        MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEven, inputEven, floatAll);
        MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOdd, inputOdd, floatAll);
        MicroAPI::Add(outputHalf, outputEven, outputOdd, halfAll);
        MicroAPI::DataCopy(output + chunk * kHalfElementsPerReg, outputHalf, halfAll);
    }
}

__aicore__ inline void RmsNormOneRow(
    __ubuf__ half *output, __ubuf__ half *input,
    __ubuf__ half *weight, __ubuf__ float *rstd,
    uint32_t hidden, float invHidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> sumEven;
        MicroAPI::RegTensor<float> sumOdd;
        MicroAPI::Duplicate(sumEven, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOdd, 0.0f, floatAll);
        AccumulateSquares(sumEven, sumOdd, input, chunkCount, halfAll, floatAll);
        FinishRstd(sumEven, sumOdd, invHidden, floatAll, floatOne);
        MicroAPI::RegTensor<float> rstdBroadcast;
        MicroAPI::Duplicate(rstdBroadcast, sumEven, floatAll);
        ApplyRmsNorm(
            output, input, weight, rstdBroadcast,
            chunkCount, halfAll, floatAll);
    }
}

__aicore__ inline void AddRmsNormOneRow(
    __ubuf__ half *output, __ubuf__ half *input,
    __ubuf__ half *residual, __ubuf__ half *weight,
    uint32_t hidden, float invHidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> sumEven;
        MicroAPI::RegTensor<float> sumOdd;
        MicroAPI::Duplicate(sumEven, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOdd, 0.0f, floatAll);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            const uint32_t offset = chunk * kHalfElementsPerReg;
            MicroAPI::RegTensor<half> inputHalf;
            MicroAPI::RegTensor<half> residualHalf;
            MicroAPI::RegTensor<float> inputEven;
            MicroAPI::RegTensor<float> inputOdd;
            MicroAPI::DataCopy(inputHalf, input + offset);
            MicroAPI::DataCopy(residualHalf, residual + offset);
            MicroAPI::Add(inputHalf, inputHalf, residualHalf, halfAll);
            MicroAPI::DataCopy(input + offset, inputHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(
                inputEven, inputHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(
                inputOdd, inputHalf, halfAll);
            MicroAPI::MulAddDst(sumEven, inputEven, inputEven, floatAll);
            MicroAPI::MulAddDst(sumOdd, inputOdd, inputOdd, floatAll);
        }
        FinishRstd(sumEven, sumOdd, invHidden, floatAll, floatOne);
        MicroAPI::RegTensor<float> rstdBroadcast;
        MicroAPI::Duplicate(rstdBroadcast, sumEven, floatAll);
        ApplyRmsNorm(
            output, input, weight, rstdBroadcast,
            chunkCount, halfAll, floatAll);
    }
}

__aicore__ inline void AddRmsNormOneRowDirect(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR residualOut,
    uint32_t hidden, float invHidden)
{
    // Single-token decode uses a compact static UB map.
    __ubuf__ half *inputUb = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *residualUb = inputUb + hidden;
    __ubuf__ half *weightUb = residualUb + hidden;
    __ubuf__ half *outputUb = weightUb + hidden;
    const uint16_t blockCount = static_cast<uint16_t>(hidden / 16U);

    copy_gm_to_ubuf(inputUb, reinterpret_cast<__gm__ half *>(x),
        0, 1, blockCount, 0, 0);
    copy_gm_to_ubuf(residualUb, reinterpret_cast<__gm__ half *>(residual),
        0, 1, blockCount, 0, 0);
    copy_gm_to_ubuf(weightUb, reinterpret_cast<__gm__ half *>(weight),
        0, 1, blockCount, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    AddRmsNormOneRow(
        outputUb, inputUb, residualUb, weightUb, hidden, invHidden);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(y), outputUb,
        0, 1, blockCount, 0, 0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(residualOut), inputUb,
        0, 1, blockCount, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

__aicore__ inline void RmsNormTwoRows(
    __ubuf__ half *outputA, __ubuf__ half *outputB,
    __ubuf__ half *inputA, __ubuf__ half *inputB,
    __ubuf__ half *weight, __ubuf__ float *rstdA,
    __ubuf__ float *rstdB, uint32_t hidden, float invHidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> sumEvenA;
        MicroAPI::RegTensor<float> sumOddA;
        MicroAPI::RegTensor<float> sumEvenB;
        MicroAPI::RegTensor<float> sumOddB;
        MicroAPI::Duplicate(sumEvenA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenB, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddB, 0.0f, floatAll);

        // Keep two independent dependency chains in flight so the vector
        // issue pipeline can execute row B while row A waits on prior ops.
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::DataCopy(inputHalfA, inputA + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfB, inputB + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::MulAddDst(sumEvenA, inputEvenA, inputEvenA, floatAll);
            MicroAPI::MulAddDst(sumEvenB, inputEvenB, inputEvenB, floatAll);
            MicroAPI::MulAddDst(sumOddA, inputOddA, inputOddA, floatAll);
            MicroAPI::MulAddDst(sumOddB, inputOddB, inputOddB, floatAll);
        }
        FinishRstd(sumEvenA, sumOddA, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenB, sumOddB, invHidden, floatAll, floatOne);
        MicroAPI::DataCopy(rstdA, sumEvenA, floatAll);
        MicroAPI::DataCopy(rstdB, sumEvenB, floatAll);
    }
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);

        MicroAPI::RegTensor<float> rstdBroadcastA;
        MicroAPI::RegTensor<float> rstdBroadcastB;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastA, rstdA);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastB, rstdB);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<half> weightHalf;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::RegTensor<float> gammaEven;
            MicroAPI::RegTensor<float> gammaOdd;
            MicroAPI::DataCopy(inputHalfA, inputA + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfB, inputB + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(weightHalf, weight + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gammaEven, weightHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gammaOdd, weightHalf, halfAll);
            MicroAPI::Adds(gammaEven, gammaEven, 1.0f, floatAll);
            MicroAPI::Adds(gammaOdd, gammaOdd, 1.0f, floatAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, gammaEven, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, gammaEven, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, gammaOdd, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, gammaOdd, floatAll);

            MicroAPI::RegTensor<half> outputEvenA;
            MicroAPI::RegTensor<half> outputOddA;
            MicroAPI::RegTensor<half> outputHalfA;
            MicroAPI::RegTensor<half> outputEvenB;
            MicroAPI::RegTensor<half> outputOddB;
            MicroAPI::RegTensor<half> outputHalfB;
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenA, inputEvenA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenB, inputEvenB, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddA, inputOddA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddB, inputOddB, floatAll);
            MicroAPI::Add(outputHalfA, outputEvenA, outputOddA, halfAll);
            MicroAPI::Add(outputHalfB, outputEvenB, outputOddB, halfAll);
            MicroAPI::DataCopy(outputA + chunk * kHalfElementsPerReg, outputHalfA, halfAll);
            MicroAPI::DataCopy(outputB + chunk * kHalfElementsPerReg, outputHalfB, halfAll);
        }
    }
}

__aicore__ inline void AddRmsNormRows1024Direct(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR residualOut, uint32_t rows)
{
    constexpr uint32_t hidden = 1024U;
    constexpr uint32_t groupRows = 2U;
    constexpr uint32_t slots = 2U;
    constexpr float invHidden = 1.0f / 1024.0f;

    __ubuf__ half *inputBase =
        reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *residualBase = inputBase + slots * groupRows * hidden;
    __ubuf__ half *sumBase = residualBase + slots * groupRows * hidden;
    __ubuf__ half *outputBase = sumBase + slots * groupRows * hidden;
    __ubuf__ half *weightUb = outputBase + slots * groupRows * hidden;
    __ubuf__ float *rstdBase =
        reinterpret_cast<__ubuf__ float *>(weightUb + hidden);
    auto *xGm = reinterpret_cast<__gm__ half *>(x);
    auto *residualGm = reinterpret_cast<__gm__ half *>(residual);
    auto *weightGm = reinterpret_cast<__gm__ half *>(weight);
    auto *yGm = reinterpret_cast<__gm__ half *>(y);
    auto *residualOutGm = reinterpret_cast<__gm__ half *>(residualOut);
    constexpr uint16_t weightBlocks = hidden / 16U;
    constexpr uint16_t groupBlocks = groupRows * hidden / 16U;
    const uint32_t groupCount = rows / groupRows;

    copy_gm_to_ubuf(weightUb, weightGm, 0, 1, weightBlocks, 0, 0);
    copy_gm_to_ubuf(inputBase, xGm, 0, 1, groupBlocks, 0, 0);
    copy_gm_to_ubuf(residualBase, residualGm, 0, 1, groupBlocks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t group = 0U; group < groupCount; ++group) {
        const uint32_t slot = group & 1U;
        const uint32_t nextGroup = group + 1U;
        if (nextGroup < groupCount) {
            const uint32_t nextSlot = nextGroup & 1U;
            if (group > 0U) {
                wait_flag(PIPE_V, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            const uint32_t nextOffset = nextSlot * groupRows * hidden;
            const uint64_t nextGmOffset =
                static_cast<uint64_t>(nextGroup) * groupRows * hidden;
            copy_gm_to_ubuf(inputBase + nextOffset, xGm + nextGmOffset,
                0, 1, groupBlocks, 0, 0);
            copy_gm_to_ubuf(
                residualBase + nextOffset, residualGm + nextGmOffset,
                0, 1, groupBlocks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        if (group >= slots) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }
        const uint32_t localOffset = slot * groupRows * hidden;
        AddFp16(sumBase + localOffset, inputBase + localOffset,
            residualBase + localOffset, groupRows * hidden);
        __ubuf__ float *rstd = rstdBase + slot * 64U;
        RmsNormTwoRows(
            outputBase + localOffset,
            outputBase + localOffset + hidden,
            sumBase + localOffset,
            sumBase + localOffset + hidden,
            weightUb, rstd, rstd + 32U, hidden, invHidden);

        const bool slotWillBeReused = group + slots < groupCount;
        if (slotWillBeReused) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        const uint64_t gmOffset =
            static_cast<uint64_t>(group) * groupRows * hidden;
        copy_ubuf_to_gm(yGm + gmOffset, outputBase + localOffset,
            0, 1, groupBlocks, 0, 0);
        copy_ubuf_to_gm(residualOutGm + gmOffset, sumBase + localOffset,
            0, 1, groupBlocks, 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

__aicore__ inline void RmsNormFourRows(
    __ubuf__ half *outputA, __ubuf__ half *outputB,
    __ubuf__ half *outputC, __ubuf__ half *outputD,
    __ubuf__ half *inputA, __ubuf__ half *inputB,
    __ubuf__ half *inputC, __ubuf__ half *inputD,
    __ubuf__ half *weight, __ubuf__ float *rstdA,
    __ubuf__ float *rstdB, __ubuf__ float *rstdC,
    __ubuf__ float *rstdD, uint32_t hidden, float invHidden)
{
    // Four rows share the weight conversion and keep four independent
    // reduction chains in flight.  This removes one vector scope and one
    // weight load per pair on large chunk-prefill batches.
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> sumEvenA;
        MicroAPI::RegTensor<float> sumOddA;
        MicroAPI::RegTensor<float> sumEvenB;
        MicroAPI::RegTensor<float> sumOddB;
        MicroAPI::RegTensor<float> sumEvenC;
        MicroAPI::RegTensor<float> sumOddC;
        MicroAPI::RegTensor<float> sumEvenD;
        MicroAPI::RegTensor<float> sumOddD;
        MicroAPI::Duplicate(sumEvenA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenB, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddB, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenC, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddC, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenD, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddD, 0.0f, floatAll);

        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<half> inputHalfC;
            MicroAPI::RegTensor<half> inputHalfD;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::RegTensor<float> inputEvenC;
            MicroAPI::RegTensor<float> inputOddC;
            MicroAPI::RegTensor<float> inputEvenD;
            MicroAPI::RegTensor<float> inputOddD;
            MicroAPI::DataCopy(inputHalfA, inputA + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfB, inputB + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfC, inputC + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfD, inputD + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenD, inputHalfD, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddD, inputHalfD, halfAll);
            MicroAPI::MulAddDst(sumEvenA, inputEvenA, inputEvenA, floatAll);
            MicroAPI::MulAddDst(sumEvenB, inputEvenB, inputEvenB, floatAll);
            MicroAPI::MulAddDst(sumEvenC, inputEvenC, inputEvenC, floatAll);
            MicroAPI::MulAddDst(sumEvenD, inputEvenD, inputEvenD, floatAll);
            MicroAPI::MulAddDst(sumOddA, inputOddA, inputOddA, floatAll);
            MicroAPI::MulAddDst(sumOddB, inputOddB, inputOddB, floatAll);
            MicroAPI::MulAddDst(sumOddC, inputOddC, inputOddC, floatAll);
            MicroAPI::MulAddDst(sumOddD, inputOddD, inputOddD, floatAll);
        }
        FinishRstd(sumEvenA, sumOddA, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenB, sumOddB, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenC, sumOddC, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenD, sumOddD, invHidden, floatAll, floatOne);
        MicroAPI::DataCopy(rstdA, sumEvenA, floatAll);
        MicroAPI::DataCopy(rstdB, sumEvenB, floatAll);
        MicroAPI::DataCopy(rstdC, sumEvenC, floatAll);
        MicroAPI::DataCopy(rstdD, sumEvenD, floatAll);
    }
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> rstdBroadcastA;
        MicroAPI::RegTensor<float> rstdBroadcastB;
        MicroAPI::RegTensor<float> rstdBroadcastC;
        MicroAPI::RegTensor<float> rstdBroadcastD;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastA, rstdA);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastB, rstdB);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastC, rstdC);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastD, rstdD);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<half> inputHalfC;
            MicroAPI::RegTensor<half> inputHalfD;
            MicroAPI::RegTensor<half> weightHalf;
            MicroAPI::RegTensor<float> gammaEven;
            MicroAPI::RegTensor<float> gammaOdd;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::RegTensor<float> inputEvenC;
            MicroAPI::RegTensor<float> inputOddC;
            MicroAPI::RegTensor<float> inputEvenD;
            MicroAPI::RegTensor<float> inputOddD;
            MicroAPI::DataCopy(inputHalfA, inputA + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfB, inputB + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfC, inputC + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(inputHalfD, inputD + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(weightHalf, weight + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gammaEven, weightHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gammaOdd, weightHalf, halfAll);
            MicroAPI::Adds(gammaEven, gammaEven, 1.0f, floatAll);
            MicroAPI::Adds(gammaOdd, gammaOdd, 1.0f, floatAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenD, inputHalfD, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddD, inputHalfD, halfAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputEvenC, inputEvenC, rstdBroadcastC, floatAll);
            MicroAPI::Mul(inputOddC, inputOddC, rstdBroadcastC, floatAll);
            MicroAPI::Mul(inputEvenD, inputEvenD, rstdBroadcastD, floatAll);
            MicroAPI::Mul(inputOddD, inputOddD, rstdBroadcastD, floatAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, gammaEven, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, gammaEven, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenC, inputEvenC, gammaEven, floatAll);
            MicroAPI::Mul(inputOddC, inputOddC, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenD, inputEvenD, gammaEven, floatAll);
            MicroAPI::Mul(inputOddD, inputOddD, gammaOdd, floatAll);
            MicroAPI::RegTensor<half> outputEvenA;
            MicroAPI::RegTensor<half> outputOddA;
            MicroAPI::RegTensor<half> outputHalfA;
            MicroAPI::RegTensor<half> outputEvenB;
            MicroAPI::RegTensor<half> outputOddB;
            MicroAPI::RegTensor<half> outputHalfB;
            MicroAPI::RegTensor<half> outputEvenC;
            MicroAPI::RegTensor<half> outputOddC;
            MicroAPI::RegTensor<half> outputHalfC;
            MicroAPI::RegTensor<half> outputEvenD;
            MicroAPI::RegTensor<half> outputOddD;
            MicroAPI::RegTensor<half> outputHalfD;
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenA, inputEvenA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddA, inputOddA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenB, inputEvenB, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddB, inputOddB, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenC, inputEvenC, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddC, inputOddC, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenD, inputEvenD, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddD, inputOddD, floatAll);
            MicroAPI::Add(outputHalfA, outputEvenA, outputOddA, halfAll);
            MicroAPI::Add(outputHalfB, outputEvenB, outputOddB, halfAll);
            MicroAPI::Add(outputHalfC, outputEvenC, outputOddC, halfAll);
            MicroAPI::Add(outputHalfD, outputEvenD, outputOddD, halfAll);
            MicroAPI::DataCopy(outputA + chunk * kHalfElementsPerReg, outputHalfA, halfAll);
            MicroAPI::DataCopy(outputB + chunk * kHalfElementsPerReg, outputHalfB, halfAll);
            MicroAPI::DataCopy(outputC + chunk * kHalfElementsPerReg, outputHalfC, halfAll);
            MicroAPI::DataCopy(outputD + chunk * kHalfElementsPerReg, outputHalfD, halfAll);
        }
    }
}

__aicore__ inline void AddRmsNormFourRows(
    __ubuf__ half *outputA, __ubuf__ half *outputB,
    __ubuf__ half *outputC, __ubuf__ half *outputD,
    __ubuf__ half *inputA, __ubuf__ half *inputB,
    __ubuf__ half *inputC, __ubuf__ half *inputD,
    __ubuf__ half *residualA, __ubuf__ half *residualB,
    __ubuf__ half *residualC, __ubuf__ half *residualD,
    __ubuf__ half *weight, __ubuf__ float *rstdA,
    __ubuf__ float *rstdB, __ubuf__ float *rstdC,
    __ubuf__ float *rstdD, uint32_t hidden, float invHidden)
{
    // Add is folded into the FP32 square-reduction pass. The rounded FP16
    // sums are retained in inputA..D for both normalization and residual_out.
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> sumEvenA;
        MicroAPI::RegTensor<float> sumOddA;
        MicroAPI::RegTensor<float> sumEvenB;
        MicroAPI::RegTensor<float> sumOddB;
        MicroAPI::RegTensor<float> sumEvenC;
        MicroAPI::RegTensor<float> sumOddC;
        MicroAPI::RegTensor<float> sumEvenD;
        MicroAPI::RegTensor<float> sumOddD;
        MicroAPI::Duplicate(sumEvenA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddA, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenB, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddB, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenC, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddC, 0.0f, floatAll);
        MicroAPI::Duplicate(sumEvenD, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOddD, 0.0f, floatAll);

        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            const uint32_t offset = chunk * kHalfElementsPerReg;
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<half> inputHalfC;
            MicroAPI::RegTensor<half> inputHalfD;
            MicroAPI::RegTensor<half> residualHalfA;
            MicroAPI::RegTensor<half> residualHalfB;
            MicroAPI::RegTensor<half> residualHalfC;
            MicroAPI::RegTensor<half> residualHalfD;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::RegTensor<float> inputEvenC;
            MicroAPI::RegTensor<float> inputOddC;
            MicroAPI::RegTensor<float> inputEvenD;
            MicroAPI::RegTensor<float> inputOddD;
            MicroAPI::DataCopy(inputHalfA, inputA + offset);
            MicroAPI::DataCopy(inputHalfB, inputB + offset);
            MicroAPI::DataCopy(inputHalfC, inputC + offset);
            MicroAPI::DataCopy(inputHalfD, inputD + offset);
            MicroAPI::DataCopy(residualHalfA, residualA + offset);
            MicroAPI::DataCopy(residualHalfB, residualB + offset);
            MicroAPI::DataCopy(residualHalfC, residualC + offset);
            MicroAPI::DataCopy(residualHalfD, residualD + offset);
            MicroAPI::Add(inputHalfA, inputHalfA, residualHalfA, halfAll);
            MicroAPI::Add(inputHalfB, inputHalfB, residualHalfB, halfAll);
            MicroAPI::Add(inputHalfC, inputHalfC, residualHalfC, halfAll);
            MicroAPI::Add(inputHalfD, inputHalfD, residualHalfD, halfAll);
            MicroAPI::DataCopy(inputA + offset, inputHalfA, halfAll);
            MicroAPI::DataCopy(inputB + offset, inputHalfB, halfAll);
            MicroAPI::DataCopy(inputC + offset, inputHalfC, halfAll);
            MicroAPI::DataCopy(inputD + offset, inputHalfD, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenD, inputHalfD, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddD, inputHalfD, halfAll);
            MicroAPI::MulAddDst(sumEvenA, inputEvenA, inputEvenA, floatAll);
            MicroAPI::MulAddDst(sumEvenB, inputEvenB, inputEvenB, floatAll);
            MicroAPI::MulAddDst(sumEvenC, inputEvenC, inputEvenC, floatAll);
            MicroAPI::MulAddDst(sumEvenD, inputEvenD, inputEvenD, floatAll);
            MicroAPI::MulAddDst(sumOddA, inputOddA, inputOddA, floatAll);
            MicroAPI::MulAddDst(sumOddB, inputOddB, inputOddB, floatAll);
            MicroAPI::MulAddDst(sumOddC, inputOddC, inputOddC, floatAll);
            MicroAPI::MulAddDst(sumOddD, inputOddD, inputOddD, floatAll);
        }
        FinishRstd(sumEvenA, sumOddA, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenB, sumOddB, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenC, sumOddC, invHidden, floatAll, floatOne);
        FinishRstd(sumEvenD, sumOddD, invHidden, floatAll, floatOne);
        MicroAPI::DataCopy(rstdA, sumEvenA, floatAll);
        MicroAPI::DataCopy(rstdB, sumEvenB, floatAll);
        MicroAPI::DataCopy(rstdC, sumEvenC, floatAll);
        MicroAPI::DataCopy(rstdD, sumEvenD, floatAll);
    }
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunkCount =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        MicroAPI::RegTensor<float> rstdBroadcastA;
        MicroAPI::RegTensor<float> rstdBroadcastB;
        MicroAPI::RegTensor<float> rstdBroadcastC;
        MicroAPI::RegTensor<float> rstdBroadcastD;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastA, rstdA);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastB, rstdB);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastC, rstdC);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(rstdBroadcastD, rstdD);
        for (uint16_t chunk = 0; chunk < chunkCount; ++chunk) {
            const uint32_t offset = chunk * kHalfElementsPerReg;
            MicroAPI::RegTensor<half> inputHalfA;
            MicroAPI::RegTensor<half> inputHalfB;
            MicroAPI::RegTensor<half> inputHalfC;
            MicroAPI::RegTensor<half> inputHalfD;
            MicroAPI::RegTensor<half> weightHalf;
            MicroAPI::RegTensor<float> gammaEven;
            MicroAPI::RegTensor<float> gammaOdd;
            MicroAPI::RegTensor<float> inputEvenA;
            MicroAPI::RegTensor<float> inputOddA;
            MicroAPI::RegTensor<float> inputEvenB;
            MicroAPI::RegTensor<float> inputOddB;
            MicroAPI::RegTensor<float> inputEvenC;
            MicroAPI::RegTensor<float> inputOddC;
            MicroAPI::RegTensor<float> inputEvenD;
            MicroAPI::RegTensor<float> inputOddD;
            MicroAPI::DataCopy(inputHalfA, inputA + offset);
            MicroAPI::DataCopy(inputHalfB, inputB + offset);
            MicroAPI::DataCopy(inputHalfC, inputC + offset);
            MicroAPI::DataCopy(inputHalfD, inputD + offset);
            MicroAPI::DataCopy(weightHalf, weight + offset);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(gammaEven, weightHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(gammaOdd, weightHalf, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatEven>(inputEvenD, inputHalfD, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddA, inputHalfA, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddB, inputHalfB, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddC, inputHalfC, halfAll);
            MicroAPI::Cast<float, half, kCastHalfToFloatOdd>(inputOddD, inputHalfD, halfAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, rstdBroadcastA, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, rstdBroadcastB, floatAll);
            MicroAPI::Mul(inputEvenC, inputEvenC, rstdBroadcastC, floatAll);
            MicroAPI::Mul(inputOddC, inputOddC, rstdBroadcastC, floatAll);
            MicroAPI::Mul(inputEvenD, inputEvenD, rstdBroadcastD, floatAll);
            MicroAPI::Mul(inputOddD, inputOddD, rstdBroadcastD, floatAll);
            MicroAPI::Mul(inputEvenA, inputEvenA, gammaEven, floatAll);
            MicroAPI::Mul(inputOddA, inputOddA, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenB, inputEvenB, gammaEven, floatAll);
            MicroAPI::Mul(inputOddB, inputOddB, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenC, inputEvenC, gammaEven, floatAll);
            MicroAPI::Mul(inputOddC, inputOddC, gammaOdd, floatAll);
            MicroAPI::Mul(inputEvenD, inputEvenD, gammaEven, floatAll);
            MicroAPI::Mul(inputOddD, inputOddD, gammaOdd, floatAll);
            MicroAPI::RegTensor<half> outputEvenA;
            MicroAPI::RegTensor<half> outputOddA;
            MicroAPI::RegTensor<half> outputHalfA;
            MicroAPI::RegTensor<half> outputEvenB;
            MicroAPI::RegTensor<half> outputOddB;
            MicroAPI::RegTensor<half> outputHalfB;
            MicroAPI::RegTensor<half> outputEvenC;
            MicroAPI::RegTensor<half> outputOddC;
            MicroAPI::RegTensor<half> outputHalfC;
            MicroAPI::RegTensor<half> outputEvenD;
            MicroAPI::RegTensor<half> outputOddD;
            MicroAPI::RegTensor<half> outputHalfD;
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenA, inputEvenA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddA, inputOddA, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenB, inputEvenB, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddB, inputOddB, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenC, inputEvenC, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddC, inputOddC, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfEven>(outputEvenD, inputEvenD, floatAll);
            MicroAPI::Cast<half, float, kCastFloatToHalfOdd>(outputOddD, inputOddD, floatAll);
            MicroAPI::Add(outputHalfA, outputEvenA, outputOddA, halfAll);
            MicroAPI::Add(outputHalfB, outputEvenB, outputOddB, halfAll);
            MicroAPI::Add(outputHalfC, outputEvenC, outputOddC, halfAll);
            MicroAPI::Add(outputHalfD, outputEvenD, outputOddD, halfAll);
            MicroAPI::DataCopy(outputA + offset, outputHalfA, halfAll);
            MicroAPI::DataCopy(outputB + offset, outputHalfB, halfAll);
            MicroAPI::DataCopy(outputC + offset, outputHalfC, halfAll);
            MicroAPI::DataCopy(outputD + offset, outputHalfD, halfAll);
        }
    }
}

#define RMS_DECL(S) MicroAPI::RegTensor<half> s##S;
#define RMS_ZERO(S) MicroAPI::Duplicate(s##S, static_cast<half>(0.0f), ha);
#define RMS_ACC(S, P) \
    MicroAPI::RegTensor<half> h##S; \
    MicroAPI::DataCopy(h##S, P + c * kHalfElementsPerReg); \
    MicroAPI::MulAddDst(s##S, h##S, h##S, ha);
#define RMS_DONE(S, O) \
    MicroAPI::ReduceSum(s##S, s##S, ha); \
    MicroAPI::Muls(s##S, s##S, static_cast<half>(inv), h1); \
    MicroAPI::Adds(s##S, s##S, static_cast<half>(kEpsilon), h1); \
    MicroAPI::RegTensor<half> variance##S; \
    MicroAPI::Duplicate(variance##S, s##S, ha); \
    MicroAPI::Rsqrt(s##S, s##S, h1); \
    MicroAPI::RegTensor<half> correction##S; \
    MicroAPI::Mul(correction##S, variance##S, s##S, h1); \
    MicroAPI::Mul(correction##S, correction##S, s##S, h1); \
    MicroAPI::Muls(correction##S, correction##S, static_cast<half>(-0.5f), h1); \
    MicroAPI::Adds(correction##S, correction##S, static_cast<half>(1.5f), h1); \
    MicroAPI::Mul(s##S, s##S, correction##S, h1); \
    MicroAPI::DataCopy(rs + O, s##S, h1);
#define RMS_BRC(S, O) MicroAPI::RegTensor<half> r##S; MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(r##S, rs + O);
#define RMS_APPLY(S, IP, OP) \
    MicroAPI::RegTensor<half> ah##S; \
    MicroAPI::DataCopy(ah##S, IP + c * kHalfElementsPerReg); \
    MicroAPI::Mul(ah##S, ah##S, r##S, ha); MicroAPI::MulAddDst(ah##S, ah##S, wh, ha); \
    MicroAPI::DataCopy(OP + c * kHalfElementsPerReg, ah##S, ha);
#define ADD_RMS_ACC(S, IP, RP) \
    MicroAPI::RegTensor<half> h##S; \
    MicroAPI::RegTensor<half> rh##S; \
    MicroAPI::DataCopy(h##S, IP + c * kHalfElementsPerReg); \
    MicroAPI::DataCopy(rh##S, RP + c * kHalfElementsPerReg); \
    MicroAPI::Add(h##S, h##S, rh##S, ha); \
    MicroAPI::DataCopy(IP + c * kHalfElementsPerReg, h##S, ha); \
    MicroAPI::MulAddDst(s##S, h##S, h##S, ha);

__aicore__ inline void RmsNormEightRows(__ubuf__ half *out, __ubuf__ half *in,
    __ubuf__ half *w, __ubuf__ half *rs, uint32_t hidden, float inv)
{
    __ubuf__ half *a = in; __ubuf__ half *b = a + hidden; __ubuf__ half *c0 = b + hidden; __ubuf__ half *d = c0 + hidden;
    __ubuf__ half *e0 = d + hidden; __ubuf__ half *f = e0 + hidden; __ubuf__ half *g = f + hidden; __ubuf__ half *h0 = g + hidden;
    __ubuf__ half *oa = out; __ubuf__ half *ob = oa + hidden; __ubuf__ half *oc = ob + hidden; __ubuf__ half *od = oc + hidden;
    __ubuf__ half *oe = od + hidden; __ubuf__ half *of = oe + hidden; __ubuf__ half *og = of + hidden; __ubuf__ half *oh = og + hidden;
    __VEC_SCOPE__ {
        MicroAPI::MaskReg ha = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg h1 = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunks = static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        RMS_DECL(A) RMS_DECL(B) RMS_DECL(C) RMS_DECL(D) RMS_DECL(E) RMS_DECL(F) RMS_DECL(G) RMS_DECL(H)
        RMS_ZERO(A) RMS_ZERO(B) RMS_ZERO(C) RMS_ZERO(D) RMS_ZERO(E) RMS_ZERO(F) RMS_ZERO(G) RMS_ZERO(H)
        for (uint16_t c = 0; c < chunks; ++c) {
            RMS_ACC(A, a) RMS_ACC(B, b) RMS_ACC(C, c0) RMS_ACC(D, d)
            RMS_ACC(E, e0) RMS_ACC(F, f) RMS_ACC(G, g) RMS_ACC(H, h0)
        }
        RMS_DONE(A, 0) RMS_DONE(B, 16) RMS_DONE(C, 32) RMS_DONE(D, 48)
        RMS_DONE(E, 64) RMS_DONE(F, 80) RMS_DONE(G, 96) RMS_DONE(H, 112)
    }
    __VEC_SCOPE__ {
        MicroAPI::MaskReg ha = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunks = static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        RMS_BRC(A, 0) RMS_BRC(B, 16) RMS_BRC(C, 32) RMS_BRC(D, 48)
        RMS_BRC(E, 64) RMS_BRC(F, 80) RMS_BRC(G, 96) RMS_BRC(H, 112)
        for (uint16_t c = 0; c < chunks; ++c) {
            MicroAPI::RegTensor<half> wh;
            MicroAPI::DataCopy(wh, w + c * kHalfElementsPerReg);
            RMS_APPLY(A, a, oa) RMS_APPLY(B, b, ob) RMS_APPLY(C, c0, oc) RMS_APPLY(D, d, od)
            RMS_APPLY(E, e0, oe) RMS_APPLY(F, f, of) RMS_APPLY(G, g, og) RMS_APPLY(H, h0, oh)
        }
    }
}

__aicore__ inline void AddRmsNormFourRowsFp16(
    __ubuf__ half *out, __ubuf__ half *in, __ubuf__ half *residual,
    __ubuf__ half *w, __ubuf__ half *rs, __gm__ half *residualOut,
    uint16_t groupBlocks, event_t event,
    uint32_t hidden, float inv)
{
    __ubuf__ half *a = in;
    __ubuf__ half *b = a + hidden;
    __ubuf__ half *c0 = b + hidden;
    __ubuf__ half *d = c0 + hidden;
    __ubuf__ half *ra = residual;
    __ubuf__ half *rb = ra + hidden;
    __ubuf__ half *rc = rb + hidden;
    __ubuf__ half *rd = rc + hidden;
    __ubuf__ half *oa = out;
    __ubuf__ half *ob = oa + hidden;
    __ubuf__ half *oc = ob + hidden;
    __ubuf__ half *od = oc + hidden;
    __VEC_SCOPE__ {
        MicroAPI::MaskReg ha =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg h1 =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunks =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        RMS_DECL(A) RMS_DECL(B) RMS_DECL(C) RMS_DECL(D)
        RMS_ZERO(A) RMS_ZERO(B) RMS_ZERO(C) RMS_ZERO(D)
        for (uint16_t c = 0; c < chunks; ++c) {
            ADD_RMS_ACC(A, a, ra) ADD_RMS_ACC(B, b, rb)
            ADD_RMS_ACC(C, c0, rc) ADD_RMS_ACC(D, d, rd)
        }
        RMS_DONE(A, 0) RMS_DONE(B, 16) RMS_DONE(C, 32) RMS_DONE(D, 48)
    }
    set_flag(PIPE_V, PIPE_MTE3, event);
    wait_flag(PIPE_V, PIPE_MTE3, event);
    copy_ubuf_to_gm(residualOut, in, 0, 1, groupBlocks, 0, 0);
    __VEC_SCOPE__ {
        MicroAPI::MaskReg ha =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        const uint16_t chunks =
            static_cast<uint16_t>(hidden / kHalfElementsPerReg);
        RMS_BRC(A, 0) RMS_BRC(B, 16) RMS_BRC(C, 32) RMS_BRC(D, 48)
        for (uint16_t c = 0; c < chunks; ++c) {
            MicroAPI::RegTensor<half> wh;
            MicroAPI::DataCopy(wh, w + c * kHalfElementsPerReg);
            RMS_APPLY(A, a, oa) RMS_APPLY(B, b, ob)
            RMS_APPLY(C, c0, oc) RMS_APPLY(D, d, od)
        }
    }
}
#undef ADD_RMS_ACC
#undef RMS_APPLY
#undef RMS_BRC
#undef RMS_DONE
#undef RMS_ACC
#undef RMS_ZERO
#undef RMS_DECL

__aicore__ inline void AddRmsNormSmallHiddenDirect(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR residualOut,
    uint32_t rows, uint32_t hidden, float invHidden)
{
    const uint32_t groupRows = hidden == 128U ? 64U : kSmallHiddenRowsPerGroup;
    constexpr uint32_t slots = kGroupBufferCount;

    // Input, residual, sum, and normalized-output slots are independent so
    // MTE2 prefetch cannot overwrite residual_out while MTE3 writes it.
    __ubuf__ half *inputBase =
        reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *residualBase = inputBase + slots * groupRows * hidden;
    __ubuf__ half *sumBase = residualBase + slots * groupRows * hidden;
    __ubuf__ half *outputBase = sumBase + slots * groupRows * hidden;
    __ubuf__ half *weightUb = outputBase + slots * groupRows * hidden;
    __ubuf__ half *rstdHalfBase = weightUb + hidden;
    __ubuf__ float *rstdFloatBase =
        reinterpret_cast<__ubuf__ float *>(rstdHalfBase + slots * 128U);
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *residualGm = reinterpret_cast<__gm__ half *>(residual);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    __gm__ half *residualOutGm =
        reinterpret_cast<__gm__ half *>(residualOut);

    const uint16_t weightBlocks = static_cast<uint16_t>(hidden / 16U);
    const uint32_t groupCount = (rows + groupRows - 1U) / groupRows;
    copy_gm_to_ubuf(weightUb, weightGm, 0, 1, weightBlocks, 0, 0);

    uint32_t rowsInGroup = rows < groupRows ? rows : groupRows;
    copy_gm_to_ubuf(inputBase, xGm, 0, 1,
        static_cast<uint16_t>(rowsInGroup * hidden / 16U), 0, 0);
    copy_gm_to_ubuf(residualBase, residualGm, 0, 1,
        static_cast<uint16_t>(rowsInGroup * hidden / 16U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t group = 0; group < groupCount; ++group) {
        const uint32_t slot = group & 1U;
        const uint32_t nextGroup = group + 1U;
        if (nextGroup < groupCount) {
            const uint32_t nextSlot = nextGroup & 1U;
            if (group > 0U) {
                wait_flag(PIPE_V, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            const uint32_t nextFirstRow = nextGroup * groupRows;
            const uint32_t nextRows = rows - nextFirstRow < groupRows ?
                rows - nextFirstRow : groupRows;
            copy_gm_to_ubuf(inputBase + nextSlot * groupRows * hidden,
                xGm + static_cast<uint64_t>(nextFirstRow) * hidden,
                0, 1, static_cast<uint16_t>(nextRows * hidden / 16U), 0, 0);
            copy_gm_to_ubuf(residualBase + nextSlot * groupRows * hidden,
                residualGm + static_cast<uint64_t>(nextFirstRow) * hidden,
                0, 1, static_cast<uint16_t>(nextRows * hidden / 16U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        if (group >= slots) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }

        const uint32_t firstRow = group * groupRows;
        rowsInGroup = rows - firstRow < groupRows ?
            rows - firstRow : groupRows;
        const uint32_t localOffset = slot * groupRows * hidden;
        AddFp16(sumBase + localOffset, inputBase + localOffset,
            residualBase + localOffset, rowsInGroup * hidden);
        uint32_t row = 0;
        for (; row + 7U < rowsInGroup; row += 8U) {
            const uint32_t offset = localOffset + row * hidden;
            RmsNormEightRows(outputBase + offset, sumBase + offset,
                weightUb, rstdHalfBase + slot * 128U, hidden, invHidden);
        }
        for (; row + 3U < rowsInGroup; row += 4U) {
            const uint32_t offset = localOffset + row * hidden;
            __ubuf__ float *rstd = rstdFloatBase + slot * 256U;
            RmsNormFourRows(
                outputBase + offset, outputBase + offset + hidden,
                outputBase + offset + hidden * 2U,
                outputBase + offset + hidden * 3U,
                sumBase + offset, sumBase + offset + hidden,
                sumBase + offset + hidden * 2U,
                sumBase + offset + hidden * 3U,
                weightUb, rstd, rstd + 64, rstd + 128, rstd + 192,
                hidden, invHidden);
        }

        const bool slotWillBeReused = group + slots < groupCount;
        if (slotWillBeReused) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        copy_ubuf_to_gm(yGm + static_cast<uint64_t>(firstRow) * hidden,
            outputBase + localOffset, 0, 1,
            static_cast<uint16_t>(rowsInGroup * hidden / 16U), 0, 0);
        copy_ubuf_to_gm(
            residualOutGm + static_cast<uint64_t>(firstRow) * hidden,
            sumBase + localOffset, 0, 1,
            static_cast<uint16_t>(rowsInGroup * hidden / 16U), 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

__aicore__ inline void AddRmsNormLargeHiddenDirect(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR residualOut,
    float invHidden)
{
    constexpr uint32_t rows = 64;
    constexpr uint32_t hidden = 2560;
    constexpr uint32_t groupRows = 4;
    constexpr uint32_t slots = 2;

    // input becomes residual_out, while residual becomes y. Two slots keep
    // the complete working set inside the Kirin9030 primary UB region.
    __ubuf__ half *inputBase =
        reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *residualBase = inputBase + slots * groupRows * hidden;
    __ubuf__ half *weightUb = residualBase + slots * groupRows * hidden;
    __ubuf__ half *rstdBase = weightUb + hidden;
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *residualGm = reinterpret_cast<__gm__ half *>(residual);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    __gm__ half *residualOutGm =
        reinterpret_cast<__gm__ half *>(residualOut);
    const uint16_t weightBlocks = static_cast<uint16_t>(hidden / 16U);
    const uint16_t groupBlocks =
        static_cast<uint16_t>(groupRows * hidden / 16U);
    const uint32_t groupCount = rows / groupRows;
    copy_gm_to_ubuf(weightUb, weightGm, 0, 1, weightBlocks, 0, 0);
    copy_gm_to_ubuf(inputBase, xGm, 0, 1, groupBlocks, 0, 0);
    copy_gm_to_ubuf(residualBase, residualGm, 0, 1, groupBlocks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t group = 0; group < groupCount; ++group) {
        const uint32_t slot = group & 1U;
        const uint32_t nextGroup = group + 1U;
        if (nextGroup < groupCount) {
            const uint32_t nextSlot = nextGroup & 1U;
            if (nextGroup >= slots) {
                wait_flag(PIPE_MTE3, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            copy_gm_to_ubuf(inputBase + nextSlot * groupRows * hidden,
                xGm + static_cast<uint64_t>(nextGroup) * groupRows * hidden,
                0, 1, groupBlocks, 0, 0);
            copy_gm_to_ubuf(residualBase + nextSlot * groupRows * hidden,
                residualGm + static_cast<uint64_t>(nextGroup) * groupRows * hidden,
                0, 1, groupBlocks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        const uint32_t localOffset = slot * groupRows * hidden;
        __ubuf__ half *rstd = rstdBase + slot * 64U;
        AddRmsNormFourRowsFp16(
            residualBase + localOffset, inputBase + localOffset,
            residualBase + localOffset, weightUb, rstd,
            residualOutGm + static_cast<uint64_t>(group) * groupRows * hidden,
            groupBlocks, static_cast<event_t>(slot),
            hidden, invHidden);

        const bool slotWillBeReused = group + slots < groupCount;
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        copy_ubuf_to_gm(
            yGm + static_cast<uint64_t>(group) * groupRows * hidden,
            residualBase + localOffset, 0, 1, groupBlocks, 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

}  // namespace

class AddRMSNormKernel {
public:
    __aicore__ inline AddRMSNormKernel() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
        GM_ADDR y, GM_ADDR residualOut,
        uint32_t rows, uint32_t hidden, float invHidden)
    {
        rows_ = rows;
        hidden_ = hidden;
        invHidden_ = invHidden;
        rowsPerGroup_ = hidden_ <= 256U && rows_ >= 256U ?
            kSmallHiddenRowsPerGroup : kDefaultRowsPerGroup;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
        residualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(residual));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
        residualOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(residualOut));

        const uint32_t rowBytes = hidden_ * sizeof(half);
        pipe_.InitBuffer(xBuf_, rowBytes * rowsPerGroup_ * kGroupBufferCount);
        pipe_.InitBuffer(
            residualBuf_, rowBytes * rowsPerGroup_ * kGroupBufferCount);
        pipe_.InitBuffer(sumBuf_, rowBytes * rowsPerGroup_ * kGroupBufferCount);
        pipe_.InitBuffer(yBuf_, rowBytes * rowsPerGroup_ * kGroupBufferCount);
        pipe_.InitBuffer(weightBuf_, rowBytes);
        // Space for both FP32 fallback and FP16 eight-row rstd staging.
        pipe_.InitBuffer(rstdBuf_, 2 * 8 * 64 * sizeof(float));
    }

    __aicore__ inline void ProcessFallback()
    {
        LocalTensor<half> weightTensor = weightBuf_.Get<half>();
        DataCopy(weightTensor, weightGm_, hidden_);

        LocalTensor<half> xTensor = xBuf_.Get<half>();
        LocalTensor<half> residualTensor = residualBuf_.Get<half>();
        LocalTensor<half> sumTensor = sumBuf_.Get<half>();
        LocalTensor<half> yTensor = yBuf_.Get<half>();
        LocalTensor<float> rstdTensor = rstdBuf_.Get<float>();
        __ubuf__ half *xBase = reinterpret_cast<__ubuf__ half *>(xTensor.GetPhyAddr());
        __ubuf__ half *sumBase = reinterpret_cast<__ubuf__ half *>(sumTensor.GetPhyAddr());
        __ubuf__ half *yBase = reinterpret_cast<__ubuf__ half *>(yTensor.GetPhyAddr());
        __ubuf__ half *weight = reinterpret_cast<__ubuf__ half *>(weightTensor.GetPhyAddr());
        __ubuf__ float *rstdBase = reinterpret_cast<__ubuf__ float *>(rstdTensor.GetPhyAddr());
        __ubuf__ half *rstdHalfBase = reinterpret_cast<__ubuf__ half *>(rstdTensor.GetPhyAddr());

        const uint32_t groupCount =
            (rows_ + rowsPerGroup_ - 1) / rowsPerGroup_;
        CopyGroupIn(0, 0, xTensor, residualTensor);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

        for (uint32_t group = 0; group < groupCount; ++group) {
            const uint32_t slot = group & 1U;
            const uint32_t nextGroup = group + 1;
            if (nextGroup < groupCount) {
                const uint32_t nextSlot = nextGroup & 1U;
                if (group > 0) {
                    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(nextSlot));
                }
                CopyGroupIn(nextGroup, nextSlot, xTensor, residualTensor);
                set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(nextSlot));
            }

            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
            if (group >= kGroupBufferCount) {
                wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
            }

            const uint32_t localRow = slot * rowsPerGroup_ * hidden_;
            const uint32_t firstRow = group * rowsPerGroup_;
            const uint32_t rowsInGroup =
                rows_ - firstRow < rowsPerGroup_ ?
                rows_ - firstRow : rowsPerGroup_;
            __ubuf__ half *residualBase =
                reinterpret_cast<__ubuf__ half *>(residualTensor.GetPhyAddr());
            AddFp16(sumBase + localRow, xBase + localRow,
                residualBase + localRow, rowsInGroup * hidden_);
            uint32_t row = 0;
            for (; rowsPerGroup_ >= 8U && row + 7U < rowsInGroup; row += 8U) {
                const uint32_t offset = localRow + row * hidden_;
                RmsNormEightRows(
                    yBase + offset, sumBase + offset, weight,
                    rstdHalfBase + slot * 128, hidden_, invHidden_);
            }
            for (; row + 3U < rowsInGroup; row += 4U) {
                const uint32_t offset = localRow + row * hidden_;
                __ubuf__ float *rstd = rstdBase + slot * 512;
                RmsNormFourRows(
                    yBase + offset, yBase + offset + hidden_,
                    yBase + offset + hidden_ * 2U,
                    yBase + offset + hidden_ * 3U,
                    sumBase + offset, sumBase + offset + hidden_,
                    sumBase + offset + hidden_ * 2U,
                    sumBase + offset + hidden_ * 3U,
                    weight, rstd, rstd + 64, rstd + 128, rstd + 192,
                    hidden_, invHidden_);
            }
            if (row + 1U < rowsInGroup) {
                const uint32_t offset = localRow + row * hidden_;
                __ubuf__ float *rstd = rstdBase + slot * 512;
                RmsNormTwoRows(
                    yBase + offset, yBase + offset + hidden_,
                    sumBase + offset, sumBase + offset + hidden_,
                    weight, rstd, rstd + 32, hidden_, invHidden_);
                row += 2U;
            }
            if (row < rowsInGroup) {
                const uint32_t offset = localRow + row * hidden_;
                RmsNormOneRow(
                    yBase + offset, sumBase + offset, weight,
                    rstdBase + slot * 512, hidden_, invHidden_);
            }
            const bool slotWillBeReused =
                group + kGroupBufferCount < groupCount;
            if (slotWillBeReused) {
                set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
            }
            set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
            CopyGroupOut(group, slot, sumTensor, yTensor);
            if (slotWillBeReused) {
                set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(slot));
            }
        }
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }

private:
    __aicore__ inline void CopyGroupIn(
        uint32_t group, uint32_t slot, LocalTensor<half> &xTensor,
        LocalTensor<half> &residualTensor)
    {
        const uint32_t firstRow = group * rowsPerGroup_;
        const uint32_t localRow = slot * rowsPerGroup_ * hidden_;
        const uint32_t rowsInGroup =
            rows_ - firstRow < rowsPerGroup_ ?
            rows_ - firstRow : rowsPerGroup_;
        DataCopy(xTensor[localRow],
            xGm_[static_cast<uint64_t>(firstRow) * hidden_],
            rowsInGroup * hidden_);
        DataCopy(residualTensor[localRow],
            residualGm_[static_cast<uint64_t>(firstRow) * hidden_],
            rowsInGroup * hidden_);
    }

    __aicore__ inline void CopyGroupOut(
        uint32_t group, uint32_t slot, LocalTensor<half> &sumTensor,
        LocalTensor<half> &yTensor)
    {
        const uint32_t firstRow = group * rowsPerGroup_;
        const uint32_t localRow = slot * rowsPerGroup_ * hidden_;
        const uint32_t rowsInGroup =
            rows_ - firstRow < rowsPerGroup_ ?
            rows_ - firstRow : rowsPerGroup_;
        DataCopy(yGm_[static_cast<uint64_t>(firstRow) * hidden_],
            yTensor[localRow], rowsInGroup * hidden_);
        DataCopy(residualOutGm_[static_cast<uint64_t>(firstRow) * hidden_],
            sumTensor[localRow], rowsInGroup * hidden_);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> residualBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> weightBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> residualGm_;
    GlobalTensor<half> weightGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> residualOutGm_;
    uint32_t rows_ = 0;
    uint32_t hidden_ = 0;
    uint32_t rowsPerGroup_ = kDefaultRowsPerGroup;
    float invHidden_ = 0.0f;
};

#ifndef QWEN35_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void add_rms_norm(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR residualOut, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(2)) {
        if (tilingData.rows == 1) {
            AddRmsNormOneRowDirect(x, residual, weight, y, residualOut,
                tilingData.hidden, tilingData.invHidden);
            return;
        }
        const bool useSmallHiddenRawUb =
            tilingData.hidden == 256U || tilingData.rows < 256U;
        if (useSmallHiddenRawUb && tilingData.hidden <= 256U &&
            tilingData.rows >= 4U && (tilingData.rows & 3U) == 0U) {
            AddRmsNormSmallHiddenDirect(x, residual, weight, y, residualOut,
                tilingData.rows, tilingData.hidden, tilingData.invHidden);
            return;
        }
        if (tilingData.hidden == 2560U && tilingData.rows == 64U) {
            AddRmsNormLargeHiddenDirect(x, residual, weight, y, residualOut,
                tilingData.invHidden);
            return;
        }
        AddRMSNormKernel kernel;
        kernel.Init(x, residual, weight, y, residualOut,
            tilingData.rows, tilingData.hidden, tilingData.invHidden);
        kernel.ProcessFallback();
    }
}
#endif
