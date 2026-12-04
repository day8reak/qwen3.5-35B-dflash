#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr float kEpsilon = 1.0e-6f;
constexpr uint32_t kHalfElementsPerReg = 128U;

constexpr MicroAPI::CastTrait kHalfToFloatEven = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kHalfToFloatOdd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kFloatToHalfEven = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr MicroAPI::CastTrait kFloatToHalfOdd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

__aicore__ inline void ComputeOneRow(
    __ubuf__ half *output, __ubuf__ half *input,
    __ubuf__ half *weight, uint32_t hidden, float invHidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg halfAll =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatAll =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg floatOne =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        const uint16_t chunks = static_cast<uint16_t>(
            hidden / kHalfElementsPerReg);

        MicroAPI::RegTensor<float> sumEven;
        MicroAPI::RegTensor<float> sumOdd;
        MicroAPI::Duplicate(sumEven, 0.0f, floatAll);
        MicroAPI::Duplicate(sumOdd, 0.0f, floatAll);
        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            MicroAPI::RegTensor<half> inputHalf;
            MicroAPI::RegTensor<float> inputEven;
            MicroAPI::RegTensor<float> inputOdd;
            MicroAPI::DataCopy(
                inputHalf, input + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kHalfToFloatEven>(
                inputEven, inputHalf, halfAll);
            MicroAPI::Cast<float, half, kHalfToFloatOdd>(
                inputOdd, inputHalf, halfAll);
            MicroAPI::MulAddDst(sumEven, inputEven, inputEven, floatAll);
            MicroAPI::MulAddDst(sumOdd, inputOdd, inputOdd, floatAll);
        }
        MicroAPI::Add(sumEven, sumEven, sumOdd, floatAll);
        MicroAPI::ReduceSum(sumEven, sumEven, floatAll);
        MicroAPI::Muls(sumEven, sumEven, invHidden, floatOne);
        MicroAPI::Adds(sumEven, sumEven, kEpsilon, floatOne);

        // One Newton correction makes the hardware reciprocal square root
        // accurate enough to reproduce the FP16 rounding boundary.
        MicroAPI::RegTensor<float> variance;
        MicroAPI::RegTensor<float> correction;
        MicroAPI::Duplicate(variance, sumEven, floatAll);
        MicroAPI::Rsqrt(sumEven, sumEven, floatOne);
        MicroAPI::Mul(correction, variance, sumEven, floatOne);
        MicroAPI::Mul(correction, correction, sumEven, floatOne);
        MicroAPI::Muls(correction, correction, -0.5f, floatOne);
        MicroAPI::Adds(correction, correction, 1.5f, floatOne);
        MicroAPI::Mul(sumEven, sumEven, correction, floatOne);
        MicroAPI::RegTensor<float> rstd;
        MicroAPI::Duplicate(rstd, sumEven, floatAll);

        for (uint16_t chunk = 0; chunk < chunks; ++chunk) {
            MicroAPI::RegTensor<half> inputHalf;
            MicroAPI::RegTensor<half> weightHalf;
            MicroAPI::RegTensor<float> inputEven;
            MicroAPI::RegTensor<float> inputOdd;
            MicroAPI::DataCopy(
                inputHalf, input + chunk * kHalfElementsPerReg);
            MicroAPI::DataCopy(
                weightHalf, weight + chunk * kHalfElementsPerReg);
            MicroAPI::Cast<float, half, kHalfToFloatEven>(
                inputEven, inputHalf, halfAll);
            MicroAPI::Cast<float, half, kHalfToFloatOdd>(
                inputOdd, inputHalf, halfAll);
            MicroAPI::Mul(inputEven, inputEven, rstd, floatAll);
            MicroAPI::Mul(inputOdd, inputOdd, rstd, floatAll);

            // Preserve the source graph's explicit FP16 rounding between
            // normalization and the direct-gamma multiplication.
            MicroAPI::RegTensor<half> normalizedEvenHalf;
            MicroAPI::RegTensor<half> normalizedOddHalf;
            MicroAPI::RegTensor<half> normalizedHalf;
            MicroAPI::Cast<half, float, kFloatToHalfEven>(
                normalizedEvenHalf, inputEven, floatAll);
            MicroAPI::Cast<half, float, kFloatToHalfOdd>(
                normalizedOddHalf, inputOdd, floatAll);
            MicroAPI::Add(
                normalizedHalf, normalizedEvenHalf, normalizedOddHalf, halfAll);

            MicroAPI::RegTensor<float> normalizedEven;
            MicroAPI::RegTensor<float> normalizedOdd;
            MicroAPI::RegTensor<float> gammaEven;
            MicroAPI::RegTensor<float> gammaOdd;
            MicroAPI::Cast<float, half, kHalfToFloatEven>(
                normalizedEven, normalizedHalf, halfAll);
            MicroAPI::Cast<float, half, kHalfToFloatOdd>(
                normalizedOdd, normalizedHalf, halfAll);
            MicroAPI::Cast<float, half, kHalfToFloatEven>(
                gammaEven, weightHalf, halfAll);
            MicroAPI::Cast<float, half, kHalfToFloatOdd>(
                gammaOdd, weightHalf, halfAll);
            MicroAPI::Mul(normalizedEven, normalizedEven, gammaEven, floatAll);
            MicroAPI::Mul(normalizedOdd, normalizedOdd, gammaOdd, floatAll);

            MicroAPI::RegTensor<half> outputEven;
            MicroAPI::RegTensor<half> outputOdd;
            MicroAPI::RegTensor<half> outputHalf;
            MicroAPI::Cast<half, float, kFloatToHalfEven>(
                outputEven, normalizedEven, floatAll);
            MicroAPI::Cast<half, float, kFloatToHalfOdd>(
                outputOdd, normalizedOdd, floatAll);
            MicroAPI::Add(outputHalf, outputEven, outputOdd, halfAll);
            MicroAPI::DataCopy(
                output + chunk * kHalfElementsPerReg, outputHalf, halfAll);
        }
    }
}
}  // namespace

extern "C" __global__ __aicore__ void d_flash_rms_norm(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0U) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    __ubuf__ half *input = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *gamma = input + tilingData.hidden;
    __ubuf__ half *output = gamma + tilingData.hidden;
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    const uint16_t blocks = static_cast<uint16_t>(tilingData.hidden / 16U);

    copy_gm_to_ubuf(gamma, weightGm, 0, 1, blocks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    for (uint32_t row = 0; row < tilingData.rows; ++row) {
        copy_gm_to_ubuf(input,
            xGm + static_cast<uint64_t>(row) * tilingData.hidden,
            0, 1, blocks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        ComputeOneRow(
            output, input, gamma, tilingData.hidden, tilingData.invHidden);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm(
            yGm + static_cast<uint64_t>(row) * tilingData.hidden,
            output, 0, 1, blocks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }
}
