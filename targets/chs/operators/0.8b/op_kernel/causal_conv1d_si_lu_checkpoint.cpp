#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kKernel = 4;
constexpr uint32_t kChannelTile = 128;
constexpr uint32_t kFloatLanes = 64;

// Per-core UB map, in half elements. The largest S=64 path uses 37 KiB.
constexpr uint32_t kMixedUb = 0;
constexpr uint32_t kOutputUb = kMixedUb + 64U * kChannelTile;
constexpr uint32_t kWeightRawUb = kOutputUb + 64U * kChannelTile;
constexpr uint32_t kStateRawUb = kWeightRawUb + kKernel * kChannelTile;
constexpr uint32_t kWeightPlaneUb = kStateRawUb + kKernel * kChannelTile;
constexpr uint32_t kStatePlaneUb = kWeightPlaneUb + kKernel * kChannelTile;
constexpr uint32_t kWeightFloatUb =
    kStatePlaneUb + 2U * kKernel * kChannelTile;

constexpr MicroAPI::CastTrait kCastHalfToFloat = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait kCastFloatToHalf = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void DeinterleaveFour(
    __ubuf__ half *planes, __ubuf__ half *raw)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> even0;
        MicroAPI::RegTensor<half> odd0;
        MicroAPI::RegTensor<half> even1;
        MicroAPI::RegTensor<half> odd1;
        MicroAPI::RegTensor<half> plane0;
        MicroAPI::RegTensor<half> plane1;
        MicroAPI::RegTensor<half> plane2;
        MicroAPI::RegTensor<half> plane3;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_DINTLV_B16>(
            even0, odd0, raw);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_DINTLV_B16>(
            even1, odd1, raw + 2U * kChannelTile);
        MicroAPI::DeInterleave(plane0, plane2, even0, even1);
        MicroAPI::DeInterleave(plane1, plane3, odd0, odd1);
        MicroAPI::DataCopy(planes, plane0, mask);
        MicroAPI::DataCopy(planes + kChannelTile, plane1, mask);
        MicroAPI::DataCopy(planes + 2U * kChannelTile, plane2, mask);
        MicroAPI::DataCopy(planes + 3U * kChannelTile, plane3, mask);
    }
}

__aicore__ inline void InterleaveFour(
    __ubuf__ half *raw, __ubuf__ half *plane0,
    __ubuf__ half *plane1, __ubuf__ half *plane2,
    __ubuf__ half *plane3)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> p0;
        MicroAPI::RegTensor<half> p1;
        MicroAPI::RegTensor<half> p2;
        MicroAPI::RegTensor<half> p3;
        MicroAPI::RegTensor<half> even0;
        MicroAPI::RegTensor<half> even1;
        MicroAPI::RegTensor<half> odd0;
        MicroAPI::RegTensor<half> odd1;
        MicroAPI::DataCopy(p0, plane0);
        MicroAPI::DataCopy(p1, plane1);
        MicroAPI::DataCopy(p2, plane2);
        MicroAPI::DataCopy(p3, plane3);
        MicroAPI::Interleave(even0, even1, p0, p2);
        MicroAPI::Interleave(odd0, odd1, p1, p3);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_INTLV_B16>(
            raw, even0, odd0, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_INTLV_B16>(
            raw + 2U * kChannelTile, even1, odd1, mask);
    }
}

__aicore__ inline void ConvertWeightPlane(
    __ubuf__ float *weights, __ubuf__ half *plane)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> halfA;
        MicroAPI::RegTensor<half> halfB;
        MicroAPI::RegTensor<float> floatA;
        MicroAPI::RegTensor<float> floatB;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            halfA, plane);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            halfB, plane + kFloatLanes);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(floatA, halfA, mask);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(floatB, halfB, mask);
        MicroAPI::DataCopy(weights, floatA, mask);
        MicroAPI::DataCopy(weights + kFloatLanes, floatB, mask);
    }
}

__aicore__ inline void ConvertWeightFour(
    __ubuf__ float *weights, __ubuf__ half *planes)
{
    for (uint32_t plane = 0; plane < kKernel; ++plane) {
        ConvertWeightPlane(weights + plane * kChannelTile,
            planes + plane * kChannelTile);
    }
}

__aicore__ inline void AccumulateTap(
    MicroAPI::RegTensor<float> &sumA,
    MicroAPI::RegTensor<float> &sumB,
    __ubuf__ half *inputA, __ubuf__ half *inputB,
    __ubuf__ float *weightA, __ubuf__ float *weightB,
    bool initialize)
{
    MicroAPI::MaskReg mask =
        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<half> inputHalfA;
    MicroAPI::RegTensor<half> inputHalfB;
    MicroAPI::RegTensor<float> inputFloatA;
    MicroAPI::RegTensor<float> inputFloatB;
    MicroAPI::RegTensor<float> weightFloatA;
    MicroAPI::RegTensor<float> weightFloatB;
    MicroAPI::RegTensor<float> productA;
    MicroAPI::RegTensor<float> productB;
    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
        inputHalfA, inputA);
    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
        inputHalfB, inputB);
    MicroAPI::DataCopy(weightFloatA, weightA);
    MicroAPI::DataCopy(weightFloatB, weightB);
    MicroAPI::Cast<float, half, kCastHalfToFloat>(
        inputFloatA, inputHalfA, mask);
    MicroAPI::Cast<float, half, kCastHalfToFloat>(
        inputFloatB, inputHalfB, mask);
    MicroAPI::Mul(productA, inputFloatA, weightFloatA, mask);
    MicroAPI::Mul(productB, inputFloatB, weightFloatB, mask);
    if (initialize) {
        sumA = productA;
        sumB = productB;
    } else {
        MicroAPI::Add(sumA, sumA, productA, mask);
        MicroAPI::Add(sumB, sumB, productB, mask);
    }
}

__aicore__ inline void ComputeToken(
    __ubuf__ half *output, __ubuf__ half *input0,
    __ubuf__ half *input1, __ubuf__ half *input2,
    __ubuf__ half *input3, __ubuf__ float *weights)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> sumA;
        MicroAPI::RegTensor<float> sumB;
        AccumulateTap(sumA, sumB, input0, input0 + kFloatLanes,
            weights, weights + kFloatLanes, true);
        AccumulateTap(sumA, sumB, input1, input1 + kFloatLanes,
            weights + kChannelTile,
            weights + kChannelTile + kFloatLanes, false);
        AccumulateTap(sumA, sumB, input2, input2 + kFloatLanes,
            weights + 2U * kChannelTile,
            weights + 2U * kChannelTile + kFloatLanes, false);
        AccumulateTap(sumA, sumB, input3, input3 + kFloatLanes,
            weights + 3U * kChannelTile,
            weights + 3U * kChannelTile + kFloatLanes, false);

        MicroAPI::RegTensor<float> probabilityA;
        MicroAPI::RegTensor<float> probabilityB;
        MicroAPI::RegTensor<float> denominatorA;
        MicroAPI::RegTensor<float> denominatorB;
        MicroAPI::RegTensor<half> outputHalfA;
        MicroAPI::RegTensor<half> outputHalfB;
        MicroAPI::Muls(probabilityA, sumA, -1.0f, mask);
        MicroAPI::Muls(probabilityB, sumB, -1.0f, mask);
        MicroAPI::Exp(probabilityA, probabilityA, mask);
        MicroAPI::Exp(probabilityB, probabilityB, mask);
        MicroAPI::Adds(denominatorA, probabilityA, 1.0f, mask);
        MicroAPI::Adds(denominatorB, probabilityB, 1.0f, mask);
        MicroAPI::Duplicate(probabilityA, 1.0f, mask);
        MicroAPI::Duplicate(probabilityB, 1.0f, mask);
        MicroAPI::Div(probabilityA, probabilityA, denominatorA, mask);
        MicroAPI::Div(probabilityB, probabilityB, denominatorB, mask);
        MicroAPI::Mul(sumA, sumA, probabilityA, mask);
        MicroAPI::Mul(sumB, sumB, probabilityB, mask);
        MicroAPI::Cast<half, float, kCastFloatToHalf>(
            outputHalfA, sumA, mask);
        MicroAPI::Cast<half, float, kCastFloatToHalf>(
            outputHalfB, sumB, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
            output, outputHalfA, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
            output + kFloatLanes, outputHalfB, mask);
    }
}

__aicore__ inline void ComputeTwoTokensHalf(
    __ubuf__ half *output0, __ubuf__ half *output1,
    __ubuf__ half *input0, __ubuf__ half *input1,
    __ubuf__ half *input2, __ubuf__ half *input3,
    __ubuf__ half *input4, __ubuf__ half *weights,
    uint32_t laneOffset)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> inputHalf;
        MicroAPI::RegTensor<half> weightHalf;
        MicroAPI::RegTensor<float> inputFloat0;
        MicroAPI::RegTensor<float> inputFloat1;
        MicroAPI::RegTensor<float> inputFloat2;
        MicroAPI::RegTensor<float> inputFloat3;
        MicroAPI::RegTensor<float> inputFloat4;
        MicroAPI::RegTensor<float> weightFloat;
        MicroAPI::RegTensor<float> product0;
        MicroAPI::RegTensor<float> product1;
        MicroAPI::RegTensor<float> sum0;
        MicroAPI::RegTensor<float> sum1;

        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            inputHalf, input0 + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            inputFloat0, inputHalf, mask);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            inputHalf, input1 + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            inputFloat1, inputHalf, mask);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            inputHalf, input2 + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            inputFloat2, inputHalf, mask);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            inputHalf, input3 + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            inputFloat3, inputHalf, mask);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            inputHalf, input4 + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            inputFloat4, inputHalf, mask);

        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            weightHalf, weights + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            weightFloat, weightHalf, mask);
        MicroAPI::Mul(product0, inputFloat0, weightFloat, mask);
        MicroAPI::Mul(product1, inputFloat1, weightFloat, mask);
        sum0 = product0;
        sum1 = product1;

        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            weightHalf, weights + kChannelTile + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            weightFloat, weightHalf, mask);
        MicroAPI::Mul(product0, inputFloat1, weightFloat, mask);
        MicroAPI::Mul(product1, inputFloat2, weightFloat, mask);
        MicroAPI::Add(sum0, sum0, product0, mask);
        MicroAPI::Add(sum1, sum1, product1, mask);

        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            weightHalf, weights + 2U * kChannelTile + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            weightFloat, weightHalf, mask);
        MicroAPI::Mul(product0, inputFloat2, weightFloat, mask);
        MicroAPI::Mul(product1, inputFloat3, weightFloat, mask);
        MicroAPI::Add(sum0, sum0, product0, mask);
        MicroAPI::Add(sum1, sum1, product1, mask);

        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            weightHalf, weights + 3U * kChannelTile + laneOffset);
        MicroAPI::Cast<float, half, kCastHalfToFloat>(
            weightFloat, weightHalf, mask);
        MicroAPI::Mul(product0, inputFloat3, weightFloat, mask);
        MicroAPI::Mul(product1, inputFloat4, weightFloat, mask);
        MicroAPI::Add(sum0, sum0, product0, mask);
        MicroAPI::Add(sum1, sum1, product1, mask);

        MicroAPI::RegTensor<float> probability0;
        MicroAPI::RegTensor<float> probability1;
        MicroAPI::RegTensor<float> denominator0;
        MicroAPI::RegTensor<float> denominator1;
        MicroAPI::RegTensor<half> outputHalf0;
        MicroAPI::RegTensor<half> outputHalf1;
        MicroAPI::Muls(probability0, sum0, -1.0f, mask);
        MicroAPI::Muls(probability1, sum1, -1.0f, mask);
        MicroAPI::Exp(probability0, probability0, mask);
        MicroAPI::Exp(probability1, probability1, mask);
        MicroAPI::Adds(denominator0, probability0, 1.0f, mask);
        MicroAPI::Adds(denominator1, probability1, 1.0f, mask);
        MicroAPI::Duplicate(probability0, 1.0f, mask);
        MicroAPI::Duplicate(probability1, 1.0f, mask);
        MicroAPI::Div(probability0, probability0, denominator0, mask);
        MicroAPI::Div(probability1, probability1, denominator1, mask);
        MicroAPI::Mul(sum0, sum0, probability0, mask);
        MicroAPI::Mul(sum1, sum1, probability1, mask);
        MicroAPI::Cast<half, float, kCastFloatToHalf>(
            outputHalf0, sum0, mask);
        MicroAPI::Cast<half, float, kCastFloatToHalf>(
            outputHalf1, sum1, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
            output0 + laneOffset, outputHalf0, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
            output1 + laneOffset, outputHalf1, mask);
    }
}

__aicore__ inline void ComputeTwoTokens(
    __ubuf__ half *output, __ubuf__ half *input0,
    __ubuf__ half *input1, __ubuf__ half *input2,
    __ubuf__ half *input3, __ubuf__ half *input4,
    __ubuf__ half *weights)
{
    ComputeTwoTokensHalf(output, output + kChannelTile,
        input0, input1, input2, input3, input4, weights, 0U);
    ComputeTwoTokensHalf(output, output + kChannelTile,
        input0, input1, input2, input3, input4, weights, kFloatLanes);
}

__aicore__ inline __ubuf__ half *CombinedRow(
    __ubuf__ half *mixed, __ubuf__ half *state,
    uint32_t combinedIndex)
{
    return combinedIndex < kKernel ?
        state + combinedIndex * kChannelTile :
        mixed + (combinedIndex - kKernel) * kChannelTile;
}

__aicore__ inline void Process(
    GM_ADDR x, GM_ADDR convState, GM_ADDR weight,
    GM_ADDR y, GM_ADDR newState, GM_ADDR checkpointState, uint32_t sequence,
    uint32_t channels, uint32_t blockIdx, uint32_t blockDim,
    bool saveCheckpoint)
{
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *stateGm = reinterpret_cast<__gm__ half *>(convState);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    __gm__ half *newStateGm = reinterpret_cast<__gm__ half *>(newState);
    __gm__ half *checkpointGm = reinterpret_cast<__gm__ half *>(checkpointState);
    __ubuf__ half *ub = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *mixedUb = ub + kMixedUb;
    __ubuf__ half *outputUb = ub + kOutputUb;
    __ubuf__ half *weightRawUb = ub + kWeightRawUb;
    __ubuf__ half *stateRawUb = ub + kStateRawUb;
    __ubuf__ half *weightPlaneUb = ub + kWeightPlaneUb;
    __ubuf__ half *statePlaneUb = ub + kStatePlaneUb;
    __ubuf__ float *weightFloatUb =
        reinterpret_cast<__ubuf__ float *>(ub + kWeightFloatUb);

    const uint32_t blockChannels = channels / blockDim;
    const uint32_t chunks = blockChannels / kChannelTile;
    const uint32_t blockStart = blockIdx * blockChannels;
    const uint16_t rowBurst = kChannelTile / 16U;
    const uint16_t rowGap = (channels - kChannelTile) / 16U;

    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        if (chunk > 0U) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
        }
        const uint32_t channel = blockStart + chunk * kChannelTile;
        copy_gm_to_ubuf(mixedUb, xGm + channel, 0,
            static_cast<uint16_t>(sequence), rowBurst, rowGap, 0);
        copy_gm_to_ubuf(weightRawUb, weightGm + channel * kKernel,
            0, 1, static_cast<uint16_t>(kKernel * kChannelTile / 16U), 0, 0);
        copy_gm_to_ubuf(stateRawUb, stateGm + channel * kKernel,
            0, 1, static_cast<uint16_t>(kKernel * kChannelTile / 16U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

        DeinterleaveFour(weightPlaneUb, weightRawUb);
        DeinterleaveFour(statePlaneUb, stateRawUb);
        ConvertWeightFour(weightFloatUb, weightPlaneUb);
        if (sequence == 2U) {
            if (saveCheckpoint) {
                InterleaveFour(stateRawUb,
                    CombinedRow(mixedUb, statePlaneUb, 1U),
                    CombinedRow(mixedUb, statePlaneUb, 2U),
                    CombinedRow(mixedUb, statePlaneUb, 3U),
                    CombinedRow(mixedUb, statePlaneUb, 4U));
                set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
                wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
                copy_ubuf_to_gm(checkpointGm + channel * kKernel, stateRawUb,
                    0, 1, static_cast<uint16_t>(kKernel * kChannelTile / 16U), 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
            }
            ComputeTwoTokens(outputUb,
                CombinedRow(mixedUb, statePlaneUb, 1U),
                CombinedRow(mixedUb, statePlaneUb, 2U),
                CombinedRow(mixedUb, statePlaneUb, 3U),
                CombinedRow(mixedUb, statePlaneUb, 4U),
                CombinedRow(mixedUb, statePlaneUb, 5U),
                weightPlaneUb);
        } else {
            for (uint32_t token = 0; token < sequence; ++token) {
                const uint32_t window = token + 1U;
                ComputeToken(outputUb + token * kChannelTile,
                    CombinedRow(mixedUb, statePlaneUb, window),
                    CombinedRow(mixedUb, statePlaneUb, window + 1U),
                    CombinedRow(mixedUb, statePlaneUb, window + 2U),
                    CombinedRow(mixedUb, statePlaneUb, window + 3U),
                    weightFloatUb);
                if (saveCheckpoint && sequence >= 2U && token == 0U) {
                    pipe_barrier(PIPE_ALL);
                    InterleaveFour(stateRawUb,
                        CombinedRow(mixedUb, statePlaneUb, 1U),
                        CombinedRow(mixedUb, statePlaneUb, 2U),
                        CombinedRow(mixedUb, statePlaneUb, 3U),
                        CombinedRow(mixedUb, statePlaneUb, 4U));
                    pipe_barrier(PIPE_ALL);
                    copy_ubuf_to_gm(checkpointGm + channel * kKernel, stateRawUb,
                        0, 1, static_cast<uint16_t>(
                            kKernel * kChannelTile / 16U), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
                }
            }
        }

        const uint32_t stateStart = sequence;
        if (saveCheckpoint && sequence >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
        }
        InterleaveFour(stateRawUb,
            CombinedRow(mixedUb, statePlaneUb, stateStart),
            CombinedRow(mixedUb, statePlaneUb, stateStart + 1U),
            CombinedRow(mixedUb, statePlaneUb, stateStart + 2U),
            CombinedRow(mixedUb, statePlaneUb, stateStart + 3U));
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm(yGm + channel, outputUb, 0,
            static_cast<uint16_t>(sequence), rowBurst, 0, rowGap);
        copy_ubuf_to_gm(newStateGm + channel * kKernel, stateRawUb,
            0, 1, static_cast<uint16_t>(kKernel * kChannelTile / 16U), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
}
}  // namespace

#ifndef QWEN35_LINEAR_ATTENTION_INCLUDE_IMPL
extern "C" __global__ __aicore__ void causal_conv1d_si_lu(
    GM_ADDR x, GM_ADDR conv_state, GM_ADDR weight,
    GM_ADDR y, GM_ADDR new_state, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Process(x, conv_state, weight, y, new_state, new_state,
        tilingData.sequence, tilingData.channels,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim, false);
}

extern "C" __global__ __aicore__ void causal_conv1d_si_lu_checkpoint(
    GM_ADDR x, GM_ADDR conv_state, GM_ADDR weight,
    GM_ADDR y, GM_ADDR new_state, GM_ADDR checkpoint_state,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    Process(x, conv_state, weight, y, new_state, checkpoint_state,
        tilingData.sequence, tilingData.channels,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim, true);
}
#endif
