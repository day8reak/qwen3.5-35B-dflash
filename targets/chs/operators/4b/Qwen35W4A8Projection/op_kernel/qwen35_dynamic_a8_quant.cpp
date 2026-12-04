#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kFp32VectorLanes = 64U;
constexpr uint32_t kScaleCarrierWidth = 16U;
constexpr uint32_t kInputUbOffset = 0U;
constexpr uint32_t kScaledUbOffset = 20U * 1024U;
constexpr uint32_t kQuantUbOffset = 64U * 1024U;
constexpr uint32_t kMaximumUbOffset = 80U * 1024U;
constexpr uint32_t kScaleUbOffset = 81U * 1024U;
static_assert(kScaleUbOffset + 32U <= 122880U);

constexpr MicroAPI::CastTrait kF16ToF32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait kF32ToF16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kF32ToS16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kS16ToU8 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

template <uint32_t K>
__aicore__ inline void LoadAndReduce(
    __ubuf__ half *input, __ubuf__ float *scaled,
    __ubuf__ float *maximumUb)
{
    constexpr uint16_t chunkCount = static_cast<uint16_t>(
        (K + kFp32VectorLanes - 1U) / kFp32VectorLanes);
    MicroAPI::MaskReg floatOne =
        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    MicroAPI::MaskReg floatAll =
        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<float> rowMaximum;
    MicroAPI::Duplicate(rowMaximum, 0.0f, floatAll);
    uint32_t remaining = K;
    for (uint16_t chunk = 0U; chunk < chunkCount; ++chunk) {
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(remaining);
        MicroAPI::RegTensor<half> packed;
        MicroAPI::RegTensor<float> value;
        MicroAPI::RegTensor<float> absolute;
        MicroAPI::RegTensor<float> maximum;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            packed, input + chunk * kFp32VectorLanes);
        MicroAPI::Cast<float, half, kF16ToF32>(value, packed, mask);
        MicroAPI::DataCopy(
            scaled + chunk * kFp32VectorLanes, value, mask);
        MicroAPI::Abs(absolute, value, mask);
        MicroAPI::ReduceMax(maximum, absolute, mask);
        MicroAPI::Max(rowMaximum, rowMaximum, maximum, floatOne);
    }
    MicroAPI::DataCopy(maximumUb, rowMaximum, floatOne);
}

template <uint32_t K>
__aicore__ inline void ScaleAndPublish(
    __ubuf__ float *scaled, __ubuf__ float *maximumUb,
    __ubuf__ half *scaleUb)
{
    MicroAPI::MaskReg floatOne =
        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    MicroAPI::MaskReg floatAll =
        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    uint32_t scaleCount = kScaleCarrierWidth;
    MicroAPI::MaskReg scaleMask =
        MicroAPI::UpdateMask<float>(scaleCount);
    MicroAPI::RegTensor<float> maximum;
    MicroAPI::RegTensor<float> factor;
    MicroAPI::RegTensor<float> scale;
    MicroAPI::RegTensor<float> scaleBroadcast;
    MicroAPI::RegTensor<half> scaleHalf;
    MicroAPI::DataCopy(maximum, maximumUb);
    MicroAPI::Maxs(maximum, maximum, 1.0e-12f, floatOne);
    MicroAPI::Muls(scale, maximum, 1.0f / 127.0f, floatOne);
    MicroAPI::Duplicate<float, MicroAPI::HighLowPart::LOWEST,
        MicroAPI::MaskMergeMode::ZEROING>(
            scaleBroadcast, scale, floatAll);
    MicroAPI::Cast<half, float, kF32ToF16>(
        scaleHalf, scaleBroadcast, scaleMask);
    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
        scaleUb, scaleHalf, scaleMask);
    MicroAPI::Rec(factor, maximum, floatOne);
    MicroAPI::Muls(factor, factor, 127.0f, floatOne);
    MicroAPI::Duplicate<float, MicroAPI::HighLowPart::LOWEST,
        MicroAPI::MaskMergeMode::ZEROING>(factor, factor, floatAll);

    constexpr uint16_t chunkCount = static_cast<uint16_t>(
        (K + kFp32VectorLanes - 1U) / kFp32VectorLanes);
    uint32_t remaining = K;
    for (uint16_t chunk = 0U; chunk < chunkCount; ++chunk) {
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(remaining);
        MicroAPI::RegTensor<float> value;
        MicroAPI::DataCopy(
            value, scaled + chunk * kFp32VectorLanes);
        MicroAPI::Mul(value, value, factor, mask);
        MicroAPI::DataCopy(
            scaled + chunk * kFp32VectorLanes, value, mask);
    }
}

template <uint32_t K>
__aicore__ inline void PackSignedInt8(
    __ubuf__ uint8_t *quantized, __ubuf__ float *scaled)
{
    constexpr uint16_t chunkCount = static_cast<uint16_t>(
        (K + kFp32VectorLanes - 1U) / kFp32VectorLanes);
    uint32_t remaining = K;
    for (uint16_t chunk = 0U; chunk < chunkCount; ++chunk) {
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(remaining);
        MicroAPI::RegTensor<float> value;
        MicroAPI::RegTensor<int16_t> shiftedS16;
        MicroAPI::RegTensor<uint8_t> shiftedU8;
        MicroAPI::RegTensor<uint8_t> signBit;
        MicroAPI::RegTensor<uint8_t> signedBytes;
        MicroAPI::DataCopy(
            value, scaled + chunk * kFp32VectorLanes);
        // DAV-L311 lacks a direct FP32->S8 vector conversion.  Reuse the
        // rerank-validated signed-byte path: shift to [1,255], round/saturate
        // through S16/U8, then flip the sign bit and compact B32 lanes.
        MicroAPI::Adds(value, value, 128.0f, mask);
        MicroAPI::Cast<int16_t, float, kF32ToS16>(
            shiftedS16, value, mask);
        MicroAPI::Cast<uint8_t, int16_t, kS16ToU8>(
            shiftedU8, shiftedS16, mask);
        MicroAPI::Duplicate(
            signBit, static_cast<uint8_t>(0x80), mask);
        MicroAPI::Xor(signedBytes, shiftedU8, signBit, mask);
        MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(
            quantized + chunk * kFp32VectorLanes,
            signedBytes, mask);
    }
}

template <uint32_t K>
__aicore__ inline void Quantize(
    __gm__ half *x, __gm__ int8_t *q, __gm__ half *scale)
{
    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ half *input = reinterpret_cast<__ubuf__ half *>(
        ub + kInputUbOffset);
    __ubuf__ float *scaled = reinterpret_cast<__ubuf__ float *>(
        ub + kScaledUbOffset);
    __ubuf__ uint8_t *quantized = ub + kQuantUbOffset;
    __ubuf__ float *maximum = reinterpret_cast<__ubuf__ float *>(
        ub + kMaximumUbOffset);
    __ubuf__ half *scaleUb = reinterpret_cast<__ubuf__ half *>(
        ub + kScaleUbOffset);
    static_assert(kInputUbOffset + K * sizeof(half) <= kScaledUbOffset);
    static_assert(kScaledUbOffset + K * sizeof(float) <= kQuantUbOffset);
    static_assert(kQuantUbOffset + K <= kMaximumUbOffset);

    copy_gm_to_ubuf_align_v2(
        reinterpret_cast<__ubuf__ uint16_t *>(input),
        reinterpret_cast<__gm__ uint16_t *>(x),
        0, 1, K * sizeof(half), 0, 0, false,
        K * sizeof(half), K * sizeof(half));
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    __VEC_SCOPE__ {
        LoadAndReduce<K>(input, scaled, maximum);
    }
    pipe_barrier(PIPE_ALL);
    __VEC_SCOPE__ {
        ScaleAndPublish<K>(scaled, maximum, scaleUb);
    }
    pipe_barrier(PIPE_ALL);
    __VEC_SCOPE__ {
        PackSignedInt8<K>(quantized, scaled);
    }
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(q),
        reinterpret_cast<__ubuf__ uint16_t *>(quantized),
        0, 1, K, K, K);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(scale),
        reinterpret_cast<__ubuf__ uint16_t *>(scaleUb),
        0, 1, kScaleCarrierWidth * sizeof(half),
        kScaleCarrierWidth * sizeof(half),
        kScaleCarrierWidth * sizeof(half));
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

template <uint32_t K>
__aicore__ inline void QuantizeRows(
    __gm__ half *x, __gm__ int8_t *q, __gm__ half *scale,
    uint32_t rows)
{
    for (uint32_t row = 0U; row < rows; ++row) {
        Quantize<K>(
            x + row * K,
            q + row * K,
            scale + row * kScaleCarrierWidth);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void qwen35_dynamic_a8_quant(
    GM_ADDR x, GM_ADDR q, GM_ADDR scale, GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.k == 2560U) {
        QuantizeRows<2560U>(
            reinterpret_cast<__gm__ half *>(x),
            reinterpret_cast<__gm__ int8_t *>(q),
            reinterpret_cast<__gm__ half *>(scale),
            tilingData.m);
    } else if (tilingData.k == 4096U) {
        QuantizeRows<4096U>(
            reinterpret_cast<__gm__ half *>(x),
            reinterpret_cast<__gm__ int8_t *>(q),
            reinterpret_cast<__gm__ half *>(scale),
            tilingData.m);
    } else {
        QuantizeRows<9216U>(
            reinterpret_cast<__gm__ half *>(x),
            reinterpret_cast<__gm__ int8_t *>(q),
            reinterpret_cast<__gm__ half *>(scale),
            tilingData.m);
    }
}
