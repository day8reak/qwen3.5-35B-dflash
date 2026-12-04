#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kExternalM = 128;
constexpr uint16_t kTileM = 16;
constexpr uint16_t kRowPanelCount = kExternalM / kTileM;
constexpr uint16_t kK = 20480;
constexpr uint16_t kN = 2560;
constexpr uint16_t kPanelN = 64;
constexpr uint16_t kPanelCount = kN / kPanelN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kAccumulatorRows = 8;
constexpr uint16_t kFp32VectorLanes = 64;

constexpr uint32_t kActivationHalfElements = kTileM * kTileK;
constexpr uint32_t kWeightHalfElements = kTileK * kPanelN;
constexpr uint32_t kActivationFloatElements = kTileM * kTileK;
constexpr uint32_t kAccumulatorFloatElements = kTileM * kPanelN;
constexpr uint32_t kResultHalfElements = kTileM * kPanelN;
constexpr uint32_t kUbBytes =
    (kActivationHalfElements + kWeightHalfElements + kResultHalfElements)
        * sizeof(half)
    + (kActivationFloatElements + kAccumulatorFloatElements) * sizeof(float);

constexpr MicroAPI::CastTrait kF16ToF32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kF32ToF16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

static_assert(kExternalM % kTileM == 0 && kRowPanelCount == 8,
              "the DFlash M128 profile must contain eight M16 row panels");
static_assert(kK % kTileK == 0 && kSplitCount == 80,
              "the DFlash K20480 profile must contain eighty K256 stages");
static_assert(kN % kPanelN == 0 && kPanelCount == 40,
              "the DFlash N2560 profile must contain forty N64 panels");
static_assert(kPanelN == kFp32VectorLanes,
              "one N panel must fill one DAV-L311 FP32 vector register");
static_assert(kTileM == 2 * kAccumulatorRows,
              "the register schedule must cover both eight-row groups");
static_assert(kUbBytes == 63488 && kUbBytes <= 112 * 1024,
              "the exact FP32 software-accumulation carrier must fit UB");

__aicore__ inline void InitializeAccumulator(__ubuf__ float *accumulator)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> zero;
        MicroAPI::Duplicate(zero, 0.0f, mask);
        for (uint16_t row = 0; row < kTileM; ++row) {
            MicroAPI::DataCopy(
                accumulator + row * kPanelN, zero, mask);
        }
    }
}

__aicore__ inline void StageOperands(
    __gm__ half *activation,
    __gm__ half *weight,
    __ubuf__ half *activationHalf,
    __ubuf__ half *weightHalf,
    uint32_t panel,
    uint32_t split)
{
    const uint32_t aOffset = split * kTileK;
    const uint32_t bOffset =
        split * kTileK * kN + panel * kPanelN;
    copy_gm_to_ubuf_align_v2(
        activationHalf, activation + aOffset, static_cast<uint8_t>(0),
        kTileM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    copy_gm_to_ubuf_align_v2(
        weightHalf, weight + bOffset, static_cast<uint8_t>(0),
        kTileK, static_cast<uint32_t>(kPanelN * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ConvertActivationToFloat(
    __ubuf__ float *activationFloat,
    __ubuf__ half *activationHalf)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t vector = 0;
             vector < kActivationFloatElements / kFp32VectorLanes;
             ++vector) {
            MicroAPI::RegTensor<half> packed;
            MicroAPI::RegTensor<float> value;
            const uint32_t offset = vector * kFp32VectorLanes;
            MicroAPI::DataCopy<
                half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    packed, activationHalf + offset);
            MicroAPI::Cast<float, half, kF16ToF32>(
                value, packed, mask);
            MicroAPI::DataCopy(activationFloat + offset, value, mask);
        }
    }
}

template <uint16_t RowBase>
__aicore__ inline void AccumulateEightRows(
    __ubuf__ float *accumulator,
    __ubuf__ float *activationFloat,
    __ubuf__ half *weightHalf)
{
    static_assert(RowBase == 0 || RowBase == kAccumulatorRows,
                  "only the lower or upper eight-row group is valid");
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> acc0;
        MicroAPI::RegTensor<float> acc1;
        MicroAPI::RegTensor<float> acc2;
        MicroAPI::RegTensor<float> acc3;
        MicroAPI::RegTensor<float> acc4;
        MicroAPI::RegTensor<float> acc5;
        MicroAPI::RegTensor<float> acc6;
        MicroAPI::RegTensor<float> acc7;
        MicroAPI::DataCopy(acc0, accumulator + (RowBase + 0) * kPanelN);
        MicroAPI::DataCopy(acc1, accumulator + (RowBase + 1) * kPanelN);
        MicroAPI::DataCopy(acc2, accumulator + (RowBase + 2) * kPanelN);
        MicroAPI::DataCopy(acc3, accumulator + (RowBase + 3) * kPanelN);
        MicroAPI::DataCopy(acc4, accumulator + (RowBase + 4) * kPanelN);
        MicroAPI::DataCopy(acc5, accumulator + (RowBase + 5) * kPanelN);
        MicroAPI::DataCopy(acc6, accumulator + (RowBase + 6) * kPanelN);
        MicroAPI::DataCopy(acc7, accumulator + (RowBase + 7) * kPanelN);

        for (uint16_t k = 0; k < kTileK; ++k) {
            MicroAPI::RegTensor<half> packedWeight;
            MicroAPI::RegTensor<float> weightFloat;
            MicroAPI::RegTensor<float> factor;
            MicroAPI::RegTensor<float> product;
            MicroAPI::DataCopy<
                half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    packedWeight, weightHalf + k * kPanelN);
            MicroAPI::Cast<float, half, kF16ToF32>(
                weightFloat, packedWeight, mask);

#define ACCUMULATE_ROW(ACC, ROW)                                               \
            MicroAPI::DataCopy<                                                \
                float, MicroAPI::LoadDist::DIST_BRC_B32>(                      \
                    factor,                                                    \
                    activationFloat + (RowBase + ROW) * kTileK + k);           \
            MicroAPI::Mul(product, weightFloat, factor, mask);                 \
            MicroAPI::Add(ACC, ACC, product, mask)

            ACCUMULATE_ROW(acc0, 0);
            ACCUMULATE_ROW(acc1, 1);
            ACCUMULATE_ROW(acc2, 2);
            ACCUMULATE_ROW(acc3, 3);
            ACCUMULATE_ROW(acc4, 4);
            ACCUMULATE_ROW(acc5, 5);
            ACCUMULATE_ROW(acc6, 6);
            ACCUMULATE_ROW(acc7, 7);
#undef ACCUMULATE_ROW
        }

        MicroAPI::DataCopy(
            accumulator + (RowBase + 0) * kPanelN, acc0, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 1) * kPanelN, acc1, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 2) * kPanelN, acc2, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 3) * kPanelN, acc3, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 4) * kPanelN, acc4, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 5) * kPanelN, acc5, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 6) * kPanelN, acc6, mask);
        MicroAPI::DataCopy(
            accumulator + (RowBase + 7) * kPanelN, acc7, mask);
    }
}

__aicore__ inline void CastAndStorePanel(
    __gm__ half *output,
    __ubuf__ float *accumulator,
    __ubuf__ half *result,
    uint32_t panel)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t row = 0; row < kTileM; ++row) {
            MicroAPI::RegTensor<float> value;
            MicroAPI::RegTensor<half> packed;
            MicroAPI::DataCopy(
                value, accumulator + row * kPanelN);
            MicroAPI::Cast<half, float, kF32ToF16>(
                packed, value, mask);
            MicroAPI::DataCopy<
                half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    result + row * kPanelN, packed, mask);
        }
    }
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(
            output + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kTileM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Exact Qwen3.5-4B DFlash feature projection.  DAV-L311 exposes only the
// half-accumulating Cube overload, which failed the frozen host threshold at
// K=20480 on physical hardware.  This correctness fallback retains FP16
// operands, multiplies and accumulates in an explicit increasing-K FP32 vector
// dependency chain, and performs one final RNE FP16 cast.  Forty independent
// N64 panels use process-local blockDim=40; this is not a performance claim.
extern "C" __global__ __aicore__ void
qwen35_projection_tile_packed_m128_k20480_n2560(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    const uint32_t panel = AscendC::GetBlockIdx();
    if (tilingData.m != kExternalM || tilingData.k != kK
        || tilingData.n != kN || tilingData.layout != 13U
        || panel >= kPanelCount) {
        return;
    }

    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightGm = reinterpret_cast<__gm__ half *>(weight);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);
    __ubuf__ half *activationHalf = reinterpret_cast<__ubuf__ half *>(0);
    __ubuf__ half *weightHalf =
        activationHalf + kActivationHalfElements;
    __ubuf__ float *activationFloat = reinterpret_cast<__ubuf__ float *>(
        weightHalf + kWeightHalfElements);
    __ubuf__ float *accumulator =
        activationFloat + kActivationFloatElements;
    __ubuf__ half *result = reinterpret_cast<__ubuf__ half *>(
        accumulator + kAccumulatorFloatElements);

    for (uint32_t rowPanel = 0; rowPanel < kRowPanelCount; ++rowPanel) {
        InitializeAccumulator(accumulator);
        pipe_barrier(PIPE_ALL);
        for (uint32_t split = 0; split < kSplitCount; ++split) {
            StageOperands(
                activationGm + rowPanel * kTileM * kK,
                weightGm, activationHalf, weightHalf, panel, split);
            ConvertActivationToFloat(activationFloat, activationHalf);
            AccumulateEightRows<0>(
                accumulator, activationFloat, weightHalf);
            AccumulateEightRows<kAccumulatorRows>(
                accumulator, activationFloat, weightHalf);
            pipe_barrier(PIPE_ALL);
        }
        CastAndStorePanel(
            outputGm + rowPanel * kTileM * kN,
            accumulator, result, panel);
    }
}
