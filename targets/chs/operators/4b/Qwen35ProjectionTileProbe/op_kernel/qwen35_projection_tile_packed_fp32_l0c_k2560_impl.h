#pragma once

// Exact Qwen3.5 M16/K2560 projection candidate with a hardware Cube FP32
// accumulator.  The public packed KxN FP16 weight and MxN FP16 output ABI is
// unchanged.  Each N64 panel executes ten K256 FP16 MADs into the same FP32
// L0C tile; only after the tenth split is the complete tile copied to UB and
// rounded once to FP16.

#include "kernel_operator.h"

using namespace AscendC;

namespace qwen35_projection_fp32_l0c_k2560 {

constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kPanelN = 64;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;

constexpr uint32_t kActivationHalfElements = kM * kTileK;
constexpr uint32_t kPanelHalfElements = kTileK * kPanelN;
constexpr uint32_t kResultFloatElements = kM * kPanelN;
constexpr uint32_t kResultHalfElements = kM * kPanelN;
constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kUbResultFloatOffset = kActivationHalfElements;

constexpr MicroAPI::CastTrait kF32ToF16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

static_assert(kK % kTileK == 0 && kSplitCount == 10,
              "the K2560 profile must split into ten K256 slices");
static_assert(kPanelN % kCubeBlock == 0,
              "the N64 panel must be Cube-block aligned");
static_assert(kActivationHalfElements * sizeof(half) == 8192,
              "compact activation must occupy exactly 8 KiB of UB");
static_assert(kPanelHalfElements * sizeof(half) == 32768,
              "the N64 L0B tile must fit DAV-L311");
static_assert(kM * kTileK * sizeof(half) +
                  kPanelHalfElements * sizeof(half) <= 512 * 1024,
              "the paired L1 tile must fit DAV-L311");
static_assert(kResultFloatElements * sizeof(float) == 4096,
              "the FP32 N64 L0C tile must occupy exactly 4 KiB");

__aicore__ inline void StageCompactUbToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source)
{
    for (uint32_t columnBlock = 0;
         columnBlock < kTileK / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * kM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kM, 1,
            static_cast<uint16_t>((kTileK / kCubeBlock) - 1), 0);
    }
}

template <uint32_t kN>
__aicore__ inline void StageLoadAndMad(
    __gm__ half *activation,
    __gm__ half *weight,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t activationOffset = split * kTileK;
    static_assert(kN == 1024 || kN == 4096,
                  "only Qwen3.5 N1024/N4096 profiles are allowed");
    const uint32_t weightOffset =
        split * kTileK * kN + panel * kPanelN;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + activationOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));

    const uint64_t bNzPara = (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(bNzPara);
    copy_gm_to_cbuf_multi_nd2nz(
        l1B, weight + weightOffset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kN * sizeof(half)),
        kTileK, kPanelN, static_cast<uint64_t>(0), false, false);
    pipe_barrier(PIPE_ALL);

    StageCompactUbToNzL1(l1A, compactA);
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kM / kCubeBlock),
        static_cast<uint16_t>(kM / kCubeBlock), false);
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<uint8_t>(kPanelN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kPanelN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);

    // The DAV-L311 contract uses cmatrixInitVal=true only for the first
    // split.  The FP32 overload keeps the Cube product and the split-K
    // accumulation in hardware L0C without an FP16 partial round-trip.
    mad(reinterpret_cast<__cc__ float *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kPanelN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

template <uint32_t kN>
__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *resultHalf,
    __ubuf__ float *resultFloat,
    uint32_t panel)
{
    static_assert(kN == 1024 || kN == 4096,
                  "only Qwen3.5 N1024/N4096 profiles are allowed");
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        resultFloat, reinterpret_cast<__cc__ float *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);

    // Keep the output conversion explicit and single-shot.  The source and
    // destination ranges are disjoint in UB (resultFloat follows compactA),
    // so no in-place vector conversion dependency is assumed.
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t row = 0; row < kM; ++row) {
            MicroAPI::RegTensor<float> value;
            MicroAPI::RegTensor<half> packed;
            MicroAPI::DataCopy(value, resultFloat + row * kPanelN);
            MicroAPI::Cast<half, float, kF32ToF16>(packed, value, mask);
            MicroAPI::DataCopy<
                half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    resultHalf + row * kPanelN, packed, mask);
        }
    }
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(output + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(resultHalf),
        0, kM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}

template <uint32_t kN>
__aicore__ inline void Run(
    __gm__ half *activation,
    __gm__ half *weight,
    __gm__ half *output)
{
    static_assert(kN == 1024 || kN == 4096,
                  "only Qwen3.5 N1024/N4096 profiles are allowed");
    static_assert(kN % kPanelN == 0,
                  "the output width must be an integer number of N64 panels");

    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;
    __ubuf__ half *compactA = reinterpret_cast<__ubuf__ half *>(0);
    __ubuf__ float *resultFloat = reinterpret_cast<__ubuf__ float *>(
        compactA + kUbResultFloatOffset);
    __ubuf__ half *resultHalf = compactA;

    for (uint32_t panel = 0; panel < kN / kPanelN; ++panel) {
        for (uint32_t split = 0; split < kSplitCount; ++split) {
            StageLoadAndMad<kN>(
                activation, weight, compactA, l1A, l1B,
                panel, split, split == 0);
        }
        StorePanel<kN>(output, resultHalf, resultFloat, panel);
    }
    pipe_barrier(PIPE_ALL);
}

}  // namespace qwen35_projection_fp32_l0c_k2560
