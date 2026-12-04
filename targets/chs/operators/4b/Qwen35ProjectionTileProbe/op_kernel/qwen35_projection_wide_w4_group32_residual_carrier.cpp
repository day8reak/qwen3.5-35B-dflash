#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 4096;
constexpr uint16_t kN = 2560;
constexpr uint16_t kTileN = 64;
constexpr uint16_t kPanelN = 32;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kGroupK = 32;
constexpr uint16_t kGroupsPerSplit = kTileK / kGroupK;
constexpr uint16_t kResidualK = 416;
constexpr uint16_t kCubeBlock = 16;
constexpr uint16_t kScaleTemplateElements = 4 * kPanelN;
constexpr uint16_t kPackedPanelBytes = kPanelN / 2;
constexpr uint16_t kPanels = kN / kPanelN;

constexpr uint32_t kQuantBytes = kTileK * kPackedPanelBytes;
constexpr uint32_t kDequantBytes = kTileK * kPanelN * sizeof(half);
constexpr uint32_t kScaleBytes =
    kGroupsPerSplit * kScaleTemplateElements * sizeof(half);
constexpr uint32_t kMainActivationBytes = kM * kTileK * sizeof(half);
constexpr uint32_t kMainQuantOffset = 0;
constexpr uint32_t kMainDequantOffset = kMainQuantOffset + kQuantBytes;
constexpr uint32_t kMainScaleOffset = kMainDequantOffset + kDequantBytes;
constexpr uint32_t kMainActivationOffset = kMainScaleOffset + kScaleBytes;
constexpr uint32_t kMainUbBytes =
    kMainActivationOffset + kMainActivationBytes;

// The residual phase aliases the main-phase UB after all K4096 main MADs.
constexpr uint32_t kResidualWeightOffset = 0;
constexpr uint32_t kResidualWeightBytes =
    kResidualK * kPanelN * sizeof(half);
constexpr uint32_t kActivationRowOffset =
    kResidualWeightOffset + kResidualWeightBytes;
constexpr uint32_t kActivationRowBytes = kK * sizeof(half);
constexpr uint32_t kIndexOffset = kActivationRowOffset + kActivationRowBytes;
constexpr uint32_t kIndexBytes = kResidualK * sizeof(uint16_t);
constexpr uint32_t kResidualActivationOffset = kIndexOffset + kIndexBytes;
constexpr uint32_t kResidualActivationBytes =
    kM * kResidualK * sizeof(half);
constexpr uint32_t kResidualUbBytes =
    kResidualActivationOffset + kResidualActivationBytes;

constexpr uint32_t kL1AElements = kM * kResidualK;
constexpr uint32_t kL1BElements = kResidualK * kPanelN;
constexpr uint32_t kL1Bytes =
    (kL1AElements + kL1BElements) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kResidualK * sizeof(half);
constexpr uint32_t kL0BBytes = kResidualK * kPanelN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPanelN * sizeof(float);

constexpr MicroAPI::CastTrait kW4Part0 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part1 = {
    MicroAPI::RegLayout::ONE,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part2 = {
    MicroAPI::RegLayout::TWO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kW4Part3 = {
    MicroAPI::RegLayout::THREE,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};

static_assert(kGroupsPerSplit == 8,
              "one K256 split must contain eight group-32 blocks");
static_assert(kResidualK % kCubeBlock == 0,
              "residual K must be Cube aligned");
static_assert(kMainUbBytes <= 120 * 1024,
              "W4 main scratch must fit DAV-L311 usable UB");
static_assert(kResidualUbBytes <= 120 * 1024,
              "W4 residual scratch must fit DAV-L311 usable UB");
static_assert(kL1Bytes <= 512 * 1024,
              "W4 fused projection L1 footprint must fit DAV-L311");
static_assert(kL0ABytes <= 32 * 1024,
              "W4 fused projection L0A footprint must fit DAV-L311");
static_assert(kL0BBytes <= 32 * 1024,
              "W4 fused projection L0B footprint must fit DAV-L311");
static_assert(kL0CBytes <= 64 * 1024,
              "W4 fused projection FP32 L0C must fit DAV-L311");

__aicore__ inline void StageActivationToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source,
    uint32_t tileK)
{
    for (uint32_t columnBlock = 0;
         columnBlock < tileK / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * kM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kM, 1,
            static_cast<uint16_t>((tileK / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void StageWeightToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source,
    uint32_t tileK)
{
    for (uint32_t columnBlock = 0;
         columnBlock < kPanelN / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * tileK * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, tileK, 1,
            static_cast<uint16_t>((kPanelN / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void DequantizeGroup32(
    __ubuf__ half *dequant,
    __ubuf__ int8_t *packed,
    __ubuf__ half *scaleTemplates)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg inputMask =
            MicroAPI::CreateMask<int8_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg outputMask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        for (uint16_t group = 0; group < kGroupsPerSplit; ++group) {
            MicroAPI::RegTensor<half> scale;
            MicroAPI::DataCopy<half>(
                scale, scaleTemplates + group * kScaleTemplateElements);
            // K32 x N32 is 512 packed bytes.  Each 256-byte register
            // expands, in row-major order, into four FP16 registers.
            for (uint16_t vector = 0; vector < 2; ++vector) {
                const uint32_t inputOffset =
                    group * kGroupK * kPackedPanelBytes + vector * 256;
                const uint32_t outputOffset =
                    group * kGroupK * kPanelN + vector * 512;
                MicroAPI::RegTensor<int8_t> input;
                MicroAPI::RegTensor<half> value0;
                MicroAPI::RegTensor<half> value1;
                MicroAPI::RegTensor<half> value2;
                MicroAPI::RegTensor<half> value3;
                MicroAPI::DataCopy<int8_t>(input, packed + inputOffset);
                MicroAPI::Cast<half, int4x2_t, kW4Part0>(
                    value0,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part1>(
                    value1,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part2>(
                    value2,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Cast<half, int4x2_t, kW4Part3>(
                    value3,
                    (MicroAPI::RegTensor<int4x2_t> &)input,
                    inputMask);
                MicroAPI::Mul(value0, value0, scale, outputMask);
                MicroAPI::Mul(value1, value1, scale, outputMask);
                MicroAPI::Mul(value2, value2, scale, outputMask);
                MicroAPI::Mul(value3, value3, scale, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset, value0, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 128, value1, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 256, value2, outputMask);
                MicroAPI::DataCopy<half>(
                    dequant + outputOffset + 384, value3, outputMask);
            }
        }
    }
}

__aicore__ inline void LoadCubeAndMad(
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t tileK,
    bool initializeC)
{
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kM / kCubeBlock),
        static_cast<uint8_t>(tileK / kCubeBlock),
        static_cast<int16_t>(kM / kCubeBlock),
        static_cast<uint16_t>(kM / kCubeBlock), false);
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(tileK / kCubeBlock),
        static_cast<uint8_t>(kPanelN / kCubeBlock),
        static_cast<int16_t>(tileK / kCubeBlock),
        static_cast<uint16_t>(kPanelN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);
    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, tileK, kPanelN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StageMainAndMad(
    __gm__ half *activation,
    __gm__ int8_t *packedWeight,
    __gm__ half *scaleTemplate,
    __ubuf__ int8_t *quant,
    __ubuf__ half *dequant,
    __ubuf__ half *scales,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t tile,
    uint32_t panel,
    uint32_t split,
    bool initializeC)
{
    const uint32_t aOffset = split * kTileK;
    const uint32_t panelIndex = tile * 2 + panel;
    const uint32_t panelNOffset = panelIndex * kPanelN;
    const uint32_t packedOffset =
        (panelIndex * kK + split * kTileK) * kPackedPanelBytes;
    const uint32_t groupsPerRow = kK / kGroupK;
    const uint32_t scaleOffset =
        ((panelNOffset / kPanelN) * groupsPerRow
         + split * kGroupsPerSplit) * kScaleTemplateElements;

    copy_gm_to_ubuf_align_v2(
        compactA, activation + aOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    copy_gm_to_ubuf_align_v2(
        quant, packedWeight + packedOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kQuantBytes),
        0, 0, false,
        static_cast<uint64_t>(kQuantBytes),
        static_cast<uint32_t>(kQuantBytes));
    copy_gm_to_ubuf_align_v2(
        scales, scaleTemplate + scaleOffset, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kScaleBytes),
        0, 0, false,
        static_cast<uint64_t>(kScaleBytes),
        static_cast<uint32_t>(kScaleBytes));
    pipe_barrier(PIPE_ALL);

    DequantizeGroup32(dequant, quant, scales);
    pipe_barrier(PIPE_ALL);
    StageActivationToNzL1(l1A, compactA, kTileK);
    StageWeightToNzL1(l1B, dequant, kTileK);
    pipe_barrier(PIPE_ALL);
    LoadCubeAndMad(l1A, l1B, kTileK, initializeC);
}

__aicore__ inline void GatherResidualActivation(
    __ubuf__ half *compact,
    __ubuf__ half *activationRow,
    __ubuf__ uint16_t *indices)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<half> zero;
        MicroAPI::MaskReg fullMask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate(zero, static_cast<half>(0.0f));
        for (uint16_t vector = 0;
             vector < (kM * kResidualK) / 128;
             ++vector) {
            MicroAPI::DataCopy<half>(
                compact + vector * 128, zero, fullMask);
        }
    }
    // The DAV-L311 Level-0 Gather contract accepts byte offsets and performs
    // the required B16 shift before vgather2.  Three full registers cover 384
    // values; the second call covers the 32-value tail.
    constexpr uint16_t kHalfRegisterElements = 128;
    constexpr uint16_t kHalfRegisterBlocks = 8;
    GatherImpl<half, uint16_t>(
        compact, activationRow, indices,
        kK, 0, kHalfRegisterElements, 3, kHalfRegisterBlocks);
    GatherImpl<half, uint16_t>(
        compact + 384, activationRow, indices + 384,
        kK, 0, kResidualK - 384, 1, kHalfRegisterBlocks);
}

__aicore__ inline void StageResidualAndMad(
    __gm__ half *activation,
    __gm__ uint16_t *selectedIndices,
    __gm__ half *residualWeight,
    __ubuf__ half *residualWeightUb,
    __ubuf__ half *activationRow,
    __ubuf__ uint16_t *indices,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t tile,
    uint32_t panel)
{
    const uint32_t panelNOffset = tile * kTileN + panel * kPanelN;
    copy_gm_to_ubuf_align_v2(
        activationRow, activation, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kActivationRowBytes),
        0, 0, false,
        static_cast<uint64_t>(kActivationRowBytes),
        static_cast<uint32_t>(kActivationRowBytes));
    copy_gm_to_ubuf_align_v2(
        indices, selectedIndices, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kIndexBytes),
        0, 0, false,
        static_cast<uint64_t>(kIndexBytes),
        static_cast<uint32_t>(kIndexBytes));
    copy_gm_to_ubuf_align_v2(
        residualWeightUb, residualWeight + panelNOffset,
        static_cast<uint8_t>(0),
        kResidualK, static_cast<uint32_t>(kPanelN * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);

    GatherResidualActivation(compactA, activationRow, indices);
    pipe_barrier(PIPE_ALL);
    StageActivationToNzL1(l1A, compactA, kResidualK);
    StageWeightToNzL1(l1B, residualWeightUb, kResidualK);
    pipe_barrier(PIPE_ALL);
    LoadCubeAndMad(l1A, l1B, kResidualK, false);
}

__aicore__ inline void StorePanel(
    __gm__ half *output,
    __ubuf__ half *result,
    uint32_t tile,
    uint32_t panel)
{
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        result, reinterpret_cast<__cc__ half *>(0), 0,
        kPanelN, kM, kPanelN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(
            output + tile * kTileN + panel * kPanelN),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kPanelN * sizeof(half)),
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Fixed decode specialization for Qwen3.5 layer0 GDR output projection.
// Rows 1..15 of activation must be zero.  Packed W4 weights are panel-major
// [N/32,K,N32/2] bytes so every K256 load is one aligned 4096-byte transfer.
// The main signed-W4/group-32 projection and the selected-channel FP16
// correction share one FP32 L0C; each N32 panel is converted to FP16 once.
extern "C" __global__ __aicore__ void
qwen35_projection_wide_w4_group32_residual_carrier(
    GM_ADDR activation,
    GM_ADDR weightQuantCarrier,
    GM_ADDR scaleTemplate,
    GM_ADDR selectedIndicesCarrier,
    GM_ADDR residualWeight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    const uint32_t tile = AscendC::GetBlockIdx();
    if (tilingData.m != kM || tilingData.k != kK
        || tilingData.n != kN || tilingData.residualK != kResidualK
        || tilingData.layout != 9U) {
        return;
    }

    __gm__ half *activationGm = reinterpret_cast<__gm__ half *>(activation);
    __gm__ int8_t *packedWeightGm =
        reinterpret_cast<__gm__ int8_t *>(weightQuantCarrier);
    __gm__ half *scaleTemplateGm =
        reinterpret_cast<__gm__ half *>(scaleTemplate);
    __gm__ uint16_t *selectedIndicesGm =
        reinterpret_cast<__gm__ uint16_t *>(selectedIndicesCarrier);
    __gm__ half *residualWeightGm =
        reinterpret_cast<__gm__ half *>(residualWeight);
    __gm__ half *outputGm = reinterpret_cast<__gm__ half *>(output);

    __ubuf__ uint8_t *ub = reinterpret_cast<__ubuf__ uint8_t *>(0);
    __ubuf__ int8_t *quant =
        reinterpret_cast<__ubuf__ int8_t *>(ub + kMainQuantOffset);
    __ubuf__ half *dequant =
        reinterpret_cast<__ubuf__ half *>(ub + kMainDequantOffset);
    __ubuf__ half *scales =
        reinterpret_cast<__ubuf__ half *>(ub + kMainScaleOffset);
    __ubuf__ half *mainA =
        reinterpret_cast<__ubuf__ half *>(ub + kMainActivationOffset);
    __ubuf__ half *residualWeightUb =
        reinterpret_cast<__ubuf__ half *>(ub + kResidualWeightOffset);
    __ubuf__ half *activationRow =
        reinterpret_cast<__ubuf__ half *>(ub + kActivationRowOffset);
    __ubuf__ uint16_t *indices =
        reinterpret_cast<__ubuf__ uint16_t *>(ub + kIndexOffset);
    __ubuf__ half *residualA =
        reinterpret_cast<__ubuf__ half *>(ub + kResidualActivationOffset);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1AElements;

    for (uint32_t panel = 0; panel < 2; ++panel) {
        StageMainAndMad(
            activationGm, packedWeightGm, scaleTemplateGm,
            quant, dequant, scales, mainA, l1A, l1B,
            tile, panel, 0, true);
        for (uint32_t split = 1; split < kK / kTileK; ++split) {
            StageMainAndMad(
                activationGm, packedWeightGm, scaleTemplateGm,
                quant, dequant, scales, mainA, l1A, l1B,
                tile, panel, split, false);
        }
        StageResidualAndMad(
            activationGm, selectedIndicesGm, residualWeightGm,
            residualWeightUb, activationRow, indices, residualA,
            l1A, l1B, tile, panel);
        StorePanel(outputGm, residualWeightUb, tile, panel);
    }
    pipe_barrier(PIPE_ALL);
}
