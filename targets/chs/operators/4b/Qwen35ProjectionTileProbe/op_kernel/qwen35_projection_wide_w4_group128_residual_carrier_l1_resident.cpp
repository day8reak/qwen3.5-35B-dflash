#define QWEN35_W4_GROUP128_HELPERS_ONLY
#include "qwen35_projection_wide_w4_group128_residual_carrier_impl.h"
#undef QWEN35_W4_GROUP128_HELPERS_ONLY

// Exact-schedule experiment: the five sparse residual activation tiles depend
// only on the shared activation and selected indices, not on the two N32
// panels.  Materialize them in L1 once per N64 logical block and reuse them for
// both panels.  Main and residual MAD order and the common FP32 L0C are
// unchanged from the qualified baseline.
namespace {
constexpr uint32_t kResidentResidualAElements =
    kMaxResidualSplits * kL1AElements;
constexpr uint32_t kResidentL1Elements =
    kL1AElements + kL1BElements + kResidentResidualAElements;
constexpr uint32_t kResidentL1Bytes =
    kResidentL1Elements * sizeof(half);

static_assert(kResidentL1Bytes <= 512 * 1024,
              "resident residual A tiles must fit DAV-L311 L1");

__aicore__ inline void PrestageResidualActivationsToL1(
    __gm__ half *activation,
    __gm__ uint16_t *selectedIndices,
    __ubuf__ half *activationRow,
    __ubuf__ uint16_t *indices,
    __ubuf__ half *compactA,
    __cbuf__ half *residentA,
    uint32_t residualK)
{
    copy_gm_to_ubuf_align_v2(
        activationRow, activation, static_cast<uint8_t>(0),
        1, static_cast<uint32_t>(kActivationRowBytes),
        0, 0, false,
        static_cast<uint64_t>(kActivationRowBytes),
        static_cast<uint32_t>(kActivationRowBytes));
    pipe_barrier(PIPE_ALL);

    const uint32_t residualSplits =
        (residualK + kResidualTileK - 1) / kResidualTileK;
    for (uint32_t split = 0; split < residualSplits; ++split) {
        const uint32_t residualOffset = split * kResidualTileK;
        const uint32_t remaining = residualK - residualOffset;
        const uint32_t tileK =
            remaining < kResidualTileK ? remaining : kResidualTileK;
        copy_gm_to_ubuf_align_v2(
            indices, selectedIndices + residualOffset,
            static_cast<uint8_t>(0),
            1, static_cast<uint32_t>(tileK * sizeof(uint16_t)),
            0, 0, false,
            static_cast<uint64_t>(tileK * sizeof(uint16_t)),
            static_cast<uint32_t>(tileK * sizeof(uint16_t)));
        pipe_barrier(PIPE_ALL);
        GatherResidualActivation(compactA, activationRow, indices, tileK);
        pipe_barrier(PIPE_ALL);
        StageActivationToNzL1(
            residentA + split * kL1AElements,
            compactA,
            tileK);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void StageResidualWeightAndMadResidentA(
    __gm__ half *residualWeight,
    __ubuf__ half *residualWeightUb,
    __cbuf__ half *residentA,
    __cbuf__ half *l1B,
    uint32_t tile,
    uint32_t panel,
    uint32_t residualK,
    uint32_t residualSplit)
{
    const uint32_t panelNOffset = tile * kTileN + panel * kPanelN;
    const uint32_t residualOffset = residualSplit * kResidualTileK;
    const uint32_t remaining = residualK - residualOffset;
    const uint32_t tileK =
        remaining < kResidualTileK ? remaining : kResidualTileK;
    copy_gm_to_ubuf_align_v2(
        residualWeightUb,
        residualWeight + residualOffset * kN + panelNOffset,
        static_cast<uint8_t>(0),
        tileK, static_cast<uint32_t>(kPanelN * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kN * sizeof(half)),
        static_cast<uint32_t>(kPanelN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
    StageWeightToNzL1(l1B, residualWeightUb, tileK);
    pipe_barrier(PIPE_ALL);
    LoadCubeAndMad(
        residentA + residualSplit * kL1AElements,
        l1B,
        tileK,
        false);
}
}  // namespace

extern "C" __global__ __aicore__ void
qwen35_projection_wide_w4_group128_residual_carrier_l1_resident(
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
        || tilingData.n != kN
        || (tilingData.residualK != kBaselineResidualK
            && tilingData.residualK != kConservativeResidualK)
        || tilingData.layout != 11U) {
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

    __cbuf__ half *l1MainA = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1MainA + kL1AElements;
    __cbuf__ half *l1ResidualA = l1B + kL1BElements;

    PrestageResidualActivationsToL1(
        activationGm,
        selectedIndicesGm,
        activationRow,
        indices,
        residualA,
        l1ResidualA,
        tilingData.residualK);

    for (uint32_t panel = 0; panel < 2; ++panel) {
        StageMainAndMad(
            activationGm, packedWeightGm, scaleTemplateGm,
            quant, dequant, scales, mainA, l1MainA, l1B,
            tile, panel, 0, true);
        for (uint32_t split = 1; split < kK / kTileK; ++split) {
            StageMainAndMad(
                activationGm, packedWeightGm, scaleTemplateGm,
                quant, dequant, scales, mainA, l1MainA, l1B,
                tile, panel, split, false);
        }
        const uint32_t residualSplits =
            (tilingData.residualK + kResidualTileK - 1) / kResidualTileK;
        for (uint32_t residualSplit = 0;
             residualSplit < residualSplits;
             ++residualSplit) {
            StageResidualWeightAndMadResidentA(
                residualWeightGm,
                residualWeightUb,
                l1ResidualA,
                l1B,
                tile,
                panel,
                tilingData.residualK,
                residualSplit);
        }
        StorePanel(outputGm, residualWeightUb, tile, panel);
    }
    pipe_barrier(PIPE_ALL);
}
