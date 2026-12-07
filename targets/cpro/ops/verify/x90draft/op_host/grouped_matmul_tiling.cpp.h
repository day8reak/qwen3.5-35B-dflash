/*!
 * \file grouped_matmul_tiling.cpp
 * \brief Tiling implementation for GroupedMatmulV555 (A8W4 MSD on Ascend 310B)
 */
 #include "grouped_matmul_tiling.h"

 #include <algorithm>
 #include <limits>
 #include "register/op_impl_registry.h"
 #include "tiling_base/tiling_base.h"
 #include "err/ops_err.h"
 
 using namespace ge;
 using namespace AscendC;
 using namespace GroupedMatmulV555;
 
 namespace optiling
 {
 #if defined(GMM_FLOOR_WEIGHT_DIRECT_B2) || \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_MIN_PAYLOAD) || \
     defined(GMM_FLOOR_WEIGHT_DIRECT_B2_K128_CONTIG) || \
     defined(GMM_FLOOR_TOTAL_GM) || \
     defined(GMM_FLOOR_TOTAL_GM_K128_CONTIG) || \
     defined(GMM_FLOOR_WEIGHT_L1_K256_STAGED) || \
     defined(GMM_FLOOR_WEIGHT_CUBE_K128_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_K128_CONTIG_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_CUBE_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_WEIGHT_L1_K256_K128_B2_CUBE_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_PHASEX_CUBE_K128_PIPELINE) || \
     defined(GMM_FLOOR_TOTAL_GM_CUBE_RADIX7_PIPELINE) || \
     defined(GMM_FLOOR_CUBE_K128) || \
     defined(GMM_FLOOR_EPILOGUE)
     // Preserve the physical N512 contract of the historical K128 floors.
     // Numerical production and current-layout modes 17/18 use N1024.
     constexpr uint32_t MAX_N_TILE = 512;
 #else
     constexpr uint32_t MAX_N_TILE = 1024;
 #endif
     constexpr uint32_t MAX_M_TILE = 16;
     constexpr uint32_t PHASE_X_K_CAP = 512;
 
     static inline uint32_t Align32Up(uint32_t a)
     {
         return (a + 31U) & ~31U;
     }
 
     static inline uint32_t AlignDown(uint32_t val, uint32_t align)
     {
         return (val / align) * align;
     }
 
     static inline uint32_t AlignUpU(uint32_t val, uint32_t align)
     {
         return ((val + align - 1) / align) * align;
     }
 
     // Nb-candidate search for the hand-written 310B MSD kernel.
     struct MsdTilingResult
     {
         uint32_t maxOneTurnToken;     // M
         uint32_t maxWeightColOneTurn; // Nb
         uint32_t totalColBatch;
         uint64_t estimatedWork;
     };
 
     static MsdTilingResult ComputeMsdTiling(
         uint32_t totalM, uint32_t groupNum, uint32_t n,
         uint32_t totalK, uint32_t kChannel,
         uint64_t ubSize, uint64_t l1Size, uint64_t l0aSize,
         uint64_t l0bSize, uint64_t l0cSize)
     {
         constexpr uint32_t ROW_ALIGN = 16;
         constexpr uint32_t COL_ALIGN = 32;
         constexpr uint64_t KERNEL_UB_LIMIT = 122880;
         uint64_t effectiveUbSize = std::min(ubSize, KERNEL_UB_LIMIT);
 
         MsdTilingResult best = {
             0, 0, 0, std::numeric_limits<uint64_t>::max()};
         uint32_t maxCandidateN = AlignDown(
             std::min(n, MAX_N_TILE), COL_ALIGN);
         for (uint32_t nb = maxCandidateN;
              nb >= COL_ALIGN; nb -= COL_ALIGN)
         {
             // The specialized pass loop has only two physical geometries:
             // four K64 passes at N1024 and the established two K128 passes
             // at N<=512. Do not let the generic candidate search manufacture
             // an unsupported intermediate width.
             if (nb > 512U && nb != 1024U)
                 continue;
             uint32_t n1024Remainder = n & 1023U;
             if (nb == 1024U &&
                 (kChannel != 256U ||
                  (n1024Remainder != 0U &&
                   n1024Remainder != 512U)))
                 continue;
             // One packed int4 weight tile resides in L0B.
             uint64_t l0bNeeded = nb == 1024U
                 ? 2ULL * 64ULL * nb / 2ULL
                 : static_cast<uint64_t>(kChannel) * nb / 2ULL;
             if (l0bNeeded > l0bSize)
                 continue;
 
             // N1024 uses the production two-plane L0C layout; its correction
             // products accumulate directly into low. The default resource
             // model is retained bit-for-bit for the established N512 path.
             uint64_t l0aBytesPerRow =
                 static_cast<uint64_t>(totalK) +
                 static_cast<uint64_t>(kChannel) / 2ULL;
             uint64_t l0cComponentCount =
                 nb == 1024U ? 2ULL : 3ULL;
             uint64_t l0cBytesPerRow =
                 l0cComponentCount *
                 static_cast<uint64_t>(nb) * sizeof(int32_t);
             uint32_t maxM = static_cast<uint32_t>(std::min(
                 l0aSize / l0aBytesPerRow,
                 l0cSize / l0cBytesPerRow));
             maxM = std::min(
                 maxM, AlignUpU(totalM, ROW_ALIGN));
             maxM = std::min(maxM, MAX_M_TILE);
             maxM = AlignDown(maxM, ROW_ALIGN);
             if (maxM < ROW_ALIGN)
                 continue;
 
             const uint32_t tryM = maxM;
 
             // L1 exactly mirrors Init(): xHigh, xLow, the valid-row ones
             // image, and two ping/pong weight tiles.
             uint64_t l1Needed =
                 static_cast<uint64_t>(tryM) * totalK +
                 static_cast<uint64_t>(kChannel) * nb;
             l1Needed +=
                 static_cast<uint64_t>(tryM) * kChannel / 2ULL;
             if (l1Needed > l1Size)
                 continue;
 
             // UB exactly mirrors InitUbBuffer().
             uint64_t outputBytes =
                 static_cast<uint64_t>(tryM) * nb * sizeof(uint16_t);
             uint64_t scaleBytes =
                 static_cast<uint64_t>(nb) * sizeof(uint64_t);
             // The production MicroAPI Phase-X path builds its nibble mask in
             // a register. The scalar epilogue reads its at-most 16 per-token
             // scales directly from GM. Neither needs persistent UB storage.
             uint64_t persistent = outputBytes + scaleBytes;
 
             // Whole-row H/L production needs 2*M*K bytes. Phase D keeps one
             // raw int32 tile and the packed-scale pong; its old second int32
             // tile and bank pad are dead in the FP16 production consumer.
             uint64_t phaseX =
                 2ULL * tryM * totalK;
             uint64_t phaseD =
                 static_cast<uint64_t>(tryM) * nb * sizeof(int32_t) +
                 scaleBytes;
             uint64_t compactScaleBytes =
                 2ULL * static_cast<uint64_t>(nb) * sizeof(float);
             uint64_t ubNeeded =
                 persistent + std::max(phaseX, phaseD) +
                 compactScaleBytes;
             if (ubNeeded > effectiveUbSize)
                 continue;
 
             uint32_t colBatches = (n + nb - 1U) / nb;
             // Runtime group counts are unavailable to the tiler. This is a
             // conservative estimate of total M tiles including expert
             // boundary tails, then multiplied by N batches.
             uint64_t estimatedMTiles =
                 (totalM + tryM - 1U) / tryM +
                 (groupNum > 0U ? groupNum - 1ULL : 0ULL);
             uint64_t work =
                 estimatedMTiles * static_cast<uint64_t>(colBatches);
             if (work < best.estimatedWork ||
                 (work == best.estimatedWork &&
                  (colBatches < best.totalColBatch ||
                   (colBatches == best.totalColBatch &&
                    tryM > best.maxOneTurnToken))))
             {
                 best = {tryM, nb, colBatches, work};
             }
         }
         return best;
     }
 
     static inline uint32_t ChooseBaseN(uint32_t n)
     {
         if (n >= 256U)
             return 256U;
         if (n >= 128U)
             return 128U;
         uint32_t rounded = (n + 15U) & ~15U;
         return rounded < 64U ? 64U : rounded;
     }
 
     static inline uint32_t ChooseBaseM(uint32_t m, uint32_t groupNum,
                                        uint32_t aicNum, bool doubleLCM)
     {
         uint32_t maxBaseM = doubleLCM ? 64U : 128U;
         uint32_t m2 = m * 2U;
         if (m2 <= 32U)
             return std::min(32U, maxBaseM);
         if (m2 <= 64U)
             return std::min(64U, maxBaseM);
         uint32_t baseM = maxBaseM;
         while (baseM > 32U)
         {
             uint64_t mTiles = static_cast<uint64_t>(CeilDiv(m2, baseM)) * groupNum;
             if (mTiles >= aicNum)
                 break;
             baseM /= 2U;
         }
         return baseM;
     }
 
     ASCENDC_EXTERN_C ge::graphStatus GetCompileInfo(gert::TilingContext *context, GMMCompileInfo *compileInfoPtr)
     {
         OP_CHECK_NULL_WITH_CONTEXT(context, context);
         fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
         OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
         OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
 
         auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
         compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
         compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
         compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
 
         OP_CHECK_IF((compileInfoPtr->aicNum == 0 || compileInfoPtr->aivNum == 0 || compileInfoPtr->ubSize == 0 ||
                      compileInfoPtr->l1Size == 0 || compileInfoPtr->l0CSize == 0 || compileInfoPtr->l0ASize == 0 ||
                      compileInfoPtr->l0BSize == 0),
                     OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                                 "platform info is invalid, aicNum=%u, aivNum=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                                                 compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize, compileInfoPtr->l1Size,
                                                 compileInfoPtr->l0CSize, compileInfoPtr->l0ASize, compileInfoPtr->l0BSize),
                     return ge::GRAPH_FAILED);
 
         OP_LOGI(context->GetNodeName(), "GMM parse compile info success, soc: %d",
                 static_cast<int>(compileInfoPtr->socVersion));
         return ge::GRAPH_SUCCESS;
     }
 
     ASCENDC_EXTERN_C ge::graphStatus TilingGMM(gert::TilingContext *context)
     {
         OP_CHECK_NULL_WITH_CONTEXT(context, context);
         auto xTensor = context->GetInputShape(X_INDEX);
         OP_CHECK_NULL_WITH_CONTEXT(context, xTensor);
         auto w0Tensor = context->GetInputShape(WEIGHT_INDEX);
         OP_CHECK_NULL_WITH_CONTEXT(context, w0Tensor);
         auto groupListTensor = context->GetInputShape(GROUPLIST_INDEX);
         auto perTokenScaleTensor = context->GetInputShape(PER_TOKEN_SCALE_INDEX);
         auto yDesc = context->GetOutputDesc(Y_INDEX);
         OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
 
         GMMCompileInfo compileInfo;
         if (GetCompileInfo(context, &compileInfo) != ge::GRAPH_SUCCESS)
         {
             return ge::GRAPH_FAILED;
         }
 
         const uint32_t aicNum = compileInfo.aicNum;
         if (aicNum == 0U)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: No AI Cores found.");
             return ge::GRAPH_FAILED;
         }
 
         if (groupListTensor == nullptr)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: group_list is required for grouped execution.");
             return ge::GRAPH_FAILED;
         }
         if (perTokenScaleTensor == nullptr)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: per_token_scale is required.");
             return ge::GRAPH_FAILED;
         }
 
         if (groupListTensor->GetStorageShape().GetDimNum() != 1U)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: expected group_list rank=1 [groupNum].");
             return ge::GRAPH_FAILED;
         }
         if (perTokenScaleTensor->GetStorageShape().GetDimNum() != 1U)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: expected per_token_scale rank=1 [m].");
             return ge::GRAPH_FAILED;
         }
 
         // Get shapes: x=[totalM, K], weight dim(0)=groupNum
         // Note: weight storage shape layout varies across metadata variants (B32, transposed, etc.)
         // so N is derived from scale tensor, not weight.
         const uint32_t m = xTensor->GetStorageShape().GetDim(0);
         const uint32_t k = xTensor->GetStorageShape().GetDim(1);
         const uint32_t groupNum = w0Tensor->GetStorageShape().GetDim(0);
         const uint32_t groupListDim0 = groupListTensor->GetStorageShape().GetDim(0);
         const uint32_t perTokenScaleDim0 = perTokenScaleTensor->GetStorageShape().GetDim(0);
         // Scale shape: [groupNum, quantGroupNum, N]
         auto scaleTensor = context->GetInputShape(SCALE_INDEX);
         OP_CHECK_NULL_WITH_CONTEXT(context, scaleTensor);
         if (scaleTensor->GetStorageShape().GetDimNum() != 3U)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: expected scale rank=3 [groupNum, quantGroupNum, N].");
             return ge::GRAPH_FAILED;
         }
         const uint32_t n = scaleTensor->GetStorageShape().GetDim(2);
         const uint32_t quantGroupNum = scaleTensor->GetStorageShape().GetDim(1);
         const uint32_t scaleGroupNum = scaleTensor->GetStorageShape().GetDim(0);
 
         if (m == 0U || k == 0U || groupNum == 0U)
         {
             OP_LOGE(context->GetNodeName(),
                     "GMM_tiling: m, k and groupNum must be positive, got m=%u, k=%u, groupNum=%u.",
                     m, k, groupNum);
             return ge::GRAPH_FAILED;
         }
         if (scaleGroupNum != groupNum)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: scale group dim (%u) must equal weight group dim (%u).",
                     scaleGroupNum, groupNum);
             return ge::GRAPH_FAILED;
         }
         if (groupListDim0 != groupNum)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: group_list dim0 (%u) must equal groupNum (%u).",
                     groupListDim0, groupNum);
             return ge::GRAPH_FAILED;
         }
         if (perTokenScaleDim0 != m)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: per_token_scale dim0 (%u) must equal m (%u).",
                     perTokenScaleDim0, m);
             return ge::GRAPH_FAILED;
         }
 
         if (quantGroupNum == 0U || k % quantGroupNum != 0U)
         {
             OP_LOGE(context->GetNodeName(),
                     "GMM_tiling: k should be divisible by quantGroupNum, but now k=%u and quantGroupNum=%u",
                     k, quantGroupNum);
             return ge::GRAPH_FAILED;
         }
         const uint32_t quantGroupSize = k / quantGroupNum;
         if (quantGroupSize % 64U != 0U)
         {
             OP_LOGE(context->GetNodeName(),
                     "GMM_tiling: quantGroupSize (%u) must be divisible by 64 for I4ZN.", quantGroupSize);
             return ge::GRAPH_FAILED;
         }
         if (n == 0U || n % 32U != 0U)
         {
             OP_LOGE(context->GetNodeName(),
                     "GMM_tiling: n (%u) must be a positive multiple of 32.", n);
             return ge::GRAPH_FAILED;
         }
         constexpr uint32_t K_UNIT = 64;
         if (k % K_UNIT != 0)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: k should be divisible by 64, but now k=%u", k);
             return ge::GRAPH_FAILED;
         }
         constexpr uint32_t MAX_K = 18432;
         if (k > MAX_K)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: K should be <= 18432, but now is %u", k);
             return ge::GRAPH_FAILED;
         }
 
         // Check offset input
         uint32_t withOffset = 0;
 
         // MSD tiling parameters
         constexpr uint32_t cvParallNum = 4;
         constexpr uint32_t THIRTY_TWO = 32;
         // These fields remain in the shared tiling ABI but are not consumed by
         // the direct mad_s4 kernel. Its actual Ascend310B resource limits are
         // computed exactly by ComputeMsdTiling() below.
         // mmadOutBuf_: baseM × align32(baseN) × 4 (up to 64 KB for C1 configs)
         // Total: 29 × ubCalSize + mmadReserve + ~10 KB ≤ 256 KB
         // With mmadReserve ≈ 64KB: ubCalSize ≤ (256-64-10)*1024/29 ≈ 6427
         constexpr uint32_t UBCALSIZE = 16U * 256U; // legacy ABI field
         constexpr uint32_t UBRESTBYTES = 9U * 16U * 256U; // 36864
 
         uint32_t A8W4_MSD_BASE_N = ChooseBaseN(n);
         constexpr bool doubleLCM = true;
         uint32_t A8W4_MSD_BASE_M = ChooseBaseM(m, groupNum, aicNum, doubleLCM);
 
         // baseK must match the actual K per matmul iteration (= quantGroupSize).
         // The kernel loops K in quantGroupSize chunks with per-group dequant scales.
         const uint32_t A8W4_MSD_BASE_K = quantGroupSize;
 
         // X tile caching: allocate quantGroupNum indexed A1 slots (instead of 2 ping-pong)
         // so preprocessed X persists across N-tiles with same mIdx, eliminating redundant
         // nibble extraction. Enable only when:
         // (1) quantGroupNum > 2 (for <=2, 2-buffer ping-pong already retains all K-tiles),
         // (2) N has multiple tiles (tileN > 1, otherwise no reuse),
         // (3) L1 budget has margin after accounting X+W buffers.
         const uint32_t xSlotSize = Align32Up(A8W4_MSD_BASE_M * quantGroupSize);
         const uint32_t wSlotSize = Align32Up(A8W4_MSD_BASE_N * quantGroupSize);
         const uint64_t xCacheBudget = static_cast<uint64_t>(quantGroupNum) * xSlotSize;
         const uint64_t wBudget = 2ULL * wSlotSize;
         const uint64_t tileN = CeilDiv(static_cast<uint64_t>(n), static_cast<uint64_t>(A8W4_MSD_BASE_N));
         // Keep 20% L1 reserve for matmul internals / safety headroom.
         const uint64_t l1UsableBudget = static_cast<uint64_t>(compileInfo.l1Size * 8ULL / 10ULL);
         const uint32_t enableXTileCache =
             (quantGroupNum > 2U && tileN > 1ULL && (xCacheBudget + wBudget) <= l1UsableBudget) ? 1U : 0U;
 
         // Populate the legacy TCubeTiling ABI member (unused by direct mad_s4).
         matmul_tiling::PlatformInfo platformInfo;
         platformInfo.socVersion = compileInfo.socVersion;
         platformInfo.l1Size = compileInfo.l1Size;
         platformInfo.l0CSize = compileInfo.l0CSize;
         platformInfo.ubSize = compileInfo.ubSize;
         platformInfo.l0ASize = compileInfo.l0ASize;
         platformInfo.l0BSize = compileInfo.l0BSize;
 
         matmul_tiling::MultiCoreMatmulTiling mm(platformInfo);
         mm.SetAType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
                     matmul_tiling::DataType::DT_INT8, false);
         mm.SetBType(matmul_tiling::TPosition::A1, matmul_tiling::CubeFormat::ND,
                     matmul_tiling::DataType::DT_INT8, false);
         mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                     matmul_tiling::DataType::DT_INT32);
         mm.SetBias(false);
         mm.SetOrgShape(A8W4_MSD_BASE_M, n, k);
         mm.SetShape(A8W4_MSD_BASE_M, A8W4_MSD_BASE_N, k);
         mm.SetFixSplit(A8W4_MSD_BASE_M, A8W4_MSD_BASE_N, A8W4_MSD_BASE_K);
 
         GMMTilingDataV555 tilingData;
         if (mm.GetTiling(tilingData.mmTilingData) == -1)
         {
             OP_LOGE(context->GetNodeName(), "GMM_tiling: GetTiling mmTilingData failed.");
             return ge::GRAPH_FAILED;
         }
 
         // Override some tiling parameters
         tilingData.mmTilingData.set_dbL0C(1); // legacy ABI field; the direct kernel uses one L0C
         // stepKa/stepKb: number of K-fractal sub-steps per tile iteration.
         // Each step covers 32 int8 elements (one cube fractal in K dimension).
         // Cap at 4 to avoid exceeding the 64 KiB L0A/L0B capacity.
         constexpr uint32_t K_FRACTAL_INT8 = 32U;
         const uint32_t stepK = std::min(4U, std::max(1U, quantGroupSize / K_FRACTAL_INT8));
         constexpr uint32_t EIGHT = 8;
         tilingData.mmTilingData.set_stepKa(stepK);
         tilingData.mmTilingData.set_stepKb(stepK);
         tilingData.mmTilingData.set_depthA1(EIGHT);
         tilingData.mmTilingData.set_depthB1(EIGHT);
         tilingData.mmTilingData.set_stepM(1);
         tilingData.mmTilingData.set_stepN(1);
 
         // Estimate useful tile parallelism and avoid over-launching cores on small workloads.
         const uint64_t totalM2 = static_cast<uint64_t>(m) * 2ULL;
         const uint64_t tileM = CeilDiv(totalM2, static_cast<uint64_t>(A8W4_MSD_BASE_M));
         const uint64_t estTileCount = tileM * tileN * static_cast<uint64_t>(groupNum);
         const uint32_t usedCoreNum = static_cast<uint32_t>(
             std::max<uint64_t>(1ULL, std::min<uint64_t>(static_cast<uint64_t>(aicNum), estTileCount)));
 
         // Set base params
         tilingData.gmmBaseParams.set_coreNum(usedCoreNum);
         tilingData.gmmBaseParams.set_groupNum(groupNum);
         tilingData.gmmBaseParams.set_totalInGroup(m);
         tilingData.gmmBaseParams.set_k(k);
         tilingData.gmmBaseParams.set_n(n);
         tilingData.gmmBaseParams.set_vBaseM(THIRTY_TWO);
         tilingData.gmmBaseParams.set_ubCalSize(UBCALSIZE);
         tilingData.gmmBaseParams.set_ubRestBytes(UBRESTBYTES);
         tilingData.gmmBaseParams.set_parallNum(cvParallNum);
         tilingData.gmmBaseParams.set_quantGroupNum(quantGroupNum);
         tilingData.gmmBaseParams.set_m(m);
         tilingData.gmmBaseParams.set_withOffset(withOffset);
         tilingData.gmmBaseParams.set_groupType(NO_SPLIT);
         tilingData.gmmBaseParams.set_groupListType(1); // count type
         tilingData.gmmBaseParams.set_singleWeight(1);
         tilingData.gmmBaseParams.set_singleX(1);
         tilingData.gmmBaseParams.set_singleY(1);
         // Detect bias input: check if bias tensor exists and has valid shape
         uint32_t hasBias = 0;
         tilingData.gmmBaseParams.set_hasBias(hasBias);
         tilingData.gmmBaseParams.set_isPreTiling(0);
         tilingData.gmmBaseParams.set_isOutputDisableL2Cache(0);
         tilingData.gmmBaseParams.set_enableXTileCache(enableXTileCache);
 
         // MSD tiling: compute optimal (M, Nb) via Nb-candidate search
         MsdTilingResult msd = ComputeMsdTiling(
             m, groupNum, n, k, quantGroupSize,
             compileInfo.ubSize, compileInfo.l1Size,
             compileInfo.l0ASize, compileInfo.l0BSize,
             compileInfo.l0CSize);
         if (msd.maxOneTurnToken == 0U ||
             msd.maxWeightColOneTurn == 0U)
         {
             OP_LOGE(context->GetNodeName(),
                     "GMM_tiling: no legal MSD tile for m=%u, k=%u, n=%u, qgs=%u.",
                     m, k, n, quantGroupSize);
             return ge::GRAPH_FAILED;
         }
         tilingData.gmmBaseParams.set_maxOneTurnToken(msd.maxOneTurnToken);
         tilingData.gmmBaseParams.set_maxWeightColOneTurn(msd.maxWeightColOneTurn);
         tilingData.gmmBaseParams.set_totalColBatch(msd.totalColBatch);
         tilingData.gmmBaseParams.set_useDoubleRaw(1U);
 
         context->SetBlockDim(usedCoreNum);
         context->SetScheduleMode(1); // Retain the established operator schedule mode.
 
         tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                                 context->GetRawTilingData()->GetCapacity());
         context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
 
         // Workspace calculation (GM):
         // no full-X staging; X int8->(high,low) split and row-sum are fused per tile on-chip.
         // Note: no full unpacked-weights GM workspace; weight int4->int8 unpack is on-the-fly into on-chip memory.
         // No user GM workspace is required by the optimized kernel.
         size_t *workspaces = context->GetWorkspaceSizes(1);
         OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
         workspaces[0] = SYS_WORKSPACE_SIZE;
 
         OP_LOGI(context->GetNodeName(),
                 "GMM_tiling: m=%u, k=%u, n=%u, groupNum=%u, quantGroupNum=%u, qgs=%u, "
                 "hasBias=%u, withOffset=%u, "
                 "MSD(M=%u, Nb=%u, CB=%u, dblRaw=%u), "
                 "baseM=%u, baseN=%u, baseK=%u, stepK=%u, cores=%u, tiles=%lu, doubleLCM=%d, xCache=%u, ws=%zu",
                 m, k, n, groupNum, quantGroupNum, quantGroupSize,
                 hasBias, withOffset,
                 msd.maxOneTurnToken, msd.maxWeightColOneTurn, msd.totalColBatch,
                 1U,
                 A8W4_MSD_BASE_M, A8W4_MSD_BASE_N, A8W4_MSD_BASE_K, stepK, usedCoreNum,
                 static_cast<unsigned long>(estTileCount), static_cast<int>(doubleLCM),
                 enableXTileCache, workspaces[0]);
 
         return ge::GRAPH_SUCCESS;
     }
 
     ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForGMM(gert::TilingParseContext *context)
     {
         OP_CHECK_NULL_WITH_CONTEXT(context, context);
         fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
         OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
         auto compileInfoPtr = context->GetCompiledInfo<GMMCompileInfo>();
         OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
 
         auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
         compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
         compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
         compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);
 
         OP_CHECK_IF((compileInfoPtr->aicNum == 0 || compileInfoPtr->aivNum == 0 || compileInfoPtr->ubSize == 0 ||
                      compileInfoPtr->l1Size == 0 || compileInfoPtr->l0CSize == 0 || compileInfoPtr->l0ASize == 0 ||
                      compileInfoPtr->l0BSize == 0),
                     OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                                 "platform info is invalid, aicNum=%u, aivNum=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                                                 compileInfoPtr->aicNum, compileInfoPtr->aivNum, compileInfoPtr->ubSize, compileInfoPtr->l1Size,
                                                 compileInfoPtr->l0CSize, compileInfoPtr->l0ASize, compileInfoPtr->l0BSize),
                     return ge::GRAPH_FAILED);
 
         OP_LOGI(context->GetNodeName(), "GMM parse compile info success, soc: %d",
                 static_cast<int>(compileInfoPtr->socVersion));
         return ge::GRAPH_SUCCESS;
     }
 
 } // namespace optiling
 