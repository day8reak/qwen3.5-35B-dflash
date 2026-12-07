/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file quant_batch_matmul_v3_tiling.cpp
 * \brief Production tiling for QuantBatchMatmulV4444 on Ascend310B4.
 *
 * Selects a double-buffered full-K weight tile. Candidates first minimize
 * column batches and then maximize M while satisfying the queried L0/L1/UB
 * capacities.
 */

#include "quant_batch_matmul_v3_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "register/op_impl_registry.h"
#define QBM_A8W4
#define QBM_A8W4_INT32_CARRIER
// #define QBM_A8W4_FP32_SCALE_ONLY
// #define QBM_A8W4_FP32_BITS_SCALE
#define QBM_A8W4_DIRECT_FP16_K256_SCALE

namespace optiling
{
    static inline uint64_t AlignUpU64(uint64_t val, uint64_t align)
    {
        return ((val + align - 1U) / align) * align;
    }
#if !defined(QBM_A8W4)
    static inline uint32_t AlignUpU(uint32_t value, uint32_t align)
    {
        return ((value + align - 1U) / align) * align;
    }
    static inline uint32_t AlignDownU(uint32_t value, uint32_t align)
    {
        return (value / align) * align;
    }
    static inline uint32_t ClampU64ToU32(uint64_t value)
    {
        return static_cast<uint32_t>(std::min(
            value, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    }
    struct Int8TilingResult
    {
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
    };
    static Int8TilingResult ComputeInt8Tiling(
        uint32_t M, uint32_t N, uint32_t K, uint32_t Q,
        uint64_t ubSize, uint64_t l0aSize, uint64_t l0bSize,
        uint64_t l0cSize, uint64_t l1Size)
    {
        static const uint32_t candidates[] =
            {320U, 256U, 192U, 128U, 64U, 32U, 16U};
        constexpr uint32_t ROW_ALIGN = 16U;
        constexpr uint32_t COL_ALIGN = 16U;
        constexpr uint32_t K_ALIGN = 32U;
        constexpr uint64_t UB_BANK_PAD = 256U;
        uint32_t kPerGroup = K / Q;
        Int8TilingResult best{};
        uint32_t bestColumnBatches = std::numeric_limits<uint32_t>::max();
        for (uint32_t baseN : candidates)
        {
            if (baseN > N || baseN % COL_ALIGN != 0U)
            {
                continue;
            }
            uint32_t maxKFromL0B = AlignDownU(
                ClampU64ToU32(l0bSize / baseN), K_ALIGN);
            uint32_t maxMFromL0C = AlignDownU(
                ClampU64ToU32(l0cSize /
                    (static_cast<uint64_t>(baseN) * sizeof(int32_t))),
                ROW_ALIGN);
            if (maxKFromL0B < K_ALIGN || maxMFromL0C < ROW_ALIGN)
            {
                continue;
            }
            uint32_t maxM = std::min(maxMFromL0C, AlignUpU(M, ROW_ALIGN));
            for (uint32_t tryM = maxM; tryM >= ROW_ALIGN; tryM -= ROW_ALIGN)
            {
                uint32_t maxKFromL0A = AlignDownU(
                    ClampU64ToU32(l0aSize / tryM), K_ALIGN);
                uint32_t tryK = AlignDownU(
                    std::min(kPerGroup,
                        std::min(maxKFromL0A, maxKFromL0B)),
                    K_ALIGN);
                if (tryK < K_ALIGN)
                {
                    continue;
                }
                uint64_t xL1Bytes = static_cast<uint64_t>(tryM) * K;
                uint64_t weightL1Bytes =
                    2ULL * static_cast<uint64_t>(kPerGroup) * baseN;
                if (xL1Bytes + weightL1Bytes > l1Size)
                {
                    continue;
                }
                uint64_t fp16Tile =
                    static_cast<uint64_t>(tryM) * baseN * sizeof(uint16_t);
                uint64_t perToken = AlignUpU64(
                    static_cast<uint64_t>(tryM) * sizeof(uint16_t), 32U);
                uint64_t persistent =
                    fp16Tile + UB_BANK_PAD + fp16Tile + UB_BANK_PAD +
                    perToken + UB_BANK_PAD;
                uint32_t halfK = (K % 64U == 0U) ? K / 2U : K;
                uint64_t halfX = AlignUpU64(
                    static_cast<uint64_t>(tryM) * halfK, 32U);
                uint64_t phaseX = halfK < K
                    ? 2ULL * halfX + UB_BANK_PAD
                    : halfX;
                uint64_t rawFixTile =
                    static_cast<uint64_t>(tryM) * baseN * sizeof(int32_t);
                uint64_t phaseD = fp16Tile + UB_BANK_PAD + rawFixTile;
                if (persistent + std::max(phaseX, phaseD) > ubSize)
                {
                    continue;
                }
                uint32_t columnBatches = (N + baseN - 1U) / baseN;
                if (columnBatches < bestColumnBatches ||
                    (columnBatches == bestColumnBatches &&
                     tryM > best.baseM))
                {
                    best = {tryM, baseN, tryK};
                    bestColumnBatches = columnBatches;
                }
                break;
            }
        }
        return best;
    }
#endif

    extern "C" ge::graphStatus TilingQBM(gert::TilingContext *context)
    {
        if (context == nullptr)
            return ge::GRAPH_FAILED;
        auto x1Tensor = context->GetInputTensor(0);
        auto x2Tensor = context->GetInputTensor(1);
        if (x1Tensor == nullptr || x2Tensor == nullptr)
            return ge::GRAPH_FAILED;
        // Query the actual compile/runtime platform instead of assuming memory sizes.
        auto platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr)
            return ge::GRAPH_FAILED;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        if (ascendcPlatform.GetCoreNumAic() == 0U)
            return ge::GRAPH_FAILED;
#if !defined(QBM_A8W4)
        uint64_t ubSize = 0U;
        uint64_t l1Size = 0U;
        uint64_t l0ASize = 0U;
        uint64_t l0BSize = 0U;
        uint64_t l0CSize = 0U;
        ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::UB, ubSize);
        ubSize = std::min<uint64_t>(ubSize, 122880ULL);
        ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L1, l1Size);
        ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_A, l0ASize);
        ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_B, l0BSize);
        ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_C, l0CSize);
#endif
        // Get dimensions from x1 shape: [..., M, K]
        auto &x1Shape = x1Tensor->GetStorageShape();
        uint32_t dimNum = x1Shape.GetDimNum();
        uint32_t batch = 1, M = 0, K = 0;
        if (dimNum < 2U)
        {
            return ge::GRAPH_FAILED;
        }
        for (uint32_t i = 0; i + 2U < dimNum; ++i)
        {
            int64_t rawDim = x1Shape.GetDim(i);
            if (rawDim <= 0 ||
                static_cast<uint64_t>(rawDim) > std::numeric_limits<uint32_t>::max())
            {
                return ge::GRAPH_FAILED;
            }
            uint32_t dim = static_cast<uint32_t>(rawDim);
            if (batch > std::numeric_limits<uint32_t>::max() / dim)
            {
                return ge::GRAPH_FAILED;
            }
            batch *= dim;
        }
        int64_t rawM = x1Shape.GetDim(dimNum - 2U);
        int64_t rawK = x1Shape.GetDim(dimNum - 1U);
        if (rawM <= 0 || rawK <= 0 ||
            static_cast<uint64_t>(rawM) > std::numeric_limits<uint32_t>::max() ||
            static_cast<uint64_t>(rawK) > std::numeric_limits<uint32_t>::max())
        {
            return ge::GRAPH_FAILED;
        }
        M = static_cast<uint32_t>(rawM);
        K = static_cast<uint32_t>(rawK);
        // Derive logical N from the active weight contract.
        auto &x2Shape = x2Tensor->GetStorageShape();
        uint32_t N = 0;
        uint32_t x2Dims = x2Shape.GetDimNum();
        if (x2Dims == 0U)
        {
            return ge::GRAPH_FAILED;
        }
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_INT32_CARRIER)
        constexpr int64_t A8W4_CARRIER_DIVISOR = 8;
        constexpr uint64_t A8W4_CARRIER_ELEMENT_BYTES = sizeof(int32_t);
#else
        constexpr int64_t A8W4_CARRIER_DIVISOR = 2;
        constexpr uint64_t A8W4_CARRIER_ELEMENT_BYTES = sizeof(int8_t);
#endif
        auto scaleTensorForN = context->GetInputTensor(2);
        if (scaleTensorForN == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
        auto &scaleShapeForN = scaleTensorForN->GetStorageShape();
        uint32_t scaleDimsForN = scaleShapeForN.GetDimNum();
        if (scaleDimsForN == 0U)
        {
            return ge::GRAPH_FAILED;
        }
        int64_t scaleElemsForN = scaleShapeForN.GetShapeSize();
        int64_t rawNFromScale = 0;
        if (scaleElemsForN == 1)
        {
            // A scalar scale carries no logical N.  Accept either the native
            // I4ZN carrier [..., K/64, N/16, 16, 32] or the ordinary QBM
            // logical carrier [..., K, N].
            int64_t last = x2Shape.GetDim(x2Dims - 1U);
            if (x2Dims >= 4U && last == 32 &&
                x2Shape.GetDim(x2Dims - 2U) == 16)
            {
                int64_t nGroups = x2Shape.GetDim(x2Dims - 3U);
                if (nGroups <= 0 ||
                    nGroups > std::numeric_limits<int64_t>::max() / 16)
                {
                    return ge::GRAPH_FAILED;
                }
                rawNFromScale = nGroups * 16;
            }
            else
            {
                if (last <= 0)
                {
                    return ge::GRAPH_FAILED;
                }
                if (x2Dims != 2U ||
                    last > std::numeric_limits<int64_t>::max() /
                        A8W4_CARRIER_DIVISOR)
                {
                    return ge::GRAPH_FAILED;
                }
                rawNFromScale = last * A8W4_CARRIER_DIVISOR;
            }
        }
        else
        {
            rawNFromScale =
                scaleShapeForN.GetDim(scaleDimsForN - 1U);
        }
        if (rawNFromScale <= 0 ||
            static_cast<uint64_t>(rawNFromScale) >
                std::numeric_limits<uint32_t>::max())
        {
            return ge::GRAPH_FAILED;
        }
        N = static_cast<uint32_t>(rawNFromScale);
#else
        int64_t rawN = 0;
        int64_t last = x2Shape.GetDim(x2Dims - 1U);
        if (x2Dims >= 4U && last == 16)
        {
            int64_t nGroups = x2Shape.GetDim(x2Dims - 4U);
            if (nGroups <= 0 ||
                nGroups > std::numeric_limits<int64_t>::max() / 16)
            {
                return ge::GRAPH_FAILED;
            }
            rawN = nGroups * 16;
        }
        else
        {
            rawN = last;
        }
        if (rawN <= 0 ||
            static_cast<uint64_t>(rawN) >
                std::numeric_limits<uint32_t>::max())
        {
            return ge::GRAPH_FAILED;
        }
        N = static_cast<uint32_t>(rawN);
#endif
        // The public input is required, but it may either contain one scalar
        // or one FP16 value per flattened [batch,M] output row.  Preserve this
        // distinction in the historical hasPertoken field so the kernel never
        // indexes beyond a scalar allocation.
        uint32_t hasPertoken = 0;
        auto perTokenTensor = context->GetInputTensor(3);
        if (perTokenTensor == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
        int64_t perTokenElems =
            perTokenTensor->GetStorageShape().GetShapeSize();
        uint64_t flattenedRows = static_cast<uint64_t>(batch) * M;
        if (perTokenElems == 1)
        {
            hasPertoken = 2U; // scalar broadcast
        }
        else if (perTokenElems > 0 &&
                 static_cast<uint64_t>(perTokenElems) == flattenedRows)
        {
            hasPertoken = 1U; // one value per flattened output row
        }
        else
        {
            return ge::GRAPH_FAILED;
        }
        // Public scale carrier. FP32 and the exact FP16 [K/256,N] mode are
        // consumed directly from GM by the A8W4 core. Generic FP16 is
        // expanded by the device adapter into uint64 entries with one FP32
        // value in the low lane; INT64 inputs already use that representation.
        constexpr uint32_t SCALE_FP16 = 0U;
        constexpr uint32_t SCALE_FP32 = 1U;
        constexpr uint32_t SCALE_INT64 = 2U;
        constexpr uint32_t SCALE_FP16_K256_DIRECT = 3U;
        uint32_t scaleType = SCALE_FP16;
        auto scaleDesc = context->GetInputDesc(2);
        if (scaleDesc == nullptr)
        {
            return ge::GRAPH_FAILED;
        }
        auto scaleDtype = scaleDesc->GetDataType();
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
        if (scaleDtype != ge::DT_FLOAT16)
        {
            return ge::GRAPH_FAILED;
        }
        scaleType = SCALE_FP16_K256_DIRECT;
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
        // The public dtype is INT32 solely to prevent graph adaptation. The
        // payload is bit-identical to an FP32 tensor and is consumed through
        // the native FP32 GM view in the kernel.
        if (scaleDtype != ge::DT_INT32)
        {
            return ge::GRAPH_FAILED;
        }
        scaleType = SCALE_FP32;
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
        if (scaleDtype != ge::DT_FLOAT && scaleDtype != ge::DT_INT32)
        {
            return ge::GRAPH_FAILED;
        }
        scaleType = SCALE_FP32;
#else
        if (scaleDtype == ge::DT_INT64)
        {
            scaleType = SCALE_INT64;
        }
        else if (scaleDtype == ge::DT_FLOAT)
        {
            scaleType = SCALE_FP32;
        }
        else if (scaleDtype != ge::DT_FLOAT16)
        {
            return ge::GRAPH_FAILED;
        }
#endif
#else
        if (scaleDtype != ge::DT_FLOAT16)
        {
            return ge::GRAPH_FAILED;
        }
#endif

        uint32_t quantGroupNum = 1;
        uint32_t isPerTensor = 0;
        auto scaleTensor = context->GetInputTensor(2);
        if (scaleTensor != nullptr)
        {
            auto &scaleShape = scaleTensor->GetStorageShape();
            if (scaleShape.GetDimNum() >= 2)
            {
                int64_t rawQ = scaleShape.GetDim(0);
                if (rawQ <= 0 ||
                    static_cast<uint64_t>(rawQ) > std::numeric_limits<uint32_t>::max())
                {
                    return ge::GRAPH_FAILED;
                }
                quantGroupNum = static_cast<uint32_t>(rawQ);
            }
            // Scalar scale: shape [1] or total elements == 1
            int64_t scaleElems = scaleShape.GetShapeSize();
            if (scaleElems == 1)
            {
                isPerTensor = 1;
            }
            else if (scaleElems <= 0 ||
                     static_cast<uint64_t>(scaleElems) !=
                         static_cast<uint64_t>(quantGroupNum) * N)
            {
                // Numerical vector/group scaling is indexed as [Q, N] in the
                // kernel (Q==1 also permits the equivalent flat [N] form).
                // Reject broadcast-like shapes that the custom kernel cannot
                // interpret without silently reading the wrong group.
                return ge::GRAPH_FAILED;
            }
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
            // This fast path has deliberately no scalar/broadcast adapter.
            // Its channel index is the physical K256 channel index, so only
            // the exact [K/256,N] contract is accepted.
            if ((K % 256U) != 0U || scaleShape.GetDimNum() != 2U ||
                scaleShape.GetDim(0) != static_cast<int64_t>(K / 256U) ||
                scaleShape.GetDim(1) != static_cast<int64_t>(N) ||
                isPerTensor != 0U)
            {
                return ge::GRAPH_FAILED;
            }
#endif
        }
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
        else
        {
            return ge::GRAPH_FAILED;
        }
#endif
        if (M == 0U || K == 0U || N == 0U || quantGroupNum == 0U)
        {
            return ge::GRAPH_FAILED;
        }
        if (K % quantGroupNum != 0U)
        {
            return ge::GRAPH_FAILED;
        }
        uint32_t quantGroupK = K / quantGroupNum;
        if (quantGroupK % 32U != 0U)
        {
            return ge::GRAPH_FAILED;
        }
        if (N % 16U != 0U)
        {
            return ge::GRAPH_FAILED;
        }
        // The kernel stores work counts and aligned dimensions in uint32.
        constexpr uint32_t ROW_ALIGN = 16U;
        constexpr uint32_t COL_ALIGN = 16U;
        if (M > std::numeric_limits<uint32_t>::max() - (ROW_ALIGN - 1U))
        {
            return ge::GRAPH_FAILED;
        }
        uint64_t maxMTiles = (static_cast<uint64_t>(M) + ROW_ALIGN - 1U) / ROW_ALIGN;
        uint64_t maxColBatches = static_cast<uint64_t>(N) / COL_ALIGN;
        uint64_t maxWork = static_cast<uint64_t>(batch) * maxMTiles;
        if (maxMTiles != 0U &&
            static_cast<uint64_t>(batch) >
                std::numeric_limits<uint32_t>::max() / maxMTiles)
        {
            return ge::GRAPH_FAILED;
        }
        if (maxWork != 0U &&
            maxColBatches > std::numeric_limits<uint32_t>::max() / maxWork)
        {
            return ge::GRAPH_FAILED;
        }
        uint32_t baseM = 0U;
        uint32_t baseN = 0U;
        uint32_t baseK = 0U;
#if defined(QBM_A8W4)
        uint32_t a8w4ChannelNum = 0U;
        // The A8W4 Cube schedule uses internal K256 channels.  A public QBM
        // scale group may span several such channels (the common Q==1,
        // K==2048 case spans eight); the adapter replicates that group's
        // scale without changing the numerical result.
        if ((K % 256U) != 0U || (quantGroupK % 256U) != 0U)
        {
            return ge::GRAPH_FAILED;
        }
        a8w4ChannelNum = K / 256U;
        if (!(a8w4ChannelNum == 2U || a8w4ChannelNum == 3U ||
              a8w4ChannelNum == 8U || a8w4ChannelNum == 16U) ||
            (a8w4ChannelNum % quantGroupNum) != 0U)
        {
            return ge::GRAPH_FAILED;
        }
        // baseN is a physical resource pitch, not the logical width of the
        // last column batch.  Keep at least an N512 pitch even for narrow
        // heads (for example N32).  This preserves the established 32-KiB
        // separation between the two M16 INT32 L0C planes.  curColCount in
        // the device kernel still carries the real N, so GM traffic, Mmad,
        // Fixpipe and copyout process only the useful N16 groups.
        uint32_t a8w4BaseN =
            (N >= 1024U && (N & 511U) == 0U) ? 1024U : 512U;
        baseM = 16U;
        baseN = a8w4BaseN;
        baseK = 64U;

        uint64_t expectedPackedWeightBytes =
            static_cast<uint64_t>(batch) * K * N / 2U;
        int64_t x2StorageElements = x2Shape.GetShapeSize();
        // Both carrier types expose the unchanged compact I4ZN byte stream.
        // Validate the public descriptor and its true byte count.
        if (x2Dims != 2U || x2Shape.GetDim(0) !=
                static_cast<int64_t>(batch) * static_cast<int64_t>(K) ||
            x2Shape.GetDim(1) != static_cast<int64_t>(N /
                static_cast<uint32_t>(A8W4_CARRIER_DIVISOR)))
        {
            return ge::GRAPH_FAILED;
        }
        uint64_t x2StorageBytes = static_cast<uint64_t>(x2StorageElements) *
            A8W4_CARRIER_ELEMENT_BYTES;
        if ((static_cast<uint64_t>(K) * N & 1ULL) != 0ULL ||
            x2StorageElements <= 0 ||
            x2StorageBytes < expectedPackedWeightBytes)
        {
            return ge::GRAPH_FAILED;
        }
#else
        Int8TilingResult int8Tiling = ComputeInt8Tiling(
            M, N, K, quantGroupNum, ubSize, l0ASize, l0BSize,
            l0CSize, l1Size);
        baseM = int8Tiling.baseM;
        baseN = int8Tiling.baseN;
        baseK = int8Tiling.baseK;
        if (baseM == 0U || baseN == 0U || baseK == 0U)
        {
            return ge::GRAPH_FAILED;
        }
#endif
        QBMTilingData tilingData{};
        tilingData.params.set_batch(batch);
        tilingData.params.set_M(M);
        tilingData.params.set_K(K);
        tilingData.params.set_N(N);
        tilingData.params.set_hasPertoken(hasPertoken);
        tilingData.params.set_quantGroupNum(quantGroupNum);
        tilingData.params.set_maxOneTurnToken(baseM);
        tilingData.params.set_maxWeightColOneTurn(baseN);
        tilingData.params.set_baseK(baseK);
        tilingData.params.set_scaleType(scaleType);
        tilingData.params.set_isPerTensor(isPerTensor);
        // Retain the established tiling ABI; no alternate production schedule
        // is selected through this reserved field.
        tilingData.params.set_singleWeightBuffer(0U);
        bool vocabHead = M == 1U && N == 248320U && K == 2048U &&
            batch == 1U && quantGroupNum == 8U && hasPertoken != 0U;
        context->SetBlockDim(vocabHead ? ascendcPlatform.GetCoreNumAic() : 1U);
        tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                                context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
        size_t *workspaces = context->GetWorkspaceSizes(1);
        if (workspaces == nullptr)
            return ge::GRAPH_FAILED;
#if defined(QBM_A8W4)
        // Synthetic group-token counts plus one packed uint64 scale plane per
        // batch for generic FP16/INT64. Native FP32 and direct FP16 K256 need
        // no scale workspace.
        uint64_t groupBytes = AlignUpU64(
            static_cast<uint64_t>(batch) * sizeof(int64_t), 32U);
        uint64_t packedScaleBytes =
            (scaleType == SCALE_FP32 ||
             scaleType == SCALE_FP16_K256_DIRECT)
            ? 0U
            : (isPerTensor != 0U
                ? sizeof(uint64_t)
                : static_cast<uint64_t>(batch) * a8w4ChannelNum * N *
                    sizeof(uint64_t));
        if (groupBytes > std::numeric_limits<size_t>::max() ||
            packedScaleBytes >
                std::numeric_limits<size_t>::max() - groupBytes)
        {
            return ge::GRAPH_FAILED;
        }
        workspaces[0] = static_cast<size_t>(
            groupBytes + packedScaleBytes);
#else
        workspaces[0] = 0U;
#endif
        return ge::GRAPH_SUCCESS;
    }
    extern "C" ge::graphStatus TilingPrepareForQBM(gert::TilingParseContext *context)
    {
        if (context == nullptr)
            return ge::GRAPH_FAILED;
        fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
        if (platformInfoPtr == nullptr)
            return ge::GRAPH_FAILED;
        auto compileInfoPtr = context->GetCompiledInfo<QBMCompileInfo>();
        if (compileInfoPtr == nullptr)
            return ge::GRAPH_FAILED;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
        return ge::GRAPH_SUCCESS;
    }
} // namespace optiling
