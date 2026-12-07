/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file quant_batch_matmul_v3_a8w4.h
 * \brief A8W4 implementation for QuantBatchMatmulV4444 on Ascend310B4.
 *
 * This is the sole implementation in the package; no feature selection is
 * required. x2 remains an INT8-
 * typed tensor but contains the packed I4ZN byte image (K*N/2 bytes per batch).
 * Public FP32 scales and exact FP16 [K/256,N] scales are loaded directly by
 * the local QBM A8W4 core. Generic FP16 scales are expanded into its packed
 * FP32 carrier, while public INT64 scales may provide that carrier directly
 * (FP32 bits in low 32 bits). Each QBM batch is mapped to one synthetic group
 * containing M rows. Activations use ordinary INT8 ND.
 */

#pragma once

#include "kernel_operator.h"
#include "quant_batch_matmul_v3_tiling_data.h"

#include "quant_batch_matmul_v3_a8w4_core.h"

namespace QBM
{
using namespace AscendC;

class QBMA8W4Compute
{
public:
    __aicore__ inline QBMA8W4Compute() {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR packedWeight, GM_ADDR scale,
        GM_ADDR pertokenScale, GM_ADDR y, GM_ADDR workspace,
        const QBMTilingData *tilingData, TPipe *pipe)
    {
        const QBMParams *p = &tilingData->params;
        valid_ = workspace != nullptr && p->batch > 0U &&
                 p->M > 0U && p->quantGroupNum > 0U && p->N > 0U;
        if (!valid_)
        {
            return;
        }

        uint64_t groupBytes = AlignUp32(
            static_cast<uint64_t>(p->batch) * sizeof(int64_t));
        GM_ADDR packedScaleAddr = workspace + groupBytes;
        GM_ADDR coreScaleAddr = packedScaleAddr;

        GlobalTensor<int64_t> groupTokens;
        GlobalTensor<half> sourceScaleFp16;
        GlobalTensor<uint64_t> sourceScaleInt64;
        GlobalTensor<uint64_t> packedScale;
        groupTokens.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t *>(workspace));
        sourceScaleFp16.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(scale));
        sourceScaleInt64.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t *>(scale));
        if (p->scaleType != SCALE_FP32 &&
            p->scaleType != SCALE_FP16_K256_DIRECT)
        {
            packedScale.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint64_t *>(packedScaleAddr));
        }
        for (uint32_t b = 0U; b < p->batch; ++b)
        {
            groupTokens.SetValue(b, static_cast<int64_t>(p->M));
        }

        uint32_t coreChannelNum = p->K / 256U;
        uint32_t coreChannelsPerScaleGroup =
            coreChannelNum / p->quantGroupNum;
        uint64_t scalesPerBatch =
            static_cast<uint64_t>(coreChannelNum) * p->N;
        uint64_t packedCount = p->isPerTensor != 0U
            ? 1U
            : static_cast<uint64_t>(p->batch) * scalesPerBatch;
        if (p->scaleType == SCALE_FP32 ||
            p->scaleType == SCALE_FP16_K256_DIRECT)
        {
            // Native FP32 and exact FP16 [K/256,N] are consumed directly by
            // the core. In particular, the LM-head scale no longer executes
            // nearly two million scalar GetValue/SetValue conversions here.
            coreScaleAddr = scale;
            packedCount = 0U;
        }
        for (uint64_t i = 0U; i < packedCount; ++i)
        {
            uint64_t withinBatch = i % scalesPerBatch;
            uint32_t coreChannel = static_cast<uint32_t>(
                withinBatch / p->N);
            uint32_t column = static_cast<uint32_t>(
                withinBatch % p->N);
            uint32_t sourceScaleGroup =
                coreChannel / coreChannelsPerScaleGroup;
            uint64_t sourceIndex = p->isPerTensor != 0U
                ? 0U
                : static_cast<uint64_t>(sourceScaleGroup) * p->N +
                    column;
            uint64_t packedValue;
            if (p->scaleType == SCALE_INT64)
            {
                // Clear the unused lane even when the producer formed the
                // carrier by sign-extending an int32 bit pattern to int64.
                // PairReduceSum in the core requires this lane to be zero.
                packedValue = sourceScaleInt64.GetValue(sourceIndex) &
                              0xffffffffULL;
            }
            else
            {
                float fp32Scale = static_cast<float>(
                    sourceScaleFp16.GetValue(sourceIndex));
                packedValue = FloatBits(fp32Scale);
            }
            packedScale.SetValue(i, packedValue);
        }
        PipeBarrier<PIPE_ALL>();

        gmmParams_.groupNum = p->batch;
        gmmParams_.n = p->N;
        gmmParams_.quantGroupNum = coreChannelNum;
        gmmParams_.k = p->K;
        gmmParams_.maxOneTurnToken = p->maxOneTurnToken;
        gmmParams_.maxWeightColOneTurn = p->maxWeightColOneTurn;
        gmmParams_.totalColBatch =
            (p->N + p->maxWeightColOneTurn - 1U) /
            p->maxWeightColOneTurn;
        gmmParams_.scaleIsScalar = p->isPerTensor;
        gmmParams_.scaleType = p->scaleType;
        gmmParams_.sourceScaleGroupNum = p->quantGroupNum;
        gmmParams_.perTokenScaleIsScalar =
            p->hasPertoken == 2U ? 1U : 0U;
        gmmParams_.totalTokenNum = p->batch * p->M;

        core_.Init(
            x1, packedWeight, workspace, coreScaleAddr,
            pertokenScale, y, &gmmParams_, pipe);
    }

    __aicore__ inline void Process()
    {
        if (valid_)
        {
            core_.Process();
        }
    }
private:
    static constexpr uint32_t SCALE_FP32 = 1U;
    static constexpr uint32_t SCALE_INT64 = 2U;
    static constexpr uint32_t SCALE_FP16_K256_DIRECT = 3U;

    __aicore__ inline static uint64_t AlignUp32(uint64_t value)
    {
        return (value + 31ULL) & ~31ULL;
    }

    __aicore__ inline static uint64_t FloatBits(float value)
    {
        union
        {
            float f;
            uint32_t u;
        } bits;
        bits.f = value;
        // The second FP32 lane is zero.  The core's pair reduction then
        // produces value*256, exactly the scale expected by its radix-7
        // reconstruction epilogue.
        return static_cast<uint64_t>(bits.u);
    }

private:
    bool valid_ = false;
    QBM_A8W4_CORE::QBMA8W4CoreParams gmmParams_{};
    QBM_A8W4_CORE::QBMA8W4Core<true> core_;
};

} // namespace QBM
