/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_v3_sort_one_core.h
 * \brief
 */
#ifndef MOE_V3_SORT_ONE_CORE_H
#define MOE_V3_SORT_ONE_CORE_H

#include "moe_v3_common.h"
#include "moe_v3_sort_base.h"

namespace MoeInitRoutingV3 {
using namespace AscendC;

class MoeSortOneCore : public MoeSortBase {
public:
    __aicore__ inline MoeSortOneCore(){};
    __aicore__ inline void Init(GM_ADDR expertIdx, GM_ADDR expendedRowIdx, GM_ADDR expertTokensCount, GM_ADDR workspace,
                                const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void SortCompute();
    __aicore__ inline void CopyOutExpertTokensFromCount(LocalTensor<int32_t> countLocal,
                                                        LocalTensor<int32_t> outputLocal);
    __aicore__ inline void ExpertCountCompute();
    __aicore__ inline void CopyOut();

private:
    int64_t sortNum;
    int64_t expertRange_;
    int64_t expertTokensNumType_ = 0;
    int64_t expertTokensNumFlag_ = 0;
    int64_t expertCountElements_ = 0;
    int64_t actualExpertNum_ = 0;
    int64_t expertNum_ = 0;
    GlobalTensor<int32_t> expertTokensCountGm_;
};

__aicore__ inline void MoeSortOneCore::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(1),
                                     static_cast<uint32_t>(this->totalLength * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams dataCopyPadParams{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(inLocal[0], expertIdxGm, dataCopyParams, dataCopyPadParams);
#else
    DataCopyPad(inLocal[0], expertIdxGm, dataCopyParams, dataCopyPadParams);
#endif
    sortDataCopyInQueue.EnQue(inLocal);
}

__aicore__ inline void MoeSortOneCore::SortCompute()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdx = inLocal[0];
    LocalTensor<int32_t> outLocal = sortDataCopyOutQueue.AllocTensor<int32_t>();
    LocalTensor<int32_t> sortedExpertLocal = outLocal[0];
    LocalTensor<int32_t> expandDstToSrcRowLocal = outLocal[this->sortNum];
    LocalTensor<int32_t> countLocal = tempBuffer.Get<int32_t>();
    LocalTensor<int32_t> offsetLocal = sortedBuffer.Get<int32_t>();
    bool writeGatherRowMap = (ep_ == 0 && rowIdxType_ == GATHER);

    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);

    Duplicate(countLocal, static_cast<int32_t>(0), static_cast<int32_t>(expertRange_));
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);

    for (int64_t srcIdx = 0; srcIdx < this->totalLength; srcIdx++) {
        int32_t curExpert = expertIdx.GetValue(srcIdx);
        int32_t expertOffset = curExpert - static_cast<int32_t>(expertStart_);
        if (expertOffset >= 0 && expertOffset < static_cast<int32_t>(expertRange_)) {
            int32_t curCount = countLocal.GetValue(expertOffset);
            countLocal.SetValue(expertOffset, curCount + 1);
        }
    }

    if (expertTokensNumFlag_ && ep_ == 0) {
        CopyOutExpertTokensFromCount(countLocal, offsetLocal);
    }

    int32_t outOffset = 0;
    for (int64_t expertOffset = 0; expertOffset < expertRange_; expertOffset++) {
        int32_t curCount = countLocal.GetValue(expertOffset);
        offsetLocal.SetValue(expertOffset, outOffset);
        outOffset += curCount;
    }

    for (int64_t srcIdx = 0; srcIdx < this->totalLength; srcIdx++) {
        int32_t curExpert = expertIdx.GetValue(srcIdx);
        int32_t expertOffset = curExpert - static_cast<int32_t>(expertStart_);
        if (expertOffset >= 0 && expertOffset < static_cast<int32_t>(expertRange_)) {
            int32_t dstOffset = offsetLocal.GetValue(expertOffset);
            if (writeGatherRowMap) {
                sortedExpertLocal.SetValue(srcIdx, dstOffset);
            } else if (ep_ == 1) {
                sortedExpertLocal.SetValue(dstOffset, curExpert);
            }
            expandDstToSrcRowLocal.SetValue(dstOffset, static_cast<int32_t>(srcIdx));
            offsetLocal.SetValue(expertOffset, dstOffset + 1);
        }
    }

    for (int64_t i = outOffset; i < this->totalLength; i++) {
        if (ep_ == 1) {
            sortedExpertLocal.SetValue(i, static_cast<int32_t>(expertEnd_));
        }
        expandDstToSrcRowLocal.SetValue(i, static_cast<int32_t>(-1));
    }

    sortDataCopyOutQueue.EnQue<int32_t>(outLocal);
    sortDataCopyInQueue.FreeTensor(inLocal);
}

__aicore__ inline void MoeSortOneCore::CopyOutExpertTokensFromCount(LocalTensor<int32_t> countLocal,
                                                                    LocalTensor<int32_t> outputLocal)
{
    if (expertTokensNumType_ == EXERPT_TOKENS_KEY_VALUE) {
        Duplicate(outputLocal, static_cast<int32_t>(0), static_cast<int32_t>(expertCountElements_));
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        int32_t expertOffsetOut = 0;
        for (int64_t i = 0; i < actualExpertNum_; i++) {
            int32_t expertCount = countLocal.GetValue(i);
            if (expertCount != 0) {
                outputLocal.SetValue(expertOffsetOut * EXERPT_TOKENS_KEY_VALUE,
                                     static_cast<int32_t>(i + expertStart_));
                outputLocal.SetValue(expertOffsetOut * EXERPT_TOKENS_KEY_VALUE + 1, expertCount);
                expertOffsetOut++;
            }
        }
    } else if (expertTokensNumType_ == EXERPT_TOKENS_CUMSUM) {
        int32_t tokenCount = 0;
        for (int64_t i = 0; i < actualExpertNum_; i++) {
            tokenCount += countLocal.GetValue(i);
            outputLocal.SetValue(i, tokenCount);
        }
    } else {
        for (int64_t i = 0; i < actualExpertNum_; i++) {
            outputLocal.SetValue(i, countLocal.GetValue(i));
        }
    }

    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                 static_cast<uint32_t>(expertCountElements_ * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(expertTokensCountGm_, outputLocal, copyParams);
    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
}

__aicore__ inline void MoeSortOneCore::CopyOut()
{
    LocalTensor<int32_t> outLocal = sortDataCopyOutQueue.DeQue<int32_t>();
    DataCopyParams intriParams;
    intriParams.blockCount = 1;
    intriParams.blockLen = this->totalLength * sizeof(int32_t);
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    if (ep_ == 0 && rowIdxType_ == GATHER) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyPadCustom(expendedRowIdxGm, outLocal[0], intriParams);
#else
        DataCopyPad(expendedRowIdxGm, outLocal[0], intriParams);
#endif
        sortDataCopyOutQueue.FreeTensor(outLocal);
        return;
    }
    if (ep_ == 1) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyPadCustom(sortedexpertIdxGm, outLocal[0], intriParams);
#else
        DataCopyPad(sortedexpertIdxGm, outLocal[0], intriParams);
#endif
    }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(expendedRowIdxGm, outLocal[this->sortNum], intriParams);
#else
    DataCopyPad(expendedRowIdxGm, outLocal[this->sortNum], intriParams);
#endif
    sortDataCopyOutQueue.FreeTensor(outLocal);
}

__aicore__ inline void MoeSortOneCore::Init(GM_ADDR expertIdx, GM_ADDR expendedRowIdx, GM_ADDR expertTokensCount,
                                            GM_ADDR workspace,
                                            const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe)
{
    this->pipe = tPipe;
    this->tileLength = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum = Ceil(this->tileLength, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->totalLength = tilingData->n * tilingData->k;
    this->coreNum = tilingData->coreNum;
    this->ep_ = tilingData->ep;
    expertStart_ = tilingData->expertStart;
    expertEnd_ = tilingData->expertEnd;
    expertRange_ = expertEnd_ - expertStart_;
    if (expertRange_ <= 0) {
        expertRange_ = 1;
    }
    actualExpertNum_ = tilingData->actualExpertNum;
    expertNum_ = tilingData->expertNum;
    expertTokensNumFlag_ = tilingData->expertTokensNumFlag;
    expertTokensNumType_ = tilingData->expertTokensNumType;
    if (expertTokensNumType_ == EXERPT_TOKENS_KEY_VALUE) {
        expertCountElements_ =
            ((actualExpertNum_ + 1) < expertNum_) ? (actualExpertNum_ + 1) * EXERPT_TOKENS_KEY_VALUE :
                                                    expertNum_ * EXERPT_TOKENS_KEY_VALUE;
    } else {
        expertCountElements_ = actualExpertNum_;
    }
    rowIdxType_ = tilingData->rowIdxType;

    expertIdxGm.SetGlobalBuffer((__gm__ int32_t *)expertIdx, this->tileLength);
    if (expertTokensNumFlag_) {
        expertTokensCountGm_.SetGlobalBuffer((__gm__ int32_t *)expertTokensCount, expertCountElements_);
    }
    sortedexpertIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workspace),
                                      Align(this->totalLength, sizeof(int32_t)));
    if (rowIdxType_ == SCATTER || ep_ == 0) {
        expendedRowIdxGm.SetGlobalBuffer((__gm__ int32_t *)expendedRowIdx, this->tileLength);
    } else {
        expendedRowIdxGm.SetGlobalBuffer((__gm__ int32_t *)workspace + Align(this->totalLength, sizeof(int32_t)),
                                         Align(this->totalLength, sizeof(int32_t)));
    }
    if (GetBlockIdx() == 0 && ep_ == 1) {
        expertCountTempGm.SetGlobalBuffer((__gm__ int32_t *)workspace +
                                              Align(tilingData->n * tilingData->k, sizeof(int32_t)) * 2,
                                          tilingData->actualExpertNum);
        InitGlobalMemory(expertCountTempGm, tilingData->actualExpertNum, 0);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    }

    // key and value
    int64_t kvFactor = 2;
    int64_t buffSize = this->sortNum * sizeof(int32_t) * kvFactor;
    int64_t expertRangeBufferSize = AlignBytes(Max(expertRange_, expertCountElements_), sizeof(int32_t));
    pipe->InitBuffer(sortDataCopyInQueue, bufferNum, buffSize);
    pipe->InitBuffer(sortDataCopyOutQueue, bufferNum, buffSize);
    pipe->InitBuffer(tempBuffer, expertRangeBufferSize);
    pipe->InitBuffer(sortedBuffer, expertRangeBufferSize);
}

__aicore__ inline void MoeSortOneCore::Process()
{
    if (GetBlockIdx() < 1) {
        CopyIn();
        SortCompute();
        CopyOut();
    }
    this->SyncAll();
}
} // namespace MoeInitRoutingV3
#endif // MOE_V3_SORT_ONE_CORE_H
