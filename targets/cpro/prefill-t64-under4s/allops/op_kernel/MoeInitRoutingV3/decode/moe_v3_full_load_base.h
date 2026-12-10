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
 * \file moe_v3_base_full_load.h
 * \brief
 */
#ifndef MOE_V3_FULL_LOAD_BASE_H
#define MOE_V3_FULL_LOAD_BASE_H

#include "moe_v3_common.h"

namespace MoeInitRoutingV3 {
using namespace AscendC;

template <typename T>
class MoeV3FullLoadBase {
public:
    __aicore__ inline MoeV3FullLoadBase(){};
    __aicore__ inline void Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx, GM_ADDR expertTokensCountOrCumsum,
                                GM_ADDR workspace, const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe);

protected:
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void TilingInKernel();
    __aicore__ inline void SortComputeWithRange();
    __aicore__ inline void SortCompute();
    __aicore__ inline void CopyOutIdx();
    __aicore__ inline void CopyOutDefaultGatherIdx();
    __aicore__ inline void CopyOutDefaultTokenCountOrCumsum();
    __aicore__ inline void ComputeExpertTokenCountOrCumsum();

protected:
    int64_t sortNum_;
    const MoeV3GatherOutComputeTilingData *gatherOutTilingData_;
    int64_t blockIdx_;
    int64_t needCoreNum_;
    int64_t coreIndicesElements_;
    int64_t perCoreIndicesElements_;
    int64_t k_;
    int64_t n_;
    int64_t cols_;
    int64_t dropPadMode_;
    int64_t activeNum_;
    int64_t expertNum_;
    int64_t expertStart_ = 0;
    int64_t expertEnd_ = 0;
    int64_t bufferNum_ = 1;
    int64_t kvFactor_ = 2;
    int64_t totalLength_;
    int64_t tileLength_;
    int64_t expertTokensNumType_ = 0;
    int64_t expertTokensNumFlag_ = 0;
    uint64_t actual_idx_num_ = 0;
    int64_t ep_ = 0;
    int64_t gatherFirstFullload_ = 0;
    int64_t isInputScale_ = 0;
    int64_t rowIdxType_ = 0;
    int64_t actualExpertNum_ = 0;
    int64_t expertCountElements_ = 0;
    int64_t curIndexStart_;
    int64_t startXRow_;
    int64_t endXRow_;
    int64_t quantMode_ = -1;

    static constexpr int64_t DST_BLK_STRIDE = 1;
    static constexpr int64_t DST_REP_STRIDE = 8;
    static constexpr int64_t MASK_STRIDE = 64;

    TQue<QuePosition::VECOUT, 1> expandedRowIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandedExpertIdxCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> expandDstToSrcRowQueue_;
    TQue<QuePosition::VECOUT, 1> expertTokensCopyOutQueue_;
    TQue<QuePosition::VECOUT, 1> sortDataCopyInQueue_;

    TBuf<TPosition::VECCALC> tempBuffer_;
    TBuf<TPosition::VECCALC> sortedBuffer_;

    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<int32_t> expertTokensCountOrCumsumGm_;

    TPipe *pipe_;
};

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::Init(GM_ADDR expertIdx, GM_ADDR expandedRowIdx,
                                                  GM_ADDR expertTokensCountOrCumsum, GM_ADDR workspace,
                                                  const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe)
{
    this->gatherOutTilingData_ = &(tilingData->gatherOutComputeParamsOp);
    this->blockIdx_ = GetBlockIdx();
    this->n_ = tilingData->n;
    this->k_ = tilingData->k;
    this->cols_ = tilingData->cols;
    this->expertStart_ = tilingData->expertStart;
    this->expertEnd_ = tilingData->expertEnd;
    this->needCoreNum_ = this->gatherOutTilingData_->needCoreNum;
    this->perCoreIndicesElements_ = this->gatherOutTilingData_->perCoreIndicesElements;
    this->dropPadMode_ = tilingData->dropPadMode;
    this->activeNum_ = tilingData->activeNum;
    this->quantMode_ = tilingData->quantMode;
    
    if (this->blockIdx_ == this->gatherOutTilingData_->needCoreNum - 1) {
        this->coreIndicesElements_ = this->gatherOutTilingData_->lastCoreIndicesElements;
    } else {
        this->coreIndicesElements_ = this->gatherOutTilingData_->perCoreIndicesElements;
    }
    
    this->expertTokensNumType_ = tilingData->expertTokensNumType;
    this->expertTokensNumFlag_ = tilingData->expertTokensNumFlag;
    this->expertNum_ = tilingData->expertNum;
    this->totalLength_ = tilingData->n * tilingData->k;
    this->ep_ = tilingData->ep;
    this->gatherFirstFullload_ = tilingData->gatherFirstFullload;
    this->isInputScale_ = tilingData->isInputScale;
    this->tileLength_ = Align(tilingData->vbsComputeParamsOp.lastCorePerLoopElements, sizeof(int32_t));
    this->sortNum_ = Ceil(this->tileLength_, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
    this->actual_idx_num_ = this->totalLength_;
    this->rowIdxType_ = tilingData->rowIdxType;
    this->actualExpertNum_ = tilingData->actualExpertNum;
    this->pipe_ = tPipe;
    
    expertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expertIdx, this->tileLength_);
    expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx, this->tileLength_);
    if (this->expertTokensNumFlag_ > 0) {
        expertTokensCountOrCumsumGm_.SetGlobalBuffer((__gm__ int32_t *)expertTokensCountOrCumsum);
    }
    
    if (expertTokensNumType_ == EXERPT_TOKENS_KEY_VALUE) {
        expertCountElements_ = expertNum_ * EXERPT_TOKENS_KEY_VALUE;
    } else {
        expertCountElements_ = actualExpertNum_;
    }
    
    // Buffer sizes calculation
    int64_t buffSizeInt32 = this->sortNum_ * sizeof(int32_t);
    int64_t buffSizeHalf = this->sortNum_ * sizeof(half);

    curIndexStart_ = this->blockIdx_ * this->perCoreIndicesElements_;
    startXRow_ = curIndexStart_ / this->k_;
    endXRow_ = (curIndexStart_ + this->coreIndicesElements_ - 1) / this->k_;
    
    // Queue buffers - need to hold int32 for output
    pipe_->InitBuffer(expandedExpertIdxCopyOutQueue_, bufferNum_, buffSizeInt32);
    pipe_->InitBuffer(expertTokensCopyOutQueue_, bufferNum_, AlignBytes(expertCountElements_, sizeof(int32_t)));
    pipe_->InitBuffer(expandDstToSrcRowQueue_, bufferNum_, buffSizeInt32);
    pipe_->InitBuffer(expandedRowIdxCopyOutQueue_, bufferNum_, buffSizeInt32);
    
    // Input queue needs space for int32 expert indices + uint32 row indices
    pipe_->InitBuffer(sortDataCopyInQueue_, bufferNum_, buffSizeInt32 * kvFactor_);
    pipe_->InitBuffer(tempBuffer_, buffSizeInt32 + buffSizeHalf * 3);
    pipe_->InitBuffer(sortedBuffer_, buffSizeInt32 + buffSizeHalf * 2);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyIn()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue_.AllocTensor<int32_t>();
    DataCopyExtParams dataCopyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0,
                                     0, 0};
    DataCopyPadExtParams<int32_t> dataCopyPadParams{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
#else
    DataCopyPad(inLocal[0], expertIdxGm_, dataCopyParams, dataCopyPadParams);
#endif
    ArithProgression<int32_t>(inLocal[this->sortNum_], 0, 1, totalLength_);
    sortDataCopyInQueue_.EnQue(inLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::Compute()
{
    if (ep_) {
        SortComputeWithRange();
    } else {
        SortCompute();
    }
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::SortComputeWithRange()
{
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdxLocal = inLocal[0];
    LocalTensor<uint32_t> rowIdxLocal = inLocal[this->sortNum_].template ReinterpretCast<uint32_t>();
    
    // ========== STEP 1: Cast expert IDs to Float, then Half ==========
    LocalTensor<float> tempFloat = sortedBuffer_.Get<float>();
    Cast(tempFloat, expertIdxLocal, RoundMode::CAST_ROUND, totalLength_);
    PipeBarrier<PIPE_V>();
    
    Muls(tempFloat, tempFloat, -1.0f, totalLength_);
    PipeBarrier<PIPE_V>();
    
    LocalTensor<half> sortKeysHalf = tempBuffer_.Get<half>(this->sortNum_ * 2);
    Cast(sortKeysHalf, tempFloat, RoundMode::CAST_ROUND, totalLength_);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 2: Filter by Expert Range ==========
    if (gatherFirstFullload_) {
        int64_t maskOffset = AlignBytes(Ceil(totalLength_, MASK_STRIDE) * MASK_STRIDE / DST_REP_STRIDE, sizeof(int8_t));
        LocalTensor<uint8_t> maskBuffer = tempBuffer_.Get<uint8_t>(this->sortNum_ * 4);
        LocalTensor<uint8_t> compareScalarMaskLocalTensor0 = maskBuffer;
        LocalTensor<uint8_t> compareScalarMaskLocalTensor1 = maskBuffer[maskOffset];
        LocalTensor<uint8_t> gatherMaskLocalTensor = maskBuffer[maskOffset * 2];
        
        AscendC::CompareScalar(compareScalarMaskLocalTensor0, sortKeysHalf, static_cast<half>(-expertStart_), AscendC::CMPMODE::LE, (totalLength_ + ONE_REPEAT_COMPARE_NUM - 1) / ONE_REPEAT_COMPARE_NUM * ONE_REPEAT_COMPARE_NUM);
        PipeBarrier<PIPE_V>();
        AscendC::CompareScalar(compareScalarMaskLocalTensor1, sortKeysHalf, static_cast<half>(-expertEnd_), AscendC::CMPMODE::GT, (totalLength_ + ONE_REPEAT_COMPARE_NUM - 1) / ONE_REPEAT_COMPARE_NUM * ONE_REPEAT_COMPARE_NUM);
        PipeBarrier<PIPE_V>();
        
        And(gatherMaskLocalTensor.ReinterpretCast<uint16_t>(), compareScalarMaskLocalTensor0.ReinterpretCast<uint16_t>(), compareScalarMaskLocalTensor1.ReinterpretCast<uint16_t>(), Ceil(totalLength_, MASK_STRIDE) * MASK_STRIDE / DST_REP_STRIDE / kvFactor_);
        PipeBarrier<PIPE_V>();
        
        uint64_t rsvdCnt = 0;
        GatherMaskParams gatherMaskParams = {1, 1, DST_REP_STRIDE, DST_REP_STRIDE};
        GatherMask(sortKeysHalf, sortKeysHalf, gatherMaskLocalTensor.ReinterpretCast<uint32_t>(), true, static_cast<uint32_t>(totalLength_), gatherMaskParams, rsvdCnt);
        PipeBarrier<PIPE_V>();
        
        actual_idx_num_ = rsvdCnt;
        sortNum_ = Ceil(actual_idx_num_, ONE_REPEAT_SORT_NUM) * ONE_REPEAT_SORT_NUM;
        
        GatherMask(rowIdxLocal, rowIdxLocal, gatherMaskLocalTensor.ReinterpretCast<uint32_t>(), true, static_cast<uint32_t>(totalLength_), gatherMaskParams, actual_idx_num_);
        PipeBarrier<PIPE_V>();
        TilingInKernel();
    } else {
        LocalTensor<uint8_t> maskLocalTensor = tempBuffer_.Get<uint8_t>(this->sortNum_ * 4);
        AscendC::CompareScalar(maskLocalTensor, sortKeysHalf, static_cast<half>(-expertStart_), AscendC::CMPMODE::GT, (totalLength_ + ONE_REPEAT_COMPARE_NUM - 1) / ONE_REPEAT_COMPARE_NUM * ONE_REPEAT_COMPARE_NUM);
        PipeBarrier<PIPE_V>();
        
        LocalTensor<half> halfMinLocalTensor = sortedBuffer_.Get<half>(this->sortNum_);
        Duplicate(halfMinLocalTensor, MIN_FP16, totalLength_);
        PipeBarrier<PIPE_V>();
        
        Select(sortKeysHalf, maskLocalTensor, halfMinLocalTensor, sortKeysHalf, SELMODE::VSEL_TENSOR_TENSOR_MODE, totalLength_);
        PipeBarrier<PIPE_V>();
    }
    
    if (actual_idx_num_ < 1) {
        sortDataCopyInQueue_.FreeTensor(inLocal);
        return;
    }
    
    // ========== STEP 3: Pad the remainder ==========
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (int64_t i = actual_idx_num_; i < this->sortNum_; i++) {
        sortKeysHalf.SetValue(i, MIN_FP16);
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    
    // ========== STEP 4: Execute Sort Natives with U32 Indices ==========
    LocalTensor<half> concatLocal = sortKeysHalf;
    LocalTensor<half> sortTempBuffer = sortedBuffer_.Get<half>(this->sortNum_ * 2);
    
    Concat(concatLocal, sortKeysHalf, sortTempBuffer, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    LocalTensor<half> sortedLocal = sortedBuffer_.Get<half>(this->sortNum_ * 3);
    Sort<half, true>(sortedLocal, concatLocal, rowIdxLocal, sortTempBuffer, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 5: Extract Sorted Keys and Indices ==========
    LocalTensor<half> sortedKeysHalf = tempBuffer_.Get<half>(this->sortNum_ * 3);
    LocalTensor<uint32_t> sortedIndices = expandDstToSrcRowQueue_.AllocTensor<uint32_t>();
    
    Extract(sortedKeysHalf, sortedIndices, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 6: Revert Sorted Keys back to int32_t ==========
    LocalTensor<int32_t> expandedExpertIdxLocalInt32 = expandedExpertIdxCopyOutQueue_.AllocTensor<int32_t>();
    Muls(sortedKeysHalf, sortedKeysHalf, static_cast<half>(-1.0f), actual_idx_num_);
    PipeBarrier<PIPE_V>();
    Cast(expandedExpertIdxLocalInt32, sortedKeysHalf, RoundMode::CAST_ROUND, actual_idx_num_);
    PipeBarrier<PIPE_V>();
    
    // Output
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdxLocalInt32);
    expandDstToSrcRowQueue_.EnQue<uint32_t>(sortedIndices);
    sortDataCopyInQueue_.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::SortCompute() {
    LocalTensor<int32_t> inLocal = sortDataCopyInQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertIdxLocal = inLocal[0];
    LocalTensor<uint32_t> rowIdxLocal = inLocal[this->sortNum_].template ReinterpretCast<uint32_t>();
    
    // ========== STEP 1: Cast expert IDs to Float, then Half ==========
    LocalTensor<float> tempFloat = sortedBuffer_.Get<float>();
    Cast(tempFloat, expertIdxLocal, RoundMode::CAST_ROUND, totalLength_);
    PipeBarrier<PIPE_V>();
    
    Muls(tempFloat, tempFloat, -1.0f, totalLength_);
    PipeBarrier<PIPE_V>();
    
    LocalTensor<half> sortKeysHalf = tempBuffer_.Get<half>(this->sortNum_ * 2);
    Cast(sortKeysHalf, tempFloat, RoundMode::CAST_ROUND, totalLength_);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 2: Pad the remainder of the array ==========
    // constexpr half MIN_FP16 = static_cast<half>(-65504.0f);
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (int64_t i = totalLength_; i < this->sortNum_; i++) {
        sortKeysHalf.SetValue(i, MIN_FP16);
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    
    // ========== STEP 3: Execute Sort natively with U32 Indices ==========
    LocalTensor<half> concatLocal = sortKeysHalf;
    // We can safely reuse sortedBuffer_ now that tempFloat is no longer needed
    LocalTensor<half> sortTempBuffer = sortedBuffer_.Get<half>(this->sortNum_ * 2); 
    
    Concat(concatLocal, sortKeysHalf, sortTempBuffer, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    LocalTensor<half> sortedLocal = sortedBuffer_.Get<half>(this->sortNum_ * 3);
    Sort<half, true>(sortedLocal, concatLocal, rowIdxLocal, sortTempBuffer, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 4: Extract Sorted Keys and Indices ==========
    LocalTensor<half> sortedKeysHalf = tempBuffer_.Get<half>(this->sortNum_ * 3);
    LocalTensor<uint32_t> sortedIndices = expandDstToSrcRowQueue_.AllocTensor<uint32_t>();
    
    Extract(sortedKeysHalf, sortedIndices, sortedLocal, this->sortNum_ / ONE_REPEAT_SORT_NUM);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 5: Revert Sorted Keys back to int32_t ==========
    LocalTensor<int32_t> expandedExpertIdxLocalInt32 = expandedExpertIdxCopyOutQueue_.AllocTensor<int32_t>();
    Muls(sortedKeysHalf, sortedKeysHalf, static_cast<half>(-1.0f), totalLength_);
    PipeBarrier<PIPE_V>();
    Cast(expandedExpertIdxLocalInt32, sortedKeysHalf, RoundMode::CAST_ROUND, totalLength_);
    PipeBarrier<PIPE_V>();
    
    // ========== STEP 6: Invert Permutation (Bypass Second Sort) ==========
    LocalTensor<uint32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.AllocTensor<uint32_t>();
    
    // Wait for Extract to finish before Scalar processor reads the indices
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    for (int64_t i = 0; i < totalLength_; i++) {
        uint32_t srcIdx = sortedIndices.GetValue(i);
        expandedRowIdx.SetValue(srcIdx, i);
    }
    SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
    
    // Output
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdxLocalInt32);
    expandedRowIdxCopyOutQueue_.EnQue<uint32_t>(expandedRowIdx);
    expandDstToSrcRowQueue_.EnQue<uint32_t>(sortedIndices);
    sortDataCopyInQueue_.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyOutDefaultGatherIdx()
{
    LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.AllocTensor<int32_t>();
    Duplicate(expandedRowIdx, static_cast<int32_t>(-1), static_cast<int32_t>(totalLength_));
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0, 0,
                                 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyCustom(expandedRowIdxGm_, expandedRowIdx, copyParams);
#else
    DataCopyPad(expandedRowIdxGm_, expandedRowIdx, copyParams);
#endif
    expandedRowIdxCopyOutQueue_.FreeTensor(expandedRowIdx);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyOutDefaultTokenCountOrCumsum()
{
    LocalTensor<int32_t> expertTokensOut = expertTokensCopyOutQueue_.AllocTensor<int32_t>();
    Duplicate(expertTokensOut, static_cast<int32_t>(0), static_cast<int32_t>(expertCountElements_));
    SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                 static_cast<uint32_t>(expertCountElements_ * sizeof(int32_t)), 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyCustom(expertTokensCountOrCumsumGm_, expertTokensOut, copyParams);
#else
    DataCopyPad(expertTokensCountOrCumsumGm_, expertTokensOut, copyParams);
#endif
    expertTokensCopyOutQueue_.FreeTensor(expertTokensOut);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::CopyOutIdx()
{
    LocalTensor<int32_t> expandedExpertIdx = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expandDstToSrcRowLocal = expandDstToSrcRowQueue_.DeQue<int32_t>();
    if (rowIdxType_ == SCATTER) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(actual_idx_num_ * sizeof(int32_t)),
                                     0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyCustom(expandedRowIdxGm_, expandDstToSrcRowLocal, copyParams);
#else
        DataCopyPad(expandedRowIdxGm_, expandDstToSrcRowLocal, copyParams);
#endif
    } else if (ep_) {
        LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.AllocTensor<int32_t>();
        Duplicate(expandedRowIdx, static_cast<int32_t>(-1), static_cast<int32_t>(totalLength_));
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        for (int64_t i = 0; i < actual_idx_num_; i++) {
            int32_t curExpertId = expandedExpertIdx.GetValue(i);
            if (curExpertId < expertStart_ || curExpertId >= expertEnd_) {
                break;
            }
            int64_t outIndices = expandDstToSrcRowLocal.GetValue(i);
            expandedRowIdx.SetValue(outIndices, i);
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0,
                                     0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyCustom(expandedRowIdxGm_, expandedRowIdx, copyParams);
#else
        DataCopyPad(expandedRowIdxGm_, expandedRowIdx, copyParams);
#endif
        expandedRowIdxCopyOutQueue_.FreeTensor(expandedRowIdx);
    } else {
        LocalTensor<int32_t> expandedRowIdx = expandedRowIdxCopyOutQueue_.DeQue<int32_t>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(totalLength_ * sizeof(int32_t)), 0,
                                     0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyCustom(expandedRowIdxGm_, expandedRowIdx, copyParams);
#else
        DataCopyPad(expandedRowIdxGm_, expandedRowIdx, copyParams);
#endif
        expandedRowIdxCopyOutQueue_.EnQue(expandedRowIdx);
    }
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdx);
    expandDstToSrcRowQueue_.EnQue<int32_t>(expandDstToSrcRowLocal);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::ComputeExpertTokenCountOrCumsum()
{
    LocalTensor<int32_t> expandedExpertIdx = expandedExpertIdxCopyOutQueue_.DeQue<int32_t>();
    LocalTensor<int32_t> expertTokensOut = expertTokensCopyOutQueue_.AllocTensor<int32_t>();
    Duplicate(expertTokensOut, static_cast<int32_t>(0), static_cast<int32_t>(expertCountElements_));
    SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
    int64_t i = 0;
    int32_t lastExpertId = expandedExpertIdx.GetValue(0);
    int32_t lastLastId = lastExpertId;
    int32_t tokenCount = 0;
    int32_t lastIndex = 0;
    int32_t Offset = 0;
    for (i = 1; i < actual_idx_num_; i++) {
        if ((lastExpertId >= expertEnd_) || (lastExpertId < expertStart_)) {
            break;
        }
        int32_t curExpertId = expandedExpertIdx.GetValue(i);
        if (curExpertId != lastExpertId || curExpertId >= expertEnd_) {
            int32_t expertOffset = lastExpertId - expertStart_;
            int32_t currentCount = static_cast<int32_t>(i) - lastIndex;
            if (expertTokensNumType_ == EXERPT_TOKENS_KEY_VALUE) {
                expertTokensOut.SetValue(Offset * EXERPT_TOKENS_KEY_VALUE + 0, lastExpertId);
                expertTokensOut.SetValue((Offset * EXERPT_TOKENS_KEY_VALUE + 1), currentCount);
                Offset += 1;
            } else if (expertTokensNumType_ == EXERPT_TOKENS_COUNT) {
                expertTokensOut.SetValue(expertOffset, currentCount);
            } else {
                for (int32_t j = lastLastId; j < lastExpertId; j++) {
                    expertTokensOut.SetValue((j - expertStart_), tokenCount);
                }
                tokenCount += currentCount;
                expertTokensOut.SetValue(expertOffset, tokenCount);
            }
            lastIndex = static_cast<int32_t>(i);
            lastLastId = lastExpertId;
            lastExpertId = curExpertId;
        }
    }

    if ((i == actual_idx_num_) && (lastExpertId >= expertStart_) && (lastExpertId < expertEnd_)) {
        int32_t expertOffset = lastExpertId - expertStart_;
        int32_t currentCount = static_cast<int32_t>(i) - lastIndex;
        if (expertTokensNumType_ == EXERPT_TOKENS_KEY_VALUE) {
            expertTokensOut.SetValue(Offset * EXERPT_TOKENS_KEY_VALUE, lastExpertId);
            expertTokensOut.SetValue((Offset * EXERPT_TOKENS_KEY_VALUE + 1), currentCount);
        } else if (expertTokensNumType_ == EXERPT_TOKENS_COUNT) {
            expertTokensOut.SetValue(expertOffset, currentCount);
        } else {
            for (int32_t j = lastLastId; j < lastExpertId; j++) {
                expertTokensOut.SetValue((j - expertStart_), tokenCount);
            }
            tokenCount += currentCount;
            expertTokensOut.SetValue(expertOffset, tokenCount);
            for (int32_t j = lastExpertId; j < expertEnd_; j++) {
                expertTokensOut.SetValue((j - expertStart_), tokenCount);
            }
        }
    } else {
        if (expertTokensNumType_ == EXERPT_TOKENS_CUMSUM) {
            for (int32_t j = lastLastId; j < expertEnd_; j++) {
                expertTokensOut.SetValue((j - expertStart_), tokenCount);
            }
        }
    }
    expandedExpertIdxCopyOutQueue_.EnQue<int32_t>(expandedExpertIdx);
    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
    DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                 static_cast<uint32_t>(expertCountElements_ * sizeof(int32_t)), 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyCustom(expertTokensCountOrCumsumGm_, expertTokensOut, copyParams);
#else
    DataCopyPad(expertTokensCountOrCumsumGm_, expertTokensOut, copyParams);
#endif
    SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    expertTokensCopyOutQueue_.FreeTensor(expertTokensOut);
}

template <typename T>
__aicore__ inline void MoeV3FullLoadBase<T>::TilingInKernel()
{
    int64_t coreNum = needCoreNum_;
    perCoreIndicesElements_ = Ceil(actual_idx_num_, coreNum);
    needCoreNum_ = Ceil(actual_idx_num_, perCoreIndicesElements_);
    int64_t lastCoreIndicesElements = actual_idx_num_ - (needCoreNum_ - 1) * perCoreIndicesElements_;
    if (blockIdx_ == needCoreNum_ - 1) {
        coreIndicesElements_ = lastCoreIndicesElements;
    } else {
        coreIndicesElements_ = perCoreIndicesElements_;
    }
    curIndexStart_ = this->blockIdx_ * this->perCoreIndicesElements_;
    startXRow_ = curIndexStart_ / this->k_;
    endXRow_ = (curIndexStart_ + this->coreIndicesElements_ - 1) / this->k_;
}

} // namespace MoeInitRoutingV3
#endif // MOE_V3_FULL_LOAD_BASE_H
