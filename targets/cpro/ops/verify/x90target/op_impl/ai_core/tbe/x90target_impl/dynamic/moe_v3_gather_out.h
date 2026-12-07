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
 * \file moe_v3_gather_out.h
 * \brief
 */
#ifndef MOE_V3_GATHER_OUT_H
#define MOE_V3_GATHER_OUT_H

#include "moe_v3_common.h"
#include "kernel_operator.h"

namespace MoeInitRoutingV3 {
using namespace AscendC;

constexpr int64_t GATHER_OUT_BUFFER_NUM = 2;

template <typename T, const int EP>
class MoeGatherOut {
public:
    __aicore__ inline MoeGatherOut(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR workspace, GM_ADDR expandedRowIdx, GM_ADDR expandedX,
                                GM_ADDR expandedScale, const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe);
    __aicore__ inline void Process();
    __aicore__ inline void CopyExpertIn(int64_t progress);
    __aicore__ inline void CopyXIn(int64_t xSrcOffset, int64_t curLoopCols);
    __aicore__ inline void CopyXOut(int64_t xDstOffset, int64_t curLoopCols);
    __aicore__ inline void CopyScaleIn(int64_t scaleSrcOffset);
    __aicore__ inline void CopyScaleOut(int64_t scaleDstOffset);
    __aicore__ inline void GatherCopyOut(int64_t progress);
    __aicore__ inline void ScatterCopyOut(int64_t progress);

private:
    TPipe *pipe_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, GATHER_OUT_BUFFER_NUM> xCopyInQueue_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, GATHER_OUT_BUFFER_NUM> scaleCopyInQueue_;
    TQue<QuePosition::VECIN, GATHER_OUT_BUFFER_NUM> expandedRowIdxCopyInQueue_;

    GlobalTensor<T> xGm_;
    GlobalTensor<half> xGscaleGm_;
    GlobalTensor<int32_t> sortedExpertIdxGm_;
    GlobalTensor<int32_t> sortedSrcRowIdxGm_;
    GlobalTensor<T> expandedXGm_;
    GlobalTensor<int32_t> expandedRowIdxGm_;
    GlobalTensor<half> expandedScaleGm_;
    GlobalTensor<int32_t> expertTotalCountGm_;

    int64_t blockIdx_;
    int64_t cols_;
    int64_t n_;
    int64_t k_;
    int64_t activeNum_;
    int64_t dropPadMode_;

    int64_t colsLoops_;
    int64_t perLoopCols_;
    int64_t lastLoopCols_;

    int64_t indicesLoops_;
    int64_t curLoopElements_;

    int64_t perCoreIndicesElements_;
    int64_t lastCoreIndicesElements_;
    int64_t perCorePerLoopIndicesElements_;
    int64_t lastCorePerLoopIndicesElements_;
    int64_t curCorePerLoopIndicesElements_;
    int64_t curCoreLastLoopIndicesElements_;
    int64_t needCoreNum_;
    int64_t curCoreIndicesElements_;

    int64_t actualExpertNum_;
    int64_t expertTotalCount_;

    int64_t rowIdxType_;
    int64_t isInputScale_;
    int64_t coreNum_;
};

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR workspace, GM_ADDR expandedRowIdx,
                                                 GM_ADDR expandedX, GM_ADDR expandedScale,
                                                 const MoeInitRoutingV3TilingData *tilingData, TPipe *tPipe)
{
    pipe_ = tPipe;
    blockIdx_ = GetBlockIdx();

    cols_ = tilingData->cols;
    n_ = tilingData->n;
    k_ = tilingData->k;
    coreNum_ = tilingData->coreNum;
    dropPadMode_ = tilingData->dropPadMode;
    activeNum_ = tilingData->activeNum;

    isInputScale_ = tilingData->isInputScale;
    rowIdxType_ = tilingData->rowIdxType;

    colsLoops_ = tilingData->gatherOutComputeParamsOp.colsLoops;
    perLoopCols_ = tilingData->gatherOutComputeParamsOp.perLoopCols;
    lastLoopCols_ = tilingData->gatherOutComputeParamsOp.lastLoopCols;

    actualExpertNum_ = tilingData->actualExpertNum;

    if constexpr (EP) {
        expertTotalCountGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + Align(n_ * k_, sizeof(int32_t)) * 2 +
                                                Align(actualExpertNum_, sizeof(int32_t)),
                                            1);
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(expertTotalCountGm_);
        expertTotalCount_ = expertTotalCountGm_.GetValue(0);
    } else {
        expertTotalCount_ = n_ * k_;
    }

    perCorePerLoopIndicesElements_ = tilingData->gatherOutComputeParamsOp.perCorePerLoopIndicesElements;
    lastCorePerLoopIndicesElements_ = tilingData->gatherOutComputeParamsOp.lastCorePerLoopIndicesElements;
    perCoreIndicesElements_ = Ceil(expertTotalCount_, tilingData->coreNum);
    needCoreNum_ = Ceil(expertTotalCount_, perCoreIndicesElements_);
    lastCoreIndicesElements_ = expertTotalCount_ - (needCoreNum_ - 1) * perCoreIndicesElements_;

    if (blockIdx_ == needCoreNum_ - 1) {
        curCoreIndicesElements_ = lastCoreIndicesElements_;
        curCorePerLoopIndicesElements_ = Min(lastCorePerLoopIndicesElements_, curCoreIndicesElements_);
    } else {
        curCoreIndicesElements_ = perCoreIndicesElements_;
        curCorePerLoopIndicesElements_ = Min(perCorePerLoopIndicesElements_, curCoreIndicesElements_);
    }
    indicesLoops_ = Ceil(curCoreIndicesElements_, curCorePerLoopIndicesElements_);
    curCoreLastLoopIndicesElements_ = curCoreIndicesElements_ - (indicesLoops_ - 1) * curCorePerLoopIndicesElements_;

    xGm_.SetGlobalBuffer((__gm__ T *)x, n_ * cols_);
    expandedXGm_.SetGlobalBuffer((__gm__ T *)expandedX);
    if (isInputScale_ == 1) {
        xGscaleGm_.SetGlobalBuffer((__gm__ half *)scale, n_);
        expandedScaleGm_.SetGlobalBuffer((__gm__ half *)expandedScale);
    }

    pipe_->InitBuffer(expandedRowIdxCopyInQueue_, GATHER_OUT_BUFFER_NUM,
                      AlignBytes(curCorePerLoopIndicesElements_, sizeof(int32_t)));
    pipe_->InitBuffer(xCopyInQueue_, GATHER_OUT_BUFFER_NUM, AlignBytes(perLoopCols_, sizeof(T)));
    pipe_->InitBuffer(scaleCopyInQueue_, GATHER_OUT_BUFFER_NUM, AlignBytes(1, sizeof(half)));

    sortedExpertIdxGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + blockIdx_ * perCoreIndicesElements_,
                                       Align(curCoreIndicesElements_, sizeof(int32_t)));

    if (rowIdxType_ == SCATTER) {
        sortedSrcRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx + blockIdx_ * perCoreIndicesElements_,
                                           Align(curCoreIndicesElements_, sizeof(int32_t)));
    } else {
        sortedSrcRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + Align(n_ * k_, sizeof(int32_t)) +
                                               blockIdx_ * perCoreIndicesElements_,
                                           Align(curCoreIndicesElements_, sizeof(int32_t)));
    }

    // 获取row idx输出/中间索引
    if constexpr (EP) {
        if (rowIdxType_ == SCATTER) {
            expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx + blockIdx_ * perCoreIndicesElements_,
                                              Align(curCoreIndicesElements_, sizeof(int32_t)));
        } else {
            expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + Align(n_ * k_, sizeof(int32_t)) +
                                                  blockIdx_ * perCoreIndicesElements_,
                                              Align(curCoreIndicesElements_, sizeof(int32_t)));
        }
    } else { // 获取gather索引
        if (rowIdxType_ == GATHER) {
            expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx + blockIdx_ * perCoreIndicesElements_,
                                              Align(curCoreIndicesElements_, sizeof(int32_t)));
        } else {
            expandedRowIdxGm_.SetGlobalBuffer((__gm__ int32_t *)workspace + Align(n_ * k_, sizeof(int32_t)) +
                                                  blockIdx_ * perCoreIndicesElements_,
                                              Align(curCoreIndicesElements_, sizeof(int32_t)));
        }
    }
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::CopyExpertIn(int64_t progress)
{
    LocalTensor<int32_t> subRowIdxLocal = expandedRowIdxCopyInQueue_.AllocTensor<int32_t>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLoopElements_ * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    if constexpr (!EP) {
        if (rowIdxType_ == GATHER) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
            DataCopyPadCustom(subRowIdxLocal, expandedRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                        padParams);
#else
            DataCopyPad(subRowIdxLocal, expandedRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                        padParams);
#endif
        } else {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
            DataCopyPadCustom(subRowIdxLocal, sortedSrcRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                        padParams);
#else
            DataCopyPad(subRowIdxLocal, sortedSrcRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                        padParams);
#endif
        }
    } else {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        DataCopyPadCustom(subRowIdxLocal, sortedSrcRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                    padParams);
#else
        DataCopyPad(subRowIdxLocal, sortedSrcRowIdxGm_[progress * curCorePerLoopIndicesElements_], copyParams,
                    padParams);
#endif
    }
    expandedRowIdxCopyInQueue_.EnQue(subRowIdxLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::CopyXIn(int64_t xSrcOffset, int64_t curLoopCols)
{
    LocalTensor<T> xLocal = xCopyInQueue_.AllocTensor<T>();
    DataCopyExtParams copyParams0{static_cast<uint16_t>(1), static_cast<uint32_t>(curLoopCols * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams0{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(xLocal, xGm_[xSrcOffset], copyParams0, padParams0);
#else
    DataCopyPad(xLocal, xGm_[xSrcOffset], copyParams0, padParams0);
#endif
    xCopyInQueue_.EnQue(xLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::CopyXOut(int64_t xDstOffset, int64_t curLoopCols)
{
    LocalTensor<T> xLocal = xCopyInQueue_.DeQue<T>();
    DataCopyExtParams copyParams2{1, static_cast<uint32_t>(curLoopCols * sizeof(T)), 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(expandedXGm_[xDstOffset], xLocal, copyParams2);
#else
    DataCopyPad(expandedXGm_[xDstOffset], xLocal, copyParams2);
#endif
    xCopyInQueue_.FreeTensor(xLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::CopyScaleIn(int64_t scaleSrcOffset)
{
    LocalTensor<half> scaleLocal = scaleCopyInQueue_.AllocTensor<half>();
    DataCopyExtParams copyParams1{static_cast<uint16_t>(1), static_cast<uint32_t>(1 * sizeof(half)), 0, 0, 0};
    DataCopyPadExtParams<half> padParams1{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(scaleLocal, xGscaleGm_[scaleSrcOffset], copyParams1, padParams1);
#else
    DataCopyPad(scaleLocal, xGscaleGm_[scaleSrcOffset], copyParams1, padParams1);
#endif
    scaleCopyInQueue_.EnQue(scaleLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::CopyScaleOut(int64_t scaleDstOffset)
{
    LocalTensor<half> scaleLocal = scaleCopyInQueue_.DeQue<half>();
    DataCopyExtParams copyParams3{1, static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    DataCopyPadCustom(expandedScaleGm_[scaleDstOffset], scaleLocal, copyParams3);
#else
    DataCopyPad(expandedScaleGm_[scaleDstOffset], scaleLocal, copyParams3);
#endif
    scaleCopyInQueue_.FreeTensor(scaleLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::GatherCopyOut(int64_t progress)
{
    LocalTensor<int32_t> subRowIdxLocal = expandedRowIdxCopyInQueue_.DeQue<int32_t>();
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    int64_t curLoopCols = perLoopCols_;
    int64_t baseIndex = blockIdx_ * perCoreIndicesElements_ + curCorePerLoopIndicesElements_ * progress;
    int64_t endIndex = baseIndex + this->curLoopElements_;
    int64_t startRow = baseIndex / k_;
    int64_t endRow = (endIndex - 1) / k_;
    for (int64_t colsLoop = 0; colsLoop < colsLoops_; colsLoop++) {
        if (colsLoop == colsLoops_ - 1) {
            curLoopCols = lastLoopCols_;
        }
        for (int64_t row = startRow; row <= endRow; row++) {
            LocalTensor<T> inLocal = xCopyInQueue_.AllocTensor<T>();
            int64_t inputOffset = row * cols_ + colsLoop * perLoopCols_;
            DataCopyExtParams xCopyParams{1, static_cast<uint32_t>(curLoopCols * sizeof(T)), 0, 0, 0};
            bool inputAligned = ((inputOffset * static_cast<int64_t>(sizeof(T))) % 32 == 0) &&
                                ((curLoopCols * static_cast<int64_t>(sizeof(T))) % 32 == 0);
            if (inputAligned) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                DataCopyCustom(inLocal, xGm_[inputOffset], curLoopCols);
#else
                DataCopy(inLocal, xGm_[inputOffset], curLoopCols);
#endif
            } else {
                DataCopyPadExtParams<T> dataCopyPadParams{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                DataCopyPadCustom(inLocal, xGm_[inputOffset], xCopyParams, dataCopyPadParams);
#else
                DataCopyPad(inLocal, xGm_[inputOffset], xCopyParams, dataCopyPadParams);
#endif
            }

            int64_t rowBegin = Max(row * k_, baseIndex);
            int64_t rowEnd = Min((row + 1) * k_, endIndex);
            int64_t localBegin = rowBegin - baseIndex;
            int64_t localEnd = rowEnd - baseIndex;
            DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
            if (isInputScale_ == 1 && colsLoop == 0) {
                LocalTensor<half> scaleLocal = scaleCopyInQueue_.AllocTensor<half>();
                DataCopyPadExtParams<half> scalePadParams{false, 0, 0, 0};
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                DataCopyPadCustom(scaleLocal, xGscaleGm_[row], scaleCopyParams, scalePadParams);
#else
                DataCopyPad(scaleLocal, xGscaleGm_[row], scaleCopyParams, scalePadParams);
#endif
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                half scaleValue = scaleLocal.GetValue(0);
                SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
                DataCopyExtParams intriParams{1, static_cast<uint32_t>(curLoopCols * sizeof(T)), 0, 0, 0};
                for (int64_t localIdx = localBegin; localIdx < localEnd; localIdx++) {
                    int32_t outIndex = subRowIdxLocal.GetValue(localIdx);
                    if (dropPadMode_ == DROPLESS_MODE && outIndex >= activeNum_) {
                        continue;
                    }
                    int64_t outOffset = outIndex * this->cols_ + colsLoop * this->perLoopCols_;
                    if ((outOffset * static_cast<int64_t>(sizeof(T))) % 32 == 0 &&
                        (curLoopCols * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                        DataCopyCustom(expandedXGm_[outOffset], inLocal, curLoopCols);
#else
                        DataCopy(expandedXGm_[outOffset], inLocal, curLoopCols);
#endif
                    } else {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                        DataCopyPadCustom(expandedXGm_[outOffset], inLocal, intriParams);
#else
                        DataCopyPad(expandedXGm_[outOffset], inLocal, intriParams);
#endif
                    }
                    expandedScaleGm_.SetValue(outIndex, scaleValue);
                }
                scaleCopyInQueue_.FreeTensor(scaleLocal);
            } else {
                SetWaitFlag<HardEvent::MTE2_MTE3>(HardEvent::MTE2_MTE3);
                DataCopyExtParams intriParams{1, static_cast<uint32_t>(curLoopCols * sizeof(T)), 0, 0, 0};
                for (int64_t localIdx = localBegin; localIdx < localEnd; localIdx++) {
                    int32_t outIndex = subRowIdxLocal.GetValue(localIdx);
                    if (dropPadMode_ == DROPLESS_MODE && outIndex >= activeNum_) {
                        continue;
                    }
                    int64_t outOffset = outIndex * this->cols_ + colsLoop * this->perLoopCols_;
                    if ((outOffset * static_cast<int64_t>(sizeof(T))) % 32 == 0 &&
                        (curLoopCols * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                        DataCopyCustom(expandedXGm_[outOffset], inLocal, curLoopCols);
#else
                        DataCopy(expandedXGm_[outOffset], inLocal, curLoopCols);
#endif
                    } else {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
                        DataCopyPadCustom(expandedXGm_[outOffset], inLocal, intriParams);
#else
                        DataCopyPad(expandedXGm_[outOffset], inLocal, intriParams);
#endif
                    }
                }
            }
            xCopyInQueue_.FreeTensor(inLocal);
        }
    }
    expandedRowIdxCopyInQueue_.FreeTensor(subRowIdxLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::ScatterCopyOut(int64_t progress)
{
    int64_t curExpertLoopOffset = progress * curCorePerLoopIndicesElements_;
    LocalTensor<int32_t> subRowIdxLocal = expandedRowIdxCopyInQueue_.DeQue<int32_t>();
    SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    for (int64_t indicesIndex = 0; indicesIndex < curLoopElements_; indicesIndex++) {
        int64_t rowIdx = subRowIdxLocal.GetValue(indicesIndex);
        if (rowIdx < 0 || rowIdx >= n_ * k_) {
            continue;
        }
        int64_t rowOffset = curExpertLoopOffset + indicesIndex + blockIdx_ * perCoreIndicesElements_;
        if (activeNum_ > 0 && dropPadMode_ == DROPLESS_MODE && rowOffset >= activeNum_) {
            break;
        }
        SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        if (isInputScale_ == 1) {
            int64_t scaleSrcOffset = rowIdx / k_;
            CopyScaleIn(scaleSrcOffset);
            CopyScaleOut(indicesIndex + curExpertLoopOffset + blockIdx_ * perCoreIndicesElements_);
        }
        int64_t curLoopCols = perLoopCols_;
        for (int64_t colsLoop = 0; colsLoop < colsLoops_; colsLoop++) {
            if (colsLoop == colsLoops_ - 1) {
                curLoopCols = lastLoopCols_;
            }
            int64_t xSrcOffset = rowIdx / k_ * cols_;
            int64_t xDstOffset = (blockIdx_ * perCoreIndicesElements_ + curExpertLoopOffset + indicesIndex) * cols_;
            int64_t colsLoopOffset = colsLoop * perLoopCols_;
            CopyXIn(xSrcOffset + colsLoopOffset, curLoopCols);
            CopyXOut(xDstOffset + colsLoopOffset, curLoopCols);
        }
    }
    expandedRowIdxCopyInQueue_.FreeTensor(subRowIdxLocal);
}

template <typename T, const int EP>
__aicore__ inline void MoeGatherOut<T, EP>::Process()
{
    if (blockIdx_ < needCoreNum_) {
        curLoopElements_ = curCorePerLoopIndicesElements_;
        for (int64_t loop = 0; loop < indicesLoops_; loop++) {
            if (loop == indicesLoops_ - 1) {
                curLoopElements_ = curCoreLastLoopIndicesElements_;
            }
            CopyExpertIn(loop);
            if constexpr (!EP) {
                if (rowIdxType_ == GATHER) {
                    GatherCopyOut(loop);
                } else {
                    ScatterCopyOut(loop);
                }
            } else {
                ScatterCopyOut(loop);
            }
        }
    }
}
} // namespace MoeInitRoutingV3
#endif // MOE_V3_GATHER_OUT_H
