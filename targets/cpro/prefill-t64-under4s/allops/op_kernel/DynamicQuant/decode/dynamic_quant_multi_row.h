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
 * \file dynamic_quant_multi_row.h
 * \brief
 */
#ifndef DYNAMIC_QUANT_MULTI_ROW_H
#define DYNAMIC_QUANT_MULTI_ROW_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
// #include "dynamic_quant_base.h"
// #include "dynamic_quant.h"


namespace DynamicQuantNDOpt {
using namespace AscendC;

template <typename xDtype, typename yDtype>
class DynamicQuantMultiRow {
public:
    __aicore__ inline DynamicQuantMultiRow(TPipe* pipe)
    {
        pPipe = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR workSpace,
        const DynamicQuantTilingData* __restrict tilingData)
    {
        blockIdx_ = GetBlockIdx();
        ParseTilingData(tilingData);

        SetupGlobalBuffers(x, scale);
        AllocateLocalBuffers();
        SetupOutputBufferAndConstants(y);
    }

    __aicore__ inline void Process()
    {
        ProcessQuant();
    }

private:
    constexpr static int32_t DIMENSION_2 = 2;

private:
    template <typename T1, typename T2>
    __aicore__ inline auto CeilDiv(T1 x, T2 y)
    {
        return y != 0 ? (x + y - 1) / y : x;
    };

    template <typename T1, typename T2>
    __aicore__ inline auto CeilAlign(T1 x, T2 y)
    {
        return y != 0 ? CeilDiv(x, y) * y : x;
    };

    __aicore__ inline void ParseTilingData(const DynamicQuantTilingData* tilingData)
    {
        rowLen = tilingData->rowLen;
        headCoreNum = tilingData->headCoreNum;
        headPerCoreRow = tilingData->rowPerHeadCore;
        singleLoopRows = tilingData->multiRowNumHeadCore;
        hasSmooth = tilingData->hasSmooth;
        ubSize = tilingData->ubSize;

        if (blockIdx_ < headCoreNum) {
            totalRows = headPerCoreRow;
            startRow = blockIdx_ * headPerCoreRow;
        } else {
            totalRows = headPerCoreRow - 1;
            startRow = blockIdx_ * totalRows + headCoreNum;
        }
        singleLoopEle = singleLoopRows * rowLen;
    }

    __aicore__ inline void SetupGlobalBuffers(GM_ADDR x, GM_ADDR scale)
    {
        inGm.SetGlobalBuffer((__gm__ xDtype*)x + static_cast<int64_t>(startRow) * rowLen);
        scaleGm.SetGlobalBuffer((__gm__ float*)scale + startRow);
    }

    __aicore__ inline void AllocateLocalBuffers()
    {
        pPipe->InitBuffer(bufQueue, ubSize - UB_RESERVED_SIZE);
        LocalTensor<uint8_t> tmp = bufQueue.Get<uint8_t>();
        uint32_t offsetBytes = 0;

        uint32_t singleLoopEleAlign = CeilAlign(singleLoopEle, ALIGN_FACTOR_32);
        uint32_t rowLenAlign = CeilAlign(rowLen, ALIGN_FACTOR_32);
        inLocal = tmp.ReinterpretCast<xDtype>();
        offsetBytes += singleLoopEleAlign * sizeof(xDtype);

        castTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += singleLoopEleAlign * sizeof(float);
        absTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += singleLoopEleAlign * sizeof(float);

        outLocal = tmp[offsetBytes].ReinterpretCast<yDtype>();
        offsetBytes += singleLoopEleAlign * sizeof(yDtype);
        scaleLocal = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += SCALE_BUFFER_SIZE * sizeof(float);
        scaleTmp = tmp[offsetBytes].ReinterpretCast<float>();
        offsetBytes += SCALE_BUFFER_SIZE * sizeof(float);
        quantScaleTmp = tmp[offsetBytes].ReinterpretCast<float>();

    }

    __aicore__ inline void SetupOutputBufferAndConstants(GM_ADDR y)
    {
        if constexpr (IsSameType<yDtype, int4b_t>::value) {
            outGm.SetGlobalBuffer((__gm__ yDtype*)y + (static_cast<int64_t>(startRow) * rowLen >> 1));
        } else {
            outGm.SetGlobalBuffer((__gm__ yDtype*)y + static_cast<int64_t>(startRow) * rowLen);
        }
    }


    __aicore__ inline void ProcessQuant()
    {
        uint32_t loopCnt = CeilDiv(totalRows, singleLoopRows);
        uint32_t srcShape1[DIMENSION_2] = {singleLoopRows, 1};
        uint32_t dstShape1[DIMENSION_2] = {singleLoopRows, rowLen};
        DataCopyExtParams copyInParams{1, 1, 0, 0, 0};
        DataCopyPadExtParams<xDtype> padParams{false, 0, 0, 0};
        event_t event_mte3_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        uint32_t ubRows = singleLoopRows;
        uint32_t ubNums = singleLoopEle;
        copyInParams.blockLen = singleLoopEle * sizeof(xDtype);
        for (uint32_t idx = 0; idx < loopCnt; idx++) {
            if (idx == loopCnt - 1) {
                ubRows = totalRows - idx * singleLoopRows;
                ubNums = ubRows * rowLen;
                srcShape1[0] = ubRows;
                dstShape1[0] = ubRows;
                copyInParams.blockLen = ubNums * sizeof(xDtype);
            }
            if (idx != 0) {
                SetFlag<HardEvent::MTE3_V>(event_mte3_v);
                WaitFlag<HardEvent::MTE3_V>(event_mte3_v);
            }
            CopyInAndApplySmooth(inGm[idx * singleLoopEle], copyInParams, padParams, ubRows, ubNums);
            ComputeQuantization(ubRows, ubNums, srcShape1, dstShape1);
            QuantizeAndWriteOut(idx, ubRows, ubNums, event_mte3_v);
        }
    }

    __aicore__ inline void CopyInAndApplySmooth(
        GlobalTensor<xDtype> srcGm, DataCopyExtParams& copyInParams, DataCopyPadExtParams<xDtype>& padParams,
        uint32_t ubRows, uint32_t ubNums)
    {
        DataCopyPad(inLocal, srcGm, copyInParams, padParams);

        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        Cast(castTmp, inLocal, RoundMode::CAST_NONE, ubNums);
        PipeBarrier<PIPE_V>();
        event_t eventId1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId1);
        WaitFlag<HardEvent::V_MTE2>(eventId1);
    }

    // Divide an FP16 row maximum (already represented in FP32) by the odd
    // symmetric quantization limit. The significand needs a 31-bit numerator.
    // No exact half-integer tie is possible when the divisor is odd.
    __aicore__ inline void ComputeOutputScales(uint32_t rows)
    {
        constexpr uint32_t limit = IsSameType<yDtype, int4b_t>::value ? 7U : 127U;
        constexpr uint32_t bits = IsSameType<yDtype, int4b_t>::value ? 3U : 7U;
        constexpr uint32_t hidden = 1U << 23;
        auto maxima = scaleTmp.ReinterpretCast<uint32_t>();
        auto scales = quantScaleTmp.ReinterpretCast<uint32_t>();
        PipeBarrier<PIPE_ALL>();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t raw = maxima.GetValue(row);
            if (raw == 0) {
                scales.SetValue(row, 0);
                continue;
            }
            const uint32_t mantissa = hidden | (raw & (hidden - 1));
            const uint32_t shift = mantissa >= (limit << (24U - bits)) ? bits - 1 : bits;
            const uint32_t rounded = ((mantissa << shift) + limit / 2) / limit;
            const uint32_t exponent = (raw >> 23) - shift;
            scales.SetValue(row, (exponent << 23) + (rounded - hidden));
        }
        PipeBarrier<PIPE_ALL>();
    }

    // Near a half-integer, a one-ULP error in VDIV can change the INT8 code.
    // Compare the exact rational to the half-integer and both FP32 midpoints.
    __aicore__ inline int16_t RoundNearHalf(uint16_t input, uint32_t scaleBits)
    {
        const uint32_t abits = input & 0x7fff;
        if (abits == 0 || scaleBits == 0) return 0;
        const uint32_t hexp = abits >> 10;
        uint32_t xmant = abits & 1023U;
        int xexp = -14;
        if (hexp != 0) {
            xexp = static_cast<int>(hexp) - 15;
            xmant += 1024;
        } else {
            while (xmant < 1024) { xmant <<= 1; --xexp; }
        }
        const int shift = xexp - (static_cast<int>(scaleBits >> 23) - 127);
        if (shift < -1) return 0;
        uint32_t num = xmant << 13;
        uint32_t den = (1U << 23) | (scaleBits & ((1U << 23) - 1));
        if (shift >= 0) num <<= shift;
        else den <<= 1;
        const uint32_t floorValue = num / den;
        const int delta = static_cast<int>((num - floorValue * den) << 1) - static_cast<int>(den);
        // floor(log2(floorValue + 0.5)); for floorValue == 0 this is -1.
        int thresholdExponent = -1;
        for (uint32_t v = floorValue; v != 0; v >>= 1) ++thresholdExponent;
        const int halfUlpBand = static_cast<int>(den >> (23 - thresholdExponent));
        const bool roundUp = (floorValue & 1U) ? delta >= -halfUlpBand : delta > halfUlpBand;
        const int16_t code = static_cast<int16_t>(floorValue + static_cast<uint32_t>(roundUp));
        return (input & 0x8000U) ? -code : code;
    }

    __aicore__ inline void CastNormalized(uint32_t count)
    {
        // The 2^-10 window exceeds one FP32 ULP everywhere in [-127, 127].
        // Handle the common path in vectors and visit only marked lanes.
        Cast(castTmp.ReinterpretCast<int32_t>(), absTmp, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
        Cast(castTmp, castTmp.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Adds(castTmp, castTmp, 0.5f, count);
        Sub(castTmp, absTmp, castTmp, count);
        Abs(castTmp, castTmp, count);
        auto maskBytes = outLocal.template ReinterpretCast<uint8_t>();
        CompareScalar(maskBytes, castTmp, 0.0009765625f, CMPMODE::LT, count);
        auto codes = absTmp.ReinterpretCast<int16_t>();
        Cast(codes, absTmp, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_ALL>();
        auto mask = maskBytes.template ReinterpretCast<uint32_t>();
        auto bits = inLocal.template ReinterpretCast<uint16_t>();
        auto scales = quantScaleTmp.ReinterpretCast<uint32_t>();
        for (uint32_t word = 0; word < (count + 31) / 32; ++word) {
            uint32_t pending = mask.GetValue(word);
            while (pending != 0) {
                const uint32_t lane = __builtin_ctz(pending);
                const uint32_t index = word * 32 + lane;
                if (index < count) {
                    codes.SetValue(index, RoundNearHalf(bits.GetValue(index), scales.GetValue(index / rowLen)));
                }
                pending &= pending - 1;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeQuantization(
        uint32_t ubRows, uint32_t ubNums, uint32_t srcShape1[DIMENSION_2], uint32_t dstShape1[DIMENSION_2])
    {
        Abs(absTmp, castTmp, ubNums);
        PipeBarrier<PIPE_V>();
        ComputeReduceMax(ubRows);
        PipeBarrier<PIPE_V>();

        ComputeOutputScales(ubRows);
        // Only a zero FP16 row has a scale below the smallest normal FP32.
        // Preserve its zero output scale and use a nonzero divisor for its zero activations.
        Maxs(scaleTmp, quantScaleTmp, 0x1.0p-126f, ubRows);
        PipeBarrier<PIPE_V>();

        BroadCast<float, DIMENSION_2, 1>(absTmp, scaleTmp, dstShape1, srcShape1);
        PipeBarrier<PIPE_V>();

        Div(absTmp, castTmp, absTmp, ubNums);
        PipeBarrier<PIPE_V>();
        CastNormalized(ubNums);
        Cast(absTmp.ReinterpretCast<half>(), absTmp.ReinterpretCast<int16_t>(), RoundMode::CAST_ROUND, ubNums);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void QuantizeAndWriteOut(uint32_t idx, uint32_t ubRows, uint32_t ubNums, event_t event_mte3_v)
    {
        Adds(scaleLocal, quantScaleTmp, 0.0f, ubRows);
        Cast(outLocal, absTmp.ReinterpretCast<half>(), RoundMode::CAST_TRUNC, ubNums);
        PipeBarrier<PIPE_V>();
        event_t event_v_mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event_v_mte3);
        WaitFlag<HardEvent::V_MTE3>(event_v_mte3);

        DataCopyParams outScaleParams{1, static_cast<uint16_t>(ubRows * sizeof(float)), 0, 0};
        DataCopyPad(scaleGm[idx * singleLoopRows], scaleLocal, outScaleParams);

        DataCopyParams copyOutParams{1, static_cast<uint16_t>(ubNums * sizeof(yDtype)), 0, 0};
        if constexpr (IsSameType<yDtype, int4b_t>::value) {
            copyOutParams.blockLen = copyOutParams.blockLen >> 1;
        }
        DataCopyPad(outGm[idx * singleLoopEle], outLocal, copyOutParams);
    }
    __aicore__ inline void ComputeReduceMax(uint32_t ubRows)
    {
        LocalTensor<float> calcTensor;
        BinaryRepeatParams repeatParams{1, 1, 1, 0, STRIDE_8, 0};

        for (uint32_t i = 0; i < ubRows; i++) {
            calcTensor = absTmp[i * rowLen];
            uint32_t repeatTimes = rowLen / BLOCK_SIZE_64;
            uint32_t remainElements = rowLen % BLOCK_SIZE_64;

            if (remainElements > 0) {
                Max(calcTensor, calcTensor, calcTensor[repeatTimes * BLOCK_SIZE_64], remainElements, 1, repeatParams);
                PipeBarrier<PIPE_V>();
            }

            if (repeatTimes > 1) {
                Max(calcTensor, calcTensor[BLOCK_SIZE_64], calcTensor, BLOCK_SIZE_64, repeatTimes - 1, repeatParams);
                PipeBarrier<PIPE_V>();
            }
        }
        WholeReduceMax(scaleTmp, absTmp, BLOCK_SIZE_64, ubRows, 1, 1, rowLen / STRIDE_8, ReduceOrder::ORDER_ONLY_VALUE);
    }

private:
    constexpr static int32_t UB_RESERVED_SIZE = 1024;
    constexpr static int32_t ALIGN_FACTOR_32 = 32;
    constexpr static int32_t ALIGN_FACTOR_16 = 16;
    constexpr static int32_t SCALE_BUFFER_SIZE = 192;
    constexpr static int32_t CONST_SCALE_ELEMENTS = 8;
    constexpr static int32_t BLOCK_SIZE_64 = 64;
    constexpr static int32_t STRIDE_8 = 8;

    uint32_t blockIdx_ = 0;
    uint32_t rowLen = 0;
    uint32_t headCoreNum = 0;    // head核数量
    uint32_t headPerCoreRow = 0; // head核处理的行数
    uint32_t singleLoopRows = 0; // 每次ub最多载入的行数
    uint32_t startRow = 0;       // 当前核开始处理的行数
    uint32_t totalRows = 0;      // 当前核计算的总行数
    bool hasSmooth = false;
    uint32_t ubSize = 0;

    uint32_t singleLoopEle = 0;

    TPipe* pPipe = nullptr;

    TBuf<QuePosition::VECCALC> bufQueue;

    /* global memory address */
    GlobalTensor<xDtype> inGm;
    GlobalTensor<xDtype> smoothGm;
    GlobalTensor<yDtype> outGm;
    GlobalTensor<float> scaleGm;
    LocalTensor<xDtype> inLocal;
    LocalTensor<float> smoothLocal;
    LocalTensor<yDtype> outLocal;
    LocalTensor<float> castTmp, absTmp, scaleTmp, quantScaleTmp, brcbQuantScaleTmp;
    LocalTensor<float> scaleLocal;
};
} // namespace DynamicQuantNDOpt
#endif // DYNAMIC_QUANT_MULTI_ROW_H
