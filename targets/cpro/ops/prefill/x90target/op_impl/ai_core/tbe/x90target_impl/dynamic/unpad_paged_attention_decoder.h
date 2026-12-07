/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file unpad_paged_attention_decoder.h
 * \brief
 */

#ifndef UNPAD_PAGED_ATTENTION_DECODER_H
#define UNPAD_PAGED_ATTENTION_DECODER_H
#include "common.h"
#include "common_func.h"
#include "simd.h"
#include "iterator.h"
#include "mma.h"
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ifa_public_define.h"
#include "gm_to_l1_iterator.h"
#include "gm_to_ub_iterator.h"
#include "l0c_to_gm_iterator.h"
#include "l0c_to_l1_iterator.h"
#include "l0c_to_ub_iterator.h"
#include "l1_to_bt_iterator.h"
#include "l1_to_fb_iterator.h"
#include "l1_to_l0_iterator.h"
#include "l1_to_ub_iterator.h"
#include <cstdlib>
constexpr int32_t LOCAL_STORAGE_BUFFER_SIZE = 4096;
constexpr int32_t PV_BUFFER_SIZE = 4096;

template <CalcMode DECODE_MODE = CalcMode::CALC_MODE_DEFAULT>
class PagedAttentionDecoder {
public:
    __aicore__ inline PagedAttentionDecoder(__gm__ uint8_t *__restrict__ gmSrcQ, __gm__ uint8_t *__restrict__ gmSrcK,
                                            __gm__ uint8_t *__restrict__ gmSrcV, __gm__ uint8_t *__restrict__ gmSrcM,
                                            __gm__ uint8_t *__restrict__ gmDstO, half tor, uint32_t ntokensQ,
                                            uint32_t blockSize, uint32_t maskStride)
        : gmSrcQ(gmSrcQ), gmSrcK(gmSrcK), gmSrcV(gmSrcV), gmSrcM(gmSrcM), gmDstO(gmDstO), tor(tor),
        ntokensQ(ntokensQ), blockSize(blockSize), maskStride(maskStride)
    {
        gmSrcQTensor.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gmSrcQ));
        gmSrcKTensor.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gmSrcK));
        gmSrcVTensor.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gmSrcV));
        gmSrcMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gmSrcM));
        gmDstOTensor.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gmDstO));

        switch (DECODE_MODE) {
            case (CalcMode::CALC_MODE_PREFILL):{
                InitOffsetPrefill();
                break;
            }
            case (CalcMode::CALC_MODE_DEFAULT):{
            }
            default: {
                InitOffsetDefault();
            }
        }

        lsUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(lsUbufOffset);
        lpUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(lpUbufOffset);
        ls32UbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, float>(ls32UbufOffset);
        loUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, float>(loUbufOffset);
        lmUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(lmUbufOffset);
        hmUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(hmUbufOffset);
        gmUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(gmUbufOffset);
        dmUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(dmUbufOffset);
        llUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, float>(llUbufOffset);
        glUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, float>(glUbufOffset);
        tvUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(tvUbufOffset);
        goUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, float>(goUbufOffset);
        maskUbufTensor = buf.GetBuffer<BufferType::ASCEND_UB, half>(maskUbufOffset);
    }

    __aicore__ inline void SetMask(int32_t len)
    {
        if (len >= VECTOR_SIZE_I) {
            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        int32_t highMask = len - static_cast<int32_t>(MAX_LEN_64_BYTES) > 0 ? len - MAX_LEN_64_BYTES : 0;
        int32_t lowMask = len -static_cast<int32_t>(MAX_LEN_64_BYTES) >= 0 ? MAX_LEN_64_BYTES : len;
        if (len < MAX_LEN_64_BYTES) {
            SetVectorMask<int8_t>(0x0, ((uint64_t)1 << lowMask) - 1);
            return;
        }
        SetVectorMask<int8_t>(((uint64_t)1 << highMask) - 1, 0xffffffffffffffff);
    }

    __aicore__ inline void SetVcgMask(int32_t len)
    {
        if (len > BLOCK_SIZE_I) {
            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        uint64_t subMask = ((uint64_t)1 << len) - 1;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask;
        SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void ExpandToBlockHalf(AscendC::LocalTensor<half> dstTensor,
                                            AscendC::LocalTensor<half> srcTensor, int32_t len)
    {
        const uint32_t BLOCK_TWO = 2;
        const uint32_t BLOCK_NUM = 8;
        for (int32_t vaddsIdx = 0; vaddsIdx < BLOCK_TWO; ++vaddsIdx) {
            adds_v<ArchType::ASCEND_V200, half>(
                dstTensor[vaddsIdx * BLOCK_NUM * BLOCK_SIZE_I],
                srcTensor,
                0.0, len / BLOCK_SIZE_I, 1, 0, BLOCK_TWO * BLOCK_NUM, 1);
        }
        PIPE_BARRIER(V);
        for (int32_t vtransIdx = 0; vtransIdx < (len / BLOCK_SIZE_I); ++vtransIdx) {
            tranpose_v<ArchType::ASCEND_V200, half>(
                dstTensor[vtransIdx * CUBE_MATRIX_SIZE_I],
                dstTensor[vtransIdx * CUBE_MATRIX_SIZE_I]);
        }
        PIPE_BARRIER(V);
    }

    __aicore__ inline void InitOffsetPrefill()
    {
    }

    __aicore__ inline void InitOffsetDefault()
    {
        lsUbufOffset = 0;
        ls32UbufOffset = 8192U;
        lpUbufOffset   = 24576U;
        loUbufOffset   = 32768U;
        tvUbufOffset   = 65536U;
        constexpr uint32_t STAT = 81920U;
        lmUbufOffset   = STAT;
        hmUbufOffset   = STAT + 512U;
        dmUbufOffset   = STAT + 1024U;
        llUbufOffset   = STAT + 3072U;
        gmUbufOffset   = STAT + 5120U;
        glUbufOffset   = STAT + 5632U;
        maskUbufOffset = STAT + 6144U;
        goUbufOffset   = STAT + 8192U;
    }

    __aicore__ inline void Init(uint64_t srcqOffsetReal, uint64_t srckOffsetReal, uint64_t srcvOffsetReal,
                                uint64_t srckOffsetReal1, uint64_t srcvOffsetReal1, uint64_t srcmOffsetReal,
                                uint64_t dstoOffsetReal, uint32_t initGReal, uint32_t wrapOReal)
    {
        srcqOffset = srcqOffsetReal;
        srckOffset = srckOffsetReal;
        srcvOffset = srcvOffsetReal;
        srckOffset1 = srckOffsetReal1;
        srcvOffset1 = srcvOffsetReal1;
        srcmOffset = srcmOffsetReal;
        dstoOffset = dstoOffsetReal;
        initG = initGReal;
        wrapO = wrapOReal;
    }

public:
    __aicore__ inline void Decode(const uint32_t fm, const uint32_t fn, const uint32_t fk, const uint32_t bn,
                                const uint32_t mActual, const uint32_t n0Actual, const uint32_t n1Actual,
                                const uint32_t maskType, const uint32_t initKVE, const uint32_t headOffset = 0,
                                const uint32_t initKV = 1, half localTor = 1, const uint32_t scaleType = 0,
                                const uint32_t qSeqLen = 0, const uint32_t kvSeqLen = 0);

private:
    const uint32_t PingFlag = 0;
    const uint32_t PongFlag = 1;
    uint32_t vmPingPongFlag = 1;

    __gm__ uint8_t *__restrict__ gmSrcQ;
    __gm__ uint8_t *__restrict__ gmSrcK;
    __gm__ uint8_t *__restrict__ gmSrcV;
    __gm__ uint8_t *__restrict__ gmSrcM;
    __gm__ uint8_t *__restrict__ gmDstO;
    AscendC::GlobalTensor<half> gmSrcQTensor;
    AscendC::GlobalTensor<half> gmSrcKTensor;
    AscendC::GlobalTensor<half> gmSrcVTensor;
    AscendC::GlobalTensor<half> gmSrcMTensor;
    AscendC::GlobalTensor<half> gmDstOTensor;

    AsdopsBuffer<ArchType::ASCEND_V200> buf;

    uint32_t l1qBufAddrOffset = 0;
    uint32_t l1kBufAddrOffset = 2 * UB_UINT8_BLOCK_SIZE_I;
    uint32_t l1pBufAddrOffset = 2 * L1_UINT8_BLOCK_SIZE;
    uint32_t l1vBufAddrOffset = 2 * L1_UINT8_BLOCK_SIZE + 2 * UB_UINT8_BLOCK_SIZE_I;
    uint32_t l1maskBufAddrOffset = 4 * L1_UINT8_BLOCK_SIZE;

    uint32_t l0aBufOffset = 0;
    uint32_t l0bBufOffset = 0;
    uint32_t l0cBufOffset = 0;

    uint32_t lsUbufOffset = 0;
    uint32_t lpUbufOffset = 0;
    uint32_t ls32UbufOffset = 0;
    uint32_t maskUbufOffset = 0;
    uint32_t loUbufOffset = 0;
    uint32_t lmUbufOffset = 0;
    uint32_t hmUbufOffset = 0;
    uint32_t gmUbufOffset = 0;
    uint32_t dmUbufOffset = 0;
    uint32_t llUbufOffset = 0;
    uint32_t glUbufOffset = 0;
    uint32_t tvUbufOffset = 0;
    uint32_t goUbufOffset = 0;

    AscendC::LocalTensor<half> l1qBufAddrTensor = buf.GetBuffer<BufferType::ASCEND_CB, half>(l1qBufAddrOffset);
    AscendC::LocalTensor<half> l1kBufAddrTensor = buf.GetBuffer<BufferType::ASCEND_CB, half>(l1kBufAddrOffset);
    AscendC::LocalTensor<half> l1pBufAddrTensor = buf.GetBuffer<BufferType::ASCEND_CB, half>(l1pBufAddrOffset);
    AscendC::LocalTensor<half> l1vBufAddrTensor = buf.GetBuffer<BufferType::ASCEND_CB, half>(l1vBufAddrOffset);
    AscendC::LocalTensor<half> l1maskBufAddr_tensor =
        buf.GetBuffer<BufferType::ASCEND_CB, half>(l1maskBufAddrOffset);

    AscendC::LocalTensor<half> l0aBufTensor = buf.GetBuffer<BufferType::ASCEND_L0A, half>(l0aBufOffset);
    AscendC::LocalTensor<half> l0bBufTensor = buf.GetBuffer<BufferType::ASCEND_L0B, half>(l0bBufOffset);
    AscendC::LocalTensor<half> l0cBufTensor = buf.GetBuffer<BufferType::ASCEND_L0C, half>(l0cBufOffset);

    AscendC::LocalTensor<half> lsUbufTensor;
    AscendC::LocalTensor<half> lpUbufTensor;
    AscendC::LocalTensor<half> lmUbufTensor;
    AscendC::LocalTensor<half> hmUbufTensor;
    AscendC::LocalTensor<half> gmUbufTensor;
    AscendC::LocalTensor<half> dmUbufTensor;
    AscendC::LocalTensor<half> tvUbufTensor;
    AscendC::LocalTensor<half> maskUbufTensor;
    AscendC::LocalTensor<float> ls32UbufTensor;
    AscendC::LocalTensor<float> loUbufTensor;
    AscendC::LocalTensor<float> llUbufTensor;
    AscendC::LocalTensor<float> glUbufTensor;
    AscendC::LocalTensor<float> goUbufTensor;

    half tor = 1.0;
    uint32_t ntokensQ = 0;
    uint32_t blockSize = 32;

    uint64_t srcqOffset = 0;
    uint64_t srckOffset = 0;
    uint64_t srcvOffset = 0;
    uint64_t srckOffset1 = 0;
    uint64_t srcvOffset1 = 0;
    uint64_t dstoOffset = 0;
    uint64_t srcmOffset = 0;
    uint64_t maskStride = 0;

    uint32_t initG = 0;
    uint32_t wrapO = 0;
};


template<>
__aicore__ inline void PagedAttentionDecoder<CalcMode::CALC_MODE_DEFAULT>::Decode(const uint32_t fm, const uint32_t fn,
                                                                                const uint32_t fk, const uint32_t bn,
                                                                                const uint32_t mActual,
                                                                                const uint32_t n0Actual,
                                                                                const uint32_t n1Actual,
                                                                                const uint32_t maskType,
                                                                                const uint32_t initKVE,
                                                                                const uint32_t headOffset,
                                                                                const uint32_t initKV,
                                                                                half localTor,
                                                                                const uint32_t scaleType,
                                                                                const uint32_t qSeqLen,
                                                                                const uint32_t kvSeqLen)
{

    if (scaleType == 0) {
        localTor = tor;
    }

    AscendC::LocalTensor<half> l1kPingBufTensor =
        l1kBufAddrTensor.ReinterpretCast<uint8_t>()[PingFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();
    AscendC::LocalTensor<half> l1kPongBufTensor =
        l1kBufAddrTensor.ReinterpretCast<uint8_t>()[PongFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();
    AscendC::LocalTensor<half> l1vPingBufTensor =
        l1vBufAddrTensor.ReinterpretCast<uint8_t>()[PingFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();
    AscendC::LocalTensor<half> l1vPongBufTensor =
        l1vBufAddrTensor.ReinterpretCast<uint8_t>()[PongFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();
    AscendC::LocalTensor<half> l1pPingBufTensor =
        l1pBufAddrTensor.ReinterpretCast<uint8_t>()[PingFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();
    AscendC::LocalTensor<half> l1pPongBufTensor =
        l1pBufAddrTensor.ReinterpretCast<uint8_t>()[PongFlag * 4 * L1_UINT8_BLOCK_SIZE].ReinterpretCast<half>();

    uint32_t oSize = fm * fk;
    uint32_t mAlignFloat = (fm + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t kAlignFloat = (fk + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t n0AlignFloat = (fn + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t n1AlignFloat = (bn + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t oSizeAlignFloat = (oSize + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t mAlignVector = (fm + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t kAlignVector = (fk + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t n0AlignVector = (fn + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t n1AlignVector = (bn + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t n0AlignBlock = (fn + BLOCK_SIZE_I - 1) / BLOCK_SIZE_I;
    uint32_t n1AlignBlock = (bn + BLOCK_SIZE_I - 1) / BLOCK_SIZE_I;
    uint32_t initGgDm = (initG == 1) ? 1 : 0;
    uint32_t initGgO = (initG == 1) ? 1 : 0;
    uint32_t initKVG = (initG && initKV) ? 1 : 0; // synchronization for head loop start
    uint32_t initGgMask = (initG == 1) ? 1 : 0;
    uint32_t qOffset = headOffset * fm * FLOAT_VECTOR_SIZE_I * kAlignFloat;
    uint32_t gmUOffset = headOffset * fm * BLOCK_SIZE_I;
    uint32_t glUOffset = gmUOffset;
    uint32_t goUOffset = qOffset;
    uint32_t pSize = fm * fn;
    uint32_t pSizeB = fm * bn;
    uint32_t pSizeAlignFloat = (pSize + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t pSizeBAlignFloat = (pSizeB + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
        // fix: 使用 mActual 而非 fm，消除 fm=16 padding 导致的冗余 Vector 计算
    uint32_t mActualPSizeAlignFloat  = (mActual * fn + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t mActualRepeatTimes      = (mActual * fn + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t mActualPSizeBAlignFloat = (mActual * bn + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;
    uint32_t mActualRepeatTimesB     = (mActual * bn + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t mActualOSizeAlignFloat  = (mActual * fk + FLOAT_VECTOR_SIZE_I - 1) / FLOAT_VECTOR_SIZE_I;

    half inputVal(0.0);

    if (initGgO != 0) {
        if (initKVG) {
            WAIT_FLAG(MTE1, MTE2, PingFlag);
            WAIT_FLAG(MTE1, MTE2, PongFlag);
        }
        if (mActual == 1) {
            gm_to_l1<ArchType::ASCEND_V200, half, DataFormatT::NZ, DataFormatT::NZ>(
                l1qBufAddrTensor[qOffset],
                gmSrcQTensor[srcqOffset],
                1, ntokensQ, 1, fk, fk, fk);
        } else {
            AscendC::DataCopy(l1qBufAddrTensor[qOffset],
                              gmSrcQTensor[srcqOffset],
                              AscendC::DataCopyParams(fk / BLOCK_SIZE_I,
                                                      mActual,
                                                      ntokensQ - mActual,
                                                      fm - mActual));
        }
        SET_FLAG(MTE2, MTE1, PingFlag);
        if (n1Actual != 0) {
            SET_FLAG(MTE2, MTE1, PongFlag);
        }
    }
    
    if (maskType != 0) {
        WAIT_FLAG(MTE1, MTE2, PingFlag + 2);
        AscendC::DataCopy(l1maskBufAddr_tensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            gmSrcMTensor[srcmOffset],
            AscendC::DataCopyParams(mActual,
                                    fn / 16,
                                    (kvSeqLen - fn) / 16,
                                    0));
        SET_FLAG(MTE2, MTE1, PingFlag + 2);
        WAIT_FLAG(MTE2, MTE1, PingFlag + 2);
        WAIT_FLAG(V, MTE1, PingFlag);
        AscendC::DataCopy(maskUbufTensor[PingFlag * pSize],
            l1maskBufAddr_tensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            AscendC::DataCopyParams(mActual,
                                    fn / 16,
                                    0,
                                    0));
        SET_FLAG(MTE1, V, PingFlag);
        SET_FLAG(MTE1, MTE2, PingFlag + 2);
        if (n1Actual != 0) {
            WAIT_FLAG(MTE1, MTE2, PongFlag + 2);
            AscendC::DataCopy(l1maskBufAddr_tensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                gmSrcMTensor[srcmOffset + blockSize],
                AscendC::DataCopyParams(mActual,
                                        bn / 16,
                                        (kvSeqLen - bn) / 16,
                                        0));
            SET_FLAG(MTE2, MTE1, PongFlag + 2);
            WAIT_FLAG(MTE2, MTE1, PongFlag + 2);
            WAIT_FLAG(V, MTE1, PongFlag);
            AscendC::DataCopy(maskUbufTensor[PongFlag * pSize],
                l1maskBufAddr_tensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                AscendC::DataCopyParams(mActual,
                                        bn / 16,
                                        0,
                                        0));
            SET_FLAG(MTE1, V, PongFlag);
            SET_FLAG(MTE1, MTE2, PongFlag + 2);
        }
    }

    WAIT_FLAG(M, MTE1, PingFlag);
    if (initGgO == 1) {
        WAIT_FLAG(MTE2, MTE1, PingFlag);
    }
    if (mActual == 1) {
        l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
            l0aBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            l1qBufAddrTensor[qOffset].ReinterpretCast<half>(),
            0, 1, 0, 1, 0, 0);
    } else {
        l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::NZ, DataFormatT::ZZ>(
            l0aBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            l1qBufAddrTensor[qOffset].ReinterpretCast<half>(),
            fm, fk, 0, 0, 0, 0);
    }
    
    SET_FLAG(MTE1, M, PingFlag);
#if __CCE_AICORE__ == 100
    WAIT_FLAG(MTE1, MTE2, PingFlag + 2);
#else
    WAIT_FLAG(MTE1, MTE2, PingFlag + 4);
#endif
    if (initKV) {
        gm_to_l1<ArchType::ASCEND_V200, half, DataFormatT::NZ, DataFormatT::NZ>(
            l1kPingBufTensor,
            gmSrcKTensor[srckOffset],
            fn, blockSize, fn, fk, fk, fk);
    }
    SET_FLAG(MTE2, MTE1, PingFlag);
    WAIT_FLAG(MTE2, MTE1, PingFlag);
    WAIT_FLAG(M, MTE1, PingFlag + 2);
    l1_to_l0_b<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
        l0bBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
        l1kPingBufTensor,
        0, fk * fn / CUBE_MATRIX_SIZE_I, 0, 1, 0, 0);
#if __CCE_AICORE__ == 100
    SET_FLAG(MTE1, MTE2, PingFlag + 2);
#else
    SET_FLAG(MTE1, MTE2, PingFlag + 4);
#endif
    SET_FLAG(MTE1, M, PingFlag + 2);
    if (n1Actual != 0) {
        WAIT_FLAG(M, MTE1, PongFlag);
        if (initGgO == 1) {
            WAIT_FLAG(MTE2, MTE1, PongFlag);
        }
        if (mActual == 1) {
            l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
                l0aBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                l1qBufAddrTensor[qOffset],
                0, 1, 0, 1, 0, 0);
        } else {
            l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::NZ, DataFormatT::ZZ>(
                l0aBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                l1qBufAddrTensor[qOffset].ReinterpretCast<half>(),
                fm, fk, 0, 0, 0, 0);
        }
        
        SET_FLAG(MTE1, M, PongFlag);
#if __CCE_AICORE__ == 100
        WAIT_FLAG(MTE1, MTE2, PongFlag + 2);
#else
        WAIT_FLAG(MTE1, MTE2, PongFlag + 4);
#endif
        if (initKV) {
            gm_to_l1<ArchType::ASCEND_V200, half, DataFormatT::NZ, DataFormatT::NZ>(
                l1kPongBufTensor,
                gmSrcKTensor[srckOffset1],
                bn, blockSize, bn, fk, fk, fk);
        }
        SET_FLAG(MTE2, MTE1, PongFlag);
        WAIT_FLAG(MTE2, MTE1, PongFlag);
        WAIT_FLAG(M, MTE1, PongFlag + 2);
        l1_to_l0_b<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
            l0bBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
            l1kPongBufTensor,
            0, fk * bn / CUBE_MATRIX_SIZE_I, 0, 1, 0, 0);
        SET_FLAG(MTE1, M, PongFlag + 2);
#if __CCE_AICORE__ == 100
        SET_FLAG(MTE1, MTE2, PongFlag + 2);
#else
        SET_FLAG(MTE1, MTE2, PongFlag + 4);
#endif
    }
#if __CCE_AICORE__ == 100
    WAIT_FLAG(MTE1, MTE2, PingFlag + 2);
#else
    WAIT_FLAG(MTE1, MTE2, PingFlag + 6);
#endif
    if (initKV) {
        gm_to_l1<ArchType::ASCEND_V200, half, DataFormatT::NZ, DataFormatT::NZ>(
            l1vPingBufTensor,
            gmSrcVTensor[srcvOffset],
            fn, blockSize, fn, fk, fk, fk);
    }
#if __CCE_AICORE__ == 100
    SET_FLAG(MTE2, MTE1, PingFlag + 2);
#else
    SET_FLAG(MTE2, MTE1, PingFlag + 4);
#endif
    WAIT_FLAG(MTE1, M, PingFlag + 2);
    WAIT_FLAG(MTE1, M, PingFlag);
    WAIT_FLAG(V, M, PingFlag);
    mmad<ArchType::ASCEND_V200, half, half, half, false>(
        l0cBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
        l0aBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
        l0bBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
        mActual, n0Actual, fk, 1);
    
    SET_FLAG(M, V, PingFlag);
    SET_FLAG(M, FIX, PingFlag);
    SET_FLAG(M, MTE1, PingFlag);
    SET_FLAG(M, MTE1, PingFlag + 2);
#if __CCE_AICORE__ == 100
    WAIT_FLAG(MTE2, MTE1, PingFlag + 2);
#else
    WAIT_FLAG(MTE2, MTE1, PingFlag + 4);
#endif
    WAIT_FLAG(M, MTE1, PingFlag + 2);
    if (fk == 16) {
        l1_to_l0_b<ArchType::ASCEND_V200, half, 1, DataFormatT::VECTOR, DataFormatT::VECTOR>(
            l0bBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            l1vPingBufTensor,
            0, fn / BLOCK_SIZE_I, 0, 1, 0, 0);
    } else {
        for (int32_t l0bLoadIdx = 0; l0bLoadIdx < (fn / BLOCK_SIZE_I); ++l0bLoadIdx) {
            AscendC::LoadData2dTransposeParams loadDataParams2;
            loadDataParams2.startIndex = 0;
            loadDataParams2.repeatTimes = fk / BLOCK_SIZE_I;
            loadDataParams2.srcStride =  fn / BLOCK_SIZE_I;
            loadDataParams2.dstGap =0;
            loadDataParams2.dstFracGap = 0;
            LoadDataWithTranspose(l0bBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I+ l0bLoadIdx * fk * BLOCK_SIZE_I ],
            l1vPingBufTensor[l0bLoadIdx * CUBE_MATRIX_SIZE_I],loadDataParams2);
        }
    }
#if __CCE_AICORE__ == 100
    SET_FLAG(MTE1, MTE2, PingFlag + 2);
#else
    SET_FLAG(MTE1, MTE2, PingFlag + 6);
#endif
    SET_FLAG(MTE1, M, PingFlag + 2);
    if (n1Actual != 0) {
#if __CCE_AICORE__ == 100
        WAIT_FLAG(MTE1, MTE2, PongFlag + 2);
#else
        WAIT_FLAG(MTE1, MTE2, PongFlag + 6);
#endif
        if (initKV) {
            gm_to_l1<ArchType::ASCEND_V200, half, DataFormatT::NZ, DataFormatT::NZ>(
                l1vPongBufTensor,
                gmSrcVTensor[srcvOffset1],
                bn, blockSize, bn, fk, fk, fk);
        }
#if __CCE_AICORE__ == 100
        SET_FLAG(MTE2, MTE1, PongFlag + 2);
#else
        SET_FLAG(MTE2, MTE1, PongFlag + 4);
#endif
        WAIT_FLAG(MTE1, M, PongFlag + 2);
        WAIT_FLAG(MTE1, M, PongFlag);
        WAIT_FLAG(V, M, PongFlag);
        mmad<ArchType::ASCEND_V200, half, half, half, false>(
            l0cBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
            l0aBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
            l0bBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
            mActual, n1Actual, fk, 1);
        SET_FLAG(M, V, PongFlag);
        SET_FLAG(M, FIX, PongFlag);
        SET_FLAG(M, MTE1, PongFlag);
        SET_FLAG(M, MTE1, PongFlag + 2);
#if __CCE_AICORE__ == 100
        WAIT_FLAG(MTE2, MTE1, PongFlag + 2);
#else
        WAIT_FLAG(MTE2, MTE1, PongFlag + 4);
#endif
        WAIT_FLAG(M, MTE1, PongFlag + 2);
        if (fk == 16) {
            l1_to_l0_b<ArchType::ASCEND_V200, half, true, DataFormatT::VECTOR, DataFormatT::VECTOR>(
                l0bBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                l1vPongBufTensor,
                0, bn / BLOCK_SIZE_I, 0, 1, 0, 0);
        } else {
            for (int32_t l0bLoadIdx = 0; l0bLoadIdx < (bn / BLOCK_SIZE_I); ++l0bLoadIdx) { // Nz -> nZ
                AscendC::LoadData2dTransposeParams loadDataParams2;
                loadDataParams2.startIndex = 0;
                loadDataParams2.repeatTimes = fk / BLOCK_SIZE_I;
                loadDataParams2.srcStride =  bn / BLOCK_SIZE_I;
                loadDataParams2.dstGap =0;
                loadDataParams2.dstFracGap = 0;
                LoadDataWithTranspose(l0bBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I+ l0bLoadIdx * fk * BLOCK_SIZE_I ],
                l1vPongBufTensor[l0bLoadIdx * CUBE_MATRIX_SIZE_I],loadDataParams2);
            }
        }
#if __CCE_AICORE__ == 100
        SET_FLAG(MTE1, MTE2, PongFlag + 2);
#else
        SET_FLAG(MTE1, MTE2, PongFlag + 6);
#endif
        SET_FLAG(MTE1, M, PongFlag + 2);
    }
    WAIT_FLAG(M, V, PingFlag);
    WAIT_FLAG(M, FIX, PingFlag);
    AscendC::FixpipeParams<half> intriParams;
    intriParams.mSize = 16;
    intriParams.nSize = 16;
    intriParams.srcStride = 0;
    intriParams.dstStride = 0;
    intriParams.SetNz2ndEnable(false);
    Fixpipe<half, half>(ls32UbufTensor.ReinterpretCast<half>()[PingFlag * LOCAL_STORAGE_BUFFER_SIZE],
    l0cBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],intriParams);
    PIPE_BARRIER(FIX);
    Fixpipe<half, half>(ls32UbufTensor.ReinterpretCast<half>()[PingFlag * LOCAL_STORAGE_BUFFER_SIZE + 256],
    l0cBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I + 256],intriParams);
    PIPE_BARRIER(FIX);
    SET_FLAG(FIX,S,PingFlag);
    WAIT_FLAG(FIX,S,PingFlag);
    SET_FLAG(S,V,PingFlag);
    WAIT_FLAG(S,V,PingFlag);
    PIPE_BARRIER(V);

    for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < n0AlignBlock; fractalBlkIdx++) {
        ub_to_ub<ArchType::ASCEND_V200, half>(
            lsUbufTensor[PingFlag * pSize + fractalBlkIdx * BLOCK_SIZE_I],
            ls32UbufTensor.ReinterpretCast<half>()[PingFlag * LOCAL_STORAGE_BUFFER_SIZE + fractalBlkIdx * fm * BLOCK_SIZE_I],
            0,
            mActual,
            1,
            0,
            fn / BLOCK_SIZE_I - 1
        );
    }
    PIPE_BARRIER(V);
    SET_FLAG(V, M, PingFlag);
    // uint32_t repeatTimes = (pSize + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
    uint32_t repeatTimes = mActualRepeatTimes;  // fix: mActual*fn, not fm*fn
    muls_v<ArchType::ASCEND_V200, half>(
        lsUbufTensor[PingFlag * pSize],
        lsUbufTensor[PingFlag * pSize],
        localTor, repeatTimes, 1, 1, 8, 8);
    PIPE_BARRIER(V);

    
    if (maskType != 0) {
        WAIT_FLAG(MTE1, V, PingFlag);
        SetMask(n0Actual % VECTOR_SIZE_I);
        Add(lsUbufTensor[PingFlag * pSize], lsUbufTensor[PingFlag * pSize], maskUbufTensor[PingFlag * pSize], 32, mActual, { 1, 1, 1, 2, 2, 2});
        PIPE_BARRIER(V);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        SET_FLAG(V, MTE1, PingFlag);
    }

    if (n0Actual <= VECTOR_SIZE_I) {//直接计算最大值
        if (n0Actual != VECTOR_SIZE_I) {
            SetMask(n0Actual % VECTOR_SIZE_I);
        }
        cmax_v<ArchType::ASCEND_V200, half, AscendC::ReduceOrder::ORDER_ONLY_VALUE>(
            lmUbufTensor,
            lsUbufTensor[PingFlag * pSize],
            mActual, 1, 1, n0AlignBlock);
        PIPE_BARRIER(V);
    } else {//分步计算最大值
        ub_to_ub<ArchType::ASCEND_V200, half>(
            tvUbufTensor,
            lsUbufTensor[PingFlag * pSize],
            0, mActual, 8, (fn - VECTOR_SIZE_I) / BLOCK_SIZE_I, 0);
        PIPE_BARRIER(V);
        if (n0Actual % VECTOR_SIZE_I != 0) {
            SetMask(n0Actual % VECTOR_SIZE_I);
        }
        max_v<ArchType::ASCEND_V200, half>(
            tvUbufTensor,
            tvUbufTensor,
            lsUbufTensor[PingFlag * pSize + VECTOR_SIZE_I],
            mActual, 1, 1, 1, 8, 8, n0AlignBlock);
        PIPE_BARRIER(V);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        cmax_v<ArchType::ASCEND_V200, half, AscendC::ReduceOrder::ORDER_ONLY_VALUE>(
            lmUbufTensor,
            tvUbufTensor,
            mActual, 1, 1, 8);
        PIPE_BARRIER(V);
    }
    SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    PIPE_BARRIER(V);
    if (initGgDm == 0) {
        max_v<ArchType::ASCEND_V200, half>(
            hmUbufTensor,
            lmUbufTensor,
            gmUbufTensor[gmUOffset],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        sub_v<ArchType::ASCEND_V200, half>(
            dmUbufTensor[PingFlag * UB_HALF_LINE_SIZE_I],
            gmUbufTensor[gmUOffset],
            hmUbufTensor,
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        // fm*2是因为返回了value和index, 310P不支持配置ONLY_VALUE
        ub_to_ub<ArchType::ASCEND_V200, half>(
            gmUbufTensor[gmUOffset],
            hmUbufTensor,
            0, 1, 2 * fm / BLOCK_SIZE_I, 0, 0);
        PIPE_BARRIER(V);
        ExpandToBlockHalf(tvUbufTensor, hmUbufTensor, fm * 2);
    } else {
        initGgDm = 0;
        // fm*2是因为返回了value和index, 310P不支持配置ONLY_VALUE
        ub_to_ub<ArchType::ASCEND_V200, half>(
            gmUbufTensor[gmUOffset],
            lmUbufTensor,
            0, 1, 2 * fm / BLOCK_SIZE_I, 0, 0);
        PIPE_BARRIER(V);
        ExpandToBlockHalf(tvUbufTensor, gmUbufTensor[gmUOffset], fm * 2);
    }

    if (fn < VECTOR_SIZE_I) {
        SetMask(fn);
    }
    for (uint32_t vSubIdx = 0; vSubIdx < n0AlignVector; vSubIdx++) {
        sub_v<ArchType::ASCEND_V200, half>(lsUbufTensor[PingFlag * pSize + vSubIdx * VECTOR_SIZE_I],
                                           lsUbufTensor[PingFlag * pSize + vSubIdx * VECTOR_SIZE_I],
                                           tvUbufTensor,
                                           mActual, 1, 1, 0, fn / BLOCK_SIZE_I, fn / BLOCK_SIZE_I, 2);
    }
    if (fn < VECTOR_SIZE_I) {
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
    }

    PIPE_BARRIER(V);
    conv_v<ArchType::ASCEND_V200, half, float>(
        ls32UbufTensor[PingFlag * pSize],
        lsUbufTensor[PingFlag * LOCAL_STORAGE_BUFFER_SIZE],
        mActualPSizeAlignFloat, 1, 1, 8, 4);
    PIPE_BARRIER(V);
    exp_v<ArchType::ASCEND_V200, float>(
        ls32UbufTensor[PingFlag * pSize],
        ls32UbufTensor[PingFlag * pSize],
        mActualPSizeAlignFloat, 1, 1, 8, 8);
    PIPE_BARRIER(V);
    WAIT_FLAG(MTE3, V, PingFlag);
    conv_v<ArchType::ASCEND_V200, float, half>(
        lpUbufTensor[PingFlag * pSize],
        ls32UbufTensor[PingFlag * pSize],
        mActualPSizeAlignFloat, 1, 1, 4, 8);
    PIPE_BARRIER(V);
    SET_FLAG(V, MTE3, PingFlag);
    SetMaskNorm();

    if (n0Actual < FLOAT_VECTOR_SIZE_I) {
        if (n0Actual != FLOAT_VECTOR_SIZE_I) {
            SetVectorMask<int8_t>(0x0, ((long)1 << n0Actual) - 1);
        }
        cadd_v<ArchType::ASCEND_V200, float>(
            llUbufTensor[PingFlag * UB_FLOAT_LINE_SIZE_I],
            ls32UbufTensor[PingFlag * pSize],
            mActual,
            2,
            1,
            fn / BLOCK_SIZE_FLOAT);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
    } else {
        for (int64_t vcalcIdx = 1; vcalcIdx < n0Actual / FLOAT_VECTOR_SIZE_I; vcalcIdx++) {
            add_v<ArchType::ASCEND_V200, float>(
                ls32UbufTensor[PingFlag * pSize],
                ls32UbufTensor[PingFlag * pSize],
                ls32UbufTensor[PingFlag * pSize + vcalcIdx * FLOAT_VECTOR_SIZE_I],
                mActual, 1, 1, 1, fn / BLOCK_SIZE_FLOAT, fn / BLOCK_SIZE_FLOAT, fn / BLOCK_SIZE_FLOAT);
            PIPE_BARRIER(V);
        }
        if (n0Actual % FLOAT_VECTOR_SIZE_I != 0) {
            SetMask(n0Actual % FLOAT_VECTOR_SIZE_I);
            add_v<ArchType::ASCEND_V200, float>(
                ls32UbufTensor[PingFlag * pSize],
                ls32UbufTensor[PingFlag * pSize],
                ls32UbufTensor[PingFlag * pSize + (n0Actual / FLOAT_VECTOR_SIZE_I) * FLOAT_VECTOR_SIZE_I],
                mActual, 1, 1, 1, fn / BLOCK_SIZE_FLOAT, fn / BLOCK_SIZE_FLOAT, fn / BLOCK_SIZE_FLOAT);
            PIPE_BARRIER(V);
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        }
        cadd_v<ArchType::ASCEND_V200, float>(
            llUbufTensor[PingFlag * UB_FLOAT_LINE_SIZE_I],
            ls32UbufTensor[PingFlag * pSize],
            mActual, 2, 1, fn / BLOCK_SIZE_FLOAT);
    }

    PIPE_BARRIER(V);
    SetMaskNorm();
    SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
    WAIT_FLAG(MTE1, MTE3, PingFlag);
    WAIT_FLAG(V, MTE3, PingFlag);

    if (mActual == 1) {
        ub_to_l1<ArchType::ASCEND_V200, half>(
            l1pPingBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            lpUbufTensor[PingFlag * pSize],
            1, fn / BLOCK_SIZE_I, 0, 0);
    } else {
        for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < n0AlignBlock; fractalBlkIdx++) {
            ub_to_l1<ArchType::ASCEND_V200, half>(
                l1pPingBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I + fractalBlkIdx * fm * BLOCK_SIZE_I],
                lpUbufTensor[PingFlag * pSize + fractalBlkIdx * BLOCK_SIZE_I],
                mActual,
                1,
                fn / BLOCK_SIZE_I - 1,
                0);
        }
    }

    SET_FLAG(MTE3, V, PingFlag);
    SET_FLAG(MTE3, MTE1, PingFlag);
    if (n1Actual != 0) {
        WAIT_FLAG(M, V, PongFlag);
        WAIT_FLAG(M, FIX, PongFlag);
        AscendC::FixpipeParams<half> intriParams;
        intriParams.mSize = 16;
        intriParams.nSize = 16;
        intriParams.srcStride = 16;
        intriParams.dstStride = 16;
        intriParams.SetNz2ndEnable(false);
        Fixpipe<half, half>(ls32UbufTensor.ReinterpretCast<half>()[PongFlag * LOCAL_STORAGE_BUFFER_SIZE],
        l0cBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],intriParams);
        Fixpipe<half, half>(ls32UbufTensor.ReinterpretCast<half>()[PongFlag * LOCAL_STORAGE_BUFFER_SIZE + 256],
        l0cBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I + 256],intriParams);


        SET_FLAG(FIX,S,PongFlag);
        WAIT_FLAG(FIX,S,PongFlag);
        SET_FLAG(S,V,PongFlag);
        WAIT_FLAG(S,V,PongFlag);
        PIPE_BARRIER(V);

        for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < n1AlignBlock; fractalBlkIdx++) {

                ub_to_ub<ArchType::ASCEND_V200, half>(
                lsUbufTensor[PongFlag * pSize + fractalBlkIdx * BLOCK_SIZE_I],
                ls32UbufTensor.ReinterpretCast<half>()[PongFlag * LOCAL_STORAGE_BUFFER_SIZE + fractalBlkIdx * fm * BLOCK_SIZE_I],
                0,
                mActual,
                1,
                0,
                bn / BLOCK_SIZE_I - 1
            );
        }
        PIPE_BARRIER(V);
        SET_FLAG(V, M, PongFlag);
        // uint32_t repeatTimes = (pSizeB + VECTOR_SIZE_I - 1) / VECTOR_SIZE_I;
        uint32_t repeatTimes = mActualRepeatTimesB;
        muls_v<ArchType::ASCEND_V200, half>(
            lsUbufTensor[PongFlag * pSize],
            lsUbufTensor[PongFlag * pSize],
            localTor,
            repeatTimes, 1, 1, 8, 8);
        PIPE_BARRIER(V);
        if (maskType != 0) {
            WAIT_FLAG(MTE1, V, PongFlag);
            SetMask(n1Actual % VECTOR_SIZE_I);
            Add(lsUbufTensor[PongFlag * pSize], lsUbufTensor[PongFlag * pSize], maskUbufTensor[PongFlag * pSize], 32, mActual, { 1, 1, 1, 2, 2, 2 });
            PIPE_BARRIER(V);
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
            SET_FLAG(V, MTE1, PongFlag);
        }

        if (n1Actual <= VECTOR_SIZE_I) {
            if (n1Actual != VECTOR_SIZE_I) {
                SetMask(n1Actual % VECTOR_SIZE_I);
            }
            cmax_v<ArchType::ASCEND_V200, half, AscendC::ReduceOrder::ORDER_ONLY_VALUE>(
                lmUbufTensor,
                lsUbufTensor[PongFlag * pSize],
                mActual, 1, 1, n1AlignBlock);
            PIPE_BARRIER(V);
        } else {
            ub_to_ub<ArchType::ASCEND_V200, half>(
                tvUbufTensor,
                lsUbufTensor[PongFlag * pSize],
                0, mActual, 8, (bn - VECTOR_SIZE_I) / BLOCK_SIZE_I, 0);
            PIPE_BARRIER(V);
            if (n1Actual % VECTOR_SIZE_I != 0) {
                SetMask(n1Actual % VECTOR_SIZE_I);
            }
            max_v<ArchType::ASCEND_V200, half>(
                tvUbufTensor,
                tvUbufTensor,
                lsUbufTensor[PongFlag * pSize + VECTOR_SIZE_I],
                mActual, 1, 1, 1, 8, 8, n1AlignBlock);
            PIPE_BARRIER(V);
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
            cmax_v<ArchType::ASCEND_V200, half, AscendC::ReduceOrder::ORDER_ONLY_VALUE>(
                lmUbufTensor,
                tvUbufTensor,
                mActual, 1, 1, 8);
            PIPE_BARRIER(V);
        }
        SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        
        PIPE_BARRIER(V);
        max_v<ArchType::ASCEND_V200, half>(
            hmUbufTensor,
            lmUbufTensor,
            gmUbufTensor[gmUOffset],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        sub_v<ArchType::ASCEND_V200, half>(
            dmUbufTensor[PongFlag * UB_HALF_LINE_SIZE_I],
            gmUbufTensor[gmUOffset],
            hmUbufTensor,
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        ExpandToBlockHalf(tvUbufTensor, hmUbufTensor, 2 * fm);
        ub_to_ub<ArchType::ASCEND_V200, half>(
            gmUbufTensor[gmUOffset],
            hmUbufTensor,
            0, 1, 2 * fm / BLOCK_SIZE_I, 0, 0);
        PIPE_BARRIER(V);

        if (bn < VECTOR_SIZE_I) {
            SetMask(bn);
        }
        for (uint32_t vSubIdx = 0; vSubIdx < n1AlignVector; vSubIdx++) {
            sub_v<ArchType::ASCEND_V200, half>(lsUbufTensor[PongFlag * pSize + vSubIdx * VECTOR_SIZE_I],
                                            lsUbufTensor[PongFlag * pSize + vSubIdx * VECTOR_SIZE_I],
                                            tvUbufTensor,
                                            mActual, 1, 1, 0, bn / BLOCK_SIZE_I, bn / BLOCK_SIZE_I, 2);
        }
        if (bn < VECTOR_SIZE_I) {
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        }

        PIPE_BARRIER(V);
        conv_v<ArchType::ASCEND_V200, half, float>(
            ls32UbufTensor[PongFlag * pSize],
            lsUbufTensor[PongFlag * pSize],
            mActualPSizeBAlignFloat, 1, 1, 8, 4);
        PIPE_BARRIER(V);
        exp_v<ArchType::ASCEND_V200, float>(
            ls32UbufTensor[PongFlag * pSize],
            ls32UbufTensor[PongFlag * pSize],
            mActualPSizeBAlignFloat, 1, 1, 8, 8);
        PIPE_BARRIER(V);
        WAIT_FLAG(MTE3, V, PongFlag);
        conv_v<ArchType::ASCEND_V200, float, half>(
            lpUbufTensor[PongFlag * pSize],
            ls32UbufTensor[PongFlag * pSize],
            mActualPSizeBAlignFloat, 1, 1, 4, 8);
        PIPE_BARRIER(V);
        SET_FLAG(V, MTE3, PongFlag);
        SetMaskNorm();

        if (n1Actual < FLOAT_VECTOR_SIZE_I) {
            if (n1Actual != FLOAT_VECTOR_SIZE_I) {
                SetVectorMask<int8_t>(0x0, ((long)1 << n1Actual) - 1);
            }
            cadd_v<ArchType::ASCEND_V200, float>(
                llUbufTensor[PongFlag * UB_FLOAT_LINE_SIZE_I],
                ls32UbufTensor[PongFlag * pSize],
                mActual,
                2,
                1,
                bn / BLOCK_SIZE_FLOAT);
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        } else {
            for (int64_t vcalcIdx = 1; vcalcIdx < n1Actual / FLOAT_VECTOR_SIZE_I; vcalcIdx++) {
                add_v<ArchType::ASCEND_V200, float>(
                    ls32UbufTensor[PongFlag * pSize],
                    ls32UbufTensor[PongFlag * pSize],
                    ls32UbufTensor[PongFlag * pSize + vcalcIdx * FLOAT_VECTOR_SIZE_I],
                    mActual,
                    1,
                    1,
                    1,
                    bn / BLOCK_SIZE_FLOAT,
                    bn / BLOCK_SIZE_FLOAT,
                    bn / BLOCK_SIZE_FLOAT);
                PIPE_BARRIER(V);
            }
            if (n1Actual % FLOAT_VECTOR_SIZE_I != 0) {
                SetVectorMask<int8_t>(0x0, ((long)1 << (n1Actual % FLOAT_VECTOR_SIZE_I)) - 1);
                add_v<ArchType::ASCEND_V200, float>(
                    ls32UbufTensor[PongFlag * pSize],
                    ls32UbufTensor[PongFlag * pSize],
                    ls32UbufTensor[PongFlag * pSize + (n1Actual / FLOAT_VECTOR_SIZE_I) * FLOAT_VECTOR_SIZE_I],
                    mActual,
                    1,
                    1,
                    1,
                    bn / BLOCK_SIZE_FLOAT,
                    bn / BLOCK_SIZE_FLOAT,
                    bn / BLOCK_SIZE_FLOAT);
                PIPE_BARRIER(V);
                SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
            }
            // dstRepStride填2是为了和cmax保持一致，max会多返回一个索引，这样更新rowsum时才可以对应相乘
            cadd_v<ArchType::ASCEND_V200, float>(
                llUbufTensor[PongFlag * UB_FLOAT_LINE_SIZE_I],
                ls32UbufTensor[PongFlag * pSize],
                mActual, 2, 1, bn / BLOCK_SIZE_FLOAT);
        }

        PIPE_BARRIER(V);
        SetMaskNorm();
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        WAIT_FLAG(MTE1, MTE3, PongFlag);
        WAIT_FLAG(V, MTE3, PongFlag);
        
        if (mActual == 1) {
            ub_to_l1<ArchType::ASCEND_V200, half>(
                l1pPongBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                lpUbufTensor[PongFlag * pSize],
                1, bn / BLOCK_SIZE_I, 0, 0);
        } else {
            for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < n1AlignBlock; fractalBlkIdx++) {
                ub_to_l1<ArchType::ASCEND_V200, half>(
                    l1pPingBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I + fractalBlkIdx * fm * BLOCK_SIZE_I],
                    lpUbufTensor[PongFlag * pSize + fractalBlkIdx * BLOCK_SIZE_I],
                    mActual,
                    1,
                    bn / BLOCK_SIZE_I - 1,
                    0);
            }
        }
        SET_FLAG(MTE3, V, PongFlag);
        SET_FLAG(MTE3, MTE1, PongFlag);
    }
    WAIT_FLAG(MTE3, MTE1, PingFlag);
    WAIT_FLAG(M, MTE1, PingFlag);
    if (mActual == 1) {
        l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
            l0aBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            l1pPingBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            0, 1, 0, 1, 0, 0);
    } else {
        l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::NZ, DataFormatT::ZZ>(
            l0aBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            l1pPingBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
            fm, fn, 0, 0, 0, 0);
    }
    
    SET_FLAG(MTE1, MTE3, PingFlag);
    SET_FLAG(MTE1, M, PingFlag);
    WAIT_FLAG(MTE1, M, PingFlag);
    WAIT_FLAG(MTE1, M, PingFlag + 2);
    WAIT_FLAG(V, M, PingFlag);

    mmad<ArchType::ASCEND_V200, half, half, half, false>(
        l0cBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I],
        l0aBufTensor.ReinterpretCast<half>()[PingFlag * L0AB_HALF_BUF_SIZE_I],
        l0bBufTensor.ReinterpretCast<half>()[PingFlag * L0AB_HALF_BUF_SIZE_I],
        mActual, fk, n0Actual, 1);
    
    SET_FLAG(M, MTE1, PingFlag);
    SET_FLAG(M, MTE1, PingFlag + 2);
    SET_FLAG(M, V, PingFlag);
    SET_FLAG(M, FIX, PingFlag);
    if (initKVE) {
        SET_FLAG(MTE1, MTE2, PingFlag);
        if (n1Actual == 0) {
            SET_FLAG(MTE1, MTE2, PongFlag);
        }
    }
    if (n1Actual != 0) {
        WAIT_FLAG(MTE3, MTE1, PongFlag);
        WAIT_FLAG(M, MTE1, PongFlag);
        if (mActual == 1) {
            l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::VECTOR, DataFormatT::VECTOR>(
                l0aBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                l1pPongBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                0, 1, 0, 1, 0, 0);
        } else {
            l1_to_l0_a<ArchType::ASCEND_V200, half, false, DataFormatT::NZ, DataFormatT::ZZ>(
                l0aBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                l1pPingBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
                fm, bn, 0, 0, 0, 0);
        }
        SET_FLAG(MTE1, MTE3, PongFlag);
        SET_FLAG(MTE1, M, PongFlag);
        WAIT_FLAG(MTE1, M, PongFlag);
        WAIT_FLAG(MTE1, M, PongFlag + 2);
        WAIT_FLAG(V, M, PongFlag);

        mmad<ArchType::ASCEND_V200, half, half, half, false>(
            l0cBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I],
            l0aBufTensor.ReinterpretCast<half>()[PongFlag * L0AB_HALF_BUF_SIZE_I],
            l0bBufTensor.ReinterpretCast<half>()[PongFlag * L0AB_HALF_BUF_SIZE_I],
            mActual, fk, n1Actual, 1);
        
        SET_FLAG(M, MTE1, PongFlag);
        SET_FLAG(M, MTE1, PongFlag + 2);
        SET_FLAG(M, V, PongFlag);
        SET_FLAG(M, FIX, PongFlag);
        if (initKVE) {
            SET_FLAG(MTE1, MTE2, PongFlag);
        }
    }
    WAIT_FLAG(M, V, PingFlag);
    WAIT_FLAG(M, FIX, PingFlag);

    for(uint32_t i = 0;i<16;i++)
    {
        AscendC::FixpipeParams<half> intriParams;
        intriParams.mSize = 16;
        intriParams.nSize = 16;
        intriParams.srcStride = 16;
        intriParams.dstStride = 16;
        intriParams.SetNz2ndEnable(false);
        Fixpipe<half, half>(loUbufTensor.ReinterpretCast<half>()[i*256],
        l0cBufTensor[PingFlag * L0AB_HALF_BUF_SIZE_I + i*256],intriParams);
    }


    SET_FLAG(FIX,S,PingFlag);
    WAIT_FLAG(FIX,S,PingFlag);
    SET_FLAG(S,V,PingFlag);
    WAIT_FLAG(S,V,PingFlag);
    PIPE_BARRIER(V);
    Cast(lsUbufTensor.ReinterpretCast<float>()[PingFlag * PV_BUFFER_SIZE], loUbufTensor.ReinterpretCast<half>()[PingFlag * PV_BUFFER_SIZE], RoundMode::CAST_NONE , oSize);
    PIPE_BARRIER(V);

    for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < fk / BLOCK_SIZE_I; fractalBlkIdx++) {

            ub_to_ub<ArchType::ASCEND_V200, float>(
            loUbufTensor[PingFlag * PV_BUFFER_SIZE + fractalBlkIdx * BLOCK_SIZE_I],
            lsUbufTensor.ReinterpretCast<float>()[fractalBlkIdx * fm * BLOCK_SIZE_I],
            0,
            mActual,
            2,
            0,
            2 * fk / BLOCK_SIZE_I - 2
        );

    }
    PIPE_BARRIER(V);
    if (n1Actual != 0) {
        WAIT_FLAG(M, V, PongFlag);
        WAIT_FLAG(M, FIX, PongFlag);
        for(uint32_t i = 0;i<16;i++)
        {
            AscendC::FixpipeParams<half> intriParams;
            intriParams.mSize = 16;
            intriParams.nSize = 16;
            intriParams.srcStride = 16;
            intriParams.dstStride = 16;
            intriParams.SetNz2ndEnable(false);
            Fixpipe<half, half>(loUbufTensor.ReinterpretCast<half>()[PongFlag * PV_BUFFER_SIZE * 2 + i*256],
            l0cBufTensor[PongFlag * L0AB_HALF_BUF_SIZE_I + i*256],intriParams);
        }
        SET_FLAG(FIX,S,PongFlag);
        WAIT_FLAG(FIX,S,PongFlag);
        SET_FLAG(S,V,PongFlag);
        WAIT_FLAG(S,V,PongFlag);
        PIPE_BARRIER(V);
        Cast(lsUbufTensor.ReinterpretCast<float>()[PongFlag * PV_BUFFER_SIZE], loUbufTensor.ReinterpretCast<half>()[PongFlag * PV_BUFFER_SIZE * 2], RoundMode::CAST_NONE , oSize);
        PIPE_BARRIER(V);

        for (uint32_t fractalBlkIdx = 0; fractalBlkIdx < fk / BLOCK_SIZE_I; fractalBlkIdx++) {

            ub_to_ub<ArchType::ASCEND_V200, float>(
                loUbufTensor[PongFlag * PV_BUFFER_SIZE + fractalBlkIdx * BLOCK_SIZE_I],
                lsUbufTensor.ReinterpretCast<float>()[PongFlag * PV_BUFFER_SIZE + fractalBlkIdx * fm * BLOCK_SIZE_I],
                0,
                mActual,
                2,
                0,
                2 * fk / BLOCK_SIZE_I - 2
            );

        }
        PIPE_BARRIER(V);
    }
    if (initGgO == 0) {
        conv_v<ArchType::ASCEND_V200, half, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            dmUbufTensor[PingFlag * UB_HALF_LINE_SIZE_I],
            1, 1, 1, uint16_t(8), uint16_t(4));
        PIPE_BARRIER(V);
        exp_v<ArchType::ASCEND_V200, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor.ReinterpretCast<float>(),
            1, 1, 1, uint16_t(8), uint16_t(8));
        PIPE_BARRIER(V);
        SetMask(2 * fm);
        mul_v<ArchType::ASCEND_V200, float>(
            glUbufTensor[glUOffset],
            tvUbufTensor.ReinterpretCast<float>(),
            glUbufTensor[glUOffset],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        add_v<ArchType::ASCEND_V200, float>(
            glUbufTensor[glUOffset],
            glUbufTensor[glUOffset],
            llUbufTensor[PingFlag * UB_FLOAT_LINE_SIZE_I],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        ExpandToBlockHalf(tvUbufTensor, dmUbufTensor[PingFlag * UB_HALF_LINE_SIZE_I], 2 * fm);

        // (fm, 16) -> (fm, fk)
        // 往后放，这样half->float可以原地转
        if (fk < VECTOR_SIZE_I) {
            SetMask(fk % VECTOR_SIZE_I);
        }
        for (uint32_t mIdx = 0; mIdx < mActual; mIdx++) {
            // *2是因为max结果有value和idx两部分
            adds_v<ArchType::ASCEND_V200, half>(
                tvUbufTensor[8192 - fm * fk + mIdx * fk],
                tvUbufTensor[mIdx * BLOCK_SIZE_I * 2],
                0.0, kAlignVector, 1, 0, 8, 0);
            PIPE_BARRIER(V);
        }
        if (fk < VECTOR_SIZE_I) {
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        }

        conv_v<ArchType::ASCEND_V200, half, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor[8192 - fm * fk],
            mActualOSizeAlignFloat , 1, 1, uint16_t(8), uint16_t(4));
        PIPE_BARRIER(V);
        exp_v<ArchType::ASCEND_V200, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor.ReinterpretCast<float>(),
            mActualOSizeAlignFloat , 1, 1, uint16_t(8), uint16_t(8));
        PIPE_BARRIER(V);
        if (vmPingPongFlag == 1) {
            WAIT_FLAG(MTE3, V, EVENT_ID2);
            vmPingPongFlag = 0;
        }
        mul_v<ArchType::ASCEND_V200, float>(
            goUbufTensor[goUOffset],
            goUbufTensor[goUOffset],
            tvUbufTensor.ReinterpretCast<float>(),
            mActualOSizeAlignFloat , 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        add_v<ArchType::ASCEND_V200, float>(
            goUbufTensor[goUOffset],
            goUbufTensor[goUOffset],
            loUbufTensor[PingFlag * PV_BUFFER_SIZE],
            mActualOSizeAlignFloat , 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
    } else {
        ub_to_ub<ArchType::ASCEND_V200, float>(
            glUbufTensor[glUOffset],
            llUbufTensor[PingFlag * UB_FLOAT_LINE_SIZE_I],
            0, 1, 2 * fm / BLOCK_SIZE_FLOAT, 0, 0);
        PIPE_BARRIER(V);
        if (vmPingPongFlag == 1) {
            WAIT_FLAG(MTE3, V, EVENT_ID2);
            vmPingPongFlag = 0;
        }
        ub_to_ub<ArchType::ASCEND_V200, float>(
            goUbufTensor[goUOffset],
            loUbufTensor[PingFlag * PV_BUFFER_SIZE],
            0, 1, fm * fk / BLOCK_SIZE_FLOAT, 0, 0);
        PIPE_BARRIER(V);
    }
    PIPE_BARRIER(V);
    initGgO = 0;

    if (n1Actual != 0) {
        conv_v<ArchType::ASCEND_V200, half, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            dmUbufTensor[PongFlag * UB_HALF_LINE_SIZE_I],
            1, 1, 1, uint16_t(8), uint16_t(4));
        PIPE_BARRIER(V);
        exp_v<ArchType::ASCEND_V200, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor.ReinterpretCast<float>(),
            1, 1, 1, uint16_t(8), uint16_t(8));
        PIPE_BARRIER(V);
        SetMask(2 * fm);
        mul_v<ArchType::ASCEND_V200, float>(
            glUbufTensor[glUOffset],
            tvUbufTensor.ReinterpretCast<float>(),
            glUbufTensor[glUOffset],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        add_v<ArchType::ASCEND_V200, float>(
            glUbufTensor[glUOffset],
            glUbufTensor[glUOffset],
            llUbufTensor[PongFlag * UB_FLOAT_LINE_SIZE_I],
            1, 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        ExpandToBlockHalf(tvUbufTensor, dmUbufTensor[PongFlag * UB_HALF_LINE_SIZE_I], 2 * fm);
        if (fk < VECTOR_SIZE_I) {
            SetMask(fk % VECTOR_SIZE_I);
        }
        for (uint32_t mIdx = 0; mIdx < mActual; mIdx++) {
            adds_v<ArchType::ASCEND_V200, half>(
                tvUbufTensor[8192 - fm * fk + mIdx * fk],
                tvUbufTensor[mIdx * BLOCK_SIZE_I * 2],
                0.0, kAlignVector, 1, 0, 8, 0);
            PIPE_BARRIER(V);
        }
        if (fk < VECTOR_SIZE_I) {
            SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        }
        
        conv_v<ArchType::ASCEND_V200, half, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor[8192 - fm * fk],
            mActualOSizeAlignFloat , 1, 1, uint16_t(8), uint16_t(4));
        PIPE_BARRIER(V);
        exp_v<ArchType::ASCEND_V200, float>(
            tvUbufTensor.ReinterpretCast<float>(),
            tvUbufTensor.ReinterpretCast<float>(),
            mActualOSizeAlignFloat , 1, 1, uint16_t(8), uint16_t(8));
        PIPE_BARRIER(V);
        if (vmPingPongFlag == 1) {
            WAIT_FLAG(MTE3, V, EVENT_ID2);
            vmPingPongFlag = 0;
        }
        mul_v<ArchType::ASCEND_V200, float>(
            goUbufTensor[goUOffset],
            goUbufTensor[goUOffset],
            tvUbufTensor.ReinterpretCast<float>(),
            mActualOSizeAlignFloat , 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        add_v<ArchType::ASCEND_V200, float>(
            goUbufTensor[goUOffset],
            goUbufTensor[goUOffset],
            loUbufTensor[PongFlag * PV_BUFFER_SIZE],
            mActualOSizeAlignFloat , 1, 1, 1, 8, 8, 8);
        PIPE_BARRIER(V);
        SET_FLAG(V, M, PongFlag);
    }
    SET_FLAG(V, M, PingFlag);
    if (wrapO == 1) {
        SetMask(fm * 2);
        conv_v<ArchType::ASCEND_V200, float, half>(
            glUbufTensor[glUOffset].ReinterpretCast<half>(),
            glUbufTensor[glUOffset],
            1, 1, 1, uint16_t(4), uint16_t(8));
        PIPE_BARRIER(V);
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        conv_v<ArchType::ASCEND_V200, float, half>(
            goUbufTensor[goUOffset].ReinterpretCast<half>(),
            goUbufTensor[goUOffset],
            mActualOSizeAlignFloat , 1, 1, uint16_t(4), uint16_t(8));
        PIPE_BARRIER(V);
        ExpandToBlockHalf(tvUbufTensor, glUbufTensor[glUOffset].ReinterpretCast<half>(), 2 * fm);
        SetVectorMask<int8_t>(0x0, ((long)1 << (16)) - 1);
        
        for (int32_t vdivIdx = 0; vdivIdx < (fk / BLOCK_SIZE_I); ++vdivIdx) { // Oi / li
            div_v<ArchType::ASCEND_V200, half>(
                goUbufTensor[goUOffset].ReinterpretCast<half>()[vdivIdx * BLOCK_SIZE_I],
                goUbufTensor[goUOffset].ReinterpretCast<half>()[vdivIdx * BLOCK_SIZE_I],
                tvUbufTensor,
                mActual,
                1,
                1,
                1,
                fk / BLOCK_SIZE_I,
                fk / BLOCK_SIZE_I,
                2);
            PIPE_BARRIER(V);
        }
        SetVectorMask<int8_t>(0xffffffffffffffff, 0xffffffffffffffff);
        PIPE_BARRIER(V);
        SET_FLAG(V, MTE3, EVENT_ID2);
        WAIT_FLAG(V, MTE3, EVENT_ID2);
        for (uint32_t copyOutIdx = 0; copyOutIdx < fk / BLOCK_SIZE_I; copyOutIdx++) {
            ub_to_gm<ArchType::ASCEND_V200, half>(
                gmDstOTensor[(int64_t)(dstoOffset + copyOutIdx * BLOCK_SIZE_I * ntokensQ)],
                goUbufTensor[goUOffset].ReinterpretCast<half>()[copyOutIdx * BLOCK_SIZE_I],
                0,
                mActual,
                1,
                fk / BLOCK_SIZE_I - 1,
                0);
        }
        if (vmPingPongFlag == 0) {
            SET_FLAG(MTE3, V, EVENT_ID2);
            vmPingPongFlag = 1;
        }
    }
}

template <typename IFAT>
class PagedAttentionDecoderMask {
public:
    __aicore__ inline PagedAttentionDecoderMask(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *blockTable,  __gm__ uint8_t *allSeqLengthsQ, __gm__ uint8_t *attentionOut,
                                __gm__ uint8_t *workspace, const typename IFAT::TilingType *__restrict tiling);
    __aicore__ inline void Process();

    using T = float;
    using Q_T = typename IFAT::queryType;
    using KV_T = typename IFAT::kvType;
    using OUT_T = typename IFAT::outputType;

protected:
    const typename IFAT::TilingType *__restrict tilingData = nullptr;

    GlobalTensor<int64_t> promptLensGmTensor;
    GlobalTensor<int64_t> contextLensGmTensor;
    GlobalTensor<int32_t> blockTablesGmTensor;
    GlobalTensor<int64_t> allPromptLensGmTensor;
    uint32_t numTokens = 0;
    uint32_t numTokensPad = 0;
    uint32_t numHeads = 0;
    uint32_t embeddingSize = 0;
    uint32_t numBlocks = 0;
    uint32_t blockSize = 0;
    uint32_t maxNumBlocksPerQuery = 0;
    half tor = 0;
    uint32_t kvHeads = 0;
    uint32_t groupNum = 0;
    uint32_t scaleType = 0;
    uint32_t headSplit = 1;
    uint32_t maskType = 0;
    uint32_t maskStride = 0;
    uint32_t runMode = 0;
    int64_t headMaskStride = 0;
    int64_t batchMaskStride = 0;
    uint32_t maxTokensQ = 1;

    uint32_t seqStepQ_ = 0;
    uint32_t startBatchId_ = 0;
    uint32_t qBlkNumByStartBatch_ = 0;
    uint32_t endBatchId_ = 0;

    uint32_t startBlk = 0;
    uint32_t endBlk = 0;
    uint32_t startBatch = 0;
    uint32_t endBatch = 0;
    __gm__ uint8_t *query;
    __gm__ uint8_t *key;
    __gm__ uint8_t *value;
    __gm__ uint8_t *attenMask;
    __gm__ uint8_t *attentionOut;

    template <typename T> __aicore__ inline T Align(T num, T rnd)
    {
        return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
    }
    __aicore__ inline void InitTilingData();
    __aicore__ inline void CalcLoopStartInfo();
    __aicore__ inline void RunDefault(uint32_t startBlk, uint32_t endBlk, uint32_t numHeads, uint32_t startBatch,
                                        uint32_t endBatch, uint32_t kvHeads, uint64_t batchMaskStride, uint64_t headMaskStride,
                                        uint64_t strideKV, uint32_t groupNum, uint32_t blockSize, uint64_t strideQO,
                                        uint32_t maxNumBlocksPerQuery, uint32_t embeddingSize, uint32_t maskStride,
                                        uint32_t maskType, uint32_t headSplit,
                                        AscendC::GlobalTensor<int64_t> promptLensGmTensor,
                                        AscendC::GlobalTensor<int64_t> contextLensGmTensor,
                                        AscendC::GlobalTensor<int32_t> blockTablesGmTensor,
                                        PagedAttentionDecoder<CalcMode::CALC_MODE_DEFAULT> &pa,
                                        PagedAttentionDecoder<CalcMode::CALC_MODE_PREFILL> &paPrefill,
                                        uint32_t scaleType, half tor, AscendC::GlobalTensor<int64_t> allPromptLensGmTensor);
    __aicore__ inline void SyncStart()
    {
        SET_FLAG(M, MTE1, EVENT_ID0);
        SET_FLAG(M, MTE1, EVENT_ID1);
        SET_FLAG(M, MTE1, EVENT_ID2);
        SET_FLAG(M, MTE1, EVENT_ID3);
        SET_FLAG(V, M, EVENT_ID0);
        SET_FLAG(V, M, EVENT_ID1);
        SET_FLAG(V, M, EVENT_ID2);
        SET_FLAG(V, M, EVENT_ID3);
        SET_FLAG(V, MTE1, EVENT_ID0);
        SET_FLAG(V, MTE1, EVENT_ID1);
        SET_FLAG(MTE3, V, EVENT_ID0);
        SET_FLAG(MTE3, V, EVENT_ID1);
        SET_FLAG(MTE3, V, EVENT_ID2);
        SET_FLAG(MTE3, V, EVENT_ID3);
        SET_FLAG(MTE1, MTE3, EVENT_ID0);
        SET_FLAG(MTE1, MTE3, EVENT_ID1);
        SET_FLAG(MTE1, MTE2, EVENT_ID0);
        SET_FLAG(MTE1, MTE2, EVENT_ID1);
        SET_FLAG(MTE1, MTE2, EVENT_ID2);
        SET_FLAG(MTE1, MTE2, EVENT_ID3);
    #if __CCE_AICORE__ == 100
    #else
        SET_FLAG(MTE1, MTE2, EVENT_ID4);
        SET_FLAG(MTE1, MTE2, EVENT_ID5);
        SET_FLAG(MTE1, MTE2, EVENT_ID6);
        SET_FLAG(MTE1, MTE2, EVENT_ID7);
    #endif
    }

    __aicore__ inline void SyncEnd()
    {
        WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
    #if __CCE_AICORE__ == 100
    #else
        WAIT_FLAG(MTE1, MTE2, EVENT_ID4);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID5);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID6);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID7);
    #endif
        WAIT_FLAG(V, MTE1, EVENT_ID0);
        WAIT_FLAG(V, MTE1, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE3, EVENT_ID0);
        WAIT_FLAG(MTE1, MTE3, EVENT_ID1);
        WAIT_FLAG(MTE3, V, EVENT_ID0);
        WAIT_FLAG(MTE3, V, EVENT_ID1);
        WAIT_FLAG(MTE3, V, EVENT_ID2);
        WAIT_FLAG(MTE3, V, EVENT_ID3);
        WAIT_FLAG(V, M, EVENT_ID0);
        WAIT_FLAG(V, M, EVENT_ID1);
        WAIT_FLAG(V, M, EVENT_ID2);
        WAIT_FLAG(V, M, EVENT_ID3);
        WAIT_FLAG(M, MTE1, EVENT_ID0);
        WAIT_FLAG(M, MTE1, EVENT_ID1);
        WAIT_FLAG(M, MTE1, EVENT_ID2);
        WAIT_FLAG(M, MTE1, EVENT_ID3);
        PIPE_BARRIER(ALL);
    }
};


template <typename IFAT>
__aicore__ inline void PagedAttentionDecoderMask<IFAT>::Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                                                __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
                                                                __gm__ uint8_t *blockTable, __gm__ uint8_t *allSeqLengthsQ, __gm__ uint8_t *attentionOut, __gm__ uint8_t *workspace,
                                                                const typename IFAT::TilingType *__restrict tiling)
{
    promptLensGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(actualSeqLengthsQ));
    contextLensGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(actualSeqLengths));
    blockTablesGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(blockTable));
    allPromptLensGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(allSeqLengthsQ));
    this->tilingData = tiling;
    this->query = query;
    this->key = key;
    this->value = value;
    this->attenMask = attenMask;
    this->attentionOut = attentionOut;
    this->promptLensGmTensor.SetValue(0, tilingData->tilingBase.actualSeqLengthsQ);
    InitTilingData();
}

template <typename IFAT>
__aicore__ inline void PagedAttentionDecoderMask<IFAT>::Process()
{
    SetMaskNorm();
    SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    SetLoadDataPaddingValue<uint64_t>(uint16_t(0));
    SetAtomicNone();

    SET_FLAG(MTE2, S, EVENT_ID0);
    WAIT_FLAG(MTE2, S, EVENT_ID0);

    uint64_t strideQO = numTokensPad * embeddingSize;
    uint64_t strideKV = blockSize * embeddingSize;

    PagedAttentionDecoder<CalcMode::CALC_MODE_DEFAULT> pa(query, key, value, attenMask, attentionOut, tor, numTokensPad, blockSize, maskStride);
    PagedAttentionDecoder<CalcMode::CALC_MODE_PREFILL> paPrefill(query, key, value, attenMask, attentionOut, tor, numTokensPad, blockSize, maskStride);

    SET_FLAG(S, MTE2, EVENT_ID0);
    WAIT_FLAG(S, MTE2, EVENT_ID0);

    SyncStart();
    RunDefault(startBlk, endBlk, numHeads, startBatch, endBatch, kvHeads,
                batchMaskStride, headMaskStride, strideKV, groupNum, blockSize,
                strideQO, maxNumBlocksPerQuery, embeddingSize, maskStride, maskType, headSplit, promptLensGmTensor,
                contextLensGmTensor, blockTablesGmTensor, pa, paPrefill, scaleType, tor, allPromptLensGmTensor);
    SyncEnd();
}

template <typename IFAT>
__aicore__ inline void PagedAttentionDecoderMask<IFAT>::InitTilingData()
{
    uint32_t tmp_block_idx = GetBlockIdx();
    startBlk = tilingData->tilingPerCore.startBlk[tmp_block_idx];
    endBlk = tilingData->tilingPerCore.endBlk[tmp_block_idx];
    startBatch = tilingData->tilingPerCore.startBatch[tmp_block_idx];
    endBatch = tilingData->tilingPerCore.endBatch[tmp_block_idx];
    numTokens = tilingData->tilingBase.batchSize;
    numHeads = tilingData->tilingBase.qHeadNum;
    embeddingSize = tilingData->tilingBase.headSize;
    numBlocks = tilingData->tilingBase.totalBlockNum;
    blockSize = tilingData->tilingBase.blockSize;
    maxNumBlocksPerQuery = tilingData->tilingBase.maxBlockNumPerBatch;
    tor = tilingData->tilingBase.scaleValue;
    kvHeads = tilingData->tilingBase.kvHeadNum;
    maskType = tilingData->tilingBase.attenMaskFlag;
    headMaskStride = tilingData->tilingPerCore.maskHeadStride;
    batchMaskStride = tilingData->tilingPerCore.maskBatchStride;
    maxTokensQ = tilingData->tilingPerCore.qTokens;
    seqStepQ_ = tilingData->tilingBase.querySeqStep;
    numTokensPad = maxTokensQ;
    groupNum = numHeads / kvHeads;
    maskStride = BLOCK_SIZE_I;
    runMode = 0;
    CalcLoopStartInfo();
}

template <typename IFAT>
__aicore__ inline void PagedAttentionDecoderMask<IFAT>::CalcLoopStartInfo()
{
    bool startInit = false;
    uint32_t qBlkNumByCurBatch = 0;

    for (uint32_t bId = 0; bId < numTokens; bId++) {
        uint32_t qSeqBlock = ((uint32_t)(promptLensGmTensor.GetValue(bId)) + seqStepQ_ - 1) / seqStepQ_;
        uint32_t qBlkNumCurBatch = qSeqBlock * numHeads;
        if (!startInit && (qBlkNumByCurBatch + qBlkNumCurBatch > startBlk)) {
            startBatchId_ = bId;
            startInit = true;
            qBlkNumByStartBatch_ = qBlkNumByCurBatch;
        }
        if (qBlkNumByCurBatch + qBlkNumCurBatch >= endBlk) {
            endBatchId_ = bId;
            break;
        }
        qBlkNumByCurBatch += qBlkNumCurBatch;
    }
}

template <typename IFAT>
__aicore__ inline void PagedAttentionDecoderMask<IFAT>::RunDefault(uint32_t startBlk, uint32_t endBlk, uint32_t numHeads, uint32_t startBatch,
                                                                   uint32_t endBatch, uint32_t kvHeads, uint64_t batchMaskStride, uint64_t headMaskStride,
                                                                   uint64_t strideKV, uint32_t groupNum, uint32_t blockSize, uint64_t strideQO,
                                                                   uint32_t maxNumBlocksPerQuery, uint32_t embeddingSize, uint32_t maskStride,
                                                                   uint32_t maskType, uint32_t headSplit,
                                                                   AscendC::GlobalTensor<int64_t> promptLensGmTensor,
                                                                   AscendC::GlobalTensor<int64_t> contextLensGmTensor,
                                                                   AscendC::GlobalTensor<int32_t> blockTablesGmTensor,
                                                                   PagedAttentionDecoder<CalcMode::CALC_MODE_DEFAULT> &pa,
                                                                   PagedAttentionDecoder<CalcMode::CALC_MODE_PREFILL> &paPrefill,
                                                                   uint32_t scaleType, half tor, AscendC::GlobalTensor<int64_t> allPromptLensGmTensor)
{
    uint32_t allQLen = allPromptLensGmTensor.GetValue(0);

    uint32_t curBatch = startBatchId_;
    uint32_t qBlkNumByCurBatch = qBlkNumByStartBatch_;
    uint32_t promptLenCurBatch = (uint32_t)(promptLensGmTensor.GetValue(curBatch));
    uint32_t qSeqBlockNum = (promptLenCurBatch + seqStepQ_ - 1) / seqStepQ_;
    uint32_t qBlkNumCurBatch = qSeqBlockNum * numHeads;
    for (uint32_t taskId = startBlk; taskId < endBlk; taskId++) {
        if (taskId >= qBlkNumByCurBatch + qBlkNumCurBatch) {
            curBatch += 1;
            qBlkNumByCurBatch += qBlkNumCurBatch;
            promptLenCurBatch = (uint32_t)(promptLensGmTensor.GetValue(curBatch));
            qSeqBlockNum = (promptLenCurBatch + seqStepQ_ - 1) / seqStepQ_;
            qBlkNumCurBatch = qSeqBlockNum * numHeads;
        }
        uint32_t headId = (taskId - qBlkNumByCurBatch) / qSeqBlockNum;
        uint32_t qSeqBlockIdx = (taskId - qBlkNumByCurBatch) % qSeqBlockNum;
        uint32_t repeatLen = min(headSplit, min(endBlk - taskId, groupNum - headId % groupNum));
        uint32_t contextLen = contextLensGmTensor.GetValue(0);
        uint32_t nLoop = (allQLen + blockSize - 1) / blockSize;


        uint32_t tail = allQLen % blockSize == 0 ? blockSize : allQLen % blockSize;
        uint32_t mActual =
            (qSeqBlockIdx == qSeqBlockNum - 1) ? (promptLenCurBatch - qSeqBlockIdx * seqStepQ_) : seqStepQ_;
        uint32_t roundM = Align<uint32_t>(mActual, 16);
        uint32_t __k = embeddingSize;
        uint32_t roundK = Align<uint32_t>(__k, 16);
        uint64_t kvHeadOffset = (headId / groupNum) * strideKV;
        half localTor = 0;
        for (uint32_t nIdx = 0; nIdx < nLoop; nIdx += 2) {
            uint64_t numBlocksId0 =blockTablesGmTensor[curBatch * maxNumBlocksPerQuery].GetValue(nIdx);
            uint64_t kvOffset0 = numBlocksId0 * blockSize * kvHeads * embeddingSize + kvHeadOffset;
            uint64_t numBlocksId1 = 0;
            uint64_t kvOffset1 = 0;
            if ((nIdx + 1) != nLoop) {
                uint64_t numBlocksId1 =blockTablesGmTensor[curBatch * maxNumBlocksPerQuery].GetValue(nIdx + 1);
                kvOffset1 = numBlocksId1 * blockSize * kvHeads * embeddingSize + kvHeadOffset;
            }
            uint32_t warpO = (nIdx == (nLoop - 1) || (nIdx + 1) == (nLoop - 1)) ? 1 : 0;
            uint32_t initG = (nIdx == 0) ? 1 : 0;
            uint32_t n0Actual = (nIdx == nLoop - 1) ? tail : blockSize;
            uint32_t n1Actual = ((nIdx + 1) == nLoop - 1) ? tail : blockSize;
            uint32_t roundN0 = Align<uint32_t>(n0Actual, 16);
            uint32_t roundN1 = Align<uint32_t>(n1Actual, 16);
            if ((nIdx + 1) == (nLoop)) {
                n1Actual = 0;
            }

            uint64_t qOffset = curBatch * embeddingSize * numHeads * maxTokensQ +        // batchOffset
                               headId * strideQO +                                       // headOffset
                               qSeqBlockIdx * seqStepQ_ * BLOCK_SIZE_I;                  // seqBlockOffset(NZ)
            uint64_t maskOffset = curBatch * batchMaskStride + qSeqBlockIdx * seqStepQ_ * contextLen + nIdx * blockSize;
            for (uint32_t headOffset = 0; headOffset < repeatLen; ++headOffset) {
                uint32_t initKV = (headOffset == 0) ? 1 : 0; // kv move to L1 flags
                uint32_t initKVE = (warpO && headOffset == repeatLen - 1) ? 1 : 0; // synchronization for head loop end
                pa.Init(qOffset, kvOffset0, kvOffset0, kvOffset1, kvOffset1, maskOffset, qOffset, initG, warpO);
                pa.Decode(roundM, roundN0, roundK, roundN1, mActual, n0Actual, n1Actual, maskType, initKVE,
                            headOffset, initKV, localTor, scaleType, promptLensGmTensor.GetValue(0), contextLensGmTensor.GetValue(0));
                qOffset += strideQO;
                maskOffset += headMaskStride;
            }
        }
        taskId += repeatLen - 1;
    }
}
#endif // UNPAD_PAGED_ATTENTION_DECODER_H