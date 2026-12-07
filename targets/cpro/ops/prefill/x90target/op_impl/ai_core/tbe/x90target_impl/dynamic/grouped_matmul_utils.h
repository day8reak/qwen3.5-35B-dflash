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
 * \file grouped_matmul_utils.h
 * \brief Utilities for GroupedMatmulV555 (A8W4 MSD on Ascend 310P)
 */
#ifndef ASCENDC_GROUPED_MATMUL_UTILS_H
#define ASCENDC_GROUPED_MATMUL_UTILS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

// A8W4 MSD defines for 310P: always active since this operator only supports A8W4
#define GMM_ANTI_QUANT_A8W4_MSD
#define GMM_ANTI_QUANT_A8W4
#define GMM_ANTI_QUANT_A8W4_MSD_OUT_FP16

#define MM_DTYPE_Y int32_t

#if defined(CONST_TILING)
  #define TILING_TYPE const int32_t
#else
  #define TILING_TYPE __gm__ int32_t
#endif

#if defined(CONST_TILING)
  #define GET_TILING_DATA_MEMBER_ADDR(tilingType, member, var, tiling)            \
    GET_TILING_DATA_MEMBER(tilingType, member, obj, tiling);                      \
    const int32_t* (var) = (const int32_t*)((const uint8_t*)&obj);
#else
  #define GET_TILING_DATA_MEMBER_ADDR(tilingType, member, var, tiling)            \
    size_t offset##var = (size_t)(&((tilingType*)0)->member);                     \
    __gm__ int32_t* (var) = (__gm__ int32_t*)((tiling) + (offset##var));
#endif

namespace GROUPED_MATMUL {
using namespace AscendC;

constexpr uint32_t INT8_BITS = 8;
constexpr uint32_t UB_BLOCK_UNIT_SIZE = 32;

template <typename T>
__aicore__ inline T Max(T a, T b) {
    return a > b ? a : b;
}

template <typename T>
__aicore__ inline T Min(T a, T b) {
    return a > b ? b : a;
}

template <uint32_t base, typename T = uint32_t>
__aicore__ inline T AlignUp(T a) {
  return (a + base - 1) / base * base;
}

template <typename T>
__aicore__ inline T AlignUp(T a, T base) {
  return (a + base - 1) / base * base;
}

template <>
__aicore__ inline uint32_t AlignUp<4, uint32_t>(uint32_t a) {
  return (a + 3) & ~3;
}

template <>
__aicore__ inline uint32_t AlignUp<8, uint32_t>(uint32_t a) {
  return (a + 7) & ~7;
}

template <>
__aicore__ inline uint32_t AlignUp<16, uint32_t>(uint32_t a) {
  return (a + 15) & ~15;
}

template <>
__aicore__ inline uint32_t AlignUp<32, uint32_t>(uint32_t a) {
  return (a + 31) & ~31;
}

template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr) {
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}

}  // namespace GROUPED_MATMUL

#endif  // ASCENDC_GROUPED_MATMUL_UTILS_H
