/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */
#ifndef QUANT_BATCH_MATMUL_V3_UTILS_H
#define QUANT_BATCH_MATMUL_V3_UTILS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace QBM {
using namespace AscendC;

// Weight type template parameter
constexpr int WEIGHT_INT8 = 0;
constexpr int WEIGHT_INT4 = 1;

// Scale type template parameter
constexpr int SCALE_FP32 = 0;
constexpr int SCALE_INT32 = 1;
constexpr int SCALE_UINT64 = 2;

// Cube micro-tile sizes for 310P (int8 x int8)
constexpr uint32_t CUBE_M0 = 16;
constexpr uint32_t CUBE_N0 = 16;
constexpr uint32_t CUBE_K0_INT8 = 32;
constexpr uint32_t CUBE_K0_INT4 = 64;

constexpr uint32_t UB_BLOCK_SIZE = 32;
constexpr uint32_t L0C_ELEMENT_SIZE = 4;  // int32

template <typename T>
__aicore__ inline T AlignUp(T a, T base) {
    return (a + base - 1) / base * base;
}

template <uint32_t base>
__aicore__ inline uint32_t AlignUp(uint32_t a) {
    return (a + base - 1) / base * base;
}

template <typename T>
__aicore__ inline T Min(T a, T b) {
    return a < b ? a : b;
}

template <typename T>
__aicore__ inline T Max(T a, T b) {
    return a > b ? a : b;
}

template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr) {
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}

}  // namespace QBM

#endif  // QUANT_BATCH_MATMUL_V3_UTILS_H
