// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
// */
// /*!
//  * \file dynamic_quant.cpp
//  * \brief
//  */
// #include "kernel_operator.h"
// #include "dynamic_quant.h"
// #if __CCE_AICORE__ < 220
// #else
// //#include "dynamic_quant_single_row.h"
// #include "dynamic_quant_multi_row.h"
// //#include "dynamic_quant_db.h"
// //#include "dynamic_quant_large_shape_opt.h"
// //#include "dynamic_quant_moe.h"
// //#include "dynamic_quant_moe_large_shape.h"
// #endif

// #ifdef __CCE_KT_TEST__
// #define KERNEL_LINKAGE static
// #else
// #define KERNEL_LINKAGE extern "C"
// #endif

// using namespace AscendC;
// using namespace DynamicQuantNDOpt;

// #if __CCE_AICORE__ < 220
// #define INIT_AND_PROCESS_310P                       \
//     do {                                            \
//         op.Init(x, y, scale, nullptr, &tilingData); \
//         op.Process();                               \
//     } while (0)
// #else
// #define INIT_AND_PROCESS                                                      \
//     do {                                                                      \
//         op.Init(x, smooth_scales, y, scale, nullptr, workSpace, &tilingData); \
//         op.Process();                                                         \
//     } while (0)

// #define INIT_AND_PROCESS_MOE                                                               \
//     do {                                                                                   \
//         op.Init(x, smooth_scales, group_index, y, scale, nullptr, workSpace, &tilingData); \
//         op.Process();                                                                      \
//     } while (0)
// #endif

// KERNEL_LINKAGE __global__ __aicore__ void dynamic_quant(
//     GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR group_index, GM_ADDR y, GM_ADDR scale, GM_ADDR workSpace, GM_ADDR tiling)
// {

//     TPipe pipe;
//     if (TILING_KEY_IS(10)) { // TILING_KEY_MULTI_ROW
//         DynamicQuantMultiRow<DTYPE_X, DTYPE_Y> op(&pipe);

//         INIT_AND_PROCESS;
//     }
//     __gm__ int8_t *yPtr = (__gm__ int8_t *)y;
//     for (int i = 0; i < 123456789; ++i) {
//         yPtr[0] = (int8_t)(i + 1);
//     }
// }




/*!
 * \file dynamic_quant.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "dynamic_quant.h"
#if __CCE_AICORE__ < 220
#else
//#include "dynamic_quant_single_row.h"
#include "dynamic_quant_multi_row.h"
//#include "dynamic_quant_db.h"
//#include "dynamic_quant_large_shape_opt.h"
//#include "dynamic_quant_moe.h"
//#include "dynamic_quant_moe_large_shape.h"
#endif

#ifdef __CCE_KT_TEST__
#define KERNEL_LINKAGE static
#else
#define KERNEL_LINKAGE extern "C"
#endif

using namespace AscendC;
using namespace DynamicQuantNDOpt;

#if __CCE_AICORE__ < 220
#define INIT_AND_PROCESS_310P                       \
    do {                                            \
        op.Init(x, y, scale, nullptr, &tilingData); \
        op.Process();                               \
    } while (0)
#else
#define INIT_AND_PROCESS                                                      \
    do {                                                                      \
        op.Init(x, y, scale, workSpace, &tilingData); \
        op.Process();                                                         \
    } while (0)

#define INIT_AND_PROCESS_MOE                                                               \
    do {                                                                                   \
        op.Init(x, smooth_scales, group_index, y, scale, nullptr, workSpace, &tilingData); \
        op.Process();                                                                      \
    } while (0)
#endif

KERNEL_LINKAGE __global__ __aicore__ void dynamic_quant(
    GM_ADDR x,GM_ADDR y, GM_ADDR scale, GM_ADDR workSpace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(10)) { // TILING_KEY_MULTI_ROW
        DynamicQuantMultiRow<half, int8_t> op(&pipe);
        INIT_AND_PROCESS;
    }

}
