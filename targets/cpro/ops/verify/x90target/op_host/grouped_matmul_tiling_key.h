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
 * \file grouped_matmul_tiling_key.h
 * \brief Template argument declarations for GroupedMatmulV555 (A8W4 MSD only)
 */

#ifndef GROUPED_MATMUL_TILING_KEY_H
#define GROUPED_MATMUL_TILING_KEY_H


#define GMM_TPL_INVALID 0xFFFFFFFF
#define GMM_TPL_FLOAT 0
#define GMM_TPL_FLOAT16 1
#define GMM_TPL_INT8 2
#define GMM_TPL_INT32 3
#define GMM_TPL_BF16 27
#define GMM_TPL_INT4 29

// Double LCM mode: use baseM=64 with two L0C output buffers for true tile-level ping-pong
#define GMM_DOUBLE_LCM 1

#define GROUPED_MATMUL_GROUP_LIST_TYPE_CUMSUM 0
#define GROUPED_MATMUL_GROUP_LIST_TYPE_COUNT 1

#define GROUPED_MATMUL_A8W4_KERNEL_TEMPLATE_NONE 0
#define GROUPED_MATMUL_A8W4_KERNEL_TEMPLATE_MSD_API_DEQUANT 1

#define GROUPED_MATMUL_A16W8_KERNEL_TEMPLATE_NONE 0

#define GROUPED_MATMUL_CUBE_ONLY 0
#define GROUPED_MATMUL_AIV_AIC_RATIO_1 1
#define GROUPED_MATMUL_AIV_AIC_RATIO_2 2


#endif // GROUPED_MATMUL_TILING_KEY_H
