/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_batch_matmul_v3_tiling_key.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V3_TILING_KEY_H
#define QUANT_BATCH_MATMUL_V3_TILING_KEY_H


#define QUANT_BATCH_MATMUL_V3_NOT_TRANS 0
#define QUANT_BATCH_MATMUL_V3_B_TRANS 1
#define QUANT_BATCH_MATMUL_V3_A_TRANS 2
#define QUANT_BATCH_MATMUL_V3_ALL_TRANS 3

#define QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE 0
#define QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC 1
#define QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT 2

#define QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN 0
#define QUANT_BATCH_MATMUL_V3_IS_PERTOKEN 1

#define QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE 0
#define QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN 1
#define QUANT_BATCH_MATMUL_V3_IS_AICAIV_1_2 2

#endif // QUANT_BATCH_MATMUL_V3_TILING_KEY_H
