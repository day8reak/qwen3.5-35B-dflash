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
 * \file grouped_matmul_host_util.h
 * \brief Host-side utilities for GroupedMatmulV555
 */

#ifndef GROUPED_MATMUL_HOST_UTIL_H
#define GROUPED_MATMUL_HOST_UTIL_H

namespace GroupedMatmulV555 {

constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t SCALE_INDEX = 2;
constexpr uint32_t GROUPLIST_INDEX = 3;
constexpr uint32_t PER_TOKEN_SCALE_INDEX = 4;

constexpr uint32_t BIAS_INDEX = 2;
constexpr uint32_t OFFSET_INDEX = 4;
constexpr uint32_t ANTIQUANT_SCALE_INDEX = 5;
constexpr uint32_t ANTIQUANT_OFFSET_INDEX = 6;
constexpr uint32_t Y_INDEX = 0;

constexpr int32_t BEST_BASEN_MSD = 512;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t UB_BLOCK_UNIT_SIZE = 32;
constexpr uint32_t FP32_DATATYPE_SIZE = 4;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16U * 1024U * 1024U;

constexpr int32_t NO_SPLIT = -1;
constexpr int32_t SPLIT_M = 0;

constexpr uint64_t TILING_KEY_A8W4_MSD = 8;

constexpr uint64_t ATTR_INDEX_SPLIT_ITEM = 0;
constexpr uint64_t ATTR_INDEX_TRANS_W = 2;
constexpr uint64_t ATTR_INDEX_TRANS_X = 3;
constexpr uint64_t ATTR_INDEX_GROUPTYPE = 4;
constexpr uint32_t ATTR_INDEX_GROUP_LIST_TYPE = 5;

constexpr int64_t GMM_X_Y_SEPARATED = 0;
constexpr int64_t GMM_NO_SEPARATED = 3;
constexpr int64_t GMM_NO_SPLIT = -1L;
constexpr int64_t GMM_SPLIT_M = 0L;

template <typename T1, typename T2>
auto CeilDiv(T1 a, T2 b) -> T1
{
    return (a + b - 1) / b;
}

}  // namespace GroupedMatmulV555

#endif  // GROUPED_MATMUL_HOST_UTIL_H
