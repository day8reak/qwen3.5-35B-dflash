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
 * \file grouped_matmul_tiling.h
 * \brief Tiling data structures for GroupedMatmulV555
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_GROUPED_MATMUL_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_GROUPED_MATMUL_H

#include <exe_graph/runtime/tiling_context.h>
//#include <graph/utils/type_utils.h>

#include "grouped_matmul_host_util.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(GMMBaseParamsV555)
TILING_DATA_FIELD_DEF(uint32_t, groupNum);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, activeType);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseK);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseN);
TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);
TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);
TILING_DATA_FIELD_DEF(uint32_t, singleWeight);
TILING_DATA_FIELD_DEF(uint32_t, singleX);
TILING_DATA_FIELD_DEF(uint32_t, singleY);
TILING_DATA_FIELD_DEF(int32_t, groupType);
TILING_DATA_FIELD_DEF(uint32_t, singleN);
TILING_DATA_FIELD_DEF(uint32_t, quantParam);
TILING_DATA_FIELD_DEF(uint32_t, groupListType);
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, hasBias);
TILING_DATA_FIELD_DEF(uint64_t, workspaceSize);
TILING_DATA_FIELD_DEF(uint64_t, totalInGroup);
TILING_DATA_FIELD_DEF(uint64_t, k);
TILING_DATA_FIELD_DEF(uint64_t, n);
TILING_DATA_FIELD_DEF(uint64_t, vBaseM);
TILING_DATA_FIELD_DEF(uint64_t, parallNum);
TILING_DATA_FIELD_DEF(uint64_t, quantGroupNum);
TILING_DATA_FIELD_DEF(uint64_t, isPreTiling);
TILING_DATA_FIELD_DEF(uint32_t, withOffset);
TILING_DATA_FIELD_DEF(uint32_t, isOutputDisableL2Cache);
TILING_DATA_FIELD_DEF(uint32_t, enableXTileCache);
TILING_DATA_FIELD_DEF(uint32_t, maxOneTurnToken);
TILING_DATA_FIELD_DEF(uint32_t, maxWeightColOneTurn);
TILING_DATA_FIELD_DEF(uint32_t, totalColBatch);
TILING_DATA_FIELD_DEF(uint32_t, useDoubleRaw);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GMMBaseParamsV555Op, GMMBaseParamsV555)

BEGIN_TILING_DATA_DEF(GMMArrayV555)
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, mList);
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, kList);
TILING_DATA_FIELD_DEF_ARR(int32_t, 128, nList);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GMMArrayV555Op, GMMArrayV555)

BEGIN_TILING_DATA_DEF(GMMTilingDataV555)
TILING_DATA_FIELD_DEF_STRUCT(GMMBaseParamsV555, gmmBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(GMMArrayV555, gmmArray);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupedMatmulV555, GMMTilingDataV555)

struct GMMCompileInfo {
    uint32_t aicNum;
    uint32_t aivNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l2Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;
    platform_ascendc::SocVersion socVersion;
};

}  // namespace optiling

#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_GROUPED_MATMUL_H
