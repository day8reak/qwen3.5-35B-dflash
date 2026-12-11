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
 * \file moe_init_routing_v3.cpp
 * \brief
 */
#include "moe_v3_full_load_unquantized.h"
#include "moe_v3_sort_one_core.h"
#include "moe_v3_expert_tokens_count.h"
#include "moe_v3_row_idx_gather.h"
#include "moe_v3_gather_out.h"


/*
 * 高性能模板, 全在模板
 */
#define UNQUANTIZED_FULLLOAD 2100000
#define MOE_INIT_ROUTING_V3_SORTONECORE_GATHER_NODROP 1000000
#define MOE_INIT_ROUTING_V3_SORTONECORE_SCATTER_NODROP 1001000

using namespace AscendC;
using namespace MoeInitRoutingV3;

extern "C" __global__ __aicore__ void moe_init_routing_v3(GM_ADDR x, GM_ADDR expertIdx, GM_ADDR scale, GM_ADDR offset,
                                                          GM_ADDR expandedX, GM_ADDR expandedRowIdx,
                                                          GM_ADDR expertTokensCountOrCumsum, GM_ADDR expandedScale,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (g_coreType == AIC) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    auto t = &tilingData;

    

    if (TILING_KEY_IS(UNQUANTIZED_FULLLOAD)) {
        TPipe fullLoadPipe;
        MoeV3FullLoadUnquantized<DTYPE_X> op;
        op.Init(x, expertIdx, scale, expandedX, expandedRowIdx, expertTokensCountOrCumsum, expandedScale, userWS, t,
                &fullLoadPipe);
        op.Process();
        fullLoadPipe.Destroy();
        return;
    }

    if (TILING_KEY_IS(MOE_INIT_ROUTING_V3_SORTONECORE_GATHER_NODROP) ||
        TILING_KEY_IS(MOE_INIT_ROUTING_V3_SORTONECORE_SCATTER_NODROP)) {
        TPipe sortPipe;
        MoeSortOneCore sortOp;
        sortOp.Init(expertIdx, expandedRowIdx, expertTokensCountOrCumsum, userWS, t, &sortPipe);
        sortOp.Process();
        sortPipe.Destroy();

        if (t->ep == 1) {
            TPipe histogramPipe;
            if (t->expertTokensNumType == CUMSUM_MODE) {
                ExpertTokensCount<CUMSUM_MODE> countOp;
                countOp.Init<false>(expandedRowIdx, expertTokensCountOrCumsum, userWS, t, &histogramPipe);
                countOp.Process();
            } else if (t->expertTokensNumType == COUNT_MODE) {
                ExpertTokensCount<COUNT_MODE> countOp;
                countOp.Init<false>(expandedRowIdx, expertTokensCountOrCumsum, userWS, t, &histogramPipe);
                countOp.Process();
            } else {
                ExpertTokensCount<KEY_VALUE_MODE> countOp;
                countOp.Init<false>(expandedRowIdx, expertTokensCountOrCumsum, userWS, t, &histogramPipe);
                countOp.Process();
            }
            histogramPipe.Destroy();
        }

        if (t->ep == 1) {
            TPipe rowIdxPipe;
            RowIdxGather rowIdxGatherOp;
            rowIdxGatherOp.Init(expandedRowIdx, userWS, t, &rowIdxPipe);
            rowIdxGatherOp.Process();
            rowIdxPipe.Destroy();
        }

        TPipe gatherPipe;
        if (t->ep == 1) {
            MoeGatherOut<DTYPE_X, 1> gatherOp;
            gatherOp.Init(x, scale, userWS, expandedRowIdx, expandedX, expandedScale, t, &gatherPipe);
            gatherOp.Process();
        } else {
            MoeGatherOut<DTYPE_X, 0> gatherOp;
            gatherOp.Init(x, scale, userWS, expandedRowIdx, expandedX, expandedScale, t, &gatherPipe);
            gatherOp.Process();
        }
        gatherPipe.Destroy();
        return;
    }
}
