/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */
#ifndef QUANT_BATCH_MATMUL_V3_TILING_H
#define QUANT_BATCH_MATMUL_V3_TILING_H

#include <exe_graph/runtime/tiling_context.h>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling
{

    BEGIN_TILING_DATA_DEF(QBMParams)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, M);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    // Per-token scale mode: 0=disabled, 1=one value per flattened output
    // row, 2=one scalar broadcast to every output row.
    TILING_DATA_FIELD_DEF(uint32_t, hasPertoken);
    TILING_DATA_FIELD_DEF(uint32_t, quantGroupNum);
    TILING_DATA_FIELD_DEF(uint32_t, maxOneTurnToken);
    TILING_DATA_FIELD_DEF(uint32_t, maxWeightColOneTurn);
    TILING_DATA_FIELD_DEF(uint32_t, baseK);
    // Public scale carrier: 0=FP16 numerical values, 1=FP32 numerical
    // values, 2=INT64 with the corresponding FP32 bit pattern in low 32 bits.
    TILING_DATA_FIELD_DEF(uint32_t, scaleType);
    TILING_DATA_FIELD_DEF(uint32_t, isPerTensor);
    // Weight staging mode: 0=full-K ping/pong, 1=full-K single,
    // 2=one-ahead slabs, 3=two-ahead ring, 4=four-ahead ring,
    // 5=progressively refilled full-K tile.
    TILING_DATA_FIELD_DEF(uint32_t, singleWeightBuffer);
    END_TILING_DATA_DEF;
    REGISTER_TILING_DATA_CLASS(QBMParamsOp, QBMParams)

    BEGIN_TILING_DATA_DEF(QBMTilingData)
    TILING_DATA_FIELD_DEF_STRUCT(QBMParams, params);
    END_TILING_DATA_DEF;

    REGISTER_TILING_DATA_CLASS(QuantBatchMatmulV4444, QBMTilingData)

    struct QBMCompileInfo
    {
        uint32_t aicNum;
        uint64_t ubSize;
        uint64_t l1Size;
        uint64_t l0CSize;
        uint64_t l0ASize;
        uint64_t l0BSize;
    };

}  // namespace optiling

#endif  // QUANT_BATCH_MATMUL_V3_TILING_H
