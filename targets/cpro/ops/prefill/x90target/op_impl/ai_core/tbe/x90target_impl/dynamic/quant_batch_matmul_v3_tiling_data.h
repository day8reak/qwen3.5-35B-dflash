/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */
#ifndef QUANT_BATCH_MATMUL_V3_TILING_DATA_H
#define QUANT_BATCH_MATMUL_V3_TILING_DATA_H

// Kernel-side tiling data — must match host REGISTER_TILING_DATA_CLASS layout.
#if 0
#pragma pack(push, 8)
struct alignas(8) QBMParamsK {
    uint32_t batch;
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t usedCoreNum;
    uint32_t hasBias;
    uint32_t hasPertoken;
    uint32_t quantGroupNum;
    uint32_t maxOneTurnToken;
    uint32_t maxWeightColOneTurn;
    uint32_t baseK;         // K per Mmad pass (= Kq if no split)
    uint32_t scaleType;     // 0=FP32 (encode in kernel), 2=UINT64 (pre-encoded)
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) QBMTilingDataK {
    QBMParamsK params;
};
#pragma pack(pop)
#endif

#endif  // QUANT_BATCH_MATMUL_V3_TILING_DATA_H
