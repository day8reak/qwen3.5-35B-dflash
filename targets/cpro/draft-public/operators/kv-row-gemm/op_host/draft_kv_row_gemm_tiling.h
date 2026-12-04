#ifndef DRAFT_KV_ROW_GEMM_TILING_H
#define DRAFT_KV_ROW_GEMM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DraftKvRowGemmTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, m);
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    TILING_DATA_FIELD_DEF(uint32_t, kSplit);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(DraftKvRowGemm, DraftKvRowGemmTilingData)
}  // namespace optiling
#endif
