#ifndef OPS_DRAFT_TILING_H
#define OPS_DRAFT_TILING_H
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90DraftCacheWriteTilingData)
TILING_DATA_FIELD_DEF(uint32_t, unused);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90DraftCacheWrite, X90DraftCacheWriteTilingData)

BEGIN_TILING_DATA_DEF(X90DraftIncAttentionTilingData)
TILING_DATA_FIELD_DEF(uint32_t, unused);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90DraftIncAttention, X90DraftIncAttentionTilingData)

BEGIN_TILING_DATA_DEF(CustomMatmulTilingData)
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, n);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, kSplit);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CustomMatmul, CustomMatmulTilingData)

BEGIN_TILING_DATA_DEF(X90DraftRmsNormTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, cols);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90DraftRmsNorm, X90DraftRmsNormTilingData)
}
#endif
