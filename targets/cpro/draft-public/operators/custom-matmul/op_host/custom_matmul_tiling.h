#ifndef CUSTOM_MATMUL_TILING_H
#define CUSTOM_MATMUL_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CustomMatmulTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, m);
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    TILING_DATA_FIELD_DEF(uint32_t, kSplit);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(CustomMatmul, CustomMatmulTilingData)
}  // namespace optiling
#endif
