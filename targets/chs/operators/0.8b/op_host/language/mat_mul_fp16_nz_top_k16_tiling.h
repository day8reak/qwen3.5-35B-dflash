#ifndef OP_HOST_MAT_MUL_FP16_NZ_TOP_K16_TILING_H
#define OP_HOST_MAT_MUL_FP16_NZ_TOP_K16_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MatMulFp16NzTopK16TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MatMulFp16NzTopK16,
                           MatMulFp16NzTopK16TilingData)
}  // namespace optiling

#endif  // OP_HOST_MAT_MUL_FP16_NZ_TOP_K16_TILING_H
