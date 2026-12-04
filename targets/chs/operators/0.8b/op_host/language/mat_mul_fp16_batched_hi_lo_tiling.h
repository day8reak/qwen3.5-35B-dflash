#ifndef OP_HOST_MAT_MUL_FP16_BATCHED_HI_LO_TILING_H
#define OP_HOST_MAT_MUL_FP16_BATCHED_HI_LO_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MatMulFp16BatchedHiLoTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batchCount);
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, tileN);
  TILING_DATA_FIELD_DEF(uint32_t, weightHalfUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, accumFloatUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, componentHalfUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, componentFloatUbSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    MatMulFp16BatchedHiLo, MatMulFp16BatchedHiLoTilingData)
}  // namespace optiling

#endif  // OP_HOST_MAT_MUL_FP16_BATCHED_HI_LO_TILING_H
