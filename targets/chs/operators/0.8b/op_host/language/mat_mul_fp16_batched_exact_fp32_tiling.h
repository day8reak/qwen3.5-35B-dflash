#ifndef OP_HOST_MAT_MUL_FP16_BATCHED_EXACT_FP32_TILING_H
#define OP_HOST_MAT_MUL_FP16_BATCHED_EXACT_FP32_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MatMulFp16BatchedExactFp32TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batchCount);
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, tileN);
  TILING_DATA_FIELD_DEF(uint32_t, weightHalfUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, accumFloatUbSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    MatMulFp16BatchedExactFp32,
    MatMulFp16BatchedExactFp32TilingData)
}  // namespace optiling

#endif  // OP_HOST_MAT_MUL_FP16_BATCHED_EXACT_FP32_TILING_H
