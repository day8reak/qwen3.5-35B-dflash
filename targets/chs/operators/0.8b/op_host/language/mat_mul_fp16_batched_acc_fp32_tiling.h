#ifndef OP_HOST_MAT_MUL_FP16_BATCHED_ACC_FP32_TILING_H
#define OP_HOST_MAT_MUL_FP16_BATCHED_ACC_FP32_TILING_H

#include "lib/matmul/matmul_tilingdata.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MatMulFp16BatchedAccFp32TilingData)
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling);
  TILING_DATA_FIELD_DEF(uint32_t, batchCount);
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, tileN);
  TILING_DATA_FIELD_DEF(uint32_t, chunkK);
  TILING_DATA_FIELD_DEF(uint32_t, tmpUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, partialHalfUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, partialFloatUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, accumFloatUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, outputHalfUbSize);
  TILING_DATA_FIELD_DEF(uint64_t, systemWorkspaceSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    MatMulFp16BatchedAccFp32, MatMulFp16BatchedAccFp32TilingData)
}  // namespace optiling

#endif  // OP_HOST_MAT_MUL_FP16_BATCHED_ACC_FP32_TILING_H
