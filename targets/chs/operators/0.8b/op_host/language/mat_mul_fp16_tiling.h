#ifndef OP_HOST_MAT_MUL_FP16_TILING_H
#define OP_HOST_MAT_MUL_FP16_TILING_H

#include "lib/matmul/matmul_tilingdata.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MatMulFp16TilingData)
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling);
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, computeM);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, batchCount);
  TILING_DATA_FIELD_DEF(uint32_t, batched);
  TILING_DATA_FIELD_DEF(uint32_t, transposeB);
  TILING_DATA_FIELD_DEF(uint32_t, mBlocks);
  TILING_DATA_FIELD_DEF(uint32_t, nBlocks);
  TILING_DATA_FIELD_DEF(uint32_t, tmpUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, padUbSize);
  TILING_DATA_FIELD_DEF(uint64_t, systemWorkspaceSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MatMulFp16, MatMulFp16TilingData)
}  // namespace optiling

#endif  // OP_HOST_MAT_MUL_FP16_TILING_H
