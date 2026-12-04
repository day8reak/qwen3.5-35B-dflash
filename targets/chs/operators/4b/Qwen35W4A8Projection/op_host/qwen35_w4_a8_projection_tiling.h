#ifndef OP_HOST_QWEN35_W4_A8_PROJECTION_TILING_H
#define OP_HOST_QWEN35_W4_A8_PROJECTION_TILING_H

#include "lib/matmul/bmm_tiling.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35W4A8ProjectionTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, groupSize);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Qwen35W4A8Projection, Qwen35W4A8ProjectionTilingData)
REGISTER_TILING_DATA_CLASS(Qwen35W4A8ProjectionScaled, Qwen35W4A8ProjectionTilingData)
}  // namespace optiling

#endif  // OP_HOST_QWEN35_W4_A8_PROJECTION_TILING_H
