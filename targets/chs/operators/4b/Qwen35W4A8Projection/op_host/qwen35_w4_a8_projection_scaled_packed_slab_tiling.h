#ifndef OP_HOST_QWEN35_W4_A8_PROJECTION_SCALED_PACKED_SLAB_TILING_H
#define OP_HOST_QWEN35_W4_A8_PROJECTION_SCALED_PACKED_SLAB_TILING_H

#include "lib/matmul/bmm_tiling.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35W4A8ProjectionScaledPackedSlabTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, groupSize);
  TILING_DATA_FIELD_DEF(uint64_t, weightOffsetBytes);
  TILING_DATA_FIELD_DEF(uint64_t, biasOffsetBytes);
  TILING_DATA_FIELD_DEF(uint64_t, deqOffsetBytes);
  // The shared implementation header also carries the rollback entry for the
  // original projection ABI. Keep its compile-time carrier present; the
  // packed-slab entry never reads this field.
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35W4A8ProjectionScaledPackedSlab,
    Qwen35W4A8ProjectionScaledPackedSlabTilingData)
}  // namespace optiling

#endif  // OP_HOST_QWEN35_W4_A8_PROJECTION_SCALED_PACKED_SLAB_TILING_H
