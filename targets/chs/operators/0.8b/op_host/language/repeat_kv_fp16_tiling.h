#ifndef OP_HOST_REPEAT_KV_FP16_TILING_H
#define OP_HOST_REPEAT_KV_FP16_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RepeatKvFp16TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, sequence);
  TILING_DATA_FIELD_DEF(uint32_t, headDim);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatKvFp16, RepeatKvFp16TilingData)
}  // namespace optiling

#endif  // OP_HOST_REPEAT_KV_FP16_TILING_H
