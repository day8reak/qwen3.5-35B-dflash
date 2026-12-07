
#ifndef OP_HOST_CACHEUPDATE_TILING_H
#define OP_HOST_CACHEUPDATE_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CacheUpdateTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, input_dim0);
  TILING_DATA_FIELD_DEF(uint32_t, input_dim1);
  TILING_DATA_FIELD_DEF(uint32_t, input_dim2);
  TILING_DATA_FIELD_DEF(uint32_t, input_dim3);
  TILING_DATA_FIELD_DEF(uint32_t, updates_dim0);
  TILING_DATA_FIELD_DEF(uint32_t, target_block);
  TILING_DATA_FIELD_DEF(uint32_t, offset_in_block);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CacheUpdate, CacheUpdateTilingData)
}

#endif // OP_HOST_CACHEUPDATE_TILING_H
