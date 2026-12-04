#ifndef OP_HOST_GATED_DELTA_NET_TILING_H
#define OP_HOST_GATED_DELTA_NET_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GatedDeltaNetTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, sequence);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GatedDeltaNet, GatedDeltaNetTilingData)
REGISTER_TILING_DATA_CLASS(GatedDeltaNetCheckpoint, GatedDeltaNetTilingData)
}  // namespace optiling

#endif  // OP_HOST_GATED_DELTA_NET_TILING_H
