#ifndef OP_HOST_CAUSAL_CONV1D_SILU_TILING_H
#define OP_HOST_CAUSAL_CONV1D_SILU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CausalConv1dSiLUTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, sequence);
  TILING_DATA_FIELD_DEF(uint32_t, channels);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CausalConv1dSiLU, CausalConv1dSiLUTilingData)
REGISTER_TILING_DATA_CLASS(CausalConv1dSiLUCheckpoint, CausalConv1dSiLUTilingData)
}  // namespace optiling

#endif  // OP_HOST_CAUSAL_CONV1D_SILU_TILING_H
