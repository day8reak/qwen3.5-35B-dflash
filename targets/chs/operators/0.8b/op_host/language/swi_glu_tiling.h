
#ifndef OP_HOST_SWIGLU_TILING_H
#define OP_HOST_SWIGLU_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SwiGLUTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalElements);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwiGLU, SwiGLUTilingData)
}

#endif  // OP_HOST_SWIGLU_TILING_H
