
#ifndef OP_HOST_X90OFFSETRMSNORM_TILING_H
#define OP_HOST_X90OFFSETRMSNORM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(X90OffsetRmsnormTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
  TILING_DATA_FIELD_DEF(uint32_t, lastDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(X90OffsetRmsnorm, X90OffsetRmsnormTilingData)
}

#endif // OP_HOST_X90OFFSETRMSNORM_TILING_H
