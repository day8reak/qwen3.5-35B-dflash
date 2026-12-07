
#ifndef OP_HOST_RMSNORMPATCH_TILING_H
#define OP_HOST_RMSNORMPATCH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RmsnormPatchTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
  TILING_DATA_FIELD_DEF(uint32_t, lastDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RmsnormPatch, RmsnormPatchTilingData)
}

#endif // OP_HOST_RMSNORMPATCH_TILING_H
