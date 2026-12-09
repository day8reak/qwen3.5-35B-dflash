
#ifndef OP_HOST_SILUPATCH_TILING_H
#define OP_HOST_SILUPATCH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SiluPatchTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SiluPatch, SiluPatchTilingData)
}

#endif // OP_HOST_SILUPATCH_TILING_H
