
#ifndef OP_HOST_SOFTPLUSPATCH_TILING_H
#define OP_HOST_SOFTPLUSPATCH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftplusPatchTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftplusPatch, SoftplusPatchTilingData)
}

#endif // OP_HOST_SOFTPLUSPATCH_TILING_H
