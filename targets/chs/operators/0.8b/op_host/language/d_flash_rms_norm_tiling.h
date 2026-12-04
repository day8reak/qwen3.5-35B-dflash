#ifndef OP_HOST_D_FLASH_RMS_NORM_TILING_H
#define OP_HOST_D_FLASH_RMS_NORM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DFlashRMSNormTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, rows);
  TILING_DATA_FIELD_DEF(uint32_t, hidden);
  TILING_DATA_FIELD_DEF(float, invHidden);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DFlashRMSNorm, DFlashRMSNormTilingData)
}  // namespace optiling

#endif  // OP_HOST_D_FLASH_RMS_NORM_TILING_H
