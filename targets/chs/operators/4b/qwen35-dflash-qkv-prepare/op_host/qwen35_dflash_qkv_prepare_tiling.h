#ifndef QWEN35_DFLASH_QKV_PREPARE_TILING_H
#define QWEN35_DFLASH_QKV_PREPARE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35DFlashQkvPrepareTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35DFlashQkvPrepare, Qwen35DFlashQkvPrepareTilingData)
}  // namespace optiling

#endif  // QWEN35_DFLASH_QKV_PREPARE_TILING_H
