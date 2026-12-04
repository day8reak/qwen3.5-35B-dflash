#ifndef QWEN35_DFLASH_ATTENTION_CORE_TILING_H
#define QWEN35_DFLASH_ATTENTION_CORE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35DFlashAttentionCoreTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, kvRows);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35DFlashAttentionCore, Qwen35DFlashAttentionCoreTilingData)
}  // namespace optiling

#endif  // QWEN35_DFLASH_ATTENTION_CORE_TILING_H
