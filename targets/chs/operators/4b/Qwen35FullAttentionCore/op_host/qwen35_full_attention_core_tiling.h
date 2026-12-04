#ifndef QWEN35_FULL_ATTENTION_CORE_TILING_H
#define QWEN35_FULL_ATTENTION_CORE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35FullAttentionCoreTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, pastSteps);
  TILING_DATA_FIELD_DEF(uint32_t, totalKv);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, attentionMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Qwen35FullAttentionCore, Qwen35FullAttentionCoreTilingData)
}  // namespace optiling

#endif  // QWEN35_FULL_ATTENTION_CORE_TILING_H
