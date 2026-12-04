#ifndef QWEN35_FULL_ATTENTION_WINDOW_DELTA_T16_CORE_TILING_H
#define QWEN35_FULL_ATTENTION_WINDOW_DELTA_T16_CORE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35FullAttentionWindowDeltaT16CoreTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, pastSteps);
  TILING_DATA_FIELD_DEF(uint32_t, totalKv);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, attentionMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35FullAttentionWindowDeltaT16Core,
    Qwen35FullAttentionWindowDeltaT16CoreTilingData)
}  // namespace optiling

#endif  // QWEN35_FULL_ATTENTION_WINDOW_DELTA_T16_CORE_TILING_H
