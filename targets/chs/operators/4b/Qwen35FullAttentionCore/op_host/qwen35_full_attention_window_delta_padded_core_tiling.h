#ifndef QWEN35_FULL_ATTENTION_WINDOW_DELTA_PADDED_CORE_TILING_H
#define QWEN35_FULL_ATTENTION_WINDOW_DELTA_PADDED_CORE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35FullAttentionWindowDeltaPaddedCoreTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, pastSteps);
  TILING_DATA_FIELD_DEF(uint32_t, totalKv);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, attentionMode);
  TILING_DATA_FIELD_DEF(uint32_t, queryHeadStart);
  TILING_DATA_FIELD_DEF(uint32_t, queryHeadCount);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35FullAttentionWindowDeltaPaddedCore,
    Qwen35FullAttentionWindowDeltaPaddedCoreTilingData)
}  // namespace optiling

#endif  // QWEN35_FULL_ATTENTION_WINDOW_DELTA_PADDED_CORE_TILING_H
