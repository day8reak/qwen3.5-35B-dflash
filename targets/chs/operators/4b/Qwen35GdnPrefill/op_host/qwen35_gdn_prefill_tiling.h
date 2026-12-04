#ifndef QWEN35_GDN_PREFILL_TILING_H
#define QWEN35_GDN_PREFILL_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35GdnPrefillTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, recurrentMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Qwen35GdnPrefill, Qwen35GdnPrefillTilingData)

BEGIN_TILING_DATA_DEF(Qwen35GdnPrefillPaddedTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, recurrentMode);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35GdnPrefillPadded, Qwen35GdnPrefillPaddedTilingData)

BEGIN_TILING_DATA_DEF(Qwen35RecurrentCarrierCopyTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, elementsPerBlock);
  TILING_DATA_FIELD_DEF(uint32_t, tileElements);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35RecurrentCarrierCopy, Qwen35RecurrentCarrierCopyTilingData)
}  // namespace optiling

#endif  // QWEN35_GDN_PREFILL_TILING_H
