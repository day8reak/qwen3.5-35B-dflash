#ifndef QWEN35_GDN_DECODE_TILING_H
#define QWEN35_GDN_DECODE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35GdnDecodeTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, recurrentMode);
  TILING_DATA_FIELD_DEF(uint32_t, coreScaleLog2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Qwen35GdnDecode, Qwen35GdnDecodeTilingData)
REGISTER_TILING_DATA_CLASS(Qwen35GdnDecodePadded, Qwen35GdnDecodeTilingData)
REGISTER_TILING_DATA_CLASS(
  Qwen35GdnDecodeRmsNormGateH128,
  Qwen35GdnDecodeTilingData)
}  // namespace optiling

#endif  // QWEN35_GDN_DECODE_TILING_H
