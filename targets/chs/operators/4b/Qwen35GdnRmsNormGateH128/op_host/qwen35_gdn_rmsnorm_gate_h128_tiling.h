#ifndef QWEN35_GDN_RMSNORM_GATE_H128_TILING_H
#define QWEN35_GDN_RMSNORM_GATE_H128_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35GdnRmsNormGateH128TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, steps);
  TILING_DATA_FIELD_DEF(uint32_t, rows);
  TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
  TILING_DATA_FIELD_DEF(uint32_t, coreScaleLog2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35GdnRmsNormGateH128,
    Qwen35GdnRmsNormGateH128TilingData)
}  // namespace optiling

#endif  // QWEN35_GDN_RMSNORM_GATE_H128_TILING_H
