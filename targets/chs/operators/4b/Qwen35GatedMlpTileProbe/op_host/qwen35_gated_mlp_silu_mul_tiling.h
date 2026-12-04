#ifndef QWEN35_GATED_MLP_SILU_MUL_TILING_H
#define QWEN35_GATED_MLP_SILU_MUL_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35GatedMlpSiluMulTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, rows);
  TILING_DATA_FIELD_DEF(uint32_t, columns);
  TILING_DATA_FIELD_DEF(uint32_t, tile_elements);
  TILING_DATA_FIELD_DEF(uint32_t, tile_count);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35GatedMlpSiluMul, Qwen35GatedMlpSiluMulTilingData)
}  // namespace optiling

#endif  // QWEN35_GATED_MLP_SILU_MUL_TILING_H
