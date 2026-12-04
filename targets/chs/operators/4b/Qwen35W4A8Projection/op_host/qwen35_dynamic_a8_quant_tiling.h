#ifndef OP_HOST_QWEN35_DYNAMIC_A8_QUANT_TILING_H
#define OP_HOST_QWEN35_DYNAMIC_A8_QUANT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35DynamicA8QuantTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, k);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Qwen35DynamicA8Quant, Qwen35DynamicA8QuantTilingData)
}  // namespace optiling

#endif  // OP_HOST_QWEN35_DYNAMIC_A8_QUANT_TILING_H
