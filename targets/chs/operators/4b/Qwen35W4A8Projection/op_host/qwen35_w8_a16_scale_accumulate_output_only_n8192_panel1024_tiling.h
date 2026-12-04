#ifndef OP_HOST_QWEN35_W8_A16_SCALE_ACCUMULATE_OUTPUT_ONLY_N8192_PANEL1024_TILING_H
#define OP_HOST_QWEN35_W8_A16_SCALE_ACCUMULATE_OUTPUT_ONLY_N8192_PANEL1024_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(
    Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, contract_tag);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024,
    Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024TilingData)
}  // namespace optiling

#endif
