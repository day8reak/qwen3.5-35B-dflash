#ifndef OP_HOST_QWEN35_EFF_S16S8_GROUPED_DOT_N8192_B_RESIDENT_TILING_H
#define OP_HOST_QWEN35_EFF_S16S8_GROUPED_DOT_N8192_B_RESIDENT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(
    Qwen35EffS16S8GroupedDotN8192BResidentTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, contract_tag);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35EffS16S8GroupedDotN8192BResident,
    Qwen35EffS16S8GroupedDotN8192BResidentTilingData)
}  // namespace optiling

#endif
