#ifndef QWEN35_EFF_W4_ROUTE_FP16_PROBE_TILING_H
#define QWEN35_EFF_W4_ROUTE_FP16_PROBE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35EffW4RouteFp16ProbeTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, route_tag);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35EffW4RouteFp16Probe, Qwen35EffW4RouteFp16ProbeTilingData)
}  // namespace optiling

#endif
