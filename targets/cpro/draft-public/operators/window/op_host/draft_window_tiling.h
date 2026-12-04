#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(DraftWindowTiling)
    TILING_DATA_FIELD_DEF(uint32_t, rows);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(DraftCacheIndices, DraftWindowTiling)
REGISTER_TILING_DATA_CLASS(DraftWindowSoftmax, DraftWindowTiling)
}
