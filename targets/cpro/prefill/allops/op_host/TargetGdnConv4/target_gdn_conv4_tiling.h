#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(TargetGdnConv4TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, tokens);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TargetGdnConv4, TargetGdnConv4TilingData)
}
