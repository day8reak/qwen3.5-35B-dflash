#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90PrefillPartialRopeTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, heads);
    TILING_DATA_FIELD_DEF(uint32_t, tokens);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90PrefillPartialRope, X90PrefillPartialRopeTilingData);
}
