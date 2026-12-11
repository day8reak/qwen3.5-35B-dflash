#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(X90FlashGqaPrefillTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, tokens);
    TILING_DATA_FIELD_DEF(uint32_t, max_pages);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90FlashGqaPrefill, X90FlashGqaPrefillTilingData)
}  // namespace optiling
