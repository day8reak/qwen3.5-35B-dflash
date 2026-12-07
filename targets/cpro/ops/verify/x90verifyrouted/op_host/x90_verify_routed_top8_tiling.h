#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90VerifyRoutedTop8TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, owners);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90VerifyRoutedTop8, X90VerifyRoutedTop8TilingData)
}
