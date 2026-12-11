#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90RoutedGmmFp32TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, m);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90RoutedGmmFp32, X90RoutedGmmFp32TilingData)
}
