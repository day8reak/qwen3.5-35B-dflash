#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90DecodeRoutedGmmFp32TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, k);
    TILING_DATA_FIELD_DEF(uint32_t, n);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90DecodeRoutedGmmFp32, X90DecodeRoutedGmmFp32TilingData)
}
