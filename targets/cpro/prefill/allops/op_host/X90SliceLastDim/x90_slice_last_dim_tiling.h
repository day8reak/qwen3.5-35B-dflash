#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90SliceLastDimTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, rows);
    TILING_DATA_FIELD_DEF(uint32_t, inputWords);
    TILING_DATA_FIELD_DEF(uint32_t, firstWord);
    TILING_DATA_FIELD_DEF(uint32_t, outputWords);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90SliceLastDim, X90SliceLastDimTilingData)
REGISTER_TILING_DATA_CLASS(X90SliceLastDimFp32, X90SliceLastDimTilingData)
}
