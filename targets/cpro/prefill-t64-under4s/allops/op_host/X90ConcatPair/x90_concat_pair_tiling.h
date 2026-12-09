#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90ConcatPairTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, rows);
    TILING_DATA_FIELD_DEF(uint32_t, leftWords);
    TILING_DATA_FIELD_DEF(uint32_t, rightWords);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90ConcatPair, X90ConcatPairTilingData)
}
