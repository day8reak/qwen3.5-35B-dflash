#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90Chunk16ReplayRanksTiling)
    TILING_DATA_FIELD_DEF(uint32_t, headsPerCore);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(X90Chunk16ReplayRanks, X90Chunk16ReplayRanksTiling)
}
