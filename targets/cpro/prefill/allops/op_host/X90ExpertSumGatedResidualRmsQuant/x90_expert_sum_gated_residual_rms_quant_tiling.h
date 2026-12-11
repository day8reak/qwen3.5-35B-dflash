#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90ExpertSumGatedResidualRmsQuantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, rows);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90ExpertSumGatedResidualRmsQuant, X90ExpertSumGatedResidualRmsQuantTilingData)
}
