#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90VerifyAccept16Tiling)
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(X90VerifyAccept16, X90VerifyAccept16Tiling)
}
