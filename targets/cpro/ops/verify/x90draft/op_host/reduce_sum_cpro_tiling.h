
#ifndef OP_HOST_REDUCESUMCPRO_TILING_H
#define OP_HOST_REDUCESUMCPRO_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ReduceSumCproTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, innerSize);
    TILING_DATA_FIELD_DEF(uint32_t, outerSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ReduceSumCpro, ReduceSumCproTilingData)
}

#endif // OP_HOST_REDUCESUMCPRO_TILING_H
