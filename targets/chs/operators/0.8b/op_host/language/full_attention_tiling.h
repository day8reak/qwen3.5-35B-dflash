
#ifndef OP_HOST_FULLATTENTION_TILING_H
#define OP_HOST_FULLATTENTION_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FullAttentionTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, sequence);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FullAttention, FullAttentionTilingData)
}

#endif // OP_HOST_FULLATTENTION_TILING_H
