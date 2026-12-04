#ifndef OP_HOST_ROPE_EMBEDDING_TILING_H
#define OP_HOST_ROPE_EMBEDDING_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RopeEmbeddingTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, qHeads);
  TILING_DATA_FIELD_DEF(uint32_t, kHeads);
  TILING_DATA_FIELD_DEF(uint32_t, headDim);
  TILING_DATA_FIELD_DEF(uint32_t, rotaryDim);
  TILING_DATA_FIELD_DEF(uint32_t, tileRows);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RopeEmbedding, RopeEmbeddingTilingData)
}  // namespace optiling

#endif  // OP_HOST_ROPE_EMBEDDING_TILING_H
