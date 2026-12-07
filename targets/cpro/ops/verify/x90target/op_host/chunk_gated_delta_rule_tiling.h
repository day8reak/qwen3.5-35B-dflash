
#ifndef OP_HOST_CHUNKGATEDDELTARULE_TILING_H
#define OP_HOST_CHUNKGATEDDELTARULE_TILING_H
#include "register/tilingdata_base.h"
#include "lib/matmul/matmul_tilingdata.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ChunkGatedDeltaRuleTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batchSize);
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, numHead);
  TILING_DATA_FIELD_DEF(uint32_t, headDimQK);
  TILING_DATA_FIELD_DEF(uint32_t, headDimV);
  TILING_DATA_FIELD_DEF(uint32_t, chunkSize);
  TILING_DATA_FIELD_DEF(uint32_t, hasInitState);
  TILING_DATA_FIELD_DEF(uint32_t, outputFinalState);
  TILING_DATA_FIELD_DEF(uint32_t, useQKL2normInKernel);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkGatedDeltaRule, ChunkGatedDeltaRuleTilingData)
}

#endif // OP_HOST_CHUNKGATEDDELTARULE_TILING_H
