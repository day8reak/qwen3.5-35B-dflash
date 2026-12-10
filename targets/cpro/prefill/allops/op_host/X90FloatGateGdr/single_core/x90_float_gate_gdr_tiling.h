
#ifndef OP_HOST_X90FLOATGATEGDR_TILING_H
#define OP_HOST_X90FLOATGATEGDR_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(X90FloatGateGdrTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, batchSize);
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, numHead);
  TILING_DATA_FIELD_DEF(uint32_t, headDimQK);
  TILING_DATA_FIELD_DEF(uint32_t, headDimV);
  TILING_DATA_FIELD_DEF(uint32_t, chunkSize);
  TILING_DATA_FIELD_DEF(uint32_t, hasInitState);
  TILING_DATA_FIELD_DEF(uint32_t, outputFinalState);
  TILING_DATA_FIELD_DEF(uint32_t, useQKL2normInKernel);
  TILING_DATA_FIELD_DEF(uint32_t, queryHeads);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(X90FloatGateGdr, X90FloatGateGdrTilingData)
}

#endif // OP_HOST_X90FLOATGATEGDR_TILING_H
