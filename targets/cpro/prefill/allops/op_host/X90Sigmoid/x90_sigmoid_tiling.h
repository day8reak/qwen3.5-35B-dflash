
#ifndef OP_HOST_X90SIGMOID_TILING_H
#define OP_HOST_X90SIGMOID_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(X90SigmoidTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(X90Sigmoid, X90SigmoidTilingData)
}

#endif // OP_HOST_X90SIGMOID_TILING_H
