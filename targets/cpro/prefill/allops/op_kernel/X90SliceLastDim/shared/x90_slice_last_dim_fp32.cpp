#include "x90_slice_last_dim_copy.h"

extern "C" __global__ __aicore__ void x90_slice_last_dim_fp32(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t, tiling);
    CopyLastDim(x, y, t.rows, t.inputWords, t.firstWord, t.outputWords);
}
