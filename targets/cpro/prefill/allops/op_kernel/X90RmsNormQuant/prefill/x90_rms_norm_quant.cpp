#include "x90_rms_norm_quant_core.h"

extern "C" __global__ __aicore__ void x90_rms_norm_quant(
    GM_ADDR x, GM_ADDR delta, GM_ADDR codes, GM_ADDR scales, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    X90RmsQuant::RunRmsNormQuant<false, false>(cfg.rows, x, nullptr, delta, nullptr, nullptr, codes, scales, nullptr);
}
