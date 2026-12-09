#include "x90_rms_norm_quant_core.h"

extern "C" __global__ __aicore__ void x90_rms_norm_quant(
    GM_ADDR x, GM_ADDR delta, GM_ADDR codes, GM_ADDR scales, GM_ADDR workspace, GM_ADDR tiling) {
    X90RmsQuant::RunRmsNormQuant<false>(x, delta, nullptr, codes, scales, nullptr);
}
