#include "x90_rms_norm_quant_core.h"

extern "C" __global__ __aicore__ void x90_rms_norm_quant_gate(
    GM_ADDR x, GM_ADDR delta, GM_ADDR gate_weight, GM_ADDR codes, GM_ADDR scales, GM_ADDR shared_gate,
    GM_ADDR workspace, GM_ADDR tiling) {
    X90RmsQuant::RunRmsNormQuant<true>(x, delta, gate_weight, codes, scales, shared_gate);
}
