#include "x90_rms_norm_quant_core.h"

extern "C" __global__ __aicore__ void x90_add_rms_norm_quant_gate(
    GM_ADDR residual, GM_ADDR attn_out, GM_ADDR delta, GM_ADDR gate_weight,
    GM_ADDR hidden_out, GM_ADDR codes, GM_ADDR scales, GM_ADDR shared_gate,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    X90RmsQuant::RunRmsNormQuant<true, true>(cfg.rows, residual, attn_out, delta, gate_weight,
                                             hidden_out, codes, scales, shared_gate);
}
