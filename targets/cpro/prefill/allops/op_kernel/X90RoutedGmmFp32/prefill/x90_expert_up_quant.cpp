#include "x90_routed_gmm_core.h"

extern "C" __global__ __aicore__ void x90_expert_up_quant(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR group_list, GM_ADDR per_token_scale,
    GM_ADDR codes, GM_ADDR output_scale, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    ExpertTile<2048, 1024, 1024, true> expert;
    expert.run(x, weight, scale, group_list, per_token_scale, codes, output_scale, cfg.m);
}
