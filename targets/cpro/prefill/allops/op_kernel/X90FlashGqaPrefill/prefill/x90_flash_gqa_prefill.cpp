#include "x90_flash_gqa_prefill.h"

extern "C" __global__ __aicore__ void x90_flash_gqa_prefill(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR pages,
    GM_ADDR length, GM_ADDR effective_length,
    GM_ADDR first, GM_ADDR second,
    GM_ADDR workspace, GM_ADDR tiling) {
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    GET_TILING_DATA(cfg, tiling);
    AscendC::X90FlashGqa::RunFlashGqaPrefill(
        query, key, value, pages, length, effective_length, first, second,
        cfg.tokens, cfg.max_pages);
}
