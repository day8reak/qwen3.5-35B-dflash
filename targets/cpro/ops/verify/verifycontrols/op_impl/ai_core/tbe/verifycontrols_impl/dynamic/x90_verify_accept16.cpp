#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_verify_accept16(GM_ADDR target_ids, GM_ADDR input_ids,
    GM_ADDR valid, GM_ADDR accepted, GM_ADDR following, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    auto predictions = reinterpret_cast<__gm__ int32_t *>(target_ids);
    auto candidates = reinterpret_cast<__gm__ int32_t *>(input_ids);
    auto length = reinterpret_cast<__gm__ int32_t *>(valid)[0];
    // The caller includes the anchor, even for a short final window.
    if (length < 1 || length > static_cast<int32_t>(data.rowsPerCore)) return;
    int32_t n = 1;
    for (; n < length; ++n) {
        const int32_t previous = predictions[n - 1];
        if (previous == 248044 || previous == 248046 || previous != candidates[n]) break;
    }
    reinterpret_cast<__gm__ int32_t *>(accepted)[0] = n;
    reinterpret_cast<__gm__ int32_t *>(following)[0] = predictions[n - 1];
}
