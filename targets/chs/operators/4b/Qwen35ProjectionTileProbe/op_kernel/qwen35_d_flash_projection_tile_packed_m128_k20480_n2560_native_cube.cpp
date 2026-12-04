#include "qwen35_d_flash_projection_native_cube_k20480_n2560_impl.h"

namespace {
constexpr uint32_t kLayout = 71U;
}

extern "C" __global__ __aicore__ void
qwen35_d_flash_projection_tile_packed_m128_k20480_n2560_native_cube(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    if (tilingData.m != 128U || tilingData.k != 20480U
        || tilingData.n != 2560U || tilingData.layout != kLayout
        || AscendC::GetBlockIdx() != 0U) {
        return;
    }
    Qwen35DFlashProjectionNativeCube::Run<128>(
        activation, weight, output);
}
