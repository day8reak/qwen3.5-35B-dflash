#include "kernel_operator.h"
#include "qwen35_projection_tile_packed_fp32_vector_k2560_impl.h"

// Exact Qwen3.5 DFlash GDN query projection, tile-8 grouped-reassociation
// candidate:
//   FP16 [16,2560] @ packed FP16 [2560,4096] -> FP16 [16,4096].
// The public OpType, tensor ABI, weight layout and blockDim remain unchanged.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_n4096(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    qwen35_projection_fp32_vector_k2560::RunGrouped8<4096>(
        reinterpret_cast<__gm__ half *>(activation),
        reinterpret_cast<__gm__ half *>(weight),
        reinterpret_cast<__gm__ half *>(output));
}
