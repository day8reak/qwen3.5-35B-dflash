#include "kernel_operator.h"
#include "qwen35_projection_tile_packed_fp32_vector_n2560_impl.h"

// Exact Qwen3.5 DFlash body gated-MLP down projection:
//   FP16 [16,9216] @ packed FP16 [9216,2560] -> FP16 [16,2560].
// The public OpType, tensor ABI, weight layout and blockDim remain unchanged.
extern "C" __global__ __aicore__ void qwen35_projection_tile_packed_k9216_n2560(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)tilingData;
    (void)workspace;
    qwen35_projection_fp32_vector::Run<9216>(
        reinterpret_cast<__gm__ half *>(activation),
        reinterpret_cast<__gm__ half *>(weight),
        reinterpret_cast<__gm__ half *>(output));
}
