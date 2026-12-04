#include "kernel_operator.h"
#include "qwen35_projection_source_fp16_impl.h"

extern "C" __global__ __aicore__ void qwen35_projection_source_fp16_n1024(
    GM_ADDR activation,
    GM_ADDR weight,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    qwen35_projection_source_fp16::Run<1024>(
        reinterpret_cast<__gm__ half *>(activation),
        reinterpret_cast<__gm__ half *>(weight),
        reinterpret_cast<__gm__ half *>(output));
}
