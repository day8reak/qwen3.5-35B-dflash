// Reuse the already-qualified native S8xS4 math and scheduling body. This
// entry changes only the graph-visible storage carrier: three byte ranges are
// selected inside one true packed-slab input by host-validated tiling offsets.
#include "qwen35_w4_a8_projection_impl.h"

extern "C" __global__ __aicore__
void qwen35_w4_a8_projection_scaled_packed_slab(
    GM_ADDR x, GM_ADDR packedSlab, GM_ADDR activationScale, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR weight = packedSlab + tilingData.weightOffsetBytes;
    GM_ADDR bias = packedSlab + tilingData.biasOffsetBytes;
    GM_ADDR deq = packedSlab + tilingData.deqOffsetBytes;
    Qwen35W4A8ProjectionKernel::ProcessRawScaled(
        x, weight, bias, deq, activationScale, y, tilingData.m,
        tilingData.k, tilingData.n, tilingData.groupSize);
}
