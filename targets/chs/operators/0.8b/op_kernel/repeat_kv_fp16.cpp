#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kQHeads = 8U;
constexpr uint32_t kRepeats = 4U;
constexpr uint32_t kChunkElements = 32768U;

__aicore__ inline void CopyHead(
    __gm__ half *output, __gm__ half *input, uint32_t elements)
{
    __ubuf__ half *buffer = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    for (uint32_t offset = 0U; offset < elements; offset += kChunkElements) {
        const uint32_t remaining = elements - offset;
        const uint32_t count = remaining < kChunkElements ?
            remaining : kChunkElements;
        const uint16_t blocks = static_cast<uint16_t>(count / 16U);
        copy_gm_to_ubuf(buffer, input + offset, 0, 1, blocks, 0, 0);
        pipe_barrier(PIPE_ALL);
        copy_ubuf_to_gm(output + offset, buffer, 0, 1, blocks, 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}
}  // namespace

__aicore__ inline void RepeatKvFp16Direct(
    GM_ADDR x, GM_ADDR y, uint32_t sequence, uint32_t headDim,
    uint32_t blockIdx, uint32_t blockDim)
{
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    const uint32_t headElements = sequence * headDim;
    for (uint32_t qHead = blockIdx; qHead < kQHeads; qHead += blockDim) {
        const uint32_t kvHead = qHead / kRepeats;
        CopyHead(yGm + static_cast<uint64_t>(qHead) * headElements,
            xGm + static_cast<uint64_t>(kvHead) * headElements,
            headElements);
    }
}

#ifndef QWEN35_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void repeat_kv_fp16(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    RepeatKvFp16Direct(x, y, tilingData.sequence, tilingData.headDim,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim);
}
#endif
