#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kElementsPerReg = 128U;

__aicore__ inline void MulRow(
    __ubuf__ half *output, __ubuf__ half *input,
    half scale, uint32_t hidden)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> scaleReg;
        MicroAPI::Duplicate(scaleReg, scale, mask);
        const uint16_t repeats = static_cast<uint16_t>(
            hidden / kElementsPerReg);
        for (uint16_t index = 0; index < repeats; ++index) {
            MicroAPI::RegTensor<half> inputReg;
            MicroAPI::RegTensor<half> outputReg;
            const uint32_t offset = index * kElementsPerReg;
            MicroAPI::DataCopy(inputReg, input + offset);
            MicroAPI::Mul(outputReg, inputReg, scaleReg, mask);
            MicroAPI::DataCopy(output + offset, outputReg, mask);
        }
    }
}
}  // namespace

__aicore__ inline void MulFp16Direct(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y,
    uint32_t rows, uint32_t hidden, uint32_t blockIdx, uint32_t blockDim)
{
    const uint32_t rowsPerBlock = rows / blockDim;
    const uint32_t firstRow = blockIdx * rowsPerBlock;
    __gm__ half *xGm = reinterpret_cast<__gm__ half *>(x);
    __gm__ half *scaleGm = reinterpret_cast<__gm__ half *>(scale);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);
    __ubuf__ half *inputUb = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *outputUb = inputUb + hidden;
    const uint16_t blockCount = static_cast<uint16_t>(hidden / 16U);

    for (uint32_t localRow = 0; localRow < rowsPerBlock; ++localRow) {
        const uint32_t row = firstRow + localRow;
        const uint64_t offset = static_cast<uint64_t>(row) * hidden;
        copy_gm_to_ubuf(inputUb, xGm + offset,
            0, 1, blockCount, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
        MulRow(outputUb, inputUb, scaleGm[row], hidden);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm(yGm + offset, outputUb,
            0, 1, blockCount, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }
}

#ifndef QWEN35_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void mul_fp16(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    MulFp16Direct(x, scale, y, tilingData.rows, tilingData.hidden,
        static_cast<uint32_t>(GetBlockIdx()), tilingData.blockDim);
}
#endif
