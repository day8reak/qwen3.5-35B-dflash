#include "kernel_operator.h"
using namespace AscendC;

// joined[channel, :] contains four saved values followed by the current block.
// For valid=v the last four real values are joined[channel, v:v+4].
extern "C" __global__ __aicore__ void conv_state_window(
    GM_ADDR joined, GM_ADDR effective_length, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(params, tiling);
    const uint32_t stride = params.stride;
    constexpr uint32_t channels = 8192, width = 4, tile = 512;
    GlobalTensor<uint16_t> input, state;
    GlobalTensor<int16_t> lengths;
    input.SetGlobalBuffer((__gm__ uint16_t*)joined);
    lengths.SetGlobalBuffer((__gm__ int16_t*)effective_length);
    state.SetGlobalBuffer((__gm__ uint16_t*)output);
    const uint32_t start = 0; // Deliberate negative control in the test copy.
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tile * 32);
    auto local = buffer.Get<uint16_t>();
    DataCopyExtParams read{tile, width * 2, (stride - width) * 2, 0, 0};
    DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
    DataCopyExtParams write{tile, width * 2, 0, 0, 0};
    for (uint32_t ch = 0; ch < channels; ch += tile) {
        DataCopyPad(local, input[ch * stride + start], read, pad);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyPad(state[ch * width], local, write);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
}
