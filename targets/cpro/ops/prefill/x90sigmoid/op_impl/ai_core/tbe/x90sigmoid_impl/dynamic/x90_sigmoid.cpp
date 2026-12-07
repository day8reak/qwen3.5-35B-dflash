#include "kernel_operator.h"
using namespace AscendC;

template <HardEvent E>
__aicore__ inline void Sync() {
    SetFlag<E>(0);
    WaitFlag<E>(0);
}

extern "C" __global__ __aicore__ void x90_sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    if (GetBlockIdx() != 0) return;
    constexpr uint32_t tile = 1024;
    GlobalTensor<half> input;
    GlobalTensor<half> output;
    input.SetGlobalBuffer((__gm__ half *)x, cfg.size);
    output.SetGlobalBuffer((__gm__ half *)y, cfg.size);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuffer, rawOutputBuffer, maskBuffer, argumentBuffer, oneBuffer, resultBuffer;
    pipe.InitBuffer(ioBuffer, tile * sizeof(half));
    pipe.InitBuffer(rawOutputBuffer, tile * sizeof(half));
    pipe.InitBuffer(maskBuffer, tile / 8);
    pipe.InitBuffer(argumentBuffer, tile * sizeof(float));
    pipe.InitBuffer(oneBuffer, tile * sizeof(float));
    pipe.InitBuffer(resultBuffer, tile * sizeof(float));
    auto io = ioBuffer.Get<half>();
    auto roundedResult = rawOutputBuffer.Get<half>();
    auto validMask = maskBuffer.Get<uint8_t>();
    auto argument = argumentBuffer.Get<float>();
    auto ones = oneBuffer.Get<float>();
    auto result = resultBuffer.Get<float>();
    Duplicate(ones, 1.0f, tile);
    for (uint32_t pos = 0; pos < cfg.size; pos += tile) {
        uint32_t count = cfg.size - pos;
        if (count > tile) count = tile;
        const uint32_t rounded = (count + 15) / 16 * 16;
        DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(half)), 0, 0};
        // A full repeat is required by the vector comparison. All unused lanes are private UB storage.
        const uint32_t compared = (count + 127) / 128 * 128;
        if (compared > count) {
            Duplicate(io, static_cast<half>(0), compared);
            Sync<HardEvent::V_MTE2>();
        }
        if (count == rounded) {
            DataCopy(io, input[pos], count);
        } else {
            DataCopyPadParams pad{true, 0, static_cast<uint8_t>(rounded - count), 0};
            DataCopyPad(io, input[pos], params, pad);
        }
        Sync<HardEvent::MTE2_V>();
        Compare(validMask, io, io, CMPMODE::EQ, compared);
        PipeBarrier<PIPE_V>();
        Cast(argument, io, RoundMode::CAST_NONE, rounded);
        PipeBarrier<PIPE_V>();
        Muls(argument, argument, -1.0f, rounded);
        PipeBarrier<PIPE_V>();
        // sigmoid(x) for x <= -20 rounds to exactly zero in FP16.
        Mins(argument, argument, 20.0f, rounded);
        PipeBarrier<PIPE_V>();
        Exp(argument, argument, rounded);
        PipeBarrier<PIPE_V>();
        Adds(argument, argument, 1.0f, rounded);
        PipeBarrier<PIPE_V>();
        Div(result, ones, argument, rounded);
        PipeBarrier<PIPE_V>();
        Cast(roundedResult, result, RoundMode::CAST_RINT, rounded);
        PipeBarrier<PIPE_V>();
        // Preserve the input NaN when the saturating exponent clamp would otherwise make it finite.
        Select(io, validMask, roundedResult, io, SELMODE::VSEL_TENSOR_TENSOR_MODE, compared);
        Sync<HardEvent::V_MTE3>();
        if (count == rounded) DataCopy(output[pos], io, count);
        else DataCopyPad(output[pos], io, params);
        Sync<HardEvent::MTE3_MTE2>();
        Sync<HardEvent::MTE3_V>();
    }
}
