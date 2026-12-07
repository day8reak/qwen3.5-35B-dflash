#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_router_normalize_rows(GM_ADDR x, GM_ADDR row_idx, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    // The producer writes every row_idx element. Keep its third output live even
    // when routing consumers need only its expert indices and normalized scores.
    const volatile __gm__ int32_t* rowIds = (const volatile __gm__ int32_t*)row_idx;
    const int32_t firstRowId = rowIds[0];
    (void)firstRowId;
    uint32_t len = config.rows * 8;
    GlobalTensor<uint32_t> packedX, packedY;
    packedX.SetGlobalBuffer((__gm__ uint32_t*)x);
    packedY.SetGlobalBuffer((__gm__ uint32_t*)y);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8192);
    auto hx = buf.Get<half>();
    auto hy = hx[512];
    auto xf = hx[1024].ReinterpretCast<float>();
    auto den = hx[2048].ReinterpretCast<float>();
    auto yf = hx[3072].ReinterpretCast<float>();
    auto xu32 = hx.ReinterpretCast<uint32_t>();
    auto yu32 = hy.ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < len/2; ++i) xu32.SetValue(i, packedX.GetValue(i));
    PipeBarrier<PIPE_ALL>();
    Cast(xf, hx, RoundMode::CAST_NONE, len);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < len; i += 8) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < 8; ++j) sum = sum + xf.GetValue(i + j);
        for (uint32_t j = 0; j < 8; ++j) den.SetValue(i + j, sum);
    }
    PipeBarrier<PIPE_ALL>();
    Cast(hy, den, RoundMode::CAST_RINT, len);
    PipeBarrier<PIPE_V>();
    Cast(den, hy, RoundMode::CAST_NONE, len);
    PipeBarrier<PIPE_V>();
    Div(yf, xf, den, len);
    PipeBarrier<PIPE_V>();
    Cast(hy, yf, RoundMode::CAST_RINT, len);
    PipeBarrier<PIPE_ALL>();
    // DAV-l300 vector division maps 0/0 to zero. Preserve ATen's IEEE half result.
    auto xbits = hx.ReinterpretCast<uint16_t>();
    auto ybits = hy.ReinterpretCast<uint16_t>();
    auto dbits = den.ReinterpretCast<uint32_t>();
    for (uint32_t i = 0; i < len; i += 8) {
        const uint32_t d = dbits.GetValue(i);
        if ((d & 0x7fffffffU) == 0) {
            for (uint32_t j = 0; j < 8; ++j) {
                const uint16_t n = xbits.GetValue(i + j);
                const uint16_t sign = (n ^ static_cast<uint16_t>(d >> 16)) & 0x8000;
                ybits.SetValue(i + j, (n & 0x7fff) == 0 ? 0xfe00 : static_cast<uint16_t>(sign | 0x7c00));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < len/2; ++i) packedY.SetValue(i, yu32.GetValue(i));
}
