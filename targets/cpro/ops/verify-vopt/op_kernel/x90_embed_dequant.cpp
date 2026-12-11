#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void x90_embed_dequant(
    GM_ADDR weight, GM_ADDR scale, GM_ADDR ids, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(c, tiling);
    if (GetBlockIdx() != 0) return;
    GlobalTensor<int8_t> W; W.SetGlobalBuffer((__gm__ int8_t*)weight);
    GlobalTensor<float> S; S.SetGlobalBuffer((__gm__ float*)scale);
    GlobalTensor<int32_t> I; I.SetGlobalBuffer((__gm__ int32_t*)ids);
    GlobalTensor<half> Y; Y.SetGlobalBuffer((__gm__ half*)out);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 32768);
    auto f32 = buf.Get<float>();
    auto h16 = f32[2048].ReinterpretCast<half>();
    auto i8  = f32[3072].ReinterpretCast<int8_t>();
    auto ids_ub = f32[3584].ReinterpretCast<int32_t>();
    DataCopy(ids_ub, I, (c.rows + 7) / 8 * 8);
    PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 0; row < c.rows; ++row) {
        int32_t id = ids_ub.GetValue(row);
        if (id < 0 || id >= 248320) id = 0;
        uint64_t off = static_cast<uint64_t>(id) * 2048ULL;
        float sc = S.GetValue(id);
        PipeBarrier<PIPE_ALL>();
        DataCopy(i8, W[off], 2048);
        PipeBarrier<PIPE_ALL>();
        Cast(h16, i8, RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        Cast(f32, h16, RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        Muls(f32, f32, sc, 2048);
        PipeBarrier<PIPE_V>();
        Cast(h16, f32, RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[static_cast<uint64_t>(row) * 2048ULL], h16, 2048);
        PipeBarrier<PIPE_ALL>();
    }
}
