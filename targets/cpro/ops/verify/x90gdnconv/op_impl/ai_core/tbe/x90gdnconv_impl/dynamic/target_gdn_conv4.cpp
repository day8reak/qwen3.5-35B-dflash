#include "kernel_operator.h"

using namespace AscendC;

class Conv4 {
public:
    __aicore__ inline void Run(GM_ADDR xa, GM_ADDR wa, GM_ADDR ya, uint32_t tokens) {
        constexpr uint32_t rows = 16;
        const uint32_t count = rows * tokens;
        const uint32_t stride = tokens + 3;
        GlobalTensor<half> x, w, y;
        x.SetGlobalBuffer((__gm__ half *)xa);
        w.SetGlobalBuffer((__gm__ half *)wa);
        y.SetGlobalBuffer((__gm__ half *)ya);
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, 32768);
        auto h = buffer.Get<half>();
        auto xl = h;
        auto wl = h[1088];
        auto hx = h[1152];
        auto hw = h[2176];
        auto hy = h[3200];
        auto xf = h[4224].ReinterpretCast<float>();
        auto wf = h[6272].ReinterpretCast<float>();
        auto product = h[8320].ReinterpretCast<float>();
        auto acc = h[10368].ReinterpretCast<float>();
        for (uint32_t ch = 0; ch < 8192; ch += rows) {
            DataCopy(xl, x[ch * stride], rows * stride);
            DataCopy(wl, w[ch * 4], rows * 4);
            PipeBarrier<PIPE_ALL>();
            Duplicate(acc, 0.0f, count);
            PipeBarrier<PIPE_V>();
            for (uint32_t tap = 0; tap < 4; ++tap) {
                for (uint32_t row = 0; row < rows; ++row) {
                    const half coeff = wl.GetValue(row * 4 + tap);
                    for (uint32_t t = 0; t < tokens; ++t) {
                        hx.SetValue(row * tokens + t, xl.GetValue(row * stride + t + tap));
                        hw.SetValue(row * tokens + t, coeff);
                    }
                }
                PipeBarrier<PIPE_ALL>();
                Cast(xf, hx, RoundMode::CAST_NONE, count);
                Cast(wf, hw, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Mul(product, xf, wf, count);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, product, count);
                PipeBarrier<PIPE_ALL>();
            }
            Cast(hy, acc, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(y[ch * tokens], hy, count);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
extern "C" __global__ __aicore__ void target_gdn_conv4(GM_ADDR x, GM_ADDR filter, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(config, tiling);
    Conv4 kernel;
    kernel.Run(x, filter, y, config.tokens);
}
