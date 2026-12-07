#include "kernel_operator.h"
using namespace AscendC;

// BSND, 16 queries, 32 keys, four query heads per KV head. All sums are FP32.
class DraftAttentionKernel {
    TPipe pipe;
    TBuf<TPosition::VECIN> queryBuf, keyBuf, valueBuf, maskBuf;
    TBuf<TPosition::VECCALC> value32Buf, scoresBuf, resultBuf;
    TBuf<TPosition::VECOUT> outputBuf;
    GlobalTensor<half> query, key, value, output;
    GlobalTensor<uint8_t> blocked;

    template <HardEvent event> __aicore__ inline void sync() {
        auto id = static_cast<TEventID>(pipe.FetchEventID(event));
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

  public:
    __aicore__ inline void init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR y) {
        query.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q), 16 * 32 * 128);
        key.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k), 32 * 8 * 128);
        value.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(v), 32 * 8 * 128);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), 16 * 32 * 128);
        blocked.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mask), 16 * 32);
        pipe.InitBuffer(queryBuf, 256);
        pipe.InitBuffer(keyBuf, 32 * 256);
        pipe.InitBuffer(valueBuf, 32 * 256);
        pipe.InitBuffer(maskBuf, 16 * 32);
        pipe.InitBuffer(value32Buf, 32 * 128 * 4);
        pipe.InitBuffer(scoresBuf, 32 * 4);
        pipe.InitBuffer(resultBuf, 128 * 4);
        pipe.InitBuffer(outputBuf, 256);
    }
    __aicore__ inline void process() {
        auto q = queryBuf.Get<half>(), k = keyBuf.Get<half>(), v = valueBuf.Get<half>(),
             y = outputBuf.Get<half>();
        auto mask = maskBuf.Get<uint8_t>();
        auto vf = value32Buf.Get<float>(), scores = scoresBuf.Get<float>(),
             result = resultBuf.Get<float>();
        DataCopy(mask, blocked, 512);
        sync<HardEvent::MTE2_S>();
        for (uint32_t kv = 0; kv < 8; ++kv) {
            for (uint32_t j = 0; j < 32; ++j) {
                DataCopy(k[j * 128], key[(j * 8 + kv) * 128], 128);
                DataCopy(v[j * 128], value[(j * 8 + kv) * 128], 128);
            }
            sync<HardEvent::MTE2_V>();
            sync<HardEvent::MTE2_S>();
            Cast(vf, v, RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            for (uint32_t t = 0; t < 16; ++t)
                for (uint32_t g = 0; g < 4; ++g) {
                    const uint32_t offset = ((t * 32 + kv * 4 + g) * 128);
                    DataCopy(q, query[offset], 128);
                    sync<HardEvent::MTE2_S>();
                    float maximum = -3.4e38f;
                    for (uint32_t j = 0; j < 32; ++j) {
                        float sum = -3.4e38f;
                        if (mask.GetValue(t * 32 + j) == 0) {
                            sum = 0.0f;
                            for (uint32_t d = 0; d < 128; ++d)
                                sum += static_cast<float>(q.GetValue(d)) *
                                       static_cast<float>(k.GetValue(j * 128 + d));
                            sum *= 0.08838834764831845f;
                        }
                        scores.SetValue(j, sum);
                        if (sum > maximum)
                            maximum = sum;
                    }
                    sync<HardEvent::S_V>();
                    Adds(scores, scores, -maximum, 32);
                    PipeBarrier<PIPE_V>();
                    Exp(scores, scores, 32);
                    sync<HardEvent::V_S>();
                    float total = 0.0f;
                    for (uint32_t j = 0; j < 32; ++j)
                        total += scores.GetValue(j);
                    Duplicate(result, 0.0f, 128);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t j = 0; j < 32; ++j) {
                        const float alpha = scores.GetValue(j) / total;
                        Axpy(result, vf[j * 128], alpha, 128);
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(y, result, RoundMode::CAST_RINT, 128);
                    sync<HardEvent::V_MTE3>();
                    DataCopy(output[offset], y, 128);
                    sync<HardEvent::MTE3_V>();
                    sync<HardEvent::S_MTE2>();
                }
            sync<HardEvent::V_MTE2>();
            sync<HardEvent::S_MTE2>();
        }
    }
};
extern "C" __global__ __aicore__ void draft_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                                      GM_ADDR blocked, GM_ADDR y, GM_ADDR workspace,
                                                      GM_ADDR tiling) {
    (void)workspace;
    (void)tiling;
    DraftAttentionKernel kernel;
    kernel.init(q, k, v, blocked, y);
    kernel.process();
}
