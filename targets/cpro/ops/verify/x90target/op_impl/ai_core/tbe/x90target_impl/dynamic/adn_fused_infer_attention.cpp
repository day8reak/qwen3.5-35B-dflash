#include "tiled16.h"
#include "reference.h"
extern "C" __global__ __aicore__ void
adn_fused_infer_attention(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
                      __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKv, __gm__ uint8_t *deqScale1,
                      __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2, __gm__ uint8_t *quantScale2,
                      __gm__ uint8_t *quantOffset2, __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                      __gm__ uint8_t *blocktable, __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *allSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsQBack, __gm__ uint8_t *attentionOut,
                      __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    GlobalTensor<int64_t> queryLength, totalLength;
    queryLength.SetGlobalBuffer((__gm__ int64_t*)actualSeqLengthsQ,1);
    totalLength.SetGlobalBuffer((__gm__ int64_t*)allSeqLengthsQ,1);
    if (queryLength.GetValue(0)==16 && totalLength.GetValue(0)>0 && totalLength.GetValue(0)<=1280) {
        TiledPackedAttention16 kernel;
        kernel.run(query,key,value,attenMask,blocktable,allSeqLengthsQ,attentionOut);
        return;
    }
    PackedAttentionReference kernel;
    kernel.run(query, key, value, attenMask, blocktable, actualSeqLengthsQ, allSeqLengthsQ, attentionOut);
}
