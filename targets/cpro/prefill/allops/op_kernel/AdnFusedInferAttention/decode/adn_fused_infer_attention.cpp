#include "tiled.h"

extern "C" __global__ __aicore__ void
adn_fused_infer_attention(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
                      __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsKv, __gm__ uint8_t *deqScale1,
                      __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2, __gm__ uint8_t *quantScale2,
                      __gm__ uint8_t *quantOffset2, __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                      __gm__ uint8_t *blocktable, __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *allSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsQBack, __gm__ uint8_t *attentionOut,
                      __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)pseShift;
    (void)actualSeqLengthsQ;
    (void)actualSeqLengthsKv;
    (void)deqScale1;
    (void)quantScale1;
    (void)deqScale2;
    (void)quantScale2;
    (void)quantOffset2;
    (void)antiquantScale;
    (void)antiquantOffset;
    (void)kvPaddingSize;
    (void)actualSeqLengthsQBack;
    (void)workspace;
    (void)tiling;
    TiledPackedAttention kernel;
    kernel.run(query, key, value, attenMask, blocktable, allSeqLengthsQ, attentionOut);
}
