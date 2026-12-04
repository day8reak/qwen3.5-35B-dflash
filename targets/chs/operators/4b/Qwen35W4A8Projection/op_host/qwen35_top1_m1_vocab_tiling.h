#ifndef OP_HOST_QWEN35_TOP1_M1_VOCAB_TILING_H
#define OP_HOST_QWEN35_TOP1_M1_VOCAB_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Qwen35Top1M1VocabTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, contract_tag);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(
    Qwen35Top1M1Vocab, Qwen35Top1M1VocabTilingData)
}  // namespace optiling

#endif  // OP_HOST_QWEN35_TOP1_M1_VOCAB_TILING_H
