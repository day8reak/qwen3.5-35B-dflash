// Fixed-W255 padded-bucket and exact OpTypes compile the same header-only
// implementation. The host contract selects attentionMode=7.
#define QWEN35_PADDED_HEAD_GROUP_TILING
#include "qwen35_full_attention_core_impl.h"
