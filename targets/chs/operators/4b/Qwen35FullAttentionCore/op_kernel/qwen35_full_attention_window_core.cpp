// The window and exact OpTypes deliberately compile the same header-only
// implementation.  Their host contracts select attentionMode=4 versus modes
// 0--3, while separate translation units satisfy the vendor JIT closure.
#include "qwen35_full_attention_core_impl.h"
