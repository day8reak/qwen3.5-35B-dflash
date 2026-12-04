// The delta-window and exact OpTypes deliberately compile the same
// header-only implementation.  Their host contracts select attentionMode=5
// versus modes 0--4, while separate translation units satisfy JIT closure.
#include "qwen35_full_attention_core_impl.h"
