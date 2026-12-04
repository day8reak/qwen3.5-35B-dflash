// Compile the shared wide-W8 implementation with one native M64 Cube tile.
// The distinct op type preserves the qualified M16 decode ABI and lets the
// graph select this larger row tile only for aligned 64-token prefill nodes.
#define QWEN35_WIDE_W8_M 64
#define QWEN35_WIDE_W8_KERNEL \
    qwen35_projection_wide_m64_w8_group128_carrier
#include "qwen35_projection_wide_w8_group128_carrier_impl.h"
