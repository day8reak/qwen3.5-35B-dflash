#ifndef QWEN35_GDN_RMSNORM_GATE_H128_DIRECT_TILING_STUB_H
#define QWEN35_GDN_RMSNORM_GATE_H128_DIRECT_TILING_STUB_H

#include <stdint.h>

// Compile-only adapter for scripts/build_kernel.sh. The managed vendor build
// generates the real tiling-data class and GM load. This stub is never staged
// as a runnable kernel; it only lets a direct CCEC syntax/target-feature probe
// compile the canonical arithmetic source before host code generation.
struct Qwen35GdnRmsNormGateH128DirectTilingData {
    uint32_t steps;
    uint32_t rows;
    uint32_t ubBytes;
    uint32_t coreScaleLog2;
};

#define GET_TILING_DATA(name, address)                                      \
    Qwen35GdnRmsNormGateH128DirectTilingData name = {0, 1, 0, 0};           \
    (void)(address)

#endif  // QWEN35_GDN_RMSNORM_GATE_H128_DIRECT_TILING_STUB_H
