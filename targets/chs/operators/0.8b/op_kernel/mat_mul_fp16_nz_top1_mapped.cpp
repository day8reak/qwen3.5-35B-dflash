#define MAT_MUL_FP16_NZ_TOP1_IMPL_ONLY
#include "mat_mul_fp16_nz_top1_impl.h"

extern "C" __global__ __aicore__ void mat_mul_fp16_nz_top1_mapped(
    GM_ADDR x, GM_ADDR weight, GM_ADDR token_map, GM_ADDR token_id,
    GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tiling_data, tiling);
  if (GetBlockIdx() != 0U) return;
  auto* x_gm = reinterpret_cast<__gm__ half*>(x);
  auto* weight_gm = reinterpret_cast<__gm__ half*>(weight);
  auto* token_map_gm = reinterpret_cast<__gm__ int32_t*>(token_map);
  auto* token_gm = reinterpret_cast<__gm__ int32_t*>(token_id);
  for (uint32_t row = 0U; row < tiling_data.m; row += 4U) {
    const uint32_t rows = tiling_data.m - row < 4U
                              ? tiling_data.m - row
                              : 4U;
    RunTop1(x_gm + static_cast<uint64_t>(row) * tiling_data.k, weight_gm,
            token_gm + row, token_map_gm, nullptr, 1U, rows, tiling_data.k,
            tiling_data.n);
  }
}
