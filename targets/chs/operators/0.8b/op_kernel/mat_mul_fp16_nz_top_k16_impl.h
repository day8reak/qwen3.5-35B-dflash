#pragma once

#ifndef MAT_MUL_FP16_NZ_TOP1_IMPL_ONLY
#define MAT_MUL_FP16_NZ_TOP1_IMPL_ONLY
#endif
#include "mat_mul_fp16_nz_top1_impl.h"

namespace {
constexpr uint32_t kTopK16 = 16U;

// Keep each candidate in the same scalar state class already proven by
// MatMulFp16NzTop1 on the L311 phone runtime.  The high 16 bits contain the
// ordered FP16 key, the middle 16 bits preserve the exact raw FP16 score, and
// the low 32 bits contain the vocabulary ID.
__aicore__ inline uint64_t PackTopK16Candidate(uint16_t bits,
                                               uint32_t index) {
  return (static_cast<uint64_t>(OrderedKey(bits)) << 48) |
         (static_cast<uint64_t>(bits) << 32) |
         static_cast<uint64_t>(index);
}

__aicore__ inline bool BetterTopK16Candidate(uint64_t candidate,
                                              uint64_t incumbent) {
  const uint16_t candidate_key = static_cast<uint16_t>(candidate >> 48);
  const uint16_t incumbent_key = static_cast<uint16_t>(incumbent >> 48);
  const uint32_t candidate_index = static_cast<uint32_t>(candidate);
  const uint32_t incumbent_index = static_cast<uint32_t>(incumbent);
  return candidate_key > incumbent_key ||
         (candidate_key == incumbent_key &&
          candidate_index < incumbent_index);
}

__aicore__ inline void InsertTopK16Candidate(uint64_t candidate,
                                             uint64_t* best) {
  // Bubble the displaced incumbent through the remaining ranks.  This keeps
  // the state at exactly sixteen scalar uint64 values, matching the size and
  // addressing class of the board-proven Top1 scalar state.
  for (uint32_t rank = 0U; rank < kTopK16; ++rank) {
    if (BetterTopK16Candidate(candidate, best[rank])) {
      const uint64_t displaced = best[rank];
      best[rank] = candidate;
      candidate = displaced;
    }
  }
}

__aicore__ inline void ScanTileTopK16(__ubuf__ uint16_t* row,
                                      uint32_t column_start,
                                      uint64_t* best) {
  for (uint32_t column = 0U; column < kNTile; ++column) {
    const uint16_t bits = row[column];
    const uint64_t candidate =
        PackTopK16Candidate(bits, column_start + column);
    if (BetterTopK16Candidate(candidate, best[kTopK16 - 1U])) {
      InsertTopK16Candidate(candidate, best);
    }
  }
}

__aicore__ inline void RunTopK16OneRow(__gm__ half* x_gm,
                                        __gm__ half* weight_gm,
                                        __gm__ int32_t* carrier_gm,
                                        uint32_t k, uint32_t n) {
  __cbuf__ half* l1_activation = reinterpret_cast<__cbuf__ half*>(0);
  __cbuf__ half* l1_weight0 =
      l1_activation + static_cast<uint64_t>(kMPad) * k;
  __cbuf__ half* l1_weight1 =
      l1_weight0 + static_cast<uint64_t>(k) * kNTile;
  __ubuf__ half* result = reinterpret_cast<__ubuf__ half*>(0);
  __ubuf__ half* reduced = result + kMPad * kNTile;
  const uint64_t l0a = 0U;
  const uint64_t l0b = 0U;
  const uint64_t l0c = 0U;
  // The sentinel key is zero (the NaN bucket) and its ID is UINT32_MAX, so
  // real key-zero values still fill the list in earliest-ID order.
  uint64_t best[kTopK16];
  for (uint32_t rank = 0U; rank < kTopK16; ++rank) {
    best[rank] = 0xffffffffULL;
  }

  StageActivation(l1_activation, x_gm, 1U, k);
  StartStageWeight(l1_weight0, weight_gm, k, static_cast<event_t>(0));
  uint32_t sequence = 0U;
  for (uint32_t col_start = 0U; col_start < n; col_start += kNTile) {
    const uint32_t current = sequence & 1U;
    const uint32_t next = current ^ 1U;
    __cbuf__ half* current_weight = current == 0U ? l1_weight0 : l1_weight1;
    __cbuf__ half* next_weight = next == 0U ? l1_weight0 : l1_weight1;
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(current));
    if (col_start + kNTile < n) {
      StartStageWeight(next_weight,
                       weight_gm +
                           static_cast<uint64_t>(col_start + kNTile) * k,
                       k, static_cast<event_t>(next));
    }

    for (uint32_t k_start = 0U; k_start < k; k_start += kKTile) {
      const uint32_t k_chunk = k - k_start < kKTile ? k - k_start : kKTile;
      LoadActivationTile(l1_activation, l0a, k_start, k_chunk);
      LoadWeightTile(current_weight, l0b, k, k_start, k_chunk);
      WaitL1ToMad(static_cast<event_t>(0));
      mad(reinterpret_cast<__cc__ half*>(l0c),
          reinterpret_cast<__ca__ half*>(l0a),
          reinterpret_cast<__cb__ half*>(l0b), kMPad, k_chunk, kNTile,
          0, 0, 0, k_start == 0U);
      set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
      wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
    }

    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(result, reinterpret_cast<__cc__ half*>(l0c), 0,
                         static_cast<int64_t>(kNTile),
                         static_cast<int64_t>(kMPad),
                         static_cast<int64_t>(kNTile),
                         static_cast<int64_t>(kMPad), 0, 0, NoQuant,
                         0, 0, 1, 0);
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(5));
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(5));
    // Preserve the exact, board-proven FIX->V->S synchronization path used by
    // Top1.  The scalar scan still inspects all 64 values, so NaN behavior and
    // tie ordering do not depend on vector-reduction behavior.
    ReduceTileMax(result, reduced, 1U);
    WaitVectorToScalar(static_cast<event_t>(6));
    auto* result_bits = reinterpret_cast<__ubuf__ uint16_t*>(result);
    ScanTileTopK16(result_bits, col_start, best);
    ++sequence;
  }

  // A single INT32 physical output follows the board-proven Top1 task ABI.
  // The first 16 words are vocabulary IDs; the last 16 words contain the
  // zero-extended raw FP16 score bits.  The ONNX wrapper decodes those bits
  // through an exact 65536-entry FP16 lookup table, so this is a reversible
  // transport carrier rather than quantization.
  //
  // Commit with the same scalar GM stores as MatMulFp16NzTop1.  The L311
  // phone runtime rejects the otherwise CAModel-correct mixed-core task when
  // its terminal output is submitted through a UB-to-GM MTE3 burst.
  for (uint32_t rank = 0U; rank < kTopK16; ++rank) {
    carrier_gm[rank] = static_cast<int32_t>(best[rank]);
    carrier_gm[kTopK16 + rank] =
        static_cast<int32_t>((best[rank] >> 32) & 0xffffULL);
  }
  pipe_barrier(PIPE_ALL);
}
}  // namespace

#ifndef MAT_MUL_FP16_NZ_TOP_K16_IMPL_ONLY
extern "C" __global__ __aicore__ void mat_mul_fp16_nz_top_k16(
    GM_ADDR x, GM_ADDR weight, GM_ADDR candidate_carrier,
    GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tiling_data, tiling);
  if (GetBlockIdx() != 0U) return;
  auto* x_gm = reinterpret_cast<__gm__ half*>(x);
  auto* weight_gm = reinterpret_cast<__gm__ half*>(weight);
  auto* carrier_gm = reinterpret_cast<__gm__ int32_t*>(candidate_carrier);
  for (uint32_t row = 0U; row < tiling_data.m; ++row) {
    RunTopK16OneRow(x_gm + static_cast<uint64_t>(row) * tiling_data.k,
                    weight_gm, carrier_gm + row * 2U * kTopK16,
                    tiling_data.k, tiling_data.n);
  }
}
#endif
