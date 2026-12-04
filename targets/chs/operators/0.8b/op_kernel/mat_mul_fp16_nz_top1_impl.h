#pragma once

#include "kernel_operator.h"
#include "lib/kernel_api.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMPad = 16U;
constexpr uint32_t kNTile = 64U;
constexpr uint32_t kKTile = 256U;
constexpr auto kZero = GetMaskMergeMode<AscendC::Mode::ZEROING>();

__aicore__ inline void WaitGmToL1(event_t event_id) {
  set_flag(PIPE_MTE2, PIPE_MTE1, event_id);
  wait_flag(PIPE_MTE2, PIPE_MTE1, event_id);
}

__aicore__ inline void WaitL1ToMad(event_t event_id) {
  set_flag(PIPE_MTE1, PIPE_M, event_id);
  wait_flag(PIPE_MTE1, PIPE_M, event_id);
}

__aicore__ inline void WaitVectorToScalar(event_t event_id) {
  set_flag(PIPE_V, PIPE_S, event_id);
  wait_flag(PIPE_V, PIPE_S, event_id);
}

__aicore__ inline void StageActivation(__cbuf__ half* dst,
                                       __gm__ half* src,
                                       uint32_t valid_rows, uint32_t k) {
  // Route the two-row activation through UB with the board-verified GM-to-UB
  // primitive, then materialize the exact [K/16, 16, 16] NZ bytes in L1.
  // External OMC weights are initialized separately by the NNRT runtime; this
  // staging path does not depend on their container layout.
  __ubuf__ half* activation_ub = reinterpret_cast<__ubuf__ half*>(0);
  const DataCopyParams one_block(/*count=*/1U, /*len=*/1U,
                                 /*srcStride=*/0U, /*dstStride=*/0U);
  const uint32_t k_blocks = k * sizeof(half) / 32U;
  // Keep each command at one K row (64 blocks for K=1024).  A single
  // two-row/128-block command is not bit-exact in the L311 CAModel.
  for (uint32_t row = 0U; row < valid_rows; ++row) {
    const uint64_t nd_offset = static_cast<uint64_t>(row) * k;
    copy_gm_to_ubuf(activation_ub + nd_offset, src + nd_offset,
                    static_cast<uint8_t>(0), static_cast<uint16_t>(1),
                    static_cast<uint16_t>(k_blocks),
                    static_cast<uint16_t>(0), static_cast<uint16_t>(0));
    pipe_barrier(PIPE_ALL);
    for (uint32_t block = 0U; block < k_blocks; ++block) {
      const uint64_t block_offset = nd_offset + block * 16U;
      DataCopyUB2L1Impl(
          dst + static_cast<uint64_t>(block) * kMPad * 16U + row * 16U,
          activation_ub + block_offset, one_block);
    }
    pipe_barrier(PIPE_ALL);
  }
}

__aicore__ inline void StartStageWeight(__cbuf__ half* dst,
                                        __gm__ half* src, uint32_t k,
                                        event_t event_id) {
  // The full-vocabulary head remains physical FP16 NZ.  Split one 128-KiB
  // N=64 tile into bounded 32-KiB single bursts; this is byte-for-byte
  // identical to the contiguous copy and does not alter or omit any row.
  constexpr uint32_t kChunkBytes = 32768U;
  const uint32_t total_bytes = k * kNTile * sizeof(half);
  for (uint32_t byte_offset = 0U; byte_offset < total_bytes;
       byte_offset += kChunkBytes) {
    const uint32_t remaining = total_bytes - byte_offset;
    const uint32_t chunk_bytes =
        remaining < kChunkBytes ? remaining : kChunkBytes;
    const DataCopyParams chunk(/*count=*/1U,
                               /*len=*/static_cast<uint16_t>(chunk_bytes / 32U),
                               /*srcStride=*/0U, /*dstStride=*/0U);
    const uint32_t half_offset = byte_offset / sizeof(half);
    DataCopyGM2L1Impl(dst + half_offset, src + half_offset, chunk);
  }
  set_flag(PIPE_MTE2, PIPE_MTE1, event_id);
}

__aicore__ inline void LoadActivationTile(__cbuf__ half* activation,
                                          uint64_t l0a, uint32_t k_start,
                                          uint32_t k_chunk) {
  load_cbuf_to_ca(reinterpret_cast<__ca__ half*>(l0a), activation,
                  static_cast<uint16_t>(0),
                  static_cast<uint16_t>(k_start / 16U),
                  static_cast<uint8_t>(kMPad / 16U),
                  static_cast<uint8_t>(k_chunk / 16U),
                  static_cast<int16_t>(kMPad / 16U),
                  static_cast<uint16_t>(kMPad / 16U), false);
}

__aicore__ inline void LoadWeightTile(__cbuf__ half* weight, uint64_t l0b,
                                      uint32_t k, uint32_t k_start,
                                      uint32_t k_chunk) {
  load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(l0b), weight,
                  static_cast<uint16_t>(k_start / 16U),
                  static_cast<uint16_t>(0),
                  static_cast<uint8_t>(k_chunk / 16U),
                  static_cast<uint8_t>(kNTile / 16U),
                  static_cast<int16_t>(k / 16U),
                  static_cast<uint16_t>(kNTile / 16U), true);
}

__aicore__ inline uint16_t OrderedKey(uint16_t bits) {
  const uint16_t absolute = bits & 0x7fffU;
  if ((bits & 0x7c00U) == 0x7c00U && (bits & 0x03ffU) != 0U) {
    return 0U;
  }
  if (absolute == 0U) return 0x8000U;
  return (bits & 0x8000U) != 0U ? static_cast<uint16_t>(~bits)
                                : static_cast<uint16_t>(bits | 0x8000U);
}

// The high 16 bits store the order-preserving FP16 key and the low 32 bits
// store the earliest token index. Updating only on a strictly larger key
// matches the runtime's greedy tie-breaking and NaN handling exactly.
__aicore__ inline uint64_t ScanTile(__ubuf__ uint16_t* row,
                                    uint32_t column_start, uint64_t best) {
  uint16_t best_key = static_cast<uint16_t>(best >> 32);
  uint32_t best_index = static_cast<uint32_t>(best);
  for (uint32_t column = 0U; column < kNTile; ++column) {
    const uint16_t key = OrderedKey(row[column]);
    if (key > best_key) {
      best_key = key;
      best_index = column_start + column;
    }
  }
  return (static_cast<uint64_t>(best_key) << 32) | best_index;
}

__aicore__ inline void ReduceTileMax(__ubuf__ half* result,
                                     __ubuf__ half* reduced,
                                     uint32_t valid_rows) {
  __VEC_SCOPE__ {
    uint32_t tile_count = kNTile;
    uint32_t scalar_count = 1U;
    MaskReg tile = plt_b16(tile_count, POST_UPDATE);
    MaskReg scalar = plt_b16(scalar_count, POST_UPDATE);
    for (uint16_t row = 0U; row < static_cast<uint16_t>(valid_rows); ++row) {
      RegTensor<half> values;
      RegTensor<half> maximum;
      __ubuf__ half* source = result + static_cast<uint32_t>(row) * kNTile;
      __ubuf__ half* destination = reduced + static_cast<uint32_t>(row) * 16U;
      DataCopy<half, PostLiteral::POST_MODE_UPDATE>(values, source, 1, 8, tile);
      vcmax(maximum, values, tile, kZero);
      DataCopy<half, PostLiteral::POST_MODE_UPDATE>(destination, maximum,
                                                    1, 8, scalar);
    }
  }
}

__aicore__ inline void RunTop1(__gm__ half* x_gm, __gm__ half* weight_gm,
                               __gm__ int32_t* token_gm,
                               __gm__ int32_t* token_map_gm,
                               __gm__ uint64_t* candidate_gm,
                               uint32_t candidate_stride,
                               uint32_t valid_rows, uint32_t k, uint32_t n,
                               uint32_t column_base = 0U) {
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
  const uint64_t initial = static_cast<uint64_t>(0x03ffU) << 32;
  uint64_t best[kMPad];
  for (uint32_t row = 0U; row < valid_rows; ++row) {
    best[row] = initial;
  }

  StageActivation(l1_activation, x_gm, valid_rows, k);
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
      // DAV-L311 requires the Cube-to-MTE1 reuse token to be consumed for
      // every MAD, including the final K tile.  Omitting the final drain can
      // make the next N tile overwrite L0A/L0B while Cube still owns them and
      // causes an immediate device-kernel execution failure at RunSync.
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
    ReduceTileMax(result, reduced, valid_rows);
    // Only the vector reduction must finish before the scalar argmax scan.
    // A PIPE_ALL barrier here also drains the next GM-to-L1 weight prefetch,
    // serializing every 64-column tile across the full vocabulary.
    WaitVectorToScalar(static_cast<event_t>(6));
    auto* result_bits = reinterpret_cast<__ubuf__ uint16_t*>(result);
    auto* reduced_bits = reinterpret_cast<__ubuf__ uint16_t*>(reduced);
    for (uint32_t row = 0U; row < valid_rows; ++row) {
      if (OrderedKey(reduced_bits[row * 16U]) >
          static_cast<uint16_t>(best[row] >> 32)) {
        best[row] = ScanTile(result_bits + row * kNTile,
                             column_base + col_start, best[row]);
      }
    }
    ++sequence;
  }
  if (candidate_gm != nullptr) {
    for (uint32_t row = 0U; row < valid_rows; ++row) {
      candidate_gm[row * candidate_stride] = best[row];
    }
  } else {
    for (uint32_t row = 0U; row < valid_rows; ++row) {
      const uint32_t index = static_cast<uint32_t>(best[row]);
      token_gm[row] = token_map_gm == nullptr
                          ? static_cast<int32_t>(index)
                          : token_map_gm[index];
    }
  }
  pipe_barrier(PIPE_ALL);
}
}  // namespace

#ifndef MAT_MUL_FP16_NZ_TOP1_IMPL_ONLY
extern "C" __global__ __aicore__ void mat_mul_fp16_nz_top1(
    GM_ADDR x, GM_ADDR weight, GM_ADDR token_id, GM_ADDR workspace,
    GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tiling_data, tiling);
  if (GetBlockIdx() != 0U) return;
  auto* x_gm = reinterpret_cast<__gm__ half*>(x);
  auto* weight_gm = reinterpret_cast<__gm__ half*>(weight);
  auto* token_gm = reinterpret_cast<__gm__ int32_t*>(token_id);
  for (uint32_t row = 0U; row < tiling_data.m; row += 16U) {
    const uint32_t rows = tiling_data.m - row < 16U
                              ? tiling_data.m - row
                              : 16U;
    RunTop1(x_gm + static_cast<uint64_t>(row) * tiling_data.k, weight_gm,
            token_gm + row, nullptr, nullptr, 1U, rows, tiling_data.k,
            tiling_data.n);
  }
}
#endif
