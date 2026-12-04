#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMDecoderPad = 16U;
constexpr uint32_t kMPrefill = 64U;
constexpr uint32_t kDecoderNTile = 64U;
constexpr uint32_t kDecoderKTile = 256U;
constexpr uint32_t kPrefillNTile = 64U;
constexpr uint32_t kPrefillKTile = 256U;
constexpr uint32_t kUbResult = kMPrefill * kPrefillNTile;

static_assert(kMPrefill * kPrefillKTile * sizeof(half) <= 32768U,
    "L0A tile exceeds Kirin9030 capacity");
static_assert(kPrefillKTile * kPrefillNTile * sizeof(half) <= 32768U,
    "L0B tile exceeds Kirin9030 capacity");
static_assert(kMPrefill * kPrefillNTile * sizeof(float) <= 65536U,
    "L0C tile exceeds Kirin9030 capacity");
static_assert(kUbResult * sizeof(half) <= 122880U,
    "UB result exceeds Kirin9030 capacity");

__aicore__ inline void WaitGmToL1(event_t eventId)
{
    set_flag(PIPE_MTE2, PIPE_MTE1, eventId);
    wait_flag(PIPE_MTE2, PIPE_MTE1, eventId);
}

__aicore__ inline void WaitL1ToMad(event_t eventId)
{
    set_flag(PIPE_MTE1, PIPE_M, eventId);
    wait_flag(PIPE_MTE1, PIPE_M, eventId);
}

__aicore__ inline void StageActivation(
    __cbuf__ half *dst, __gm__ half *src,
    uint32_t validRows, uint32_t paddedRows, uint32_t k)
{
    const uint64_t para = (static_cast<uint64_t>(paddedRows) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1U;
    set_mte2_nz_para(para);
    copy_gm_to_cbuf_multi_nd2nz(
        dst, src, static_cast<uint8_t>(0),
        static_cast<uint64_t>(k * sizeof(half)),
        static_cast<uint16_t>(validRows), k,
        static_cast<uint64_t>(0), false, false);
    WaitGmToL1(static_cast<event_t>(0));
}

template <uint32_t NTile>
__aicore__ inline void StartStageWeight(
    __cbuf__ half *dst, __gm__ half *src,
    uint32_t k, event_t eventId)
{
    const uint16_t copyBlocks = static_cast<uint16_t>(
        static_cast<uint64_t>(k) * NTile * sizeof(half) / 32U);
    copy_gm_to_cbuf(
        reinterpret_cast<__cbuf__ void *>(dst),
        reinterpret_cast<__gm__ void *>(src),
        static_cast<uint8_t>(0), static_cast<uint16_t>(1), copyBlocks,
        static_cast<uint16_t>(0), static_cast<uint16_t>(0), PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, eventId);
}

__aicore__ inline void LoadActivationTile(
    __cbuf__ half *l1Activation, uint64_t l0A,
    uint32_t mPad, uint32_t kStart, uint32_t kChunk)
{
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(l0A), l1Activation,
        static_cast<uint16_t>(0), static_cast<uint16_t>(kStart / 16U),
        static_cast<uint8_t>(mPad / 16U),
        static_cast<uint8_t>(kChunk / 16U),
        static_cast<int16_t>(mPad / 16U),
        static_cast<uint16_t>(mPad / 16U), false);
}

template <uint32_t NTile>
__aicore__ inline void LoadWeightTile(
    __cbuf__ half *l1Weight, uint64_t l0B,
    uint32_t k, uint32_t kStart, uint32_t kChunk)
{
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(l0B), l1Weight,
        static_cast<uint16_t>(kStart / 16U), static_cast<uint16_t>(0),
        static_cast<uint8_t>(kChunk / 16U),
        static_cast<uint8_t>(NTile / 16U),
        static_cast<int16_t>(k / 16U),
        static_cast<uint16_t>(NTile / 16U), true);
}

template <uint32_t NTile>
__aicore__ inline void StoreResult(
    __gm__ half *dst, __ubuf__ half *src,
    uint32_t validRows, uint32_t n, uint32_t colStart)
{
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(dst + colStart),
        reinterpret_cast<__ubuf__ uint16_t *>(src),
        0, static_cast<uint16_t>(validRows),
        static_cast<uint16_t>(NTile * sizeof(half)),
        static_cast<uint64_t>(n * sizeof(half)),
        static_cast<uint32_t>(NTile * sizeof(half)));
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(5));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(5));
}

template <uint32_t NTile, uint32_t KTile, bool DoubleBuffer>
__aicore__ inline void RunPackedMatMul(
    __gm__ half *xGm, __gm__ half *weightGm, __gm__ half *yGm,
    uint32_t validRows, uint32_t mPad, uint32_t k, uint32_t n)
{
    __cbuf__ half *l1Activation = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1Weight[2] = {
        l1Activation + static_cast<uint64_t>(mPad) * k,
        l1Activation + static_cast<uint64_t>(mPad) * k +
            static_cast<uint64_t>(k) * NTile};
    __ubuf__ half *result = reinterpret_cast<__ubuf__ half *>(0);
    uint64_t l0A = 0U;
    uint64_t l0B = 0U;
    uint64_t l0C = 0U;

    StageActivation(l1Activation, xGm, validRows, mPad, k);
    if constexpr (DoubleBuffer) {
        StartStageWeight<NTile>(
            l1Weight[0], weightGm, k, static_cast<event_t>(0));
    }
    uint32_t sequence = 0U;
    for (uint32_t colStart = 0U; colStart < n; colStart += NTile) {
        const uint32_t current = DoubleBuffer ? sequence & 1U : 0U;
        const uint32_t next = current ^ 1U;
        if constexpr (DoubleBuffer) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(current));
            if (colStart + NTile < n) {
                StartStageWeight<NTile>(
                    l1Weight[next],
                    weightGm + static_cast<uint64_t>(colStart + NTile) * k,
                    k, static_cast<event_t>(next));
            }
        } else {
            StartStageWeight<NTile>(
                l1Weight[0],
                weightGm + static_cast<uint64_t>(colStart) * k,
                k, static_cast<event_t>(0));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        }

        for (uint32_t kStart = 0U; kStart < k; kStart += KTile) {
            const uint32_t kChunk = k - kStart < KTile ?
                k - kStart : KTile;
            LoadActivationTile(l1Activation, l0A, mPad, kStart, kChunk);
            LoadWeightTile<NTile>(
                l1Weight[current], l0B, k, kStart, kChunk);
            WaitL1ToMad(static_cast<event_t>(0));
            mad(reinterpret_cast<__cc__ half *>(l0C),
                reinterpret_cast<__ca__ half *>(l0A),
                reinterpret_cast<__cb__ half *>(l0B),
                mPad, kChunk, NTile,
                0, 0, 0, kStart == 0U);
            if (kStart + kChunk < k) {
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
            }
        }

        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            result, reinterpret_cast<__cc__ half *>(l0C), 0,
            static_cast<int64_t>(NTile), static_cast<int64_t>(mPad),
            static_cast<int64_t>(NTile), static_cast<int64_t>(mPad),
            0, 0, NoQuant, 0, 0, 1, 0);
        set_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        StoreResult<NTile>(yGm, result, validRows, n, colStart);
        ++sequence;
    }
    pipe_barrier(PIPE_ALL);
}

template <uint32_t NTile, uint32_t KTile>
__aicore__ inline void StartStageWeightTile(
    __cbuf__ half *dst, __gm__ half *src,
    uint32_t k, uint32_t kChunk, event_t eventId)
{
    copy_gm_to_cbuf(
        reinterpret_cast<__cbuf__ void *>(dst),
        reinterpret_cast<__gm__ void *>(src),
        static_cast<uint8_t>(0), static_cast<uint16_t>(NTile / 16U),
        static_cast<uint16_t>(kChunk),
        static_cast<uint16_t>(k - kChunk), static_cast<uint16_t>(0),
        PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, eventId);
}

// K=3584 cannot keep a full weight tile in L1 together with the activation.
// Stream K tiles through two L1/L0 slots so GM DMA overlaps Cube work.
template <uint32_t NTile, uint32_t KTile>
__aicore__ inline void RunResidentActivationMatMul(
    __gm__ half *xGm, __gm__ half *weightGm, __gm__ half *yGm,
    uint32_t validRows, uint32_t rowsPad, uint32_t k, uint32_t n)
{
    __cbuf__ half *l1Activation = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1Weight[2] = {
        l1Activation + static_cast<uint64_t>(rowsPad) * k,
        l1Activation + static_cast<uint64_t>(rowsPad) * k +
            static_cast<uint64_t>(KTile) * NTile};
    __ubuf__ half *result = reinterpret_cast<__ubuf__ half *>(0);
    uint64_t l0A = 0U;
    uint64_t l0B = 0U;
    uint64_t l0C = 0U;

    for (uint32_t kStart = 0U; kStart < k; kStart += KTile) {
        const uint32_t kChunk = k - kStart < KTile ?
            k - kStart : KTile;
        const uint64_t para = (static_cast<uint64_t>(rowsPad) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1U;
        set_mte2_nz_para(para);
        copy_gm_to_cbuf_multi_nd2nz(
            l1Activation + static_cast<uint64_t>(kStart) * rowsPad,
            xGm + kStart, static_cast<uint8_t>(0),
            static_cast<uint64_t>(k * sizeof(half)),
            static_cast<uint16_t>(validRows), kChunk,
            static_cast<uint64_t>(0), false, false);
        WaitGmToL1(static_cast<event_t>(0));
    }
    for (uint32_t colStart = 0U; colStart < n; colStart += NTile) {
        uint32_t kIndex = 0U;
        for (uint32_t kStart = 0U; kStart < k;
             kStart += KTile, ++kIndex) {
            const uint32_t ping = kIndex & 1U;
            const uint32_t kChunk = k - kStart < KTile ?
                k - kStart : KTile;
            if (kIndex >= 2U) {
                wait_flag(PIPE_MTE1, PIPE_MTE2,
                    static_cast<event_t>(ping));
                wait_flag(PIPE_M, PIPE_MTE1,
                    static_cast<event_t>(ping));
            }
            StartStageWeightTile<NTile, KTile>(
                l1Weight[ping],
                weightGm + static_cast<uint64_t>(colStart) * k +
                    static_cast<uint64_t>(kStart) * 16U,
                k, kChunk, static_cast<event_t>(ping));
            wait_flag(PIPE_MTE2, PIPE_MTE1,
                static_cast<event_t>(ping));
            LoadActivationTile(
                l1Activation + static_cast<uint64_t>(kStart) * rowsPad,
                l0A + static_cast<uint64_t>(ping) * rowsPad * KTile *
                    sizeof(half), rowsPad, 0U, kChunk);
            LoadWeightTile<NTile>(
                l1Weight[ping],
                l0B + static_cast<uint64_t>(ping) * KTile * NTile *
                    sizeof(half), kChunk, 0U, kChunk);
            set_flag(PIPE_MTE1, PIPE_MTE2,
                static_cast<event_t>(ping));
            set_flag(PIPE_MTE1, PIPE_M,
                static_cast<event_t>(ping));
            wait_flag(PIPE_MTE1, PIPE_M,
                static_cast<event_t>(ping));
            mad(reinterpret_cast<__cc__ half *>(l0C),
                reinterpret_cast<__ca__ half *>(
                    l0A + static_cast<uint64_t>(ping) * rowsPad * KTile *
                        sizeof(half)),
                reinterpret_cast<__cb__ half *>(
                    l0B + static_cast<uint64_t>(ping) * KTile * NTile *
                        sizeof(half)),
                rowsPad, kChunk, NTile, 0, 0, 0, kStart == 0U);
            set_flag(PIPE_M, PIPE_MTE1,
                static_cast<event_t>(ping));
        }
        for (uint32_t ping = 0U; ping < 2U; ++ping) {
            wait_flag(PIPE_MTE1, PIPE_MTE2,
                static_cast<event_t>(ping));
            wait_flag(PIPE_M, PIPE_MTE1,
                static_cast<event_t>(ping));
        }
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            result, reinterpret_cast<__cc__ half *>(l0C), 0,
            static_cast<int64_t>(NTile), static_cast<int64_t>(rowsPad),
            static_cast<int64_t>(NTile), static_cast<int64_t>(rowsPad),
            0, 0, NoQuant, 0, 0, 1, 0);
        set_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        StoreResult<NTile>(yGm, result, validRows, n, colStart);
    }
    pipe_barrier(PIPE_ALL);
}

template <uint32_t NTile, uint32_t KTile>
__aicore__ inline void RunResidentActivationSingleL0(
    __gm__ half *xGm, __gm__ half *weightGm, __gm__ half *yGm,
    uint32_t validRows, uint32_t rowsPad, uint32_t k, uint32_t n)
{
    __cbuf__ half *l1Activation = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1Weight[2] = {
        l1Activation + static_cast<uint64_t>(rowsPad) * k,
        l1Activation + static_cast<uint64_t>(rowsPad) * k +
            static_cast<uint64_t>(KTile) * NTile};
    __ubuf__ half *result = reinterpret_cast<__ubuf__ half *>(0);
    uint64_t l0A = 0U;
    uint64_t l0B = 0U;
    uint64_t l0C = 0U;

    for (uint32_t kStart = 0U; kStart < k; kStart += KTile) {
        const uint32_t kChunk = k - kStart < KTile ? k - kStart : KTile;
        const uint64_t para = (static_cast<uint64_t>(rowsPad) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1U;
        set_mte2_nz_para(para);
        copy_gm_to_cbuf_multi_nd2nz(
            l1Activation + static_cast<uint64_t>(kStart) * rowsPad,
            xGm + kStart, static_cast<uint8_t>(0),
            static_cast<uint64_t>(k * sizeof(half)),
            static_cast<uint16_t>(validRows), kChunk,
            static_cast<uint64_t>(0), false, false);
        WaitGmToL1(static_cast<event_t>(0));
    }

    const uint32_t kTiles = (k + KTile - 1U) / KTile;
    for (uint32_t colStart = 0U; colStart < n; colStart += NTile) {
        StartStageWeightTile<NTile, KTile>(
            l1Weight[0], weightGm + static_cast<uint64_t>(colStart) * k,
            k, KTile, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));

        for (uint32_t kIndex = 0U; kIndex < kTiles; ++kIndex) {
            const uint32_t ping = kIndex & 1U;
            const uint32_t kStart = kIndex * KTile;
            const uint32_t kChunk = k - kStart < KTile ?
                k - kStart : KTile;
            LoadActivationTile(
                l1Activation + static_cast<uint64_t>(kStart) * rowsPad,
                l0A, rowsPad, 0U, kChunk);
            LoadWeightTile<NTile>(l1Weight[ping], l0B, kChunk, 0U, kChunk);
            set_flag(PIPE_MTE1, PIPE_M,
                static_cast<event_t>(0));
            wait_flag(PIPE_MTE1, PIPE_M,
                static_cast<event_t>(0));
            set_flag(PIPE_MTE1, PIPE_MTE2,
                static_cast<event_t>(ping));

            const bool hasNext = kIndex + 1U < kTiles;
            if (hasNext) {
                const uint32_t next = ping ^ 1U;
                if (kIndex + 1U >= 2U) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2,
                        static_cast<event_t>(next));
                }
                const uint32_t nextKStart = kStart + KTile;
                const uint32_t nextKChunk = k - nextKStart < KTile ?
                    k - nextKStart : KTile;
                StartStageWeightTile<NTile, KTile>(
                    l1Weight[next],
                    weightGm + static_cast<uint64_t>(colStart) * k +
                        static_cast<uint64_t>(nextKStart) * 16U,
                    k, nextKChunk, static_cast<event_t>(next));
            }

            mad(reinterpret_cast<__cc__ half *>(l0C),
                reinterpret_cast<__ca__ half *>(l0A),
                reinterpret_cast<__cb__ half *>(l0B),
                rowsPad, kChunk, NTile, 0, 0, 0, kIndex == 0U);
            if (hasNext) {
                const uint32_t next = ping ^ 1U;
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
                wait_flag(PIPE_MTE2, PIPE_MTE1,
                    static_cast<event_t>(next));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(4));
            }
        }
        for (uint32_t ping = 0U; ping < 2U; ++ping) {
            wait_flag(PIPE_MTE1, PIPE_MTE2,
                static_cast<event_t>(ping));
        }
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            result, reinterpret_cast<__cc__ half *>(l0C), 0,
            static_cast<int64_t>(NTile), static_cast<int64_t>(rowsPad),
            static_cast<int64_t>(NTile), static_cast<int64_t>(rowsPad),
            0, 0, NoQuant, 0, 0, 1, 0);
        set_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_MTE3, static_cast<event_t>(0));
        StoreResult<NTile>(yGm, result, validRows, n, colStart);
    }
    pipe_barrier(PIPE_ALL);
}

}  // namespace

extern "C" __global__ __aicore__ void mat_mul_fp16_nz(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t validRows = tilingData.m;
    const uint32_t mPad = (validRows <= 4U || validRows == 16U) ?
        kMDecoderPad : kMPrefill;
    const uint32_t k = tilingData.k;
    const uint32_t n = tilingData.n;
    auto *xGm = reinterpret_cast<__gm__ half *>(x);
    auto *weightGm = reinterpret_cast<__gm__ half *>(weight);
    auto *yGm = reinterpret_cast<__gm__ half *>(y);

    if (GetBlockIdx() != 0U) {
        return;
    }

    if (validRows <= 4U) {
        if (k == 3584U || k == 5120U) {
            RunResidentActivationSingleL0<128U, 128U>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else if (k == 2048U) {
            RunPackedMatMul<32U, 256U, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else if (n == 16U) {
            RunPackedMatMul<16U, 1024U, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else {
            RunPackedMatMul<kDecoderNTile, kDecoderKTile, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        }
    } else {
        if (k == 3584U || k == 5120U) {
            RunResidentActivationMatMul<64U, 128U>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else if (k == 2048U) {
            RunPackedMatMul<32U, 256U, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else if (n == 16U) {
            RunPackedMatMul<16U, 256U, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        } else {
            RunPackedMatMul<kPrefillNTile, kPrefillKTile, true>(
                xGm, weightGm, yGm, validRows, mPad, k, n);
        }
    }
}
