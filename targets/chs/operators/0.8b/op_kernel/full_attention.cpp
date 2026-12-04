#include "kernel_operator.h"
#include "lib/kernel_api.h"

using namespace AscendC;

namespace {
constexpr uint32_t kQHeads = 8U;
constexpr uint32_t kKvHeads = 2U;
constexpr uint32_t kHeadsPerCore = 2U;
constexpr uint32_t kHeadsPerKv = kQHeads / kKvHeads;
constexpr uint32_t kHeadDim = 256U;
constexpr uint32_t kCache = 2048U;

__aicore__ inline uint32_t InferValidFromMask(__gm__ half *mask)
{
    // A left-padded chunk has masked prefix, visible interval, then masked
    // suffix. Find the rightmost visible entry instead of assuming visibility
    // starts at cache index zero. A scalar valid-length input is intentionally
    // avoided because Kirin OMG drops it from multi-node custom-op descriptors.
    __gm__ uint16_t *bits = reinterpret_cast<__gm__ uint16_t *>(mask);
    for (uint32_t index = kCache; index > 0U; --index) {
        if (bits[index - 1U] == 0U) {
            return index - 1U;
        }
    }
    return 0U;
}
constexpr uint32_t kQueryTile = 16U;
constexpr uint32_t kKeyTile = 64U;
constexpr uint32_t kVector = 128U;
constexpr half kScale = (half)0.0625f;
constexpr auto kZero = GetMaskMergeMode<AscendC::Mode::ZEROING>();

// UB map, in half elements. The score keeps one 16x2048 query tile while the
// additive mask is streamed one row at a time to stay within the 120 KiB UB.
constexpr uint32_t kUbScore = 0U;
constexpr uint32_t kUbMask = kUbScore + kQueryTile * kCache;
constexpr uint32_t kUbContext = kUbMask + kCache;
constexpr uint32_t kUbGate = kUbContext + kQueryTile * kHeadDim;
constexpr uint32_t kUbEnd = kUbGate + kHeadDim;
static_assert(kUbEnd * sizeof(half) <= 120U * 1024U,
    "FullAttention UB map exceeds Kirin9030 UB");
static_assert(kHeadDim * kKeyTile * sizeof(half) <= 32U * 1024U,
    "FullAttention L0B tile exceeds Kirin9030 capacity");

// L1 map. The A region first carries Q and later the full probability tile.
// The B region carries one 64x256 K or V tile.
constexpr uint32_t kL1A = 0U;
constexpr uint32_t kL1B = kL1A + kQueryTile * kCache;
constexpr uint32_t kL1End = kL1B + kKeyTile * kHeadDim;
static_assert(kL1End * sizeof(half) <= 128U * 1024U,
    "FullAttention L1 map exceeds 128 KiB");

__aicore__ inline void CopyCache(
    __gm__ half *dst, __gm__ half *src, __ubuf__ half *scratch)
{
    constexpr uint32_t total = kCache * kHeadDim;
    constexpr uint32_t chunk = kQueryTile * kCache;
    for (uint32_t offset = 0U; offset < total; offset += chunk) {
        copy_gm_to_ubuf(scratch, src + offset, 0, 1,
            (uint16_t)(chunk / 16U), 0, 0);
        pipe_barrier(PIPE_ALL);
        copy_ubuf_to_gm(dst + offset, scratch, 0, 1,
            (uint16_t)(chunk / 16U), 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void UpdateCache(
    __gm__ half *dst, __gm__ half *src, __ubuf__ half *scratch,
    uint32_t sequence, uint32_t valid)
{
    uint32_t elements = sequence * kHeadDim;
    copy_gm_to_ubuf(scratch, src, 0, 1,
        (uint16_t)(elements / 16U), 0, 0);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm(dst + (uint64_t)valid * kHeadDim,
        scratch, 0, 1, (uint16_t)(elements / 16U), 0, 0);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void UpdateValueCache(
    __gm__ half *dst, __gm__ half *src, __ubuf__ half *scratch,
    uint32_t sequence, uint32_t valid, uint32_t kvHead)
{
    // v is [1, sequence, 2, 256]. Gather one KV head while the transpose is
    // still inside the custom kernel, avoiding Kirin's lossy no-permute pass.
    constexpr uint16_t rowBlocks = kHeadDim / 16U;
    copy_gm_to_ubuf(scratch, src + kvHead * kHeadDim, 0,
        (uint16_t)sequence, rowBlocks, rowBlocks, 0);
    pipe_barrier(PIPE_ALL);
    copy_ubuf_to_gm(dst + (uint64_t)valid * kHeadDim, scratch, 0, 1,
        (uint16_t)(sequence * rowBlocks), 0, 0);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StageNdToL1(
    __cbuf__ half *dst, __gm__ half *src,
    uint32_t rows, uint32_t rowStride, uint32_t width,
    uint32_t paddedRows)
{
    uint64_t nz = ((uint64_t)paddedRows << 32U) |
        ((uint64_t)1U << 16U) | 1U;
    set_mte2_nz_para(nz);
    copy_gm_to_cbuf_multi_nd2nz(dst, src, 0,
        (uint64_t)(rowStride * sizeof(half)),
        (uint16_t)rows, width, 0, false, false);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ComputeQkTile(
    __ubuf__ half *score, __cbuf__ half *l1Q, __cbuf__ half *l1K,
    uint32_t rows, uint32_t keyStart)
{
    uint32_t paddedRows = kQueryTile;
    load_cbuf_to_ca((__ca__ half *)0, l1Q,
        0, 0, (uint8_t)(paddedRows / 16U),
        (uint8_t)(kHeadDim / 16U),
        (int16_t)(paddedRows / 16U),
        (uint16_t)(paddedRows / 16U), false);
    load_cbuf_to_cb((__cb__ half *)0, l1K,
        0, 0, (uint8_t)(kKeyTile / 16U),
        (uint8_t)(kHeadDim / 16U),
        (int16_t)(kKeyTile / 16U),
        (uint16_t)(kKeyTile / 16U), false);
    pipe_barrier(PIPE_ALL);
    mad((__cc__ half *)0, (__ca__ half *)0, (__cb__ half *)0,
        kQueryTile, kHeadDim, kKeyTile, 0, 0, 0, 1);
    pipe_barrier(PIPE_ALL);
    set_loop3_para((uint64_t)1ULL);
    copy_matrix_cc_to_ub(score + keyStart, (__cc__ half *)0, 0,
        (int64_t)kKeyTile, (int64_t)rows,
        (int64_t)kCache, (int64_t)paddedRows,
        0, 0, NoQuant, 0, 0, 1, 0);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void SoftmaxOneRow(
    __ubuf__ half *scoreRow, __ubuf__ half *maskRow, uint32_t keyLimit)
{
    __ubuf__ half *scalarScratch = maskRow + kCache;
    __VEC_SCOPE__ {
        uint32_t lanesCount = kVector;
        uint32_t scalarCount = 1U;
        MaskReg lanes = plt_b16(lanesCount, POST_UPDATE);
        MaskReg scalar = plt_b16(scalarCount, POST_UPDATE);
        RegTensor<half> scoreReg;
        RegTensor<half> value;
        RegTensor<half> reduced;
        RegTensor<half> rowMax;
        uint16_t chunkCount = static_cast<uint16_t>(keyLimit / kVector);
        __ubuf__ half *maxScore = scoreRow;
        __ubuf__ half *maxMask = maskRow;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(scoreReg, maxScore, 1, 8, lanes);
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(value, maxMask, 1, 8, lanes);
        vaxpy(value, scoreReg, kScale, lanes, kZero);
        vcmax(reduced, value, lanes, kZero);
        vadds(rowMax, reduced, (half)0.0f, scalar, kZero);
        for (uint16_t chunk = 1U; chunk < chunkCount; ++chunk) {
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                scoreReg, maxScore, 1, 8, lanes);
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                value, maxMask, 1, 8, lanes);
            vaxpy(value, scoreReg, kScale, lanes, kZero);
            vcmax(reduced, value, lanes, kZero);
            vmax(rowMax, rowMax, reduced, scalar, kZero);
        }
        __ubuf__ half *maxStore = scalarScratch;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
            maxStore, rowMax, 1, 8, scalar);
    }

    __VEC_SCOPE__ {
        uint32_t lanesCount = kVector;
        uint32_t scalarCount = 1U;
        MaskReg lanes = plt_b16(lanesCount, POST_UPDATE);
        MaskReg scalar = plt_b16(scalarCount, POST_UPDATE);
        RegTensor<half> scoreReg;
        RegTensor<half> value;
        RegTensor<half> reduced;
        RegTensor<half> rowMax;
        RegTensor<half> rowSum;
        RegTensor<half> broadcast;
        uint16_t chunkCount = static_cast<uint16_t>(keyLimit / kVector);
        __ubuf__ half *maxLoad = scalarScratch;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
            rowMax, maxLoad, 1, 8, scalar);
        Duplicate<half, AscendC::Pos::LOWEST, AscendC::Mode::ZEROING>(
            broadcast, rowMax, lanes);
        __ubuf__ half *expScore = scoreRow;
        __ubuf__ half *expMask = maskRow;
        __ubuf__ half *expStore = scoreRow;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(scoreReg, expScore, 1, 8, lanes);
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(value, expMask, 1, 8, lanes);
        vaxpy(value, scoreReg, kScale, lanes, kZero);
        vsub(value, value, broadcast, lanes, kZero);
        vexp(value, value, lanes, kZero);
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(expStore, value, 1, 8, lanes);
        vcadd(reduced, value, lanes, kZero);
        vadds(rowSum, reduced, (half)0.0f, scalar, kZero);
        for (uint16_t chunk = 1U; chunk < chunkCount; ++chunk) {
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                scoreReg, expScore, 1, 8, lanes);
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                value, expMask, 1, 8, lanes);
            vaxpy(value, scoreReg, kScale, lanes, kZero);
            vsub(value, value, broadcast, lanes, kZero);
            vexp(value, value, lanes, kZero);
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                expStore, value, 1, 8, lanes);
            vcadd(reduced, value, lanes, kZero);
            vadd(rowSum, rowSum, reduced, scalar, kZero);
        }
        __ubuf__ half *sumStore = scalarScratch;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
            sumStore, rowSum, 1, 8, scalar);
    }

    __VEC_SCOPE__ {
        uint32_t lanesCount = kVector;
        uint32_t scalarCount = 1U;
        MaskReg lanes = plt_b16(lanesCount, POST_UPDATE);
        MaskReg scalar = plt_b16(scalarCount, POST_UPDATE);
        RegTensor<half> value;
        RegTensor<half> rowSum;
        RegTensor<half> broadcast;
        uint16_t chunkCount = static_cast<uint16_t>(keyLimit / kVector);
        __ubuf__ half *sumLoad = scalarScratch;
        DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
            rowSum, sumLoad, 1, 8, scalar);
        vrec(rowSum, rowSum, scalar, kZero);
        Duplicate<half, AscendC::Pos::LOWEST, AscendC::Mode::ZEROING>(
            broadcast, rowSum, lanes);
        __ubuf__ half *normLoad = scoreRow;
        __ubuf__ half *normStore = scoreRow;
        for (uint16_t chunk = 0U; chunk < chunkCount; ++chunk) {
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                value, normLoad, 1, 8, lanes);
            vmul(value, value, broadcast, lanes, kZero);
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(
                normStore, value, 1, 8, lanes);
        }
    }
}

__aicore__ inline void SoftmaxRows(
    __ubuf__ half *score, __ubuf__ half *maskRow,
    __gm__ half *mask, uint32_t rowStart, uint32_t rows,
    uint32_t keyLimit)
{
    for (uint32_t row = 0U; row < rows; ++row) {
        copy_gm_to_ubuf(maskRow,
            mask + (uint64_t)(rowStart + row) * kCache, 0, 1,
            (uint16_t)(keyLimit / 16U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, (event_t)0);
        wait_flag(PIPE_MTE2, PIPE_V, (event_t)0);
        SoftmaxOneRow(score + row * kCache, maskRow, keyLimit);
        set_flag(PIPE_V, PIPE_MTE2, (event_t)0);
        wait_flag(PIPE_V, PIPE_MTE2, (event_t)0);
    }
    set_flag(PIPE_V, PIPE_MTE3, (event_t)1);
    wait_flag(PIPE_V, PIPE_MTE3, (event_t)1);
}

__aicore__ inline void StageProbability(
    __cbuf__ half *l1P, __ubuf__ half *score, uint32_t keyLimit)
{
    for (uint32_t colBlock = 0U; colBlock < keyLimit / 16U; ++colBlock) {
        copy_ubuf_to_cbuf(l1P + colBlock * kQueryTile * 16U,
            score + colBlock * 16U, 0, (uint16_t)kQueryTile, 1,
            (kCache / 16U) - 1U, 0);
    }
    pipe_barrier(PIPE_ALL);
}
__aicore__ inline void AccumulatePv(
    __cbuf__ half *l1P, __cbuf__ half *l1V,
    uint32_t rows, uint32_t keyStart)
{
    __cbuf__ half *pTile = l1P +
        (keyStart / 16U) * kQueryTile * 16U;
    load_cbuf_to_ca((__ca__ half *)0, pTile,
        0, 0, (uint8_t)(kQueryTile / 16U),
        (uint8_t)(kKeyTile / 16U),
        (int16_t)(kQueryTile / 16U),
        (uint16_t)(kQueryTile / 16U), false);
    load_cbuf_to_cb((__cb__ half *)0, l1V,
        0, 0, (uint8_t)(kKeyTile / 16U),
        (uint8_t)(kHeadDim / 16U),
        (int16_t)(kKeyTile / 16U),
        (uint16_t)(kHeadDim / 16U), true);
    pipe_barrier(PIPE_ALL);
    mad((__cc__ half *)0, (__ca__ half *)0, (__cb__ half *)0,
        kQueryTile, kKeyTile, kHeadDim, 0, 0, 0, keyStart == 0U);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void FixContext(__ubuf__ half *context, uint32_t rows)
{
    set_loop3_para((uint64_t)1ULL);
    copy_matrix_cc_to_ub(context, (__cc__ half *)0, 0,
        (int64_t)kHeadDim, (int64_t)rows,
        (int64_t)kHeadDim, (int64_t)kQueryTile,
        0, 0, NoQuant, 0, 0, 1, 0);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ApplyGateAndStore(
    __ubuf__ half *context, __ubuf__ half *gateUb,
    __gm__ half *gate, __gm__ half *output,
    uint32_t qHead, uint32_t rowStart, uint32_t rows)
{
    for (uint32_t row = 0U; row < rows; ++row) {
        __gm__ half *gateRow = gate +
            ((uint64_t)(rowStart + row) * kQHeads + qHead) * kHeadDim;
        copy_gm_to_ubuf(gateUb, gateRow, 0, 1, kHeadDim / 16U, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, (event_t)2);
        wait_flag(PIPE_MTE2, PIPE_V, (event_t)2);
        __VEC_SCOPE__ {
            uint32_t count = kVector;
            MaskReg lanes = plt_b16(count, POST_UPDATE);
            RegTensor<half> g;
            RegTensor<half> denominator;
            RegTensor<half> c;
            __ubuf__ half *gateLoad = gateUb;
            __ubuf__ half *contextLoad = context + row * kHeadDim;
            __ubuf__ half *contextStore = context + row * kHeadDim;
#define GATE_CHUNK() \
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(g, gateLoad, 1, 8, lanes); \
            vmuls(g, g, (half)-1.0f, lanes, kZero); \
            vexp(g, g, lanes, kZero); \
            vadds(denominator, g, (half)1.0f, lanes, kZero); \
            vrec(g, denominator, lanes, kZero); \
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(c, contextLoad, 1, 8, lanes); \
            vmul(c, c, g, lanes, kZero); \
            DataCopy<half, PostLiteral::POST_MODE_UPDATE>(contextStore, c, 1, 8, lanes)
            GATE_CHUNK();
            GATE_CHUNK();
#undef GATE_CHUNK
        }
        set_flag(PIPE_V, PIPE_MTE3, (event_t)2);
        wait_flag(PIPE_V, PIPE_MTE3, (event_t)2);
        __gm__ half *outRow = output +
            (uint64_t)(rowStart + row) * kQHeads * kHeadDim +
            qHead * kHeadDim;
        copy_ubuf_to_gm(outRow, context + row * kHeadDim,
            0, 1, kHeadDim / 16U, 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void RunHead(
    __gm__ half *qHead, __gm__ half *cacheKey,
    __gm__ half *cacheValue, __gm__ half *mask,
    __gm__ half *gate, __gm__ half *output,
    uint32_t qHeadIndex, uint32_t sequence, uint32_t keyLimit)
{
    __ubuf__ half *ub = (__ubuf__ half *)get_imm(0);
    __ubuf__ half *score = ub + kUbScore;
    __ubuf__ half *maskUb = ub + kUbMask;
    __ubuf__ half *context = ub + kUbContext;
    __ubuf__ half *gateUb = ub + kUbGate;
    __cbuf__ half *l1 = (__cbuf__ half *)0;
    __cbuf__ half *l1A = l1 + kL1A;
    __cbuf__ half *l1B = l1 + kL1B;

    for (uint32_t rowStart = 0U; rowStart < sequence; rowStart += kQueryTile) {
        uint32_t rows = sequence - rowStart;
        if (rows > kQueryTile) rows = kQueryTile;
        StageNdToL1(l1A, qHead + (uint64_t)rowStart * kHeadDim,
            rows, kHeadDim, kHeadDim, kQueryTile);
        for (uint32_t keyStart = 0U; keyStart < keyLimit; keyStart += kKeyTile) {
            StageNdToL1(l1B, cacheKey + (uint64_t)keyStart * kHeadDim,
                kKeyTile, kHeadDim, kHeadDim, kKeyTile);
            ComputeQkTile(score, l1A, l1B, rows, keyStart);
        }
        SoftmaxRows(score, maskUb, mask, rowStart, rows, keyLimit);
        pipe_barrier(PIPE_ALL);
        StageProbability(l1A, score, keyLimit);
        for (uint32_t keyStart = 0U; keyStart < keyLimit; keyStart += kKeyTile) {
            StageNdToL1(l1B, cacheValue + (uint64_t)keyStart * kHeadDim,
                kKeyTile, kHeadDim, kHeadDim, kKeyTile);
            AccumulatePv(l1A, l1B, rows, keyStart);
        }
        FixContext(context, rows);
        ApplyGateAndStore(context, gateUb, gate, output,
            qHeadIndex, rowStart, rows);
    }
}

__aicore__ inline void RunHeadGroup(
    __gm__ half *qHead, __gm__ half *cacheKey,
    __gm__ half *cacheValue, __gm__ half *mask,
    __gm__ half *gate, __gm__ half *output,
    uint32_t firstQHead, uint32_t sequence, uint32_t keyLimit)
{
    __ubuf__ half *ub = (__ubuf__ half *)get_imm(0);
    __ubuf__ half *score = ub + kUbScore;
    __ubuf__ half *maskUb = ub + kUbMask;
    __ubuf__ half *context = ub + kUbContext;
    __ubuf__ half *gateUb = ub + kUbGate;
    __cbuf__ half *l1 = (__cbuf__ half *)0;
    __cbuf__ half *l1A = l1 + kL1A;
    __cbuf__ half *l1B = l1 + kL1B;
    const uint32_t rows = sequence * kHeadsPerKv;

    StageNdToL1(l1A, qHead, rows, kHeadDim, kHeadDim, kQueryTile);
    for (uint32_t keyStart = 0U; keyStart < keyLimit; keyStart += kKeyTile) {
        StageNdToL1(l1B, cacheKey + (uint64_t)keyStart * kHeadDim,
            kKeyTile, kHeadDim, kHeadDim, kKeyTile);
        ComputeQkTile(score, l1A, l1B, rows, keyStart);
    }
    for (uint32_t head = 0U; head < kHeadsPerKv; ++head) {
        SoftmaxRows(score + head * sequence * kCache, maskUb, mask,
            0U, sequence, keyLimit);
    }
    pipe_barrier(PIPE_ALL);
    StageProbability(l1A, score, keyLimit);
    for (uint32_t keyStart = 0U; keyStart < keyLimit; keyStart += kKeyTile) {
        StageNdToL1(l1B, cacheValue + (uint64_t)keyStart * kHeadDim,
            kKeyTile, kHeadDim, kHeadDim, kKeyTile);
        AccumulatePv(l1A, l1B, rows, keyStart);
    }
    FixContext(context, rows);
    for (uint32_t head = 0U; head < kHeadsPerKv; ++head) {
        ApplyGateAndStore(context + head * sequence * kHeadDim,
            gateUb, gate, output, firstQHead + head, 0U, sequence);
    }
}
}  // namespace

#ifndef QWEN35_FULL_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void full_attention(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate,
    GM_ADDR kvcache_mask,
    GM_ADDR past_key, GM_ADDR past_value,
    GM_ADDR attn, GM_ADDR present_key, GM_ADDR present_value,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    uint32_t block = (uint32_t)GetBlockIdx();
    if (block >= tilingData.blockDim) return;
    uint32_t sequence = tilingData.sequence;
    uint32_t valid = InferValidFromMask((__gm__ half *)kvcache_mask);
    uint32_t keyElements = valid + sequence;
    if (keyElements > kCache) keyElements = kCache;
    uint32_t keyLimit =
        ((keyElements + kVector - 1U) / kVector) * kVector;
    uint32_t kvHead = sequence <= 2U ? block : block / 2U;
    __gm__ half *pastK = (__gm__ half *)past_key +
        (uint64_t)kvHead * kCache * kHeadDim;
    __gm__ half *pastV = (__gm__ half *)past_value +
        (uint64_t)kvHead * kCache * kHeadDim;
    __gm__ half *presentK = (__gm__ half *)present_key +
        (uint64_t)kvHead * kCache * kHeadDim;
    __gm__ half *presentV = (__gm__ half *)present_value +
        (uint64_t)kvHead * kCache * kHeadDim;
    __gm__ half *newK = (__gm__ half *)k +
        (uint64_t)kvHead * sequence * kHeadDim;
    __ubuf__ half *scratch = (__ubuf__ half *)get_imm(0);

    // Sibling cores write identical bytes for their shared KV head. This
    // removes a cross-core dependency before attention consumes the cache.
    if (presentK != pastK) CopyCache(presentK, pastK, scratch);
    if (presentV != pastV) CopyCache(presentV, pastV, scratch);
    UpdateCache(presentK, newK, scratch, sequence, valid);
    UpdateValueCache(presentV, (__gm__ half *)v, scratch,
        sequence, valid, kvHead);

    const uint32_t firstQHead = sequence <= 2U ?
        block * kHeadsPerKv : block * kHeadsPerCore;
    __gm__ half *qHeadPtr = (__gm__ half *)q +
        (uint64_t)firstQHead * sequence * kHeadDim;
    if (sequence <= 2U) {
        RunHeadGroup(qHeadPtr, presentK, presentV,
            (__gm__ half *)kvcache_mask, (__gm__ half *)gate,
            (__gm__ half *)attn, firstQHead, sequence, keyLimit);
    } else {
        for (uint32_t local = 0U; local < kHeadsPerCore; ++local) {
            uint32_t qHead = firstQHead + local;
            RunHead(qHeadPtr + (uint64_t)local * sequence * kHeadDim,
                presentK, presentV, (__gm__ half *)kvcache_mask,
                (__gm__ half *)gate, (__gm__ half *)attn,
                qHead, sequence, keyLimit);
        }
    }
    pipe_barrier(PIPE_ALL);
}
#endif
