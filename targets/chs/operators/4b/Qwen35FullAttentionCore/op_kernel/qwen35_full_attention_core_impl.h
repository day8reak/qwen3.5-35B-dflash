#ifndef QWEN35_FULL_ATTENTION_CORE_IMPL_H
#define QWEN35_FULL_ATTENTION_CORE_IMPL_H

#include "kernel_operator.h"
#include "lib/activation/softmax.h"

using namespace AscendC;

namespace {
constexpr uint32_t kQueryHeads = 16;
constexpr uint32_t kKvHeads = 4;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kCubeBlock = 16;
constexpr uint32_t kRotaryDim = 64;
constexpr uint32_t kHalfRotary = 32;
constexpr uint32_t kMaxSteps = 128;
constexpr uint32_t kMaxTotalKv = 2176;
constexpr uint32_t kWindowPast = 255;
constexpr uint32_t kReduceCount = 64;
constexpr float kNormEpsilon = 1.0e-6f;
constexpr float kQkScale = 0.0625f;  // 1/sqrt(256)

// P0 correctness layout.  Each logical query-head block keeps the normalized
// current K rows for its mapped KV head, a score/probability row, and vector
// scratch in UB.  100 KiB is below Kirin9030's reported 120 KiB usable UB.
constexpr uint32_t kCurrentKeyHalfOffset = 0;
constexpr uint32_t kCurrentKeyHalfBytes = kMaxSteps * kHeadDim * sizeof(half);  // 65536
constexpr uint32_t kScoresOffset = kCurrentKeyHalfOffset + kCurrentKeyHalfBytes;
constexpr uint32_t kScoresBytes = kMaxTotalKv * sizeof(float);                  // 8704
constexpr uint32_t kScoreWorkOffset = kScoresOffset + kScoresBytes;
constexpr uint32_t kScoreWorkBytes = kMaxTotalKv * sizeof(float);
constexpr uint32_t kProbabilityHalfOffset = kScoreWorkOffset + kScoreWorkBytes;
constexpr uint32_t kProbabilityHalfBytes = kMaxTotalKv * sizeof(half);
constexpr uint32_t kVectorHalfOffset = kProbabilityHalfOffset + kProbabilityHalfBytes;
constexpr uint32_t kWeightHalfOffset = kVectorHalfOffset + kHeadDim * sizeof(half);
constexpr uint32_t kQuantHalfOffset = kWeightHalfOffset + kHeadDim * sizeof(half);
constexpr uint32_t kValueHalfOffset = kQuantHalfOffset + kHeadDim * sizeof(half);
constexpr uint32_t kGateHalfOffset = kValueHalfOffset + kHeadDim * sizeof(half);
constexpr uint32_t kCosHalfOffset = kGateHalfOffset + kHeadDim * sizeof(half);
constexpr uint32_t kSinHalfOffset = kCosHalfOffset + kRotaryDim * sizeof(half);
constexpr uint32_t kVectorFOffset = kSinHalfOffset + kRotaryDim * sizeof(half);
constexpr uint32_t kWeightFOffset = kVectorFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kTmpFOffset = kWeightFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kAuxFOffset = kTmpFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kRopeFOffset = kAuxFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kValueFOffset = kRopeFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kContextFOffset = kValueFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kReduceOffset = kContextFOffset + kHeadDim * sizeof(float);
constexpr uint32_t kReduceWorkOffset = kReduceOffset + kReduceCount * sizeof(float);
constexpr uint32_t kCosFOffset = kReduceWorkOffset + kHeadDim * sizeof(float);
constexpr uint32_t kSinFOffset = kCosFOffset + kRotaryDim * sizeof(float);
constexpr uint32_t kUbBytes = 102400;

// P1 exact aligned bucket: T=64, logical P=0, totalKV=64. The first phase
// retains normalized K plus all FP16 probabilities; after all four QK tiles,
// K storage is overlaid by V and Q storage by the current PV context tile.
constexpr uint32_t kP1QueryTile = 16;
constexpr uint32_t kP1KvTile = 64;
constexpr uint32_t kP1ScoreElements = kP1QueryTile * kP1KvTile;
constexpr uint32_t kP1AllProbabilityElements = kP1KvTile * kP1KvTile;
constexpr uint32_t kP1StatsElements = kP1QueryTile * 8;
constexpr uint32_t kP1KeyOrValueHalfOffset = 0;
constexpr uint32_t kP1QueryOrContextHalfOffset = 32768;
constexpr uint32_t kP1ProbabilityAllHalfOffset = 40960;
constexpr uint32_t kP1ScoreHalfOffset = 49152;
constexpr uint32_t kP1MaskHalfOffset = 51200;
constexpr uint32_t kP1ScoreFOffset = 53248;
constexpr uint32_t kP1ProbabilityFOffset = 57344;
constexpr uint32_t kP1SumFOffset = 61440;
constexpr uint32_t kP1MaxFOffset = 61952;
constexpr uint32_t kP1SharedTmpOffset = 62464;
constexpr uint32_t kP1SharedTmpBytes = 8192;
constexpr uint32_t kP1L1BOffset = 32768;  // half elements; 64 KiB.

// P2 exact two-tile bucket: T=128, logical P=0, totalKV=128.  One normalized
// K64/V64 pair is retained in L1 while all eight Q16 tiles are evaluated.  The
// first KV tile writes FP32 context/max/sum to a query-head-private GM
// workspace; the second tile applies the qualified vector-only online merge.
// Normalization/gate scratch (kVectorHalfOffset and above) intentionally
// overlays the P2 context-tile/shared-temp tail because their lifetimes do not
// overlap.
constexpr uint32_t kP2Steps = 128;
constexpr uint32_t kP2QueryTile = 16;
constexpr uint32_t kP2KvTile = 64;
constexpr uint32_t kP2ScoreElements = kP2QueryTile * kP2KvTile;
constexpr uint32_t kP2ContextElements = kP2QueryTile * kHeadDim;
constexpr uint32_t kP2StatsElements = kP2QueryTile * 8;
constexpr uint32_t kP2KeyOrValueHalfOffset = 0;
constexpr uint32_t kP2QueryOrContextHalfOffset = 32768;
constexpr uint32_t kP2ScoreOrProbabilityHalfOffset = 40960;
constexpr uint32_t kP2MaskHalfOffset = 43008;
constexpr uint32_t kP2ScoreFOffset = 45056;
constexpr uint32_t kP2ProbabilityFOffset = 49152;
constexpr uint32_t kP2Sum0FOffset = 53248;
constexpr uint32_t kP2Max0FOffset = 53760;
constexpr uint32_t kP2Sum1FOffset = 54272;
constexpr uint32_t kP2Max1FOffset = 54784;
constexpr uint32_t kP2Merge0FOffset = 55296;
constexpr uint32_t kP2Merge1FOffset = 55808;
constexpr uint32_t kP2ContextAccFOffset = 56320;
constexpr uint32_t kP2ContextTileFOffset = 72704;
constexpr uint32_t kP2SharedTmpOffset = 89088;
constexpr uint32_t kP2SharedTmpBytes = 8192;
constexpr uint32_t kP2L1QueryOffset = 0;      // half elements.
constexpr uint32_t kP2L1KeyOffset = 4096;     // 8 KiB.
constexpr uint32_t kP2L1ValueOffset = 20480;  // 40 KiB.
constexpr uint32_t kP2L1HalfCapacity = 65536;
constexpr uint32_t kP2WorkspaceContextElements = kP2Steps * kHeadDim;
constexpr uint32_t kP2WorkspaceStatsElements = kP2Steps * 8;
constexpr uint32_t kP2WorkspaceSumOffset = kP2WorkspaceContextElements;
constexpr uint32_t kP2WorkspaceMaxOffset =
    kP2WorkspaceSumOffset + kP2WorkspaceStatsElements;
constexpr uint32_t kP2WorkspaceHeadElements =
    kP2WorkspaceMaxOffset + kP2WorkspaceStatsElements;

// P3 is intentionally restricted to two frozen compact-tail profiles.  It
// reuses the qualified physical Q16/K64 carrier and the P2 online merge, while
// all public tensors remain compact.  These constants are dispatch guards, not
// a claim of general dynamic-tail support.
constexpr uint32_t kP3TailSteps = 13;
constexpr uint32_t kP3TailPast = 24;
constexpr uint32_t kP3TailTotal = 37;
constexpr uint32_t kP3VerifySteps = 16;
constexpr uint32_t kP3ShortVerifySteps = 8;
constexpr uint32_t kP3VerifyPast = 64;
constexpr uint32_t kP3VerifyTotal = 80;
constexpr uint32_t kP3VerifyP65Past = 65;
constexpr uint32_t kP3VerifyP65Total = 81;
constexpr uint32_t kP3MultiSteps = 65;
constexpr uint32_t kP3MultiPast = 63;
constexpr uint32_t kP3MultiTotal = 128;
constexpr float kP3MaskPaddingValue = -10000.0f;

// Mode-6 T8 exact step reuse.  Only the first eight current-key rows are live
// in the generic 64-KiB current-key carrier.  The unused tail is overlaid with
// eight expanded query rows, eight independent FP32 contexts, eight complete
// physical score rows, and their FP16 probability boundary.  This lets one
// K/V load serve all eight query steps without changing any row-local
// reduction, softmax, cast, PV accumulation, or gate order.
constexpr uint32_t kT8Rows = kP3ShortVerifySteps;
constexpr uint32_t kT8ScoreStride =
    (kWindowPast + kP3ShortVerifySteps + 63U) & ~63U;
constexpr uint32_t kT8CurrentKeyLiveBytes =
    kT8Rows * kHeadDim * sizeof(half);
constexpr uint32_t kT8QueryFOffset = kT8CurrentKeyLiveBytes;
constexpr uint32_t kT8QueryFBytes =
    kT8Rows * kHeadDim * sizeof(float);
constexpr uint32_t kT8ContextFOffset = kT8QueryFOffset + kT8QueryFBytes;
constexpr uint32_t kT8ContextFBytes =
    kT8Rows * kHeadDim * sizeof(float);
constexpr uint32_t kT8ScoresFOffset =
    kT8ContextFOffset + kT8ContextFBytes;
constexpr uint32_t kT8ScoresFBytes =
    kT8Rows * kT8ScoreStride * sizeof(float);
constexpr uint32_t kT8ProbabilityHalfOffset =
    kT8ScoresFOffset + kT8ScoresFBytes;
constexpr uint32_t kT8ProbabilityHalfBytes =
    kT8Rows * kT8ScoreStride * sizeof(half);

// P5 exact two-query-head reuse.  Two query heads map to the same KV head, so
// their sixteen row-local QK/PV updates can consume one shared K/V load.  Only
// one FP16 probability row is needed as a transient cast boundary because the
// expanded probability is written back into that row's FP32 score carrier
// before the next row starts.
constexpr uint32_t kT8PairHeads = 2;
constexpr uint32_t kT8PairRows = kT8PairHeads * kT8Rows;
constexpr uint32_t kT8PairCurrentKeyLiveBytes =
    kP3VerifySteps * kHeadDim * sizeof(half);
constexpr uint32_t kT8PairQueryFOffset = kT8PairCurrentKeyLiveBytes;
constexpr uint32_t kT8PairQueryFBytes =
    kT8PairRows * kHeadDim * sizeof(float);
constexpr uint32_t kT8PairContextFOffset =
    kT8PairQueryFOffset + kT8PairQueryFBytes;
constexpr uint32_t kT8PairContextFBytes =
    kT8PairRows * kHeadDim * sizeof(float);
constexpr uint32_t kT8PairScoresFOffset =
    kT8PairContextFOffset + kT8PairContextFBytes;
constexpr uint32_t kT8PairScoresFBytes =
    kT8PairRows * kT8ScoreStride * sizeof(float);
constexpr uint32_t kT8PairProbabilityHalfOffset =
    kT8PairScoresFOffset + kT8PairScoresFBytes;
constexpr uint32_t kT8PairProbabilityHalfBytes =
    kT8ScoreStride * sizeof(half);

// P6 exact T1 four-query-head reuse.  All four query heads mapped to one KV
// head consume the same 255-row past cache and the same current K/V row.  The
// original row-local Q/K RMSNorm, RoPE, QK scale, mask, softmax, FP16
// probability boundary, PV accumulation, FP16 context boundary, sigmoid gate
// and final FP16 store remain in the same order for every head.
constexpr uint32_t kT1GroupedHeads = 4;
constexpr uint32_t kT1GroupedRows = kT1GroupedHeads;
constexpr uint32_t kT1ScoreStride =
    (kWindowPast + 1U + 63U) & ~63U;
constexpr uint32_t kT1CurrentKeyLiveBytes =
    kHeadDim * sizeof(half);
constexpr uint32_t kT1QueryFOffset = kT1CurrentKeyLiveBytes;
constexpr uint32_t kT1QueryFBytes =
    kT1GroupedRows * kHeadDim * sizeof(float);
constexpr uint32_t kT1ContextFOffset =
    kT1QueryFOffset + kT1QueryFBytes;
constexpr uint32_t kT1ContextFBytes =
    kT1GroupedRows * kHeadDim * sizeof(float);
constexpr uint32_t kT1ScoresFOffset =
    kT1ContextFOffset + kT1ContextFBytes;
constexpr uint32_t kT1ScoresFBytes =
    kT1GroupedRows * kT1ScoreStride * sizeof(float);
constexpr uint32_t kT1ProbabilityHalfOffset =
    kT1ScoresFOffset + kT1ScoresFBytes;
constexpr uint32_t kT1ProbabilityHalfBytes =
    kT1ScoreStride * sizeof(half);

static_assert(kSinFOffset + kRotaryDim * sizeof(float) <= kUbBytes, "E4.1 P0 UB layout overflow");
static_assert((kCurrentKeyHalfOffset % 32) == 0 && (kSinFOffset % 32) == 0, "UB offsets must be aligned");
static_assert(
    kT8ProbabilityHalfOffset + kT8ProbabilityHalfBytes <=
        kCurrentKeyHalfBytes,
    "T8 step-reuse overlay exceeds the generic current-key carrier");
static_assert(
    (kT8QueryFOffset % 32U) == 0U &&
        (kT8ContextFOffset % 32U) == 0U &&
        (kT8ScoresFOffset % 32U) == 0U &&
        (kT8ProbabilityHalfOffset % 32U) == 0U,
    "T8 step-reuse UB offsets must be aligned");
static_assert(
    kT8PairProbabilityHalfOffset + kT8PairProbabilityHalfBytes <=
        kCurrentKeyHalfBytes,
    "T8 two-query-head reuse overlay exceeds the generic current-key carrier");
static_assert(
    kT8PairCurrentKeyLiveBytes == 8192U,
    "T16 two-query-head reuse must preserve all sixteen current-key rows");
static_assert(
    (kT8PairQueryFOffset % 32U) == 0U &&
        (kT8PairContextFOffset % 32U) == 0U &&
        (kT8PairScoresFOffset % 32U) == 0U &&
        (kT8PairProbabilityHalfOffset % 32U) == 0U,
    "T8 two-query-head reuse UB offsets must be aligned");
static_assert(
    kT1ProbabilityHalfOffset + kT1ProbabilityHalfBytes <=
        kCurrentKeyHalfBytes,
    "T1 four-query-head reuse overlay exceeds the generic current-key carrier");
static_assert(
    (kT1QueryFOffset % 32U) == 0U &&
        (kT1ContextFOffset % 32U) == 0U &&
        (kT1ScoresFOffset % 32U) == 0U &&
        (kT1ProbabilityHalfOffset % 32U) == 0U,
    "T1 four-query-head reuse UB offsets must be aligned");
static_assert(kP1SharedTmpOffset + kP1SharedTmpBytes <= kVectorHalfOffset,
              "E4.2 P1 phase storage overlaps normalization scratch");
static_assert((kP1KeyOrValueHalfOffset % 32) == 0 &&
              (kP1QueryOrContextHalfOffset % 32) == 0 &&
              (kP1ProbabilityAllHalfOffset % 32) == 0 &&
              (kP1SharedTmpOffset % 32) == 0,
              "E4.2 P1 UB offsets must be aligned");
static_assert(kP2SharedTmpOffset + kP2SharedTmpBytes <= kUbBytes,
              "E4.2 P2 UB layout overflow");
static_assert(kP2L1ValueOffset + kP2KvTile * kHeadDim <=
                  kP2L1HalfCapacity,
              "E4.2 P2 L1 layout overflow");
static_assert((kP2KeyOrValueHalfOffset % 32) == 0 &&
              (kP2QueryOrContextHalfOffset % 32) == 0 &&
              (kP2ScoreOrProbabilityHalfOffset % 32) == 0 &&
              (kP2MaskHalfOffset % 32) == 0 &&
              (kP2ScoreFOffset % 32) == 0 &&
              (kP2ProbabilityFOffset % 32) == 0 &&
              (kP2ContextAccFOffset % 32) == 0 &&
              (kP2ContextTileFOffset % 32) == 0 &&
              (kP2SharedTmpOffset % 32) == 0,
              "E4.2 P2 UB offsets must be aligned");
}  // namespace

class KernelQwen35FullAttentionCore {
public:
    __aicore__ inline KernelQwen35FullAttentionCore() {}

    __aicore__ inline void Init(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR value,
        GM_ADDR gate,
        GM_ADDR qNormWeight,
        GM_ADDR kNormWeight,
        GM_ADDR cos,
        GM_ADDR sin,
        GM_ADDR attentionMask,
        GM_ADDR pastKey,
        GM_ADDR pastValue,
        GM_ADDR gatedContext,
        GM_ADDR presentKey,
        GM_ADDR presentValue,
        GM_ADDR workspace,
        uint32_t steps,
        uint32_t pastSteps,
        uint32_t totalKv,
        uint32_t attentionMode,
        uint32_t validSteps,
        uint32_t queryHeadStart = 0U,
        uint32_t queryHeadCount = kQueryHeads)
    {
        steps_ = steps;
        validSteps_ = validSteps;
        pastSteps_ = pastSteps;
        totalKv_ = totalKv;
        attentionMode_ = attentionMode;
        queryHeadStart_ = queryHeadStart;
        queryHeadCount_ = queryHeadCount;
        outputQueryHeads_ =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? queryHeadCount_
                : kQueryHeads;
        outputKvHeads_ =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? queryHeadCount_ / 4U
                : kKvHeads;
        attentionKv_ =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? pastSteps_ + validSteps_
                : totalKv_;
        validStart_ = 0U;
        outputKv_ =
            attentionMode_ == 4U
                ? kWindowPast
                : ((attentionMode_ == 5U || attentionMode_ == 6U ||
                    attentionMode_ == 7U || attentionMode_ == 8U ||
                    attentionMode_ == 9U)
                       ? steps_
                       : totalKv_);
        totalAligned_ = (attentionKv_ + 63U) & ~63U;
        queryHead_ = 0U;
        kvHead_ = 0U;
        queryStepBase_ = 0U;
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), steps_ * kQueryHeads * kHeadDim);
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(key), steps_ * kKvHeads * kHeadDim);
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(value), steps_ * kKvHeads * kHeadDim);
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), steps_ * kQueryHeads * kHeadDim);
        qWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(qNormWeight), kHeadDim);
        kWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kNormWeight), kHeadDim);
        cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), steps_ * kRotaryDim);
        sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), steps_ * kRotaryDim);
        maskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(attentionMask), steps_ * totalKv_);
        pastKeyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pastKey), kKvHeads * pastSteps_ * kHeadDim);
        pastValueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pastValue), kKvHeads * pastSteps_ * kHeadDim);
        contextOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gatedContext),
            steps_ * outputQueryHeads_ * kHeadDim);
        presentKeyGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(presentKey),
            outputKvHeads_ * outputKv_ * kHeadDim);
        presentValueGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(presentValue),
            outputKvHeads_ * outputKv_ * kHeadDim);
        workspaceGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(workspace),
            kQueryHeads * kP2WorkspaceHeadElements);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        if (validSteps_ > steps_ ||
            (attentionMode_ != 7U && attentionMode_ != 8U &&
             attentionMode_ != 9U &&
             validSteps_ != steps_)) {
            return;
        }
        const uint32_t blockIndex = AscendC::GetBlockIdx();
        if (attentionMode_ == 8U || attentionMode_ == 9U) {
            if (blockIndex != 0U || queryHeadStart_ != 0U ||
                queryHeadCount_ != kQueryHeads) {
                return;
            }
            FindWindowValidStart();
            if (attentionMode_ == 9U && validSteps_ == 1U) {
                ProcessWindowDeltaT1GroupedPaddedExact();
            } else {
                ProcessWindowDeltaPaddedGroupedExact();
            }
            return;
        }
        if (attentionMode_ == 7U) {
            if (queryHeadCount_ == kQueryHeads) {
                // Retained v3 rollback: logical blocks partition heads but
                // remain inside one graph-level kernel launch.
                if (blockIndex >= kQueryHeads) {
                    return;
                }
                queryHead_ = blockIndex;
                kvHead_ = queryHead_ / 4U;
                FindWindowValidStart();
                ProcessHead();
                return;
            }
            // v4 graph sharding uses blockDim1. Each custom node owns one
            // complete four-query-head/one-KV-head GQA group and emits compact
            // outputs. Four independent graph nodes create four kernel-task
            // boundaries; the one physical general core may execute them
            // serially without putting all 16 heads in one task.
            if (blockIndex != 0U || queryHeadCount_ != 4U ||
                queryHeadStart_ + queryHeadCount_ > kQueryHeads ||
                (queryHeadStart_ & 3U) != 0U) {
                return;
            }
            FindWindowValidStart();
            for (uint32_t localHead = 0U;
                 localHead < queryHeadCount_; ++localHead) {
                queryHead_ = queryHeadStart_ + localHead;
                kvHead_ = queryHead_ / 4U;
                ProcessHead();
            }
            return;
        }
        if (blockIndex != 0U) {
            return;
        }
        FindWindowValidStart();
        if (attentionMode_ == 3U &&
            steps_ == kP3VerifySteps &&
            ((pastSteps_ == kP3VerifyPast &&
              totalKv_ == kP3VerifyTotal) ||
             (pastSteps_ == kP3VerifyP65Past &&
              totalKv_ == kP3VerifyP65Total))) {
            ProcessP3VerifyGroupedByKvHead();
            return;
        }
        if (attentionMode_ == 6U &&
            steps_ == kP3VerifySteps &&
            pastSteps_ == kWindowPast &&
            totalKv_ == kWindowPast + kP3VerifySteps) {
            ProcessWindowDeltaT16GroupedTwoHeadReuse();
            return;
        }
        if (attentionMode_ == 6U &&
            steps_ == kP3ShortVerifySteps &&
            pastSteps_ == kWindowPast &&
            totalKv_ == kWindowPast + kP3ShortVerifySteps) {
            ProcessWindowDeltaT8GroupedTwoHeadReuse();
            return;
        }
        // Mode4 must preserve the position-specialized mode0 per-head
        // AttentionRow execution and FP16-visible rounding order.  Its fixed
        // cache ABI is still selected by CopyPresentCacheIfOwner.  Modes5/6
        // return only current-cache deltas and retain the grouped schedule.
        if ((attentionMode_ == 5U || attentionMode_ == 6U) &&
            steps_ == 1U &&
            pastSteps_ == kWindowPast &&
            totalKv_ == kWindowPast + 1U) {
            ProcessWindowDeltaT1GroupedFourHeadReuse();
            return;
        }
        for (uint32_t queryHead = 0U; queryHead < kQueryHeads;
             ++queryHead) {
            queryHead_ = queryHead;
            kvHead_ = queryHead_ / 4U;
            ProcessHead();
        }
    }

private:
    __aicore__ inline void FindWindowValidStart()
    {
        if (attentionMode_ != 4U && attentionMode_ != 5U &&
            attentionMode_ != 6U && attentionMode_ != 7U &&
            attentionMode_ != 8U && attentionMode_ != 9U) {
            return;
        }
        // Before W=255 is full, the runtime right-aligns valid K/V and marks
        // the unused prefix with a large negative additive mask.  Locate the
        // first valid row once, then avoid QK/PV work for the masked prefix.
        // A full window keeps validStart_=0 and follows the original loop.
        for (uint32_t position = 0U; position < attentionKv_; ++position) {
            const float mask =
                static_cast<float>(maskGm_.GetValue(position));
            if (mask > -1000.0f) {
                validStart_ = position;
                return;
            }
        }
    }

    __aicore__ inline void ProcessHead()
    {
        if ((attentionMode_ == 4U || attentionMode_ == 5U) &&
            (steps_ != 1U || pastSteps_ != kWindowPast ||
             totalKv_ != kWindowPast + 1U)) {
            return;
        }
        if (attentionMode_ == 1U && steps_ == kP1KvTile &&
            pastSteps_ == 0U && totalKv_ == kP1KvTile) {
            ProcessP1Aligned64();
            return;
        }
        if (attentionMode_ == 2U && steps_ == kP2Steps &&
            pastSteps_ == 0U && totalKv_ == kP2Steps) {
            ProcessP2Aligned128();
            return;
        }
        if (attentionMode_ == 3U &&
            ((steps_ == kP3TailSteps && pastSteps_ == kP3TailPast &&
              totalKv_ == kP3TailTotal) ||
             (steps_ == kP3VerifySteps && pastSteps_ == kP3VerifyPast &&
              totalKv_ == kP3VerifyTotal) ||
             (steps_ == kP3VerifySteps &&
              pastSteps_ == kP3VerifyP65Past &&
              totalKv_ == kP3VerifyP65Total) ||
             (steps_ == kP3MultiSteps && pastSteps_ == kP3MultiPast &&
              totalKv_ == kP3MultiTotal))) {
            ProcessP3Tail();
            return;
        }
        PrecomputeCurrentKeys();
        CopyPresentCacheIfOwner();
        for (uint32_t queryStep = 0; queryStep < validSteps_; ++queryStep) {
            AttentionRow(queryStep);
        }
        if (attentionMode_ == 7U) {
            ZeroPaddedContextRowsForHead();
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT8GroupedGeneric()
    {
        // Four query heads share one KV head.  The generic path used to
        // normalize/RoPE the same eight current K rows once per query head.
        // Keep AttentionRow's QK, softmax, FP16 probability/context
        // boundaries, PV accumulation, gate, and store order unchanged, but
        // prepare the shared current K carrier only once per KV head.
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * 4U;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            for (uint32_t headOffset = 0U; headOffset < 4U;
                 ++headOffset) {
                queryHead_ = kvHead * 4U + headOffset;
                for (uint32_t queryStep = 0U; queryStep < steps_;
                     ++queryStep) {
                    AttentionRow(queryStep);
                }
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT8GroupedStepReuse()
    {
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * 4U;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            for (uint32_t headOffset = 0U; headOffset < 4U;
                 ++headOffset) {
                queryHead_ = kvHead * 4U + headOffset;
                T8BuildQueriesAndReset();
                T8ComputeAllScores();
                T8SoftmaxAllRows();
                T8ComputeAllContexts();
                T8GateAndStoreAllRows();
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT8GroupedTwoHeadReuse()
    {
        queryStepBase_ = 0U;
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * 4U;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            for (uint32_t headOffset = 0U; headOffset < 4U;
                 headOffset += kT8PairHeads) {
                // queryHead_ is the base query head for this two-head group.
                queryHead_ = kvHead * 4U + headOffset;
                T8PairBuildQueriesAndReset();
                T8PairComputeAllScores();
                T8PairSoftmaxAllRows();
                T8PairComputeAllContexts();
                T8PairGateAndStoreAllRows();
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT16GroupedTwoHeadReuse()
    {
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * 4U;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            for (uint32_t queryStepBase = 0U;
                 queryStepBase < steps_;
                 queryStepBase += kT8Rows) {
                queryStepBase_ = queryStepBase;
                for (uint32_t headOffset = 0U; headOffset < 4U;
                     headOffset += kT8PairHeads) {
                    queryHead_ = kvHead * 4U + headOffset;
                    T8PairBuildQueriesAndReset();
                    T8PairComputeAllScores();
                    T8PairSoftmaxAllRows();
                    T8PairComputeAllContexts();
                    T8PairGateAndStoreAllRows();
                }
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT1GroupedFourHeadReuse()
    {
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * kT1GroupedHeads;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            T1GroupedBuildQueriesAndReset();
            T1GroupedComputeAllScores();
            T1GroupedSoftmaxAllRows();
            T1GroupedComputeAllContexts();
            T1GroupedGateAndStoreAllRows();
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaPaddedGroupedExact()
    {
        // Mode 8 keeps the row-local arithmetic and FP16 boundaries of the
        // qualified generic AttentionRow path, but executes one persistent
        // block and groups the four query heads sharing each KV head. This
        // avoids the mode-7 blockDim16 physical-T16 schedule while retaining
        // the dynamic valid-prefix and zero-tail ABI.
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * 4U;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            for (uint32_t headOffset = 0U; headOffset < 4U; ++headOffset) {
                queryHead_ = kvHead * 4U + headOffset;
                for (uint32_t queryStep = 0U; queryStep < validSteps_;
                     ++queryStep) {
                    AttentionRow(queryStep);
                }
                if (validSteps_ < steps_) {
                    ZeroPaddedContextRowsForHead();
                }
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessWindowDeltaT1GroupedPaddedExact()
    {
        // Physical-T16 row-0 bridge.  The fixed-W255 T1 route's grouped
        // implementation owns the qualified FP16 softmax/PV/gate ordering;
        // reuse it for valid_steps=1 while retaining the dynamic compact-delta
        // ABI.  The physical tail is explicitly cleared before returning.
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            queryHead_ = kvHead * kT1GroupedHeads;
            PrecomputeCurrentKeys();
            CopyPresentCacheIfOwner();
            T1GroupedBuildQueriesAndReset();
            T1GroupedComputeAllScores();
            T1GroupedSoftmaxAllRows();
            T1GroupedComputeAllContexts();
            T1GroupedGateAndStoreAllRows();
        }
        for (uint32_t queryHead = 0U; queryHead < kQueryHeads;
             ++queryHead) {
            queryHead_ = queryHead;
            ZeroPaddedContextRowsForHead();
        }
        FenceAll();
    }

    __aicore__ inline void T1GroupedBuildQueriesAndReset()
    {
        for (uint32_t localRow = 0U; localRow < kT1GroupedRows;
             ++localRow) {
            const uint32_t queryHead = queryHead_ + localRow;
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead, 0U);
            Cast(
                T1QueryF()[localRow * kHeadDim],
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            Duplicate(
                T1ContextF()[localRow * kHeadDim],
                0.0f,
                kHeadDim);
            Duplicate(
                T1ScoresF()[localRow * kT1ScoreStride],
                -65504.0f,
                totalAligned_);
            FenceAll();
        }
    }

    __aicore__ inline void T1GroupedComputeAllScores()
    {
        for (uint32_t position = validStart_; position < attentionKv_;
             ++position) {
            T8LoadSharedKey(position);
            for (uint32_t localRow = 0U; localRow < kT1GroupedRows;
                 ++localRow) {
                Mul(
                    TmpF(),
                    T1QueryF()[localRow * kHeadDim],
                    ValueF(),
                    kHeadDim);
                ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
                FenceAll();
                SyncEvent<HardEvent::V_S>();
                const float dot = Reduce().GetValue(0);
                const float mask = static_cast<float>(
                    maskGm_.GetValue(position));
                T1ScoresF().SetValue(
                    localRow * kT1ScoreStride + position,
                    dot * kQkScale + mask);
            }
        }
        SyncEvent<HardEvent::S_V>();
    }

    __aicore__ inline void T1GroupedSoftmaxAllRows()
    {
        for (uint32_t localRow = 0U; localRow < kT1GroupedRows;
             ++localRow) {
            const uint32_t scoreBase =
                localRow * kT1ScoreStride;
            ReduceMax(
                Reduce(),
                T1ScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float maximum = Reduce().GetValue(0);
            Adds(
                T1ScoresF()[scoreBase],
                T1ScoresF()[scoreBase],
                -maximum,
                totalAligned_);
            Exp(
                T1ScoresF()[scoreBase],
                T1ScoresF()[scoreBase],
                totalAligned_);
            ReduceSum(
                Reduce(),
                T1ScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseSum = 1.0f / Reduce().GetValue(0);
            Muls(
                T1ScoresF()[scoreBase],
                T1ScoresF()[scoreBase],
                inverseSum,
                totalAligned_);
            Cast(
                T1ProbabilityHalf(),
                T1ScoresF()[scoreBase],
                RoundMode::CAST_RINT,
                totalAligned_);
            FenceAll();
            Cast(
                T1ScoresF()[scoreBase],
                T1ProbabilityHalf(),
                RoundMode::CAST_NONE,
                totalAligned_);
            FenceAll();
        }
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void T1GroupedComputeAllContexts()
    {
        for (uint32_t position = validStart_; position < attentionKv_;
             ++position) {
            LoadValue(position);
            for (uint32_t localRow = 0U; localRow < kT1GroupedRows;
                 ++localRow) {
                const float probability = T1ScoresF().GetValue(
                    localRow * kT1ScoreStride + position);
                Muls(TmpF(), ValueF(), probability, kHeadDim);
                Add(
                    T1ContextF()[localRow * kHeadDim],
                    T1ContextF()[localRow * kHeadDim],
                    TmpF(),
                    kHeadDim);
                FenceAll();
            }
        }
    }

    __aicore__ inline void T1GroupedGateAndStoreAllRows()
    {
        for (uint32_t localRow = 0U; localRow < kT1GroupedRows;
             ++localRow) {
            const uint32_t queryHead = queryHead_ + localRow;
            Cast(
                QuantHalf(),
                T1ContextF()[localRow * kHeadDim],
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            Cast(
                ContextF(),
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            FenceAll();

            PrepareCopyIn();
            DataCopy(
                GateHalf(),
                gateGm_[queryHead * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
            Exp(TmpF(), TmpF(), kHeadDim);
            Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
            Reciprocal(TmpF(), TmpF(), kHeadDim);
            Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
            Cast(
                QuantHalf(),
                ContextF(),
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[queryHead * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void T8PairBuildQueriesAndReset()
    {
        for (uint32_t localRow = 0U; localRow < kT8PairRows;
             ++localRow) {
            const uint32_t queryHead =
                queryHead_ + localRow / kT8Rows;
            const uint32_t queryStep =
                queryStepBase_ + localRow % kT8Rows;
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead, queryStep);
            Cast(
                T8PairQueryF()[localRow * kHeadDim],
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            Duplicate(
                T8PairContextF()[localRow * kHeadDim],
                0.0f,
                kHeadDim);
            Duplicate(
                T8PairScoresF()[localRow * kT8ScoreStride],
                -65504.0f,
                totalAligned_);
            FenceAll();
        }
    }

    __aicore__ inline void T8PairComputeAllScores()
    {
        for (uint32_t position = validStart_; position < totalKv_;
             ++position) {
            T8LoadSharedKey(position);
            for (uint32_t localRow = 0U; localRow < kT8PairRows;
                 ++localRow) {
                Mul(
                    TmpF(),
                    T8PairQueryF()[localRow * kHeadDim],
                    ValueF(),
                    kHeadDim);
                ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
                FenceAll();
                SyncEvent<HardEvent::V_S>();
                const float dot = Reduce().GetValue(0);
                const uint32_t queryStep =
                    queryStepBase_ + localRow % kT8Rows;
                const float mask = static_cast<float>(
                    maskGm_.GetValue(
                        queryStep * totalKv_ + position));
                T8PairScoresF().SetValue(
                    localRow * kT8ScoreStride + position,
                    dot * kQkScale + mask);
            }
        }
        SyncEvent<HardEvent::S_V>();
    }

    __aicore__ inline void T8PairSoftmaxAllRows()
    {
        for (uint32_t localRow = 0U; localRow < kT8PairRows;
             ++localRow) {
            const uint32_t scoreBase =
                localRow * kT8ScoreStride;
            ReduceMax(
                Reduce(),
                T8PairScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float maximum = Reduce().GetValue(0);
            Adds(
                T8PairScoresF()[scoreBase],
                T8PairScoresF()[scoreBase],
                -maximum,
                totalAligned_);
            Exp(
                T8PairScoresF()[scoreBase],
                T8PairScoresF()[scoreBase],
                totalAligned_);
            ReduceSum(
                Reduce(),
                T8PairScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseSum = 1.0f / Reduce().GetValue(0);
            Muls(
                T8PairScoresF()[scoreBase],
                T8PairScoresF()[scoreBase],
                inverseSum,
                totalAligned_);
            Cast(
                T8PairProbabilityHalf(),
                T8PairScoresF()[scoreBase],
                RoundMode::CAST_RINT,
                totalAligned_);
            FenceAll();
            Cast(
                T8PairScoresF()[scoreBase],
                T8PairProbabilityHalf(),
                RoundMode::CAST_NONE,
                totalAligned_);
            FenceAll();
        }
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void T8PairComputeAllContexts()
    {
        for (uint32_t position = validStart_; position < totalKv_;
             ++position) {
            LoadValue(position);
            for (uint32_t localRow = 0U; localRow < kT8PairRows;
                 ++localRow) {
                const float probability = T8PairScoresF().GetValue(
                    localRow * kT8ScoreStride + position);
                Muls(TmpF(), ValueF(), probability, kHeadDim);
                Add(
                    T8PairContextF()[localRow * kHeadDim],
                    T8PairContextF()[localRow * kHeadDim],
                    TmpF(),
                    kHeadDim);
                FenceAll();
            }
        }
    }

    __aicore__ inline void T8PairGateAndStoreAllRows()
    {
        for (uint32_t localRow = 0U; localRow < kT8PairRows;
             ++localRow) {
            const uint32_t queryHead =
                queryHead_ + localRow / kT8Rows;
            const uint32_t queryStep =
                queryStepBase_ + localRow % kT8Rows;
            Cast(
                QuantHalf(),
                T8PairContextF()[localRow * kHeadDim],
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            Cast(
                ContextF(),
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            FenceAll();

            PrepareCopyIn();
            DataCopy(
                GateHalf(),
                gateGm_[
                    (queryStep * kQueryHeads + queryHead) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
            Exp(TmpF(), TmpF(), kHeadDim);
            Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
            Reciprocal(TmpF(), TmpF(), kHeadDim);
            Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
            Cast(
                QuantHalf(),
                ContextF(),
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[
                    (queryStep * kQueryHeads + queryHead) * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void T8BuildQueriesAndReset()
    {
        for (uint32_t queryStep = 0U; queryStep < kT8Rows;
             ++queryStep) {
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead_, queryStep);
            // NormalizeAndRope leaves the final RoPE FP16 boundary in
            // QuantHalf. Expand that exact carrier directly into the
            // query-row overlay; no additional rounding is introduced.
            Cast(
                T8QueryF()[queryStep * kHeadDim],
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            Duplicate(
                T8ContextF()[queryStep * kHeadDim],
                0.0f,
                kHeadDim);
            Duplicate(
                T8ScoresF()[queryStep * kT8ScoreStride],
                -65504.0f,
                totalAligned_);
            FenceAll();
        }
    }

    __aicore__ inline void T8LoadSharedKey(uint32_t position)
    {
        if (position < pastSteps_) {
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                pastKeyGm_[
                    (kvHead_ * pastSteps_ + position) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), ValueHalf(), RoundMode::CAST_NONE, kHeadDim);
        } else {
            Cast(
                ValueF(),
                CurrentKeyHalf()[
                    (position - pastSteps_) * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
        }
        FenceAll();
    }

    __aicore__ inline void T8ComputeAllScores()
    {
        for (uint32_t position = validStart_; position < totalKv_;
             ++position) {
            T8LoadSharedKey(position);
            for (uint32_t queryStep = 0U; queryStep < kT8Rows;
                 ++queryStep) {
                Mul(
                    TmpF(),
                    T8QueryF()[queryStep * kHeadDim],
                    ValueF(),
                    kHeadDim);
                ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
                FenceAll();
                SyncEvent<HardEvent::V_S>();
                const float dot = Reduce().GetValue(0);
                const float mask = static_cast<float>(
                    maskGm_.GetValue(
                        queryStep * totalKv_ + position));
                T8ScoresF().SetValue(
                    queryStep * kT8ScoreStride + position,
                    dot * kQkScale + mask);
            }
        }
        SyncEvent<HardEvent::S_V>();
    }

    __aicore__ inline void T8SoftmaxAllRows()
    {
        for (uint32_t queryStep = 0U; queryStep < kT8Rows;
             ++queryStep) {
            const uint32_t scoreBase =
                queryStep * kT8ScoreStride;
            ReduceMax(
                Reduce(),
                T8ScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float maximum = Reduce().GetValue(0);
            Adds(
                T8ScoresF()[scoreBase],
                T8ScoresF()[scoreBase],
                -maximum,
                totalAligned_);
            Exp(
                T8ScoresF()[scoreBase],
                T8ScoresF()[scoreBase],
                totalAligned_);
            ReduceSum(
                Reduce(),
                T8ScoresF()[scoreBase],
                ScoreWork(),
                static_cast<int32_t>(totalAligned_));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseSum = 1.0f / Reduce().GetValue(0);
            Muls(
                T8ScoresF()[scoreBase],
                T8ScoresF()[scoreBase],
                inverseSum,
                totalAligned_);
            Cast(
                T8ProbabilityHalf()[scoreBase],
                T8ScoresF()[scoreBase],
                RoundMode::CAST_RINT,
                totalAligned_);
            FenceAll();
            Cast(
                T8ScoresF()[scoreBase],
                T8ProbabilityHalf()[scoreBase],
                RoundMode::CAST_NONE,
                totalAligned_);
            FenceAll();
        }
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void T8ComputeAllContexts()
    {
        for (uint32_t position = validStart_; position < totalKv_;
             ++position) {
            LoadValue(position);
            for (uint32_t queryStep = 0U; queryStep < kT8Rows;
                 ++queryStep) {
                const float probability = T8ScoresF().GetValue(
                    queryStep * kT8ScoreStride + position);
                Muls(TmpF(), ValueF(), probability, kHeadDim);
                Add(
                    T8ContextF()[queryStep * kHeadDim],
                    T8ContextF()[queryStep * kHeadDim],
                    TmpF(),
                    kHeadDim);
                FenceAll();
            }
        }
    }

    __aicore__ inline void T8GateAndStoreAllRows()
    {
        for (uint32_t queryStep = 0U; queryStep < kT8Rows;
             ++queryStep) {
            Cast(
                QuantHalf(),
                T8ContextF()[queryStep * kHeadDim],
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            Cast(
                ContextF(),
                QuantHalf(),
                RoundMode::CAST_NONE,
                kHeadDim);
            FenceAll();

            PrepareCopyIn();
            DataCopy(
                GateHalf(),
                gateGm_[
                    (queryStep * kQueryHeads + queryHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
            Exp(TmpF(), TmpF(), kHeadDim);
            Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
            Reciprocal(TmpF(), TmpF(), kHeadDim);
            Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
            Cast(
                QuantHalf(),
                ContextF(),
                RoundMode::CAST_RINT,
                kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[
                    (queryStep * kQueryHeads + queryHead_) * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void FenceAll()
    {
        PipeBarrier<PIPE_ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t eventId = static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    __aicore__ inline void PrepareCopyIn()
    {
        SyncEvent<HardEvent::V_MTE2>();
        SyncEvent<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void FinishCopyIn()
    {
        SyncEvent<HardEvent::MTE2_V>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void PrepareCopyOut()
    {
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void FinishCopyOut()
    {
        SyncEvent<HardEvent::MTE3_MTE2>();
        SyncEvent<HardEvent::MTE3_V>();
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> Local(uint32_t count, uint32_t offset)
    {
        return workBuf_.GetWithOffset<T>(count, offset);
    }

    __aicore__ inline LocalTensor<half> CurrentKeyHalf()
    {
        return Local<half>(kMaxSteps * kHeadDim, kCurrentKeyHalfOffset);
    }
    __aicore__ inline LocalTensor<float> Scores() { return Local<float>(kMaxTotalKv, kScoresOffset); }
    __aicore__ inline LocalTensor<float> ScoreWork() { return Local<float>(kMaxTotalKv, kScoreWorkOffset); }
    __aicore__ inline LocalTensor<half> ProbabilityHalf()
    {
        return Local<half>(kMaxTotalKv, kProbabilityHalfOffset);
    }
    __aicore__ inline LocalTensor<half> VectorHalf() { return Local<half>(kHeadDim, kVectorHalfOffset); }
    __aicore__ inline LocalTensor<half> WeightHalf() { return Local<half>(kHeadDim, kWeightHalfOffset); }
    __aicore__ inline LocalTensor<half> QuantHalf() { return Local<half>(kHeadDim, kQuantHalfOffset); }
    __aicore__ inline LocalTensor<half> ValueHalf() { return Local<half>(kHeadDim, kValueHalfOffset); }
    __aicore__ inline LocalTensor<half> GateHalf() { return Local<half>(kHeadDim, kGateHalfOffset); }
    __aicore__ inline LocalTensor<half> CosHalf() { return Local<half>(kRotaryDim, kCosHalfOffset); }
    __aicore__ inline LocalTensor<half> SinHalf() { return Local<half>(kRotaryDim, kSinHalfOffset); }
    __aicore__ inline LocalTensor<float> VectorF() { return Local<float>(kHeadDim, kVectorFOffset); }
    __aicore__ inline LocalTensor<float> WeightF() { return Local<float>(kHeadDim, kWeightFOffset); }
    __aicore__ inline LocalTensor<float> TmpF() { return Local<float>(kHeadDim, kTmpFOffset); }
    __aicore__ inline LocalTensor<float> AuxF() { return Local<float>(kHeadDim, kAuxFOffset); }
    __aicore__ inline LocalTensor<float> RopeF() { return Local<float>(kHeadDim, kRopeFOffset); }
    __aicore__ inline LocalTensor<float> ValueF() { return Local<float>(kHeadDim, kValueFOffset); }
    __aicore__ inline LocalTensor<float> ContextF() { return Local<float>(kHeadDim, kContextFOffset); }
    __aicore__ inline LocalTensor<float> Reduce() { return Local<float>(kReduceCount, kReduceOffset); }
    __aicore__ inline LocalTensor<float> ReduceWork() { return Local<float>(kHeadDim, kReduceWorkOffset); }
    __aicore__ inline LocalTensor<float> CosF() { return Local<float>(kRotaryDim, kCosFOffset); }
    __aicore__ inline LocalTensor<float> SinF() { return Local<float>(kRotaryDim, kSinFOffset); }
    __aicore__ inline LocalTensor<float> T8QueryF()
    {
        return Local<float>(kT8Rows * kHeadDim, kT8QueryFOffset);
    }
    __aicore__ inline LocalTensor<float> T8ContextF()
    {
        return Local<float>(kT8Rows * kHeadDim, kT8ContextFOffset);
    }
    __aicore__ inline LocalTensor<float> T8ScoresF()
    {
        return Local<float>(
            kT8Rows * kT8ScoreStride, kT8ScoresFOffset);
    }
    __aicore__ inline LocalTensor<half> T8ProbabilityHalf()
    {
        return Local<half>(
            kT8Rows * kT8ScoreStride, kT8ProbabilityHalfOffset);
    }
    __aicore__ inline LocalTensor<float> T8PairQueryF()
    {
        return Local<float>(
            kT8PairRows * kHeadDim, kT8PairQueryFOffset);
    }
    __aicore__ inline LocalTensor<float> T8PairContextF()
    {
        return Local<float>(
            kT8PairRows * kHeadDim, kT8PairContextFOffset);
    }
    __aicore__ inline LocalTensor<float> T8PairScoresF()
    {
        return Local<float>(
            kT8PairRows * kT8ScoreStride, kT8PairScoresFOffset);
    }
    __aicore__ inline LocalTensor<half> T8PairProbabilityHalf()
    {
        return Local<half>(
            kT8ScoreStride, kT8PairProbabilityHalfOffset);
    }
    __aicore__ inline LocalTensor<float> T1QueryF()
    {
        return Local<float>(
            kT1GroupedRows * kHeadDim, kT1QueryFOffset);
    }
    __aicore__ inline LocalTensor<float> T1ContextF()
    {
        return Local<float>(
            kT1GroupedRows * kHeadDim, kT1ContextFOffset);
    }
    __aicore__ inline LocalTensor<float> T1ScoresF()
    {
        return Local<float>(
            kT1GroupedRows * kT1ScoreStride, kT1ScoresFOffset);
    }
    __aicore__ inline LocalTensor<half> T1ProbabilityHalf()
    {
        return Local<half>(
            kT1ScoreStride, kT1ProbabilityHalfOffset);
    }

    __aicore__ inline LocalTensor<half> P1KeyOrValueHalf()
    {
        return Local<half>(kP1KvTile * kHeadDim, kP1KeyOrValueHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P1QueryOrContextHalf()
    {
        return Local<half>(kP1QueryTile * kHeadDim, kP1QueryOrContextHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P1ProbabilityAllHalf()
    {
        return Local<half>(kP1AllProbabilityElements, kP1ProbabilityAllHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P1ScoreHalf()
    {
        return Local<half>(kP1ScoreElements, kP1ScoreHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P1MaskHalf()
    {
        return Local<half>(kP1ScoreElements, kP1MaskHalfOffset);
    }
    __aicore__ inline LocalTensor<float> P1ScoreF()
    {
        return Local<float>(kP1ScoreElements, kP1ScoreFOffset);
    }
    __aicore__ inline LocalTensor<float> P1ProbabilityF()
    {
        return Local<float>(kP1ScoreElements, kP1ProbabilityFOffset);
    }
    __aicore__ inline LocalTensor<float> P1SumF()
    {
        return Local<float>(kP1StatsElements, kP1SumFOffset);
    }
    __aicore__ inline LocalTensor<float> P1MaxF()
    {
        return Local<float>(kP1StatsElements, kP1MaxFOffset);
    }
    __aicore__ inline LocalTensor<uint8_t> P1SharedTmp()
    {
        return Local<uint8_t>(kP1SharedTmpBytes, kP1SharedTmpOffset);
    }

    __aicore__ inline LocalTensor<half> P2KeyOrValueHalf()
    {
        return Local<half>(
            kP2KvTile * kHeadDim, kP2KeyOrValueHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P2QueryOrContextHalf()
    {
        return Local<half>(
            kP2ContextElements, kP2QueryOrContextHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P2ScoreOrProbabilityHalf()
    {
        return Local<half>(
            kP2ScoreElements, kP2ScoreOrProbabilityHalfOffset);
    }
    __aicore__ inline LocalTensor<half> P2MaskHalf()
    {
        return Local<half>(kP2ScoreElements, kP2MaskHalfOffset);
    }
    __aicore__ inline LocalTensor<float> P2ScoreF()
    {
        return Local<float>(kP2ScoreElements, kP2ScoreFOffset);
    }
    __aicore__ inline LocalTensor<float> P2ProbabilityF()
    {
        return Local<float>(kP2ScoreElements, kP2ProbabilityFOffset);
    }
    __aicore__ inline LocalTensor<float> P2Sum0F()
    {
        return Local<float>(kP2StatsElements, kP2Sum0FOffset);
    }
    __aicore__ inline LocalTensor<float> P2Max0F()
    {
        return Local<float>(kP2StatsElements, kP2Max0FOffset);
    }
    __aicore__ inline LocalTensor<float> P2Sum1F()
    {
        return Local<float>(kP2StatsElements, kP2Sum1FOffset);
    }
    __aicore__ inline LocalTensor<float> P2Max1F()
    {
        return Local<float>(kP2StatsElements, kP2Max1FOffset);
    }
    __aicore__ inline LocalTensor<float> P2Merge0F()
    {
        return Local<float>(kP2StatsElements, kP2Merge0FOffset);
    }
    __aicore__ inline LocalTensor<float> P2Merge1F()
    {
        return Local<float>(kP2StatsElements, kP2Merge1FOffset);
    }
    __aicore__ inline LocalTensor<float> P2ContextAccF()
    {
        return Local<float>(kP2ContextElements, kP2ContextAccFOffset);
    }
    __aicore__ inline LocalTensor<float> P2ContextTileF()
    {
        return Local<float>(kP2ContextElements, kP2ContextTileFOffset);
    }
    __aicore__ inline LocalTensor<uint8_t> P2SharedTmp()
    {
        return Local<uint8_t>(kP2SharedTmpBytes, kP2SharedTmpOffset);
    }

    __aicore__ inline __ubuf__ half *UbHalf(LocalTensor<half> tensor)
    {
        return reinterpret_cast<__ubuf__ half *>(tensor.GetPhyAddr());
    }

    __aicore__ inline void NormalizeAndRope(
        GlobalTensor<half> &source,
        GlobalTensor<half> &weight,
        uint32_t sourceHeads,
        uint32_t head,
        uint32_t step)
    {
        PrepareCopyIn();
        DataCopy(VectorHalf(), source[(step * sourceHeads + head) * kHeadDim], kHeadDim);
        DataCopy(WeightHalf(), weight, kHeadDim);
        DataCopy(CosHalf(), cosGm_[step * kRotaryDim], kRotaryDim);
        DataCopy(SinHalf(), sinGm_[step * kRotaryDim], kRotaryDim);
        FinishCopyIn();
        Cast(VectorF(), VectorHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(WeightF(), WeightHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(CosF(), CosHalf(), RoundMode::CAST_NONE, kRotaryDim);
        Cast(SinF(), SinHalf(), RoundMode::CAST_NONE, kRotaryDim);
        FenceAll();

        Mul(TmpF(), VectorF(), VectorF(), kHeadDim);
        ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float sum = Reduce().GetValue(0);
        Duplicate(Reduce(), sum * 0.00390625f + kNormEpsilon, kReduceCount);
        Rsqrt(Reduce(), Reduce(), kReduceCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float inverse = Reduce().GetValue(0);
        Muls(VectorF(), VectorF(), inverse, kHeadDim);
        Adds(WeightF(), WeightF(), 1.0f, kHeadDim);
        Mul(VectorF(), VectorF(), WeightF(), kHeadDim);
        FenceAll();
        // Q/K RMSNorm is an FP16 boundary before partial RoPE.
        Cast(QuantHalf(), VectorF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        Cast(VectorF(), QuantHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();

        Muls(RopeF(), VectorF(), 1.0f, kHeadDim);
        Mul(TmpF(), VectorF(), CosF(), kHalfRotary);
        Mul(AuxF(), VectorF()[kHalfRotary], SinF(), kHalfRotary);
        Sub(RopeF(), TmpF(), AuxF(), kHalfRotary);
        Mul(TmpF(), VectorF()[kHalfRotary], CosF()[kHalfRotary], kHalfRotary);
        Mul(AuxF(), VectorF(), SinF()[kHalfRotary], kHalfRotary);
        Add(RopeF()[kHalfRotary], TmpF(), AuxF(), kHalfRotary);
        FenceAll();
        Cast(QuantHalf(), RopeF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        Cast(VectorF(), QuantHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void PrecomputeCurrentKeys()
    {
        for (uint32_t step = 0; step < validSteps_; ++step) {
            NormalizeAndRope(keyGm_, kWeightGm_, kKvHeads, kvHead_, step);
            Cast(CurrentKeyHalf()[step * kHeadDim], VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
        if (validSteps_ < steps_) {
            for (uint32_t step = validSteps_; step < steps_; ++step) {
                Duplicate(
                    CurrentKeyHalf()[step * kHeadDim],
                    static_cast<half>(0.0f),
                    kHeadDim);
            }
            FenceAll();
        }
    }

    __aicore__ inline void CopyPresentCacheIfOwner()
    {
        if ((queryHead_ & 3U) != 0U) {
            return;
        }
        if (attentionMode_ == 4U) {
            CopyWindowCache();
            return;
        }
        if (attentionMode_ == 5U || attentionMode_ == 6U ||
            attentionMode_ == 7U || attentionMode_ == 8U ||
            attentionMode_ == 9U) {
            CopyCurrentCache();
            return;
        }
        if (pastSteps_ > 0U) {
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                pastKeyGm_[kvHead_ * pastSteps_ * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            // Copy past cache row by row to keep the single scratch row and
            // make the ordering ledger explicit.
            for (uint32_t position = 0; position < pastSteps_; ++position) {
                if (position > 0U) {
                    PrepareCopyIn();
                    DataCopy(
                        ValueHalf(),
                        pastKeyGm_[(kvHead_ * pastSteps_ + position) * kHeadDim],
                        kHeadDim);
                    FinishCopyIn();
                }
                PrepareCopyOut();
                DataCopy(
                    presentKeyGm_[(kvHead_ * totalKv_ + position) * kHeadDim],
                    ValueHalf(),
                    kHeadDim);
                FinishCopyOut();
                PrepareCopyIn();
                DataCopy(
                    ValueHalf(),
                    pastValueGm_[(kvHead_ * pastSteps_ + position) * kHeadDim],
                    kHeadDim);
                FinishCopyIn();
                PrepareCopyOut();
                DataCopy(
                    presentValueGm_[(kvHead_ * totalKv_ + position) * kHeadDim],
                    ValueHalf(),
                    kHeadDim);
                FinishCopyOut();
            }
        }
        for (uint32_t step = 0; step < steps_; ++step) {
            PrepareCopyOut();
            DataCopy(
                presentKeyGm_[(kvHead_ * totalKv_ + pastSteps_ + step) * kHeadDim],
                CurrentKeyHalf()[step * kHeadDim],
                kHeadDim);
            FinishCopyOut();
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                valueGm_[(step * kKvHeads + kvHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            PrepareCopyOut();
            DataCopy(
                presentValueGm_[(kvHead_ * totalKv_ + pastSteps_ + step) * kHeadDim],
                ValueHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void CopyWindowCache()
    {
        // The runtime right-aligns the valid prefix while W=255 is not full.
        // In that case the next cache must remain right-aligned after adding
        // the current row: old rows [validStart_,254] move to
        // [validStart_-1,253], and the current row is written at 254.  The
        // former unconditional [1,254]->[0,253] copy silently discarded the
        // right-alignment contract and made one fixed OMC unsafe at p128.
        // Once the window is full (validStart_==0), retain the established
        // drop-oldest behavior.
        const uint32_t outputStart = validStart_ == 0U ? 0U : validStart_ - 1U;
        if (validStart_ != 0U) {
            Duplicate(QuantHalf(), static_cast<half>(0.0f), kHeadDim);
            FenceAll();
            for (uint32_t outputPosition = 0U;
                 outputPosition < outputStart; ++outputPosition) {
                PrepareCopyOut();
                DataCopy(
                    presentKeyGm_[
                        (kvHead_ * kWindowPast + outputPosition) * kHeadDim],
                    QuantHalf(),
                    kHeadDim);
                FinishCopyOut();
                PrepareCopyOut();
                DataCopy(
                    presentValueGm_[
                        (kvHead_ * kWindowPast + outputPosition) * kHeadDim],
                    QuantHalf(),
                    kHeadDim);
                FinishCopyOut();
            }
        }
        const uint32_t sourceStart = validStart_ == 0U ? 1U : validStart_;
        for (uint32_t sourcePosition = sourceStart;
             sourcePosition < kWindowPast; ++sourcePosition) {
            const uint32_t outputPosition = sourcePosition - 1U;
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                pastKeyGm_[
                    (kvHead_ * kWindowPast + sourcePosition) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            PrepareCopyOut();
            DataCopy(
                presentKeyGm_[
                    (kvHead_ * kWindowPast + outputPosition) * kHeadDim],
                ValueHalf(),
                kHeadDim);
            FinishCopyOut();

            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                pastValueGm_[
                    (kvHead_ * kWindowPast + sourcePosition) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            PrepareCopyOut();
            DataCopy(
                presentValueGm_[
                    (kvHead_ * kWindowPast + outputPosition) * kHeadDim],
                ValueHalf(),
                kHeadDim);
            FinishCopyOut();
        }

        PrepareCopyOut();
        DataCopy(
            presentKeyGm_[
                (kvHead_ * kWindowPast + kWindowPast - 1U) * kHeadDim],
            CurrentKeyHalf(),
            kHeadDim);
        FinishCopyOut();
        PrepareCopyIn();
        DataCopy(
            ValueHalf(), valueGm_[kvHead_ * kHeadDim], kHeadDim);
        FinishCopyIn();
        PrepareCopyOut();
        DataCopy(
            presentValueGm_[
                (kvHead_ * kWindowPast + kWindowPast - 1U) * kHeadDim],
            ValueHalf(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void CopyCurrentCache()
    {
        // The resident runtime owns the W=255 rolling cache.  Return only the
        // normalized/RoPE current K and raw current V so it can replace the
        // corresponding cache rows without making the NPU copy unchanged
        // history. Mode 7 publishes a fixed physical bucket but zeroes every
        // row beyond validSteps_; the runtime appends only the valid prefix.
        const uint32_t outputKvHead =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? kvHead_ - queryHeadStart_ / 4U
                : kvHead_;
        for (uint32_t step = 0U; step < validSteps_; ++step) {
            PrepareCopyOut();
            DataCopy(
                presentKeyGm_[
                    (outputKvHead * steps_ + step) * kHeadDim],
                CurrentKeyHalf()[step * kHeadDim],
                kHeadDim);
            FinishCopyOut();
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                valueGm_[(step * kKvHeads + kvHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            PrepareCopyOut();
            DataCopy(
                presentValueGm_[
                    (outputKvHead * steps_ + step) * kHeadDim],
                ValueHalf(),
                kHeadDim);
            FinishCopyOut();
        }
        if (validSteps_ < steps_) {
            Duplicate(QuantHalf(), static_cast<half>(0.0f), kHeadDim);
            FenceAll();
            for (uint32_t step = validSteps_; step < steps_; ++step) {
                PrepareCopyOut();
                DataCopy(
                    presentKeyGm_[
                        (outputKvHead * steps_ + step) * kHeadDim],
                    QuantHalf(),
                    kHeadDim);
                FinishCopyOut();
                PrepareCopyOut();
                DataCopy(
                    presentValueGm_[
                        (outputKvHead * steps_ + step) * kHeadDim],
                    QuantHalf(),
                    kHeadDim);
                FinishCopyOut();
            }
        }
    }

    __aicore__ inline void LoadKey(uint32_t position)
    {
        if (position < pastSteps_) {
            PrepareCopyIn();
            DataCopy(
                ValueHalf(),
                pastKeyGm_[(kvHead_ * pastSteps_ + position) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), ValueHalf(), RoundMode::CAST_NONE, kHeadDim);
        } else {
            Cast(
                ValueF(),
                CurrentKeyHalf()[(position - pastSteps_) * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
        }
        FenceAll();
    }

    __aicore__ inline void LoadValue(uint32_t position)
    {
        if (position >= pastSteps_ &&
            position - pastSteps_ >= validSteps_) {
            Duplicate(ValueF(), 0.0f, kHeadDim);
            FenceAll();
            return;
        }
        PrepareCopyIn();
        if (position < pastSteps_) {
            DataCopy(
                ValueHalf(),
                pastValueGm_[(kvHead_ * pastSteps_ + position) * kHeadDim],
                kHeadDim);
        } else {
            DataCopy(
                ValueHalf(),
                valueGm_[((position - pastSteps_) * kKvHeads + kvHead_) * kHeadDim],
                kHeadDim);
        }
        FinishCopyIn();
        Cast(ValueF(), ValueHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void ZeroPaddedContextRowsForHead()
    {
        if (validSteps_ >= steps_) {
            return;
        }
        Duplicate(QuantHalf(), static_cast<half>(0.0f), kHeadDim);
        FenceAll();
        const uint32_t outputQueryHead =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? queryHead_ - queryHeadStart_
                : queryHead_;
        for (uint32_t step = validSteps_; step < steps_; ++step) {
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[
                    (step * outputQueryHeads_ + outputQueryHead) * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void AttentionRow(uint32_t queryStep)
    {
        NormalizeAndRope(queryGm_, qWeightGm_, kQueryHeads, queryHead_, queryStep);
        Duplicate(Scores(), -65504.0f, totalAligned_);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        for (uint32_t position = validStart_; position < attentionKv_;
             ++position) {
            LoadKey(position);
            Mul(TmpF(), VectorF(), ValueF(), kHeadDim);
            ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float dot = Reduce().GetValue(0);
            const float mask = static_cast<float>(maskGm_.GetValue(queryStep * totalKv_ + position));
            Scores().SetValue(position, dot * kQkScale + mask);
        }
        SyncEvent<HardEvent::S_V>();
        ReduceMax(Reduce(), Scores(), ScoreWork(), static_cast<int32_t>(totalAligned_));
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float maximum = Reduce().GetValue(0);
        Adds(Scores(), Scores(), -maximum, totalAligned_);
        Exp(Scores(), Scores(), totalAligned_);
        ReduceSum(Reduce(), Scores(), ScoreWork(), static_cast<int32_t>(totalAligned_));
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float inverseSum = 1.0f / Reduce().GetValue(0);
        Muls(Scores(), Scores(), inverseSum, totalAligned_);
        // The frozen ABI rounds probabilities to FP16 before PV.
        Cast(ProbabilityHalf(), Scores(), RoundMode::CAST_RINT, totalAligned_);
        FenceAll();
        Cast(Scores(), ProbabilityHalf(), RoundMode::CAST_NONE, totalAligned_);
        FenceAll();
        SyncEvent<HardEvent::V_S>();

        Duplicate(ContextF(), 0.0f, kHeadDim);
        for (uint32_t position = validStart_; position < attentionKv_;
             ++position) {
            const float probability = Scores().GetValue(position);
            LoadValue(position);
            Muls(TmpF(), ValueF(), probability, kHeadDim);
            Add(ContextF(), ContextF(), TmpF(), kHeadDim);
            FenceAll();
        }
        // PV context is another FP16 boundary before the sigmoid gate.
        Cast(QuantHalf(), ContextF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        Cast(ContextF(), QuantHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();

        PrepareCopyIn();
        DataCopy(GateHalf(), gateGm_[(queryStep * kQueryHeads + queryHead_) * kHeadDim], kHeadDim);
        FinishCopyIn();
        Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
        Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
        Exp(TmpF(), TmpF(), kHeadDim);
        Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
        Reciprocal(TmpF(), TmpF(), kHeadDim);
        Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
        Cast(QuantHalf(), ContextF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        const uint32_t outputQueryHead =
            (attentionMode_ == 7U || attentionMode_ == 8U ||
             attentionMode_ == 9U)
                ? queryHead_ - queryHeadStart_
                : queryHead_;
        PrepareCopyOut();
        DataCopy(
            contextOutGm_[
                (queryStep * outputQueryHeads_ + outputQueryHead) * kHeadDim],
            QuantHalf(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void ProcessP1Aligned64()
    {
        P1BuildKeyTile();
        P1CopyPresentKeyIfOwner();
        for (uint32_t tileStart = 0; tileStart < kP1KvTile;
             tileStart += kP1QueryTile) {
            P1BuildQueryTile(tileStart);
            P1CubeQk();
            P1RunSoftMax(tileStart);
        }
        P1GatherValueTileAndCopyPresentIfOwner();
        for (uint32_t tileStart = 0; tileStart < kP1KvTile;
             tileStart += kP1QueryTile) {
            P1CubePv(tileStart);
            P1GateAndStore(tileStart);
        }
        FenceAll();
    }

    __aicore__ inline void P1BuildKeyTile()
    {
        for (uint32_t step = 0; step < kP1KvTile; ++step) {
            NormalizeAndRope(keyGm_, kWeightGm_, kKvHeads, kvHead_, step);
            Cast(P1KeyOrValueHalf()[step * kHeadDim],
                 VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
    }

    __aicore__ inline void P1CopyPresentKeyIfOwner()
    {
        if ((queryHead_ & 3U) != 0U) {
            return;
        }
        for (uint32_t step = 0; step < kP1KvTile; ++step) {
            PrepareCopyOut();
            DataCopy(
                presentKeyGm_[(kvHead_ * kP1KvTile + step) * kHeadDim],
                P1KeyOrValueHalf()[step * kHeadDim],
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void P1BuildQueryTile(uint32_t tileStart)
    {
        for (uint32_t row = 0; row < kP1QueryTile; ++row) {
            const uint32_t step = tileStart + row;
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead_, step);
            Cast(P1QueryOrContextHalf()[row * kHeadDim],
                 VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
    }

    __aicore__ inline void P1StageUb(
        __cbuf__ half *destination,
        __ubuf__ half *source,
        uint32_t rows,
        uint32_t columns)
    {
        for (uint32_t columnBlock = 0;
             columnBlock < columns / kCubeBlock;
             ++columnBlock) {
            copy_ubuf_to_cbuf(
                destination + columnBlock * rows * kCubeBlock,
                source + columnBlock * kCubeBlock,
                0, static_cast<uint16_t>(rows), 1,
                static_cast<uint16_t>((columns / kCubeBlock) - 1U), 0);
        }
    }

    template <bool transpose>
    __aicore__ inline void P1LoadA(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceColumns,
        uint32_t logicalM)
    {
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceColumns / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalM / kCubeBlock), transpose);
    }

    template <bool hardwareTranspose>
    __aicore__ inline void P1LoadB(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceColumns,
        uint32_t logicalN)
    {
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceColumns / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalN / kCubeBlock), hardwareTranspose);
    }

    __aicore__ inline void P1MadFix(
        LocalTensor<half> output,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        mad(reinterpret_cast<__cc__ half *>(0),
            reinterpret_cast<__ca__ half *>(0),
            reinterpret_cast<__cb__ half *>(0),
            m, k, n, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            UbHalf(output), reinterpret_cast<__cc__ half *>(0), 0,
            n, m, n, m, 0, 0, NoQuant, 0, false, true, false);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        FenceAll();
    }

    __aicore__ inline void P1CubeQk()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kP1L1BOffset;
        FenceAll();
        P1StageUb(l1A, UbHalf(P1QueryOrContextHalf()),
                  kP1QueryTile, kHeadDim);
        P1StageUb(l1B, UbHalf(P1KeyOrValueHalf()),
                  kP1KvTile, kHeadDim);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        P1LoadA<false>(l1A, kP1QueryTile, kHeadDim, kP1QueryTile);
        P1LoadB<false>(l1B, kP1KvTile, kHeadDim, kP1KvTile);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        P1MadFix(P1ScoreHalf(), kP1QueryTile, kHeadDim, kP1KvTile);
    }

    __aicore__ inline void P1RunSoftMax(uint32_t tileStart)
    {
        PrepareCopyIn();
        DataCopy(
            P1MaskHalf(),
            maskGm_[tileStart * kP1KvTile],
            kP1ScoreElements);
        FinishCopyIn();
        Cast(P1ScoreF(), P1ScoreHalf(),
             RoundMode::CAST_NONE, kP1ScoreElements);
        Cast(P1ProbabilityF(), P1MaskHalf(),
             RoundMode::CAST_NONE, kP1ScoreElements);
        FenceAll();
        Muls(P1ScoreF(), P1ScoreF(), kQkScale, kP1ScoreElements);
        Add(P1ScoreF(), P1ScoreF(),
            P1ProbabilityF(), kP1ScoreElements);
        FenceAll();

        // The public multi-row SoftMax carrier corrupts a periodic subset of
        // rows on DAV-L311.  Reuse the P0-qualified FP32 row sequence while
        // retaining the Cube QK/PV path.  P1SumF is the reduction output and
        // P1MaxF supplies at least one 64-element work row.
        for (uint32_t row = 0; row < kP1QueryTile; ++row) {
            const uint32_t elementBase = row * kP1KvTile;
            ReduceMax(P1SumF(), P1ScoreF()[elementBase], P1MaxF(),
                      static_cast<int32_t>(kP1KvTile));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float maximum = P1SumF().GetValue(0);
            Adds(P1ProbabilityF()[elementBase],
                 P1ScoreF()[elementBase], -maximum, kP1KvTile);
            Exp(P1ProbabilityF()[elementBase],
                P1ProbabilityF()[elementBase], kP1KvTile);
            ReduceSum(P1SumF(), P1ProbabilityF()[elementBase], P1MaxF(),
                      static_cast<int32_t>(kP1KvTile));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseSum = 1.0f / P1SumF().GetValue(0);
            Muls(P1ProbabilityF()[elementBase],
                 P1ProbabilityF()[elementBase], inverseSum, kP1KvTile);
        }
        Cast(
            P1ProbabilityAllHalf()[tileStart * kP1KvTile],
            P1ProbabilityF(),
            RoundMode::CAST_RINT,
            kP1ScoreElements);
        FenceAll();
    }

    __aicore__ inline void P1GatherValueTileAndCopyPresentIfOwner()
    {
        const bool owner = (queryHead_ & 3U) == 0U;
        for (uint32_t step = 0; step < kP1KvTile; ++step) {
            PrepareCopyIn();
            DataCopy(
                P1KeyOrValueHalf()[step * kHeadDim],
                valueGm_[(step * kKvHeads + kvHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            if (owner) {
                PrepareCopyOut();
                DataCopy(
                    presentValueGm_[(kvHead_ * kP1KvTile + step) * kHeadDim],
                    P1KeyOrValueHalf()[step * kHeadDim],
                    kHeadDim);
                FinishCopyOut();
            }
        }
    }

    __aicore__ inline void P1CubePv(uint32_t tileStart)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kP1L1BOffset;
        FenceAll();
        P1StageUb(
            l1A,
            UbHalf(P1ProbabilityAllHalf()[tileStart * kP1KvTile]),
            kP1QueryTile,
            kP1KvTile);
        P1StageUb(l1B, UbHalf(P1KeyOrValueHalf()),
                  kP1KvTile, kHeadDim);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        P1LoadA<false>(l1A, kP1QueryTile, kP1KvTile, kP1QueryTile);
        P1LoadB<true>(l1B, kP1KvTile, kHeadDim, kHeadDim);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        P1MadFix(
            P1QueryOrContextHalf(), kP1QueryTile, kP1KvTile, kHeadDim);
    }

    __aicore__ inline void P1GateAndStore(uint32_t tileStart)
    {
        for (uint32_t row = 0; row < kP1QueryTile; ++row) {
            const uint32_t step = tileStart + row;
            Cast(ContextF(),
                 P1QueryOrContextHalf()[row * kHeadDim],
                 RoundMode::CAST_NONE,
                 kHeadDim);
            PrepareCopyIn();
            DataCopy(
                GateHalf(),
                gateGm_[(step * kQueryHeads + queryHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
            Exp(TmpF(), TmpF(), kHeadDim);
            Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
            Reciprocal(TmpF(), TmpF(), kHeadDim);
            Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
            Cast(QuantHalf(), ContextF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[(step * kQueryHeads + queryHead_) * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ProcessP2Aligned128()
    {
        for (uint32_t kvStart = 0; kvStart < kP2Steps;
             kvStart += kP2KvTile) {
            P2StageKeyAndValueInL1(kvStart);
            for (uint32_t queryStart = 0; queryStart < kP2Steps;
                 queryStart += kP2QueryTile) {
                P2BuildQueryTile(queryStart);
                P2CubeQk();
                P2RunSoftMax(queryStart, kvStart);
                if (kvStart == 0U) {
                    P2CubePv();
                    P2StoreFirstTileState(queryStart);
                    continue;
                }
                P2LoadFirstTileState(queryStart);
                P2MergeTileStatistics();
                P2ScaleCurrentProbability();
                P2CubePv();
                P2MergeContext();
                P1GateAndStore(queryStart);
            }
        }
        FenceAll();
    }

    __aicore__ inline void P2StageKeyAndValueInL1(uint32_t kvStart)
    {
        const bool owner = (queryHead_ & 3U) == 0U;
        for (uint32_t row = 0; row < kP2KvTile; ++row) {
            const uint32_t step = kvStart + row;
            NormalizeAndRope(
                keyGm_, kWeightGm_, kKvHeads, kvHead_, step);
            Cast(P2KeyOrValueHalf()[row * kHeadDim],
                 VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
        if (owner) {
            PrepareCopyOut();
            DataCopy(
                presentKeyGm_[(kvHead_ * kP2Steps + kvStart) * kHeadDim],
                P2KeyOrValueHalf(),
                kP2KvTile * kHeadDim);
            FinishCopyOut();
        }

        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        P1StageUb(
            l1Base + kP2L1KeyOffset,
            UbHalf(P2KeyOrValueHalf()),
            kP2KvTile,
            kHeadDim);

        // PrepareCopyIn includes the MTE3->MTE2 dependency required before the
        // shared K/V UB carrier is overwritten with compact strided V rows.
        for (uint32_t row = 0; row < kP2KvTile; ++row) {
            const uint32_t step = kvStart + row;
            PrepareCopyIn();
            DataCopy(
                P2KeyOrValueHalf()[row * kHeadDim],
                valueGm_[(step * kKvHeads + kvHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
        }
        if (owner) {
            PrepareCopyOut();
            DataCopy(
                presentValueGm_[(kvHead_ * kP2Steps + kvStart) * kHeadDim],
                P2KeyOrValueHalf(),
                kP2KvTile * kHeadDim);
            FinishCopyOut();
        }
        P1StageUb(
            l1Base + kP2L1ValueOffset,
            UbHalf(P2KeyOrValueHalf()),
            kP2KvTile,
            kHeadDim);
        FenceAll();
    }

    __aicore__ inline void P2BuildQueryTile(uint32_t queryStart)
    {
        for (uint32_t row = 0; row < kP2QueryTile; ++row) {
            const uint32_t step = queryStart + row;
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead_, step);
            Cast(P2QueryOrContextHalf()[row * kHeadDim],
                 VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
    }

    __aicore__ inline void P2CubeQk()
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1Query = l1Base + kP2L1QueryOffset;
        __cbuf__ half *l1Key = l1Base + kP2L1KeyOffset;
        FenceAll();
        P1StageUb(l1Query, UbHalf(P2QueryOrContextHalf()),
                  kP2QueryTile, kHeadDim);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        P1LoadA<false>(
            l1Query, kP2QueryTile, kHeadDim, kP2QueryTile);
        P1LoadB<false>(l1Key, kP2KvTile, kHeadDim, kP2KvTile);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        P1MadFix(P2ScoreOrProbabilityHalf(),
                 kP2QueryTile, kHeadDim, kP2KvTile);
    }

    __aicore__ inline void P2RunSoftMax(
        uint32_t queryStart,
        uint32_t kvStart)
    {
        const DataCopyParams maskCopy(
            static_cast<uint16_t>(kP2QueryTile),
            static_cast<uint16_t>(kP2KvTile * sizeof(half) / 32U),
            static_cast<uint16_t>(
                (kP2Steps - kP2KvTile) * sizeof(half) / 32U),
            0U);
        PrepareCopyIn();
        DataCopy(
            P2MaskHalf(),
            maskGm_[queryStart * kP2Steps + kvStart],
            maskCopy);
        FinishCopyIn();
        Cast(P2ScoreF(), P2ScoreOrProbabilityHalf(),
             RoundMode::CAST_NONE, kP2ScoreElements);
        Cast(P2ProbabilityF(), P2MaskHalf(),
             RoundMode::CAST_NONE, kP2ScoreElements);
        FenceAll();
        Muls(P2ScoreF(), P2ScoreF(), kQkScale, kP2ScoreElements);
        Add(P2ScoreF(), P2ScoreF(),
            P2ProbabilityF(), kP2ScoreElements);
        FenceAll();

        SoftMaxTiling tiling;
        tiling.srcM = kP2QueryTile;
        tiling.srcK = kP2KvTile;
        tiling.srcSize = kP2ScoreElements;
        tiling.outMaxM = kP2QueryTile;
        tiling.outMaxK = 8;
        tiling.outMaxSize = kP2StatsElements;
        tiling.splitM = kP2QueryTile;
        tiling.splitK = kP2KvTile;
        tiling.splitSize = kP2ScoreElements;
        tiling.reduceM = kP2QueryTile;
        tiling.reduceK = 8;
        tiling.reduceSize = kP2StatsElements;
        tiling.rangeM = 1;
        tiling.tailM = 0;
        tiling.tailSplitSize = 0;
        tiling.tailReduceSize = 0;
        const SoftMaxShapeInfo shape = {
            kP2QueryTile, kP2KvTile, kP2QueryTile, kP2KvTile};
        SoftMax(P2ProbabilityF(), P2Sum1F(), P2Max1F(), P2ScoreF(),
                P2SharedTmp(), tiling, shape);
        FenceAll();
        Cast(P2ScoreOrProbabilityHalf(), P2ProbabilityF(),
             RoundMode::CAST_RINT, kP2ScoreElements);
        FenceAll();
    }

    __aicore__ inline void P2CubePv()
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1Probability = l1Base + kP2L1QueryOffset;
        __cbuf__ half *l1Value = l1Base + kP2L1ValueOffset;
        FenceAll();
        P1StageUb(l1Probability, UbHalf(P2ScoreOrProbabilityHalf()),
                  kP2QueryTile, kP2KvTile);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        P1LoadA<false>(
            l1Probability, kP2QueryTile, kP2KvTile, kP2QueryTile);
        P1LoadB<true>(l1Value, kP2KvTile, kHeadDim, kHeadDim);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        P1MadFix(P2QueryOrContextHalf(),
                 kP2QueryTile, kP2KvTile, kHeadDim);
    }

    __aicore__ inline uint32_t P2WorkspaceHeadBase() const
    {
        return queryHead_ * kP2WorkspaceHeadElements;
    }

    __aicore__ inline void P2StoreFirstTileState(uint32_t queryStart)
    {
        Cast(P2ContextAccF(), P2QueryOrContextHalf(),
             RoundMode::CAST_NONE, kP2ContextElements);
        FenceAll();
        const uint32_t base = P2WorkspaceHeadBase();
        PrepareCopyOut();
        DataCopy(
            workspaceGm_[base + queryStart * kHeadDim],
            P2ContextAccF(),
            kP2ContextElements);
        DataCopy(
            workspaceGm_[base + kP2WorkspaceSumOffset + queryStart * 8U],
            P2Sum1F(),
            kP2StatsElements);
        DataCopy(
            workspaceGm_[base + kP2WorkspaceMaxOffset + queryStart * 8U],
            P2Max1F(),
            kP2StatsElements);
        FinishCopyOut();
    }

    __aicore__ inline void P2StoreMergedTileState(uint32_t queryStart)
    {
        // More than two K64 tiles require the just-merged context and online
        // softmax statistics to become the accumulator for the next tile.
        // P2Sum1F is the mass under the merged maximum in P2Merge0F.
        Cast(P2ContextAccF(), P2QueryOrContextHalf(),
             RoundMode::CAST_NONE, kP2ContextElements);
        FenceAll();
        const uint32_t base = P2WorkspaceHeadBase();
        PrepareCopyOut();
        DataCopy(
            workspaceGm_[base + queryStart * kHeadDim],
            P2ContextAccF(),
            kP2ContextElements);
        DataCopy(
            workspaceGm_[base + kP2WorkspaceSumOffset + queryStart * 8U],
            P2Sum1F(),
            kP2StatsElements);
        DataCopy(
            workspaceGm_[base + kP2WorkspaceMaxOffset + queryStart * 8U],
            P2Merge0F(),
            kP2StatsElements);
        FinishCopyOut();
    }

    __aicore__ inline void P2LoadFirstTileState(uint32_t queryStart)
    {
        const uint32_t base = P2WorkspaceHeadBase();
        PrepareCopyIn();
        DataCopy(
            P2ContextAccF(),
            workspaceGm_[base + queryStart * kHeadDim],
            kP2ContextElements);
        DataCopy(
            P2Sum0F(),
            workspaceGm_[base + kP2WorkspaceSumOffset + queryStart * 8U],
            kP2StatsElements);
        DataCopy(
            P2Max0F(),
            workspaceGm_[base + kP2WorkspaceMaxOffset + queryStart * 8U],
            kP2StatsElements);
        FinishCopyIn();
    }

    __aicore__ inline void P2MergeTileStatistics()
    {
        // Merge0 carries the global max. Merge1 and Max0 become old/new
        // unnormalized mass. Sum0 and Max0 finish as new/old context weights.
        Max(P2Merge0F(), P2Max0F(), P2Max1F(), kP2StatsElements);
        FenceAll();
        Sub(P2Merge1F(), P2Max0F(), P2Merge0F(), kP2StatsElements);
        Exp(P2Merge1F(), P2Merge1F(), kP2StatsElements);
        Sub(P2Max0F(), P2Max1F(), P2Merge0F(), kP2StatsElements);
        Exp(P2Max0F(), P2Max0F(), kP2StatsElements);
        FenceAll();
        Mul(P2Merge1F(), P2Merge1F(), P2Sum0F(), kP2StatsElements);
        Mul(P2Max0F(), P2Max0F(), P2Sum1F(), kP2StatsElements);
        FenceAll();
        Add(P2Sum1F(), P2Merge1F(), P2Max0F(), kP2StatsElements);
        FenceAll();
        Div(P2Sum0F(), P2Max0F(), P2Sum1F(), kP2StatsElements);
        Div(P2Max0F(), P2Merge1F(), P2Sum1F(), kP2StatsElements);
        FenceAll();
    }

    __aicore__ inline void P2ScaleCurrentProbability()
    {
        Cast(P2ScoreF(), P2ScoreOrProbabilityHalf(),
             RoundMode::CAST_NONE, kP2ScoreElements);
        FenceAll();
        const BinaryRepeatParams rowBroadcast(
            1U, 1U, 0U,
            8U, 8U, 0U);
        for (uint32_t row = 0; row < kP2QueryTile; ++row) {
            Mul(
                P2ScoreF()[row * kP2KvTile],
                P2ScoreF()[row * kP2KvTile],
                P2Sum0F()[row * 8U],
                static_cast<uint64_t>(kP2KvTile),
                static_cast<uint8_t>(1U),
                rowBroadcast);
        }
        FenceAll();
        Cast(P2ScoreOrProbabilityHalf(), P2ScoreF(),
             RoundMode::CAST_RINT, kP2ScoreElements);
        FenceAll();
    }

    __aicore__ inline void P2MergeContext()
    {
        Cast(P2ContextTileF(), P2QueryOrContextHalf(),
             RoundMode::CAST_NONE, kP2ContextElements);
        FenceAll();
        const BinaryRepeatParams rowBroadcast(
            1U, 1U, 0U,
            8U, 8U, 0U);
        for (uint32_t row = 0; row < kP2QueryTile; ++row) {
            Mul(
                P2ContextAccF()[row * kHeadDim],
                P2ContextAccF()[row * kHeadDim],
                P2Max0F()[row * 8U],
                static_cast<uint64_t>(64U),
                static_cast<uint8_t>(4U),
                rowBroadcast);
        }
        FenceAll();
        Add(P2ContextAccF(), P2ContextAccF(),
            P2ContextTileF(), kP2ContextElements);
        FenceAll();
        Cast(P2QueryOrContextHalf(), P2ContextAccF(),
             RoundMode::CAST_RINT, kP2ContextElements);
        FenceAll();
    }

    __aicore__ inline void ProcessP3VerifyGroupedByKvHead()
    {
        for (uint32_t kvHead = 0U; kvHead < kKvHeads; ++kvHead) {
            kvHead_ = kvHead;
            for (uint32_t kvStart = validStart_; kvStart < totalKv_;
                 kvStart += kP2KvTile) {
                queryHead_ = kvHead * 4U;
                P3StageKeyAndValueInL1(kvStart);
                for (uint32_t headOffset = 0U; headOffset < 4U;
                     ++headOffset) {
                    queryHead_ = kvHead * 4U + headOffset;
                    for (uint32_t queryStart = 0U; queryStart < steps_;
                         queryStart += kP2QueryTile) {
                        P3BuildQueryTile(queryStart);
                        P2CubeQk();
                        P3RunSoftMax(queryStart, kvStart);
                        if (kvStart == validStart_) {
                            P2CubePv();
                            P2StoreFirstTileState(queryStart);
                            continue;
                        }
                        P2LoadFirstTileState(queryStart);
                        P2MergeTileStatistics();
                        P2ScaleCurrentProbability();
                        P2CubePv();
                        P2MergeContext();
                        P3GateAndStore(queryStart);
                        if (kvStart + kP2KvTile < totalKv_) {
                            P2StoreMergedTileState(queryStart);
                        }
                    }
                }
            }
        }
        FenceAll();
    }

    __aicore__ inline void ProcessP3Tail()
    {
        for (uint32_t kvStart = 0; kvStart < totalKv_;
             kvStart += kP2KvTile) {
            P3StageKeyAndValueInL1(kvStart);
            for (uint32_t queryStart = 0; queryStart < steps_;
                 queryStart += kP2QueryTile) {
                P3BuildQueryTile(queryStart);
                P2CubeQk();
                P3RunSoftMax(queryStart, kvStart);
                if (totalKv_ <= kP2KvTile) {
                    P2CubePv();
                    P3GateAndStore(queryStart);
                    continue;
                }
                if (kvStart == 0U) {
                    P2CubePv();
                    P2StoreFirstTileState(queryStart);
                    continue;
                }
                P2LoadFirstTileState(queryStart);
                P2MergeTileStatistics();
                P2ScaleCurrentProbability();
                P2CubePv();
                P2MergeContext();
                P3GateAndStore(queryStart);
            }
        }
        FenceAll();
    }

    __aicore__ inline void P3StageKeyAndValueInL1(uint32_t kvStart)
    {
        const bool owner = (queryHead_ & 3U) == 0U;
        const bool deltaOutput = attentionMode_ == 6U;
        Duplicate(P2KeyOrValueHalf(), static_cast<half>(0.0f),
                  kP2KvTile * kHeadDim);
        FenceAll();
        for (uint32_t row = 0; row < kP2KvTile; ++row) {
            const uint32_t logicalKv = kvStart + row;
            if (logicalKv >= totalKv_) {
                continue;
            }
            if (logicalKv < pastSteps_) {
                PrepareCopyIn();
                DataCopy(
                    P2KeyOrValueHalf()[row * kHeadDim],
                    pastKeyGm_[(kvHead_ * pastSteps_ + logicalKv) *
                               kHeadDim],
                    kHeadDim);
                FinishCopyIn();
            } else {
                const uint32_t currentStep = logicalKv - pastSteps_;
                NormalizeAndRope(
                    keyGm_, kWeightGm_, kKvHeads, kvHead_, currentStep);
                Cast(P2KeyOrValueHalf()[row * kHeadDim],
                     VectorF(), RoundMode::CAST_RINT, kHeadDim);
                FenceAll();
            }
            if (owner && (!deltaOutput || logicalKv >= pastSteps_)) {
                const uint32_t outputKv =
                    deltaOutput ? (logicalKv - pastSteps_) : logicalKv;
                PrepareCopyOut();
                DataCopy(
                    presentKeyGm_[(kvHead_ * outputKv_ + outputKv) *
                                  kHeadDim],
                    P2KeyOrValueHalf()[row * kHeadDim],
                    kHeadDim);
                FinishCopyOut();
            }
        }

        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        P1StageUb(l1Base + kP2L1KeyOffset,
                  UbHalf(P2KeyOrValueHalf()), kP2KvTile, kHeadDim);

        // The valid V rows below overwrite the valid K carrier through MTE2,
        // whose first PrepareCopyIn preserves the qualified MTE3->MTE2
        // dependency used by P2.  K padding is already zero, so a Vector
        // clear here would be both redundant and an unsafe MTE3->V overwrite.
        for (uint32_t row = 0; row < kP2KvTile; ++row) {
            const uint32_t logicalKv = kvStart + row;
            if (logicalKv >= totalKv_) {
                continue;
            }
            PrepareCopyIn();
            if (logicalKv < pastSteps_) {
                DataCopy(
                    P2KeyOrValueHalf()[row * kHeadDim],
                    pastValueGm_[(kvHead_ * pastSteps_ + logicalKv) *
                                 kHeadDim],
                    kHeadDim);
            } else {
                const uint32_t currentStep = logicalKv - pastSteps_;
                DataCopy(
                    P2KeyOrValueHalf()[row * kHeadDim],
                    valueGm_[(currentStep * kKvHeads + kvHead_) *
                             kHeadDim],
                    kHeadDim);
            }
            FinishCopyIn();
            if (owner && (!deltaOutput || logicalKv >= pastSteps_)) {
                const uint32_t outputKv =
                    deltaOutput ? (logicalKv - pastSteps_) : logicalKv;
                PrepareCopyOut();
                DataCopy(
                    presentValueGm_[(kvHead_ * outputKv_ + outputKv) *
                                    kHeadDim],
                    P2KeyOrValueHalf()[row * kHeadDim],
                    kHeadDim);
                FinishCopyOut();
            }
        }
        P1StageUb(l1Base + kP2L1ValueOffset,
                  UbHalf(P2KeyOrValueHalf()), kP2KvTile, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void P3BuildQueryTile(uint32_t queryStart)
    {
        Duplicate(P2QueryOrContextHalf(), static_cast<half>(0.0f),
                  kP2ContextElements);
        FenceAll();
        const uint32_t validRows =
            (steps_ - queryStart) < kP2QueryTile
                ? (steps_ - queryStart)
                : kP2QueryTile;
        for (uint32_t row = 0; row < validRows; ++row) {
            const uint32_t queryStep = queryStart + row;
            NormalizeAndRope(
                queryGm_, qWeightGm_, kQueryHeads, queryHead_, queryStep);
            Cast(P2QueryOrContextHalf()[row * kHeadDim],
                 VectorF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        }
    }

    __aicore__ inline void P3RunSoftMax(
        uint32_t queryStart,
        uint32_t kvStart)
    {
        const uint32_t validRows =
            (steps_ - queryStart) < kP2QueryTile
                ? (steps_ - queryStart)
                : kP2QueryTile;
        const uint32_t validKv =
            (totalKv_ - kvStart) < kP2KvTile
                ? (totalKv_ - kvStart)
                : kP2KvTile;
        const half maskPadding = static_cast<half>(kP3MaskPaddingValue);
        Duplicate(P2MaskHalf(), maskPadding, kP2ScoreElements);
        FenceAll();
        const bool verifyT16 =
            steps_ == kP3VerifySteps &&
            (((attentionMode_ == 3U) &&
              ((pastSteps_ == kP3VerifyPast &&
                totalKv_ == kP3VerifyTotal) ||
               (pastSteps_ == kP3VerifyP65Past &&
                totalKv_ == kP3VerifyP65Total))) ||
             (attentionMode_ == 6U &&
              pastSteps_ == kWindowPast &&
              totalKv_ == kWindowPast + kP3VerifySteps));
        if (verifyT16) {
            // Copy only complete 32-byte mask blocks. T16/P65's second tile
            // has one additional FP16 value; place that scalar explicitly so
            // no row-overread can overwrite the -10000 physical padding.
            for (uint32_t row = 0; row < validRows; ++row) {
                const uint32_t alignedValues = validKv & ~15U;
                if (alignedValues > 0U) {
                    PrepareCopyIn();
                    DataCopy(
                        P2MaskHalf()[row * kP2KvTile],
                        maskGm_[
                            (queryStart + row) * totalKv_ + kvStart],
                        alignedValues);
                    FinishCopyIn();
                }
                for (uint32_t column = alignedValues;
                     column < validKv; ++column) {
                    const half maskValue = maskGm_.GetValue(
                        (queryStart + row) * totalKv_ +
                        kvStart + column);
                    P2MaskHalf().SetValue(
                        row * kP2KvTile + column, maskValue);
                }
            }
            SyncEvent<HardEvent::S_V>();
        } else {
            const DataCopyExtParams copyParams{
                static_cast<uint16_t>(validRows),
                static_cast<uint32_t>(validKv * sizeof(half)),
                static_cast<uint32_t>((totalKv_ - validKv) * sizeof(half)),
                0U,
                0U};
            const DataCopyPadExtParams<half> padParams{
                true,
                0U,
                static_cast<uint8_t>(kP2KvTile - validKv),
                maskPadding};
            PrepareCopyIn();
            DataCopyPad(
                P2MaskHalf(),
                maskGm_[queryStart * totalKv_ + kvStart],
                copyParams,
                padParams);
            FinishCopyIn();
        }

        Cast(P2ScoreF(), P2ScoreOrProbabilityHalf(),
             RoundMode::CAST_NONE, kP2ScoreElements);
        Cast(P2ProbabilityF(), P2MaskHalf(),
             RoundMode::CAST_NONE, kP2ScoreElements);
        FenceAll();
        Muls(P2ScoreF(), P2ScoreF(), kQkScale, kP2ScoreElements);
        Add(P2ScoreF(), P2ScoreF(),
            P2ProbabilityF(), kP2ScoreElements);
        FenceAll();

        if (verifyT16) {
            // DAV-L311's public multi-row SoftMax carrier corrupts rows 12-15
            // for this physical Q16/K64 profile.  Reuse the P0-qualified
            // row-wise FP32 reduction sequence.  P2 online merge consumes the
            // first scalar in each 8-float statistics row, so retain the
            // unnormalised sum and maximum there exactly as SoftMax does.
            Duplicate(P2Sum1F(), 0.0f, kP2StatsElements);
            Duplicate(P2Max1F(), 0.0f, kP2StatsElements);
            FenceAll();
            for (uint32_t row = 0; row < kP2QueryTile; ++row) {
                const uint32_t elementBase = row * kP2KvTile;
                const uint32_t statsBase = row * 8U;
                ReduceMax(
                    P2Sum1F()[statsBase],
                    P2ScoreF()[elementBase],
                    P2Merge0F(),
                    static_cast<int32_t>(kP2KvTile));
                FenceAll();
                SyncEvent<HardEvent::V_S>();
                const float maximum = P2Sum1F().GetValue(statsBase);
                Duplicate(P2Max1F()[statsBase], maximum, 8U);
                Adds(
                    P2ProbabilityF()[elementBase],
                    P2ScoreF()[elementBase],
                    -maximum,
                    kP2KvTile);
                Exp(
                    P2ProbabilityF()[elementBase],
                    P2ProbabilityF()[elementBase],
                    kP2KvTile);
                ReduceSum(
                    P2Sum1F()[statsBase],
                    P2ProbabilityF()[elementBase],
                    P2Merge0F(),
                    static_cast<int32_t>(kP2KvTile));
                FenceAll();
                SyncEvent<HardEvent::V_S>();
                const float sum = P2Sum1F().GetValue(statsBase);
                Duplicate(P2Sum1F()[statsBase], sum, 8U);
                const float inverseSum = 1.0f / sum;
                Muls(
                    P2ProbabilityF()[elementBase],
                    P2ProbabilityF()[elementBase],
                    inverseSum,
                    kP2KvTile);
            }
        } else {
            SoftMaxTiling tiling;
            tiling.srcM = kP2QueryTile;
            tiling.srcK = kP2KvTile;
            tiling.srcSize = kP2ScoreElements;
            tiling.outMaxM = kP2QueryTile;
            tiling.outMaxK = 8;
            tiling.outMaxSize = kP2StatsElements;
            tiling.splitM = kP2QueryTile;
            tiling.splitK = kP2KvTile;
            tiling.splitSize = kP2ScoreElements;
            tiling.reduceM = kP2QueryTile;
            tiling.reduceK = 8;
            tiling.reduceSize = kP2StatsElements;
            tiling.rangeM = 1;
            tiling.tailM = 0;
            tiling.tailSplitSize = 0;
            tiling.tailReduceSize = 0;
            const SoftMaxShapeInfo shape = {
                kP2QueryTile, kP2KvTile, kP2QueryTile, kP2KvTile};
            SoftMax(
                P2ProbabilityF(),
                P2Sum1F(),
                P2Max1F(),
                P2ScoreF(),
                P2SharedTmp(),
                tiling,
                shape);
            FenceAll();
        }
        Cast(P2ScoreOrProbabilityHalf(), P2ProbabilityF(),
             RoundMode::CAST_RINT, kP2ScoreElements);
        FenceAll();
    }

    __aicore__ inline void P3GateAndStore(uint32_t queryStart)
    {
        const uint32_t validRows =
            (steps_ - queryStart) < kP2QueryTile
                ? (steps_ - queryStart)
                : kP2QueryTile;
        for (uint32_t row = 0; row < validRows; ++row) {
            const uint32_t queryStep = queryStart + row;
            Cast(ContextF(),
                 P2QueryOrContextHalf()[row * kHeadDim],
                 RoundMode::CAST_NONE,
                 kHeadDim);
            PrepareCopyIn();
            DataCopy(
                GateHalf(),
                gateGm_[(queryStep * kQueryHeads + queryHead_) * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ValueF(), GateHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Muls(TmpF(), ValueF(), -1.0f, kHeadDim);
            Exp(TmpF(), TmpF(), kHeadDim);
            Adds(TmpF(), TmpF(), 1.0f, kHeadDim);
            Reciprocal(TmpF(), TmpF(), kHeadDim);
            Mul(ContextF(), ContextF(), TmpF(), kHeadDim);
            Cast(QuantHalf(), ContextF(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                contextOutGm_[
                    (queryStep * kQueryHeads + queryHead_) * kHeadDim],
                QuantHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> keyGm_;
    GlobalTensor<half> valueGm_;
    GlobalTensor<half> gateGm_;
    GlobalTensor<half> qWeightGm_;
    GlobalTensor<half> kWeightGm_;
    GlobalTensor<half> cosGm_;
    GlobalTensor<half> sinGm_;
    GlobalTensor<half> maskGm_;
    GlobalTensor<half> pastKeyGm_;
    GlobalTensor<half> pastValueGm_;
    GlobalTensor<half> contextOutGm_;
    GlobalTensor<half> presentKeyGm_;
    GlobalTensor<half> presentValueGm_;
    GlobalTensor<float> workspaceGm_;
    uint32_t steps_;
    uint32_t validSteps_;
    uint32_t pastSteps_;
    uint32_t totalKv_;
    uint32_t attentionKv_;
    uint32_t outputKv_;
    uint32_t totalAligned_;
    uint32_t attentionMode_;
    uint32_t validStart_;
    uint32_t queryHeadStart_;
    uint32_t queryHeadCount_;
    uint32_t outputQueryHeads_;
    uint32_t outputKvHeads_;
    uint32_t queryHead_;
    uint32_t kvHead_;
    uint32_t queryStepBase_;
};

extern "C" __global__ __aicore__ void qwen35_full_attention_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR gate,
    GM_ADDR qNormWeight,
    GM_ADDR kNormWeight,
    GM_ADDR cos,
    GM_ADDR sin,
    GM_ADDR attentionMask,
    GM_ADDR pastKey,
    GM_ADDR pastValue,
    GM_ADDR gatedContext,
    GM_ADDR presentKey,
    GM_ADDR presentValue,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35FullAttentionCore op;
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        presentKey,
        presentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        tilingData.steps);
    op.Process();
}

extern "C" __global__ __aicore__ void qwen35_full_attention_window_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR gate,
    GM_ADDR qNormWeight,
    GM_ADDR kNormWeight,
    GM_ADDR cos,
    GM_ADDR sin,
    GM_ADDR attentionMask,
    GM_ADDR pastKey,
    GM_ADDR pastValue,
    GM_ADDR gatedContext,
    GM_ADDR presentKey,
    GM_ADDR presentValue,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // Absolute position is carried by the runtime-generated cos/sin inputs.
    // The kernel never resets RoPE at the window boundary.
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35FullAttentionCore op;
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        presentKey,
        presentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        tilingData.steps);
    op.Process();
}

extern "C" __global__ __aicore__ void qwen35_full_attention_window_delta_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR gate,
    GM_ADDR qNormWeight,
    GM_ADDR kNormWeight,
    GM_ADDR cos,
    GM_ADDR sin,
    GM_ADDR attentionMask,
    GM_ADDR pastKey,
    GM_ADDR pastValue,
    GM_ADDR gatedContext,
    GM_ADDR currentKey,
    GM_ADDR currentValue,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // The runtime updates its resident ring/window cache with currentKey and
    // currentValue; no historical row is copied to public output here.
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35FullAttentionCore op;
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        currentKey,
        currentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        tilingData.steps);
    op.Process();
}

extern "C" __global__ __aicore__ void qwen35_full_attention_window_delta_t16_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR gate,
    GM_ADDR qNormWeight,
    GM_ADDR kNormWeight,
    GM_ADDR cos,
    GM_ADDR sin,
    GM_ADDR attentionMask,
    GM_ADDR pastKey,
    GM_ADDR pastValue,
    GM_ADDR gatedContext,
    GM_ADDR currentKey,
    GM_ADDR currentValue,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // T16 verifier variant: the runtime rolls a 255-row resident cache and
    // consumes only the 16 current K/V rows returned by this invocation.
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35FullAttentionCore op;
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        currentKey,
        currentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        tilingData.steps);
    op.Process();
}

extern "C" __global__ __aicore__ void
qwen35_full_attention_window_delta_padded_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR gate,
    GM_ADDR qNormWeight,
    GM_ADDR kNormWeight,
    GM_ADDR cos,
    GM_ADDR sin,
    GM_ADDR attentionMask,
    GM_ADDR pastKey,
    GM_ADDR pastValue,
    GM_ADDR validStepsCarrier,
    GM_ADDR gatedContext,
    GM_ADDR currentKey,
    GM_ADDR currentValue,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    GlobalTensor<uint16_t> validStepsGm;
    validStepsGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint16_t *>(validStepsCarrier), 16U);
    const uint32_t rawBits =
        static_cast<uint32_t>(validStepsGm.GetValue(0));
    const uint32_t exponent = (rawBits >> 10U) & 0x1fU;
    // Keep all-zero as the one valid empty-chunk encoding used by a fully
    // padded internal T32 tail.  Every malformed carrier is represented by
    // steps+1 so it remains distinguishable from that valid zero.
    uint32_t validSteps = tilingData.steps + 1U;
    if (rawBits == 0U) {
        validSteps = 0U;
    } else if ((rawBits & 0x8000U) == 0U &&
        exponent >= 15U &&
        exponent <= 22U) {
        const uint32_t significand = 1024U + (rawBits & 0x03ffU);
        const uint32_t shift = 25U - exponent;
        const uint32_t fractionalMask = (1U << shift) - 1U;
        if ((significand & fractionalMask) == 0U) {
            validSteps = significand >> shift;
        }
    }
    for (uint32_t lane = 1U; lane < 16U; ++lane) {
        if (static_cast<uint32_t>(validStepsGm.GetValue(lane)) != rawBits) {
            validSteps = tilingData.steps + 1U;
        }
    }

    KernelQwen35FullAttentionCore op;
#if defined(QWEN35_PADDED_HEAD_GROUP_TILING)
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        currentKey,
        currentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        validSteps,
        tilingData.queryHeadStart,
        tilingData.queryHeadCount);
#else
    // Every registered OpType compiles this shared header. Only the padded
    // translation unit owns the extended tiling ABI; sibling kernels retain
    // their original tiling structs and compile this unused entry with the
    // full-head defaults.
    op.Init(
        query,
        key,
        value,
        gate,
        qNormWeight,
        kNormWeight,
        cos,
        sin,
        attentionMask,
        pastKey,
        pastValue,
        gatedContext,
        currentKey,
        currentValue,
        workspace,
        tilingData.steps,
        tilingData.pastSteps,
        tilingData.totalKv,
        tilingData.attentionMode,
        validSteps);
#endif
    op.Process();
}

#endif  // QWEN35_FULL_ATTENTION_CORE_IMPL_H
