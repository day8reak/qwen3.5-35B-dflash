#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kConvDim = 8192;
constexpr uint32_t kConvWidth = 4;
constexpr uint32_t kHeads = 32;
constexpr uint32_t kKeyHeads = 16;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kKeyDim = kKeyHeads * kHeadDim;
constexpr uint32_t kStatePerHead = kHeadDim * kHeadDim;
constexpr uint32_t kSmallCount = 32;
constexpr uint32_t kReduceCount = 64;
constexpr uint32_t kCubeBlock = 16;
constexpr uint32_t kOuterPackCount = kHeadDim * kCubeBlock;
constexpr uint32_t kUpdateTileCount = 2048;
constexpr uint32_t kMaxSteps = 32;
constexpr uint32_t kLowRankSteps = 16;
constexpr uint32_t kLowRankBatchRows = 2U * kLowRankSteps;
constexpr uint32_t kLowRankBatchCount =
    kLowRankBatchRows * kHeadDim;
constexpr uint32_t kLowRankHistoryCount =
    kLowRankSteps * kHeadDim;
constexpr uint32_t kLowRankGramWidth = 64;
constexpr uint32_t kLowRankGramCount =
    kLowRankBatchRows * kLowRankGramWidth;
constexpr uint32_t kLowRankSavedKOffset = kLowRankBatchCount;
constexpr uint32_t kLowRankSavedGramOffset =
    kLowRankSavedKOffset + kLowRankHistoryCount;
constexpr uint32_t kLowRankSavedStaticCount =
    kLowRankSavedGramOffset + kLowRankGramCount;
constexpr uint32_t kLowRankL1BackupHalfOffset = 32768;  // 64 KiB
constexpr uint32_t kLockedL1Bytes = 512U * 1024U;
constexpr float kNormEpsilon = 1.0e-6f;
constexpr float kGateScaledCoreEpsilon = 1.048576f;
constexpr float kReciprocalHeadDim = 0.0078125f;
constexpr float kQueryScale = 0.08838834764831845f;  // 1/sqrt(128)
// DAV-L311 Cube/FIX flushes FP16 subnormal results.  Production decode may
// explicitly request an exact 2^10 carrier to the paired H128 RMSNorm.  That
// operator scales epsilon by 2^20, preserving the mathematical normalized
// result while keeping the physical FP16 carrier in the normal range.  The
// default standalone and T=2..32 chunk contracts remain unscaled.
constexpr float kDecodeOutputRecoveryScale = 1024.0f;

// UB layout. Every byte offset is 32-byte aligned. The 116 KiB allocation is
// below Kirin9030 AiCore's reported 120 KiB usable UB.
constexpr uint32_t kStateOffset = 0;
constexpr uint32_t kStateBytes = kStatePerHead * sizeof(float);       // 65536
constexpr uint32_t kQOffset = kStateOffset + kStateBytes;             // 65536
constexpr uint32_t kKOffset = kQOffset + 512;
constexpr uint32_t kVOffset = kKOffset + 512;
constexpr uint32_t kKvOffset = kVOffset + 512;
constexpr uint32_t kDeltaOffset = kKvOffset + 512;
constexpr uint32_t kOutOffset = kDeltaOffset + 512;
constexpr uint32_t kTmpOffset = kOutOffset + 512;
constexpr uint32_t kAccumOffset = kTmpOffset + 512;
constexpr uint32_t kSrcFOffset = kAccumOffset + 512;
constexpr uint32_t kWeightFOffset = kSrcFOffset + 512;
constexpr uint32_t kReduceOffset = kWeightFOffset + 512;
constexpr uint32_t kReduceWorkOffset = kReduceOffset + 256;
constexpr uint32_t kAOffset = kReduceWorkOffset + 512;
constexpr uint32_t kBOffset = kAOffset + 128;
constexpr uint32_t kDtOffset = kBOffset + 128;
constexpr uint32_t kALogOffset = kDtOffset + 128;
constexpr uint32_t kDecayOffset = kALogOffset + 128;
constexpr uint32_t kBetaOffset = kDecayOffset + 128;
constexpr uint32_t kSmallTmpOffset = kBetaOffset + 128;
constexpr uint32_t kBfSrcOffset = kSmallTmpOffset + 128;
constexpr uint32_t kBfWeightOffset = kBfSrcOffset + 256;
constexpr uint32_t kBfQuantOffset = kBfWeightOffset + 256;
constexpr uint32_t kABfOffset = kBfQuantOffset + 256;
constexpr uint32_t kBBfOffset = kABfOffset + 64;
constexpr uint32_t kDtBfOffset = kBBfOffset + 64;
constexpr uint32_t kSmallBfOffset = kDtBfOffset + 64;
// Cube recurrent scratch begins after the scalar/conv working set.  Its
// lifetime is confined to RecurrentStepCube, so the existing half vectors
// are safely reused for Q/K/KV/delta.  The full allocation remains below the
// 122,880-byte usable UB reported by Kirin9030.
constexpr uint32_t kLargeHalfOffset = 73728;
constexpr uint32_t kOuterPackOffset = kLargeHalfOffset + kStatePerHead * sizeof(half);
constexpr uint32_t kUpdateTileOffset = kOuterPackOffset + kOuterPackCount * sizeof(half);
constexpr uint32_t kUbBytes = kUpdateTileOffset + kUpdateTileCount * sizeof(float);
constexpr uint32_t kL1BOffset = 4096;  // half elements; 8 KiB aligned.

// Modes 3-7 prepare all token-local values first, then keep recurrent
// state resident in UB across the complete token sequence.  The workspace is
// divided into 16 independent key-head slots.  Every step stores Q/K/V0/V1 as
// FP16 plus the complete FP32 decay/beta vectors; retaining the public FP16
// boundaries and FP32 scalars makes the recurrence bit-for-bit schedule
// equivalent in mode 3 while eliminating intermediate state GM write/read
// pairs. Mode 5 is an accuracy-gated FP16 resident-state experiment. Mode 6
// adds the paired K/Q projection plus rank-one output correction to mode 5.
// Mode 7 is retained as a rejected N=256 experiment; Kirin9030's 32 KiB L0B
// cannot hold its paired state matrix. Mode 8 uses a T16 low-rank recurrence:
// all K/Q projections against the entry state are batched once, token-local
// rank-one corrections remain as short FP16 histories, and one final
// K^T@delta materialization commits the state at the block boundary. Mode 9
// shares the immutable K/Q basis and Gram matrix across paired value heads.
// Mode 10 keeps the same mode-9 arithmetic but accepts/emits each head's
// recurrent state as FP16 values in the first half of its same-sized carrier,
// avoiding redundant FP32<->FP16 state conversion between T16 blocks. Mode 11
// keeps mode 10's recurrence and consumes precomputed FP16 decay/beta tensors
// from the a/b ports; the paired N32 projection computes those scalars once
// per layer instead of redundantly in all 16 key-head blocks. Mode 12 keeps
// mode 11 arithmetic and stores the shared 16 KiB low-rank basis in an
// otherwise-unused L1 range instead of round-tripping it through GM. Mode
// 13 keeps mode 11 arithmetic and loads only the aligned 16-head FP16
// decay/beta half containing the two heads owned by each key-head block,
// eliminating the redundant FP32 scalar workspace round-trip. Mode 14 keeps
// mode 13 arithmetic but gathers both T16 value histories and the aligned
// decay/beta rows into the unused upper half of the packed-state UB region
// once, then scatters each head's complete T16 output with one MTE3 transfer.
// It changes only the GM/UB movement schedule, not the recurrence order or any
// FP16 rounding boundary. Mode 15 retains mode 11's prepared scalar and packed
// state contracts, but evaluates the two value heads owned by a key head as
// one 256-element low-rank recurrence. Entry projections and entry states are
// parked in L1 while the shared Gram matrix and paired delta history remain in
// UB. This reduces short Vector and MTE issue count without changing weights,
// formulas, public FP16 boundaries, or the packed-state ABI. Mode 16 retains
// mode 15's recurrence and additionally evaluates the four causal-convolution
// SiLU activations as one 512-element Vector batch. Q/K casts and stores and
// the paired V store are also coalesced, while every per-element arithmetic
// order and public FP16 rounding point remain unchanged. Mode 17 keeps mode
// 16 arithmetic and lets one logical block iterate all 16 disjoint key heads;
// this tests removal of logical-block setup on Kirin9030's single physical
// mixed core without changing tensor ownership or the packed-state ABI. Mode
// 18 returns to mode 16's 16-block ownership and gathers/scatters all four
// three-row causal-convolution shifts with two strided UB copies, replacing
// twelve short Vector copies without changing the shifted FP16 values. Mode
// 19 keeps mode 16 arithmetic and block ownership, but coalesces current Q/K
// and paired V GM loads and the four-tap convolution-state entry/exit copies.
// Mode 22 returns to exact mode-16 arithmetic and stages the complete T16
// Q/K basis, paired values and prepared decay/beta carriers in otherwise-free
// L1. This removes the phase-1 -> phase-2 GM round-trip without changing any
// FP16 boundary, recurrent operation order or public tensor ABI.
// Mode 25 is an explicitly accuracy-gated T16 verifier experiment. It keeps
// the entry-state projection and current-token correction, ignores earlier
// token deltas inside the block, and commits only the last token's rank-one
// update. The packed-state ABI is unchanged.
// Mode 26 is restricted to T1 decode. It preserves mode-1 recurrence
// arithmetic while loading and storing the recurrent state as FP16 values in
// the first half of the unchanged, FP32-sized public carrier. The one-time
// FP32-to-FP16 pack at the p127 boundary is owned by the resident runner.
constexpr uint32_t kPreparedVectors = 4;
constexpr uint32_t kPreparedHalfPerStep = kPreparedVectors * kHeadDim;
constexpr uint32_t kPreparedFloatPerStep =
    (kPreparedHalfPerStep * sizeof(half) +
     2U * kHeads * sizeof(float)) / sizeof(float);
constexpr uint32_t kPreparedHalfStride =
    kPreparedFloatPerStep * sizeof(float) / sizeof(half);
constexpr uint32_t kPreparedDecayFloatOffset =
    kPreparedHalfPerStep * sizeof(half) / sizeof(float);
constexpr uint32_t kPreparedBetaFloatOffset =
    kPreparedDecayFloatOffset + kHeads;
constexpr uint32_t kPreparedHalfPerBlock = kMaxSteps * kPreparedHalfStride;
constexpr uint32_t kPreparedFloatPerBlock = kMaxSteps * kPreparedFloatPerStep;
constexpr uint32_t kResidentWorkspaceBytes =
    kKeyHeads * kPreparedHalfPerBlock * sizeof(half);
constexpr uint32_t kConvGroupCount = 4;
constexpr uint32_t kConvTileCount = kConvWidth * kHeadDim;
constexpr uint32_t kConvBatchCount = kConvGroupCount * kConvTileCount;
// ConvGroup executes before recurrent state is loaded for the current head.
// Reuse the otherwise-dead state region to batch all four taps and collapse
// four MTE event ledgers into one without changing arithmetic order.
constexpr uint32_t kConvSourceHalfOffset = kStateOffset;
constexpr uint32_t kConvWeightHalfOffset =
    kConvSourceHalfOffset + kConvBatchCount * sizeof(half);
constexpr uint32_t kConvSourceFloatOffset =
    kConvWeightHalfOffset + kConvBatchCount * sizeof(half);
constexpr uint32_t kConvWeightFloatOffset =
    kConvSourceFloatOffset + kConvBatchCount * sizeof(float);
constexpr uint32_t kMode14StageOffset =
    kStatePerHead * sizeof(half);
constexpr uint32_t kMode14ValueCount =
    kLowRankSteps * kHeadDim;
constexpr uint32_t kMode14ScalarRowCount = kCubeBlock;
constexpr uint32_t kMode14ScalarCount =
    kLowRankSteps * kMode14ScalarRowCount;
constexpr uint32_t kMode14Value0Offset = 0;
constexpr uint32_t kMode14Value1Offset =
    kMode14Value0Offset + kMode14ValueCount;
constexpr uint32_t kMode14DecayOffset =
    kMode14Value1Offset + kMode14ValueCount;
constexpr uint32_t kMode14BetaOffset =
    kMode14DecayOffset + kMode14ScalarCount;
constexpr uint32_t kMode14OutputOffset =
    kMode14BetaOffset + kMode14ScalarCount;
constexpr uint32_t kMode14StageCount =
    kMode14OutputOffset + kMode14ValueCount;
// The exact fused GDN+H128 gate candidate is restricted to packed-state
// mode 11. Its recurrent state occupies only the lower 32 KiB of the
// ABI-sized 64 KiB state region, so the upper half can retain one immutable
// H128 norm weight plus one head's T16 gate input/output staging.
constexpr uint32_t kFusedGateWeightOffset =
    kStatePerHead * sizeof(half);
constexpr uint32_t kFusedGateWeightCount = kHeadDim;
constexpr uint32_t kFusedGateInputOffset =
    kFusedGateWeightOffset +
    kFusedGateWeightCount * sizeof(half);
constexpr uint32_t kFusedGateHeadCount =
    kLowRankSteps * kHeadDim;
constexpr uint32_t kFusedGateOutputOffset =
    kFusedGateInputOffset +
    kFusedGateHeadCount * sizeof(half);
constexpr uint32_t kFusedGateFloatAOffset =
    kFusedGateOutputOffset +
    kFusedGateHeadCount * sizeof(half);
constexpr uint32_t kFusedGateFloatBOffset =
    kFusedGateFloatAOffset +
    kFusedGateHeadCount * sizeof(float);
constexpr uint32_t kMode15PairCount = 2U * kHeadDim;
constexpr uint32_t kMode15DeltaPairCount =
    kLowRankSteps * kMode15PairCount;
constexpr uint32_t kMode20DeltaHeadCount =
    kLowRankSteps * kHeadDim;
constexpr uint32_t kMode15GramHalfOffset =
    2U * kLowRankBatchCount +
    kLowRankHistoryCount +
    kMode15DeltaPairCount;
constexpr uint32_t kMode15L1State0HalfOffset = 32768U;
constexpr uint32_t kMode15L1State1HalfOffset =
    kMode15L1State0HalfOffset + kStatePerHead;
constexpr uint32_t kMode15L1Base0HalfOffset =
    kMode15L1State1HalfOffset + kStatePerHead;
constexpr uint32_t kMode15L1Base1HalfOffset =
    kMode15L1Base0HalfOffset + kLowRankBatchCount;
constexpr uint32_t kMode15L1KHistoryHalfOffset =
    kMode15L1Base1HalfOffset + kLowRankBatchCount;
constexpr uint32_t kMode15L1DeltaPairHalfOffset =
    kMode15L1KHistoryHalfOffset + kLowRankHistoryCount;
constexpr uint32_t kMode15L1EndHalfOffset =
    kMode15L1DeltaPairHalfOffset + kMode15DeltaPairCount;
constexpr uint32_t kMode22L1BasisHalfOffset =
    kMode15L1EndHalfOffset;
constexpr uint32_t kMode22L1BasisCount =
    kLowRankBatchCount;
constexpr uint32_t kMode22L1ValueHalfOffset =
    kMode22L1BasisHalfOffset + kMode22L1BasisCount;
constexpr uint32_t kMode22L1ValueCount =
    kLowRankSteps * kMode15PairCount;
constexpr uint32_t kMode22L1ScalarHalfOffset =
    kMode22L1ValueHalfOffset + kMode22L1ValueCount;
constexpr uint32_t kMode22L1ScalarCount =
    2U * kLowRankSteps * kHeads;
constexpr uint32_t kMode22L1EndHalfOffset =
    kMode22L1ScalarHalfOffset + kMode22L1ScalarCount;

static_assert(kSmallBfOffset + 64 <= kLargeHalfOffset,
    "Qwen35GdnDecode scalar/conv scratch overlaps Cube matrix scratch");
static_assert(kUbBytes == 118784, "Qwen35GdnDecode Cube UB layout changed unexpectedly");
static_assert(kUbBytes <= 122880, "Qwen35GdnDecode exceeds Kirin9030 usable UB");
static_assert(kStatePerHead * sizeof(half) <= 32768, "Qwen35GdnDecode L0B overflow");
static_assert(kStatePerHead * sizeof(float) <= 65536, "Qwen35GdnDecode L0C overflow");
static_assert((kStateOffset % 32) == 0 && (kSmallBfOffset % 32) == 0, "UB offsets must be aligned");
static_assert(kPreparedHalfStride == 640, "Qwen35GdnDecode prepared-step layout changed");
static_assert(kResidentWorkspaceBytes == 655360,
    "Qwen35GdnDecode resident workspace contract changed");
static_assert(
    2U * kLowRankBatchCount + 2U * kLowRankHistoryCount +
        kLowRankGramCount <=
        kStatePerHead,
    "Qwen35GdnDecode T16 low-rank scratch exceeds the large half region");
static_assert(
    kLowRankSteps * kPreparedHalfStride + kLowRankSavedStaticCount <=
        kPreparedHalfPerBlock,
    "Qwen35GdnDecode T16 low-rank save exceeds the unused workspace tail");
static_assert(
    (kLowRankL1BackupHalfOffset + kLowRankSavedStaticCount) *
        sizeof(half) <= kLockedL1Bytes,
    "Qwen35GdnDecode T16 low-rank L1 backup exceeds locked Kirin9030 L1");
static_assert(kConvWeightFloatOffset + kConvBatchCount * sizeof(float) <=
    kStateBytes, "Qwen35GdnDecode batched conv scratch exceeds state alias");
static_assert(
    kMode14StageOffset +
        kMode14StageCount * sizeof(half) <= kQOffset,
    "Qwen35GdnDecode mode14 staging exceeds packed-state UB spare");
static_assert(
    kFusedGateFloatBOffset +
        kFusedGateHeadCount * sizeof(float) <= kQOffset,
    "Qwen35GdnDecode fused gate staging exceeds packed-state UB spare");
static_assert(
    kMode15GramHalfOffset + kLowRankGramCount <=
        kStatePerHead,
    "Qwen35GdnDecode mode15 paired low-rank scratch exceeds UB");
static_assert(
    kMode15L1EndHalfOffset * sizeof(half) <= kLockedL1Bytes,
    "Qwen35GdnDecode mode15 state/base backup exceeds L1");
static_assert(
    kMode22L1EndHalfOffset * sizeof(half) <= kLockedL1Bytes,
    "Qwen35GdnDecode mode22 prepared carriers exceed L1");
static_assert(
    2U * kMode20DeltaHeadCount <= 2U * kUpdateTileCount,
    "Qwen35GdnDecode mode20 head-major delta history exceeds UB");
}  // namespace

class KernelQwen35GdnDecode {
public:
    __aicore__ inline KernelQwen35GdnDecode() {}

    __aicore__ inline void Init(
        GM_ADDR mixedQkv,
        GM_ADDR a,
        GM_ADDR b,
        GM_ADDR convStateIn,
        GM_ADDR convWeight,
        GM_ADDR aLog,
        GM_ADDR dtBias,
        GM_ADDR recurrentStateIn,
        GM_ADDR coreAttnOut,
        GM_ADDR convStateOut,
        GM_ADDR recurrentStateOut,
        GM_ADDR workspace,
        uint32_t steps,
        uint32_t recurrentMode,
        uint32_t coreScaleLog2)
    {
        steps_ = steps;
        physicalSteps_ = steps;
        validSteps_ = steps;
        recurrentMode_ = recurrentMode;
        scaledCoreOutput_ = coreScaleLog2 == 10U;
        mixedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(mixedQkv), steps_ * kConvDim);
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), steps_ * kHeads);
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b), steps_ * kHeads);
        convInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(convStateIn), kConvWidth * kConvDim);
        convWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(convWeight), kConvWidth * kConvDim);
        aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog), kHeads);
        dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dtBias), kHeads);
        recurrentInGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(recurrentStateIn), kHeads * kStatePerHead);
        recurrentPackedInGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(recurrentStateIn),
            2U * kHeads * kStatePerHead);
        coreOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(coreAttnOut), steps_ * kHeads * kHeadDim);
        convOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(convStateOut), kConvWidth * kConvDim);
        recurrentOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(recurrentStateOut), kHeads * kStatePerHead);
        recurrentPackedOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(recurrentStateOut),
            2U * kHeads * kStatePerHead);
        fusedGate_ = false;
        if (recurrentMode_ >= 3U && recurrentMode_ <= 26U) {
            workspaceHalfGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half *>(workspace),
                kResidentWorkspaceBytes / sizeof(half));
            workspaceFloatGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ float *>(workspace),
                kResidentWorkspaceBytes / sizeof(float));
        }
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    // Padded decode keeps all public tensors at the physical T16 tile while
    // the host supplies the logical prefix length separately.  All existing
    // recurrence helpers use steps_ for their token loops and row strides,
    // which are channel-contiguous; setting it to the valid prefix therefore
    // preserves the exact T1..T16 schedule while the buffers remain sized for
    // the physical tile.  The tail is explicitly zeroed before returning.
    __aicore__ inline void InitPadded(
        GM_ADDR mixedQkv,
        GM_ADDR a,
        GM_ADDR b,
        GM_ADDR convStateIn,
        GM_ADDR convWeight,
        GM_ADDR aLog,
        GM_ADDR dtBias,
        GM_ADDR recurrentStateIn,
        GM_ADDR coreAttnOut,
        GM_ADDR convStateOut,
        GM_ADDR recurrentStateOut,
        GM_ADDR workspace,
        uint32_t physicalSteps,
        uint32_t validSteps,
        uint32_t recurrentMode,
        uint32_t coreScaleLog2)
    {
        Init(
            mixedQkv,
            a,
            b,
            convStateIn,
            convWeight,
            aLog,
            dtBias,
            recurrentStateIn,
            coreAttnOut,
            convStateOut,
            recurrentStateOut,
            workspace,
            physicalSteps,
            recurrentMode,
            coreScaleLog2);
        validSteps_ = validSteps;
        steps_ = validSteps;
    }

    __aicore__ inline void InitGated(
        GM_ADDR mixedQkv,
        GM_ADDR a,
        GM_ADDR b,
        GM_ADDR convStateIn,
        GM_ADDR convWeight,
        GM_ADDR aLog,
        GM_ADDR dtBias,
        GM_ADDR recurrentStateIn,
        GM_ADDR gateZ,
        GM_ADDR normWeight,
        GM_ADDR gatedOutput,
        GM_ADDR convStateOut,
        GM_ADDR recurrentStateOut,
        GM_ADDR workspace,
        uint32_t steps,
        uint32_t recurrentMode,
        uint32_t coreScaleLog2)
    {
        Init(
            mixedQkv,
            a,
            b,
            convStateIn,
            convWeight,
            aLog,
            dtBias,
            recurrentStateIn,
            gatedOutput,
            convStateOut,
            recurrentStateOut,
            workspace,
            steps,
            recurrentMode,
            coreScaleLog2);
        fusedGate_ = true;
        gateZGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gateZ),
            steps_ * kHeads * kHeadDim);
        normWeightGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(normWeight),
            kHeadDim);
        gatedOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gatedOutput),
            steps_ * kHeads * kHeadDim);
    }

    __aicore__ inline void Process()
    {
        const uint32_t keyHead = AscendC::GetBlockIdx();
        if (validSteps_ == 0U || validSteps_ > physicalSteps_) {
            return;
        }
        if (recurrentMode_ == 17U) {
            for (uint32_t residentHead = 0U;
                 residentHead < kKeyHeads; ++residentHead) {
                ProcessResident(residentHead);
                ZeroPaddedRows(residentHead);
            }
            FenceAll();
            return;
        }
        if ((recurrentMode_ >= 3U && recurrentMode_ <= 16U) ||
            recurrentMode_ == 18U || recurrentMode_ == 19U ||
            recurrentMode_ == 20U || recurrentMode_ == 21U ||
            recurrentMode_ == 22U || recurrentMode_ == 25U ||
            recurrentMode_ == 26U) {
            ProcessResident(keyHead);
            ZeroPaddedRows(keyHead);
            FenceAll();
            return;
        }
        for (uint32_t step = 0; step < steps_; ++step) {
            if (recurrentMode_ >= 11U) {
                LoadPreparedScalars(step);
            } else {
                PrepareScalars(step);
            }
            ConvGroup(step, keyHead * kHeadDim, Q());
            ConvGroup(step, kKeyDim + keyHead * kHeadDim, K());
            Normalize(Q(), kQueryScale);
            Normalize(K(), 1.0f);
            for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                ConvGroup(step, 2U * kKeyDim + head * kHeadDim, V());
                const bool vectorRecurrent = recurrentMode_ == 0U ||
                    (recurrentMode_ == 2U && head == 12U);
                if (vectorRecurrent) {
                    RecurrentStepVector(step, head);
                } else {
                    RecurrentStepCube(step, head);
                }
            }
        }
        ZeroPaddedRows(keyHead);
        FenceAll();
    }

private:
    __aicore__ inline void ZeroPaddedRows(uint32_t keyHead)
    {
        if (validSteps_ >= physicalSteps_) {
            return;
        }
        Duplicate(BfQuant(), static_cast<half>(0.0f), kHeadDim);
        FenceAll();
        for (uint32_t step = validSteps_; step < physicalSteps_; ++step) {
            for (uint32_t valueIndex = 0U; valueIndex < 2U; ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                PrepareCopyOut();
                if (fusedGate_) {
                    DataCopy(
                        gatedOutGm_[(step * kHeads + head) * kHeadDim],
                        BfQuant(),
                        kHeadDim);
                } else {
                    DataCopy(
                        coreOutGm_[(step * kHeads + head) * kHeadDim],
                        BfQuant(),
                        kHeadDim);
                }
                FinishCopyOut();
            }
        }
    }

    // PipeBarrier orders instructions inside a pipeline.  It does not replace
    // the hard-event handshakes required when a TBuf is shared by MTE2, Vector,
    // Scalar and MTE3.  The event sequence below mirrors the DDK's own
    // TPipe::ReadSpmBuffer/WriteSpmBuffer implementation.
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

    __aicore__ inline LocalTensor<float> State() { return Local<float>(kStatePerHead, kStateOffset); }
    __aicore__ inline LocalTensor<float> Q() { return Local<float>(kHeadDim, kQOffset); }
    __aicore__ inline LocalTensor<float> K() { return Local<float>(kHeadDim, kKOffset); }
    __aicore__ inline LocalTensor<float> V() { return Local<float>(kHeadDim, kVOffset); }
    __aicore__ inline LocalTensor<float> Kv() { return Local<float>(kHeadDim, kKvOffset); }
    __aicore__ inline LocalTensor<float> Delta() { return Local<float>(kHeadDim, kDeltaOffset); }
    __aicore__ inline LocalTensor<float> Out() { return Local<float>(kHeadDim, kOutOffset); }
    __aicore__ inline LocalTensor<float> Tmp() { return Local<float>(kHeadDim, kTmpOffset); }
    __aicore__ inline LocalTensor<float> Accum() { return Local<float>(kHeadDim, kAccumOffset); }
    __aicore__ inline LocalTensor<float> SrcF() { return Local<float>(kHeadDim, kSrcFOffset); }
    __aicore__ inline LocalTensor<float> WeightF() { return Local<float>(kHeadDim, kWeightFOffset); }
    __aicore__ inline LocalTensor<float> Mode15KvPair()
    {
        return Local<float>(kMode15PairCount, kQOffset);
    }
    __aicore__ inline LocalTensor<float> Mode15OutPair()
    {
        return Local<float>(kMode15PairCount, kVOffset);
    }
    __aicore__ inline LocalTensor<float> Mode15ValuePair()
    {
        return Local<float>(kMode15PairCount, kDeltaOffset);
    }
    __aicore__ inline LocalTensor<float> Reduce() { return Local<float>(kReduceCount, kReduceOffset); }
    __aicore__ inline LocalTensor<float> ReduceWork() { return Local<float>(kHeadDim, kReduceWorkOffset); }
    __aicore__ inline LocalTensor<float> A() { return Local<float>(kSmallCount, kAOffset); }
    __aicore__ inline LocalTensor<float> B() { return Local<float>(kSmallCount, kBOffset); }
    __aicore__ inline LocalTensor<float> Dt() { return Local<float>(kSmallCount, kDtOffset); }
    __aicore__ inline LocalTensor<float> ALog() { return Local<float>(kSmallCount, kALogOffset); }
    __aicore__ inline LocalTensor<float> Decay() { return Local<float>(kSmallCount, kDecayOffset); }
    __aicore__ inline LocalTensor<float> Beta() { return Local<float>(kSmallCount, kBetaOffset); }
    __aicore__ inline LocalTensor<float> SmallTmp() { return Local<float>(kSmallCount, kSmallTmpOffset); }
    __aicore__ inline LocalTensor<half> BfSrc() { return Local<half>(kHeadDim, kBfSrcOffset); }
    __aicore__ inline LocalTensor<half> BfWeight() { return Local<half>(kHeadDim, kBfWeightOffset); }
    __aicore__ inline LocalTensor<half> BfQuant() { return Local<half>(kHeadDim, kBfQuantOffset); }
    __aicore__ inline LocalTensor<half> ABf() { return Local<half>(kSmallCount, kABfOffset); }
    __aicore__ inline LocalTensor<half> BBf() { return Local<half>(kSmallCount, kBBfOffset); }
    __aicore__ inline LocalTensor<half> DtBf() { return Local<half>(kSmallCount, kDtBfOffset); }
    __aicore__ inline LocalTensor<half> SmallBf() { return Local<half>(kSmallCount, kSmallBfOffset); }
    // These aliases are used only after ConvGroup has finished consuming its
    // half scratch for the current value head.
    __aicore__ inline LocalTensor<half> QHalf() { return Local<half>(kHeadDim, kBfSrcOffset); }
    __aicore__ inline LocalTensor<half> KHalf() { return Local<half>(kHeadDim, kBfWeightOffset); }
    __aicore__ inline LocalTensor<half> KvHalf() { return Local<half>(kHeadDim, kBfQuantOffset); }
    __aicore__ inline LocalTensor<half> DeltaHalf() { return Local<half>(kHeadDim, kTmpOffset); }
    __aicore__ inline LocalTensor<half> DeltaPairHalf()
    {
        return Local<half>(2U * kHeadDim, kTmpOffset);
    }
    __aicore__ inline LocalTensor<half> LargeHalf()
    {
        return Local<half>(kStatePerHead, kLargeHalfOffset);
    }
    __aicore__ inline LocalTensor<half> LowRankBatchInput()
    {
        return LargeHalf();
    }
    __aicore__ inline LocalTensor<half> LowRankBatchBase()
    {
        return LargeHalf()[kLowRankBatchCount];
    }
    __aicore__ inline LocalTensor<half> LowRankKHistory()
    {
        return LargeHalf()[2U * kLowRankBatchCount];
    }
    __aicore__ inline LocalTensor<half> LowRankDeltaHistory()
    {
        return LargeHalf()[
            2U * kLowRankBatchCount + kLowRankHistoryCount];
    }
    __aicore__ inline LocalTensor<half> LowRankGram()
    {
        return LargeHalf()[
            2U * kLowRankBatchCount +
            2U * kLowRankHistoryCount];
    }
    __aicore__ inline LocalTensor<half> Mode15DeltaPair()
    {
        return LargeHalf()[
            2U * kLowRankBatchCount +
            kLowRankHistoryCount];
    }
    __aicore__ inline LocalTensor<half> Mode15Gram()
    {
        return LargeHalf()[kMode15GramHalfOffset];
    }
    __aicore__ inline LocalTensor<half> Mode15ValuePairHalf()
    {
        return OuterPack();
    }
    __aicore__ inline LocalTensor<half> Mode20DeltaHeadMajor()
    {
        return UpdateTileHalf();
    }
    __aicore__ inline LocalTensor<half> Mode21DeltaScale()
    {
        return UpdateTileHalf();
    }
    __aicore__ inline LocalTensor<half> StateHalf()
    {
        return Local<half>(kStatePerHead, kStateOffset);
    }
    __aicore__ inline LocalTensor<half> Mode14StageHalf()
    {
        return Local<half>(
            kMode14StageCount, kMode14StageOffset);
    }
    __aicore__ inline LocalTensor<half> Mode14Value(
        uint32_t valueIndex)
    {
        return Mode14StageHalf()[
            valueIndex == 0U ?
                kMode14Value0Offset : kMode14Value1Offset];
    }
    __aicore__ inline LocalTensor<half> Mode14Decay()
    {
        return Mode14StageHalf()[kMode14DecayOffset];
    }
    __aicore__ inline LocalTensor<half> Mode14Beta()
    {
        return Mode14StageHalf()[kMode14BetaOffset];
    }
    __aicore__ inline LocalTensor<half> Mode14Output()
    {
        return Mode14StageHalf()[kMode14OutputOffset];
    }
    __aicore__ inline LocalTensor<half> FusedGateWeight()
    {
        return Local<half>(
            kFusedGateWeightCount, kFusedGateWeightOffset);
    }
    __aicore__ inline LocalTensor<half> FusedGateInput()
    {
        return Local<half>(
            kFusedGateHeadCount, kFusedGateInputOffset);
    }
    __aicore__ inline LocalTensor<half> FusedGateOutput()
    {
        return Local<half>(
            kFusedGateHeadCount, kFusedGateOutputOffset);
    }
    __aicore__ inline LocalTensor<float> FusedGateFloatA()
    {
        return Local<float>(
            kFusedGateHeadCount, kFusedGateFloatAOffset);
    }
    __aicore__ inline LocalTensor<float> FusedGateFloatB()
    {
        return Local<float>(
            kFusedGateHeadCount, kFusedGateFloatBOffset);
    }
    __aicore__ inline LocalTensor<half> OuterPack()
    {
        return Local<half>(kOuterPackCount, kOuterPackOffset);
    }
    __aicore__ inline LocalTensor<float> UpdateTile()
    {
        return Local<float>(kUpdateTileCount, kUpdateTileOffset);
    }
    __aicore__ inline LocalTensor<half> UpdateTileHalf()
    {
        return Local<half>(
            2U * kUpdateTileCount, kUpdateTileOffset);
    }
    __aicore__ inline LocalTensor<half> ConvSourceHalf()
    {
        return Local<half>(kConvBatchCount, kConvSourceHalfOffset);
    }
    __aicore__ inline LocalTensor<half> ConvWeightHalf()
    {
        return Local<half>(kConvBatchCount, kConvWeightHalfOffset);
    }
    __aicore__ inline LocalTensor<float> ConvSourceFloat()
    {
        return Local<float>(kConvBatchCount, kConvSourceFloatOffset);
    }
    __aicore__ inline LocalTensor<float> ConvWeightFloat()
    {
        return Local<float>(kConvBatchCount, kConvWeightFloatOffset);
    }

    __aicore__ inline uint32_t PreparedHalfBase(
        uint32_t keyHead,
        uint32_t step)
    {
        return keyHead * kPreparedHalfPerBlock +
            step * kPreparedHalfStride;
    }

    __aicore__ inline uint32_t PreparedFloatBase(
        uint32_t keyHead,
        uint32_t step)
    {
        return keyHead * kPreparedFloatPerBlock +
            step * kPreparedFloatPerStep;
    }

    __aicore__ inline void StorePreparedScalars(
        uint32_t keyHead,
        uint32_t step)
    {
        const uint32_t base = PreparedFloatBase(keyHead, step);
        PrepareCopyOut();
        DataCopy(
            workspaceFloatGm_[base + kPreparedDecayFloatOffset],
            Decay(),
            kHeads);
        DataCopy(
            workspaceFloatGm_[base + kPreparedBetaFloatOffset],
            Beta(),
            kHeads);
        FinishCopyOut();
    }

    __aicore__ inline void StorePreparedQk(
        uint32_t keyHead,
        uint32_t step)
    {
        Cast(QHalf(), Q(), RoundMode::CAST_RINT, kHeadDim);
        Cast(KHalf(), K(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        const uint32_t base = PreparedHalfBase(keyHead, step);
        PrepareCopyOut();
        DataCopy(workspaceHalfGm_[base], QHalf(), kHeadDim);
        DataCopy(
            workspaceHalfGm_[base + kHeadDim],
            KHalf(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void StorePreparedValue(
        uint32_t keyHead,
        uint32_t step,
        uint32_t valueIndex)
    {
        // ConvGroup already leaves the public FP16 activation boundary in
        // BfQuant, so store that carrier directly without an extra rounding.
        const uint32_t base = PreparedHalfBase(keyHead, step) +
            (2U + valueIndex) * kHeadDim;
        PrepareCopyOut();
        DataCopy(workspaceHalfGm_[base], BfQuant(), kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void StorePreparedQkPair(
        uint32_t keyHead,
        uint32_t step)
    {
        // Q and K are adjacent in both UB layouts. Coalescing their cast and
        // MTE3 transfer changes only instruction issue, not element order.
        Cast(
            QHalf(),
            Q(),
            RoundMode::CAST_RINT,
            2U * kHeadDim);
        FenceAll();
        const uint32_t base = PreparedHalfBase(keyHead, step);
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[base],
            QHalf(),
            2U * kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void StorePreparedValuePair(
        uint32_t keyHead,
        uint32_t step)
    {
        const uint32_t base = PreparedHalfBase(keyHead, step) +
            2U * kHeadDim;
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[base],
            OuterPack()[2U * kHeadDim],
            2U * kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void StoreMode22PreparedStep(
        uint32_t step)
    {
        // Preserve mode 16's normalized-Q/K FP16 boundary. K then Q is the
        // native row order consumed by the low-rank batch projection.
        Cast(
            QHalf(),
            Q(),
            RoundMode::CAST_RINT,
            2U * kHeadDim);
        FenceAll();
        const uint32_t basisOffset =
            kMode22L1BasisHalfOffset +
            2U * step * kHeadDim;
        const uint32_t valueOffset =
            kMode22L1ValueHalfOffset +
            step * kMode15PairCount;
        const uint32_t scalarOffset =
            kMode22L1ScalarHalfOffset +
            2U * step * kHeads;

        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        copy_ubuf_to_cbuf(
            Mode15L1(basisOffset),
            UbHalf(KHalf()),
            0,
            1,
            static_cast<uint16_t>(
                kHeadDim * sizeof(half) / 32U),
            0,
            0);
        copy_ubuf_to_cbuf(
            Mode15L1(basisOffset + kHeadDim),
            UbHalf(QHalf()),
            0,
            1,
            static_cast<uint16_t>(
                kHeadDim * sizeof(half) / 32U),
            0,
            0);
        copy_ubuf_to_cbuf(
            Mode15L1(valueOffset),
            UbHalf(OuterPack()[2U * kHeadDim]),
            0,
            1,
            static_cast<uint16_t>(
                kMode15PairCount * sizeof(half) / 32U),
            0,
            0);
        // ABf and BBf are adjacent FP16 arrays and are the exact source of
        // mode 16's FP32 decay/beta workspace carriers.
        copy_ubuf_to_cbuf(
            Mode15L1(scalarOffset),
            UbHalf(ABf()),
            0,
            1,
            static_cast<uint16_t>(
                2U * kHeads * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE3_S>();
    }

    __aicore__ inline void LoadPreparedStep(
        uint32_t keyHead,
        uint32_t step,
        uint32_t valueIndex)
    {
        const uint32_t halfBase = PreparedHalfBase(keyHead, step);
        PrepareCopyIn();
        if (recurrentMode_ != 13U) {
            DataCopy(QHalf(), workspaceHalfGm_[halfBase], kHeadDim);
            DataCopy(
                KHalf(),
                workspaceHalfGm_[halfBase + kHeadDim],
                kHeadDim);
        }
        DataCopy(
            BfQuant(),
            workspaceHalfGm_[
                halfBase + (2U + valueIndex) * kHeadDim],
            kHeadDim);
        if (recurrentMode_ == 13U) {
            // MTE2 requires a 32-byte aligned transfer.  Each key-head owns
            // two adjacent value heads, so one aligned 16-half load selects
            // either heads 0..15 or heads 16..31 and retains both required
            // scalars without changing their FP16->FP32 conversion.
            const uint32_t scalarBase = keyHead < 8U ? 0U : 16U;
            DataCopy(
                ABf(),
                aGm_[step * kHeads + scalarBase],
                kCubeBlock);
            DataCopy(
                BBf(),
                bGm_[step * kHeads + scalarBase],
                kCubeBlock);
        } else {
            const uint32_t floatBase = PreparedFloatBase(keyHead, step);
            DataCopy(
                Decay(),
                workspaceFloatGm_[
                    floatBase + kPreparedDecayFloatOffset],
                kHeads);
            DataCopy(
                Beta(),
                workspaceFloatGm_[
                    floatBase + kPreparedBetaFloatOffset],
                kHeads);
        }
        FinishCopyIn();
        if (recurrentMode_ == 13U) {
            Cast(Decay(), ABf(), RoundMode::CAST_NONE, kCubeBlock);
            Cast(Beta(), BBf(), RoundMode::CAST_NONE, kCubeBlock);
        }
        Cast(V(), BfQuant(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void LoadPreparedValueOnly(
        uint32_t keyHead,
        uint32_t step,
        uint32_t valueIndex)
    {
        const uint32_t halfBase = PreparedHalfBase(keyHead, step);
        PrepareCopyIn();
        DataCopy(
            BfQuant(),
            workspaceHalfGm_[
                halfBase + (2U + valueIndex) * kHeadDim],
            kHeadDim);
        FinishCopyIn();
        Cast(V(), BfQuant(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void StageMode14Dynamic(
        uint32_t keyHead)
    {
        constexpr uint16_t valueBlocks =
            kHeadDim * sizeof(half) / 32U;
        constexpr uint16_t valueSourceStride =
            (kPreparedHalfStride - kHeadDim) *
                sizeof(half) / 32U;
        constexpr uint16_t scalarBlocks =
            kMode14ScalarRowCount * sizeof(half) / 32U;
        constexpr uint16_t scalarSourceStride =
            (kHeads - kMode14ScalarRowCount) *
                sizeof(half) / 32U;
        const DataCopyParams valueRows(
            static_cast<uint16_t>(kLowRankSteps),
            valueBlocks,
            valueSourceStride,
            0U);
        const DataCopyParams scalarRows(
            static_cast<uint16_t>(kLowRankSteps),
            scalarBlocks,
            scalarSourceStride,
            0U);
        const uint32_t preparedBase =
            PreparedHalfBase(keyHead, 0U);
        const uint32_t scalarBase =
            keyHead < 8U ? 0U : kCubeBlock;

        PrepareCopyIn();
        DataCopy(
            Mode14Value(0U),
            workspaceHalfGm_[
                preparedBase + 2U * kHeadDim],
            valueRows);
        DataCopy(
            Mode14Value(1U),
            workspaceHalfGm_[
                preparedBase + 3U * kHeadDim],
            valueRows);
        DataCopy(
            Mode14Decay(),
            aGm_[scalarBase],
            scalarRows);
        DataCopy(
            Mode14Beta(),
            bGm_[scalarBase],
            scalarRows);
        FinishCopyIn();
    }

    __aicore__ inline void LoadMode14Step(
        uint32_t step,
        uint32_t valueIndex)
    {
        Cast(
            V(),
            Mode14Value(valueIndex)[step * kHeadDim],
            RoundMode::CAST_NONE,
            kHeadDim);
        Cast(
            Decay(),
            Mode14Decay()[
                step * kMode14ScalarRowCount],
            RoundMode::CAST_NONE,
            kMode14ScalarRowCount);
        Cast(
            Beta(),
            Mode14Beta()[
                step * kMode14ScalarRowCount],
            RoundMode::CAST_NONE,
            kMode14ScalarRowCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void StoreMode14Output(uint32_t head)
    {
        constexpr uint16_t outputBlocks =
            kHeadDim * sizeof(half) / 32U;
        constexpr uint16_t outputDestinationStride =
            (kHeads * kHeadDim - kHeadDim) *
                sizeof(half) / 32U;
        const DataCopyParams outputRows(
            static_cast<uint16_t>(kLowRankSteps),
            outputBlocks,
            0U,
            outputDestinationStride);
        PrepareCopyOut();
        DataCopy(
            coreOutGm_[head * kHeadDim],
            Mode14Output(),
            outputRows);
        FinishCopyOut();
    }

    __aicore__ inline void LoadFusedGateWeight()
    {
        PrepareCopyIn();
        DataCopy(
            FusedGateWeight(),
            normWeightGm_,
            kFusedGateWeightCount);
        FinishCopyIn();
    }

    __aicore__ inline void StageFusedGateHead(uint32_t head)
    {
        constexpr uint16_t rowBlocks =
            kHeadDim * sizeof(half) / 32U;
        constexpr uint16_t sourceStride =
            (kHeads * kHeadDim - kHeadDim) *
                sizeof(half) / 32U;
        const DataCopyParams rows(
            static_cast<uint16_t>(kLowRankSteps),
            rowBlocks,
            sourceStride,
            0U);
        PrepareCopyIn();
        DataCopy(
            FusedGateInput(),
            gateZGm_[head * kHeadDim],
            rows);
        FinishCopyIn();
    }

    __aicore__ inline void StoreFusedGateHead(uint32_t head)
    {
        constexpr uint16_t rowBlocks =
            kHeadDim * sizeof(half) / 32U;
        constexpr uint16_t destinationStride =
            (kHeads * kHeadDim - kHeadDim) *
                sizeof(half) / 32U;
        const DataCopyParams rows(
            static_cast<uint16_t>(kLowRankSteps),
            rowBlocks,
            0U,
            destinationStride);
        PrepareCopyOut();
        DataCopy(
            gatedOutGm_[head * kHeadDim],
            FusedGateOutput(),
            rows);
        FinishCopyOut();
    }

    __aicore__ inline void GateCurrentCore(
        uint32_t step)
    {
        // KvHalf contains the exact 2^10 FP16 carrier that the standalone
        // gate would read from GM. Re-cast it before RMS reduction so every
        // public FP16 boundary and the scaled-epsilon contract remain intact.
        Cast(
            Kv(),
            KvHalf(),
            RoundMode::CAST_NONE,
            kHeadDim);
        Mul(Tmp(), Kv(), Kv(), kHeadDim);
        ReduceSum(
            Reduce(),
            Tmp(),
            ReduceWork(),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float meanSquare =
            Reduce().GetValue(0) * kReciprocalHeadDim +
            kGateScaledCoreEpsilon;

        Duplicate(Reduce(), meanSquare, kReduceCount);
        Rsqrt(Reduce(), Reduce(), kReduceCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float inverseRmsEstimate = Reduce().GetValue(0);
        const float inverseRms =
            inverseRmsEstimate *
            (1.5f - 0.5f * meanSquare *
                inverseRmsEstimate * inverseRmsEstimate);

        Muls(Kv(), Kv(), inverseRms, kHeadDim);
        FenceAll();
        Cast(
            KvHalf(),
            Kv(),
            RoundMode::CAST_RINT,
            kHeadDim);
        FenceAll();
        Mul(
            FusedGateOutput()[step * kHeadDim],
            KvHalf(),
            FusedGateWeight(),
            kHeadDim);
        FenceAll();
    }

    __aicore__ inline void FinalizeFusedGateHead()
    {
        // Match the standalone H128 gate's 16-row vector schedule exactly:
        // all row-local RMS reductions and FP16 normalized/weighted
        // boundaries have already completed above, then one contiguous T16
        // batch evaluates FP32 SiLU and the final product. This avoids 16
        // separate Exp/Reciprocal launches per value head.
        Cast(
            FusedGateFloatA(),
            FusedGateInput(),
            RoundMode::CAST_NONE,
            kFusedGateHeadCount);
        FenceAll();
        Muls(
            FusedGateFloatB(),
            FusedGateFloatA(),
            -1.0f,
            kFusedGateHeadCount);
        Exp(
            FusedGateFloatB(),
            FusedGateFloatB(),
            kFusedGateHeadCount);
        Adds(
            FusedGateFloatB(),
            FusedGateFloatB(),
            1.0f,
            kFusedGateHeadCount);
        Reciprocal(
            FusedGateFloatB(),
            FusedGateFloatB(),
            kFusedGateHeadCount);
        Mul(
            FusedGateFloatA(),
            FusedGateFloatA(),
            FusedGateFloatB(),
            kFusedGateHeadCount);
        FenceAll();
        Cast(
            FusedGateFloatB(),
            FusedGateOutput(),
            RoundMode::CAST_NONE,
            kFusedGateHeadCount);
        FenceAll();
        Mul(
            FusedGateFloatB(),
            FusedGateFloatB(),
            FusedGateFloatA(),
            kFusedGateHeadCount);
        FenceAll();
        Cast(
            FusedGateOutput(),
            FusedGateFloatB(),
            RoundMode::CAST_RINT,
            kFusedGateHeadCount);
        FenceAll();
    }

    __aicore__ inline void ProcessResident(uint32_t keyHead)
    {
        // Phase 1 preserves the original causal convolution order and every
        // public FP16 round point while staging token-local recurrence inputs.
        // The four convolution histories and their fixed weights stay in UB
        // for the complete T block.  This replaces per-token GM cache
        // round-trips with one block-entry load and one block-exit store.
        LoadResidentConvState(keyHead);
        for (uint32_t step = 0; step < steps_; ++step) {
            if (recurrentMode_ != 13U &&
                recurrentMode_ != 14U) {
                if (recurrentMode_ >= 11U &&
                    recurrentMode_ != 26U) {
                    LoadPreparedScalars(step);
                } else {
                    PrepareScalars(step);
                }
                if (recurrentMode_ != 22U) {
                    StorePreparedScalars(keyHead, step);
                }
            }
            PrepareResidentConvStep(step, keyHead);
            if (recurrentMode_ == 16U ||
                recurrentMode_ == 17U ||
                recurrentMode_ == 18U ||
                recurrentMode_ == 19U ||
                recurrentMode_ == 20U ||
                recurrentMode_ == 21U ||
                recurrentMode_ == 22U ||
                recurrentMode_ == 25U) {
                ActivatePreparedConvGroups();
                Normalize(Q(), kQueryScale);
                Normalize(K(), 1.0f);
                if (recurrentMode_ == 22U) {
                    StoreMode22PreparedStep(step);
                } else {
                    StorePreparedQkPair(keyHead, step);
                    StorePreparedValuePair(keyHead, step);
                }
            } else {
                ActivatePreparedConvGroup(0U, Q());
                ActivatePreparedConvGroup(1U, K());
                Normalize(Q(), kQueryScale);
                Normalize(K(), 1.0f);
                StorePreparedQk(keyHead, step);
                for (uint32_t valueIndex = 0; valueIndex < 2U;
                     ++valueIndex) {
                    ActivatePreparedConvGroup(
                        2U + valueIndex, V());
                    StorePreparedValue(
                        keyHead, step, valueIndex);
                }
            }
        }
        StoreResidentConvState(keyHead);
        if (fusedGate_) {
            LoadFusedGateWeight();
        }

        // Phase 2 loads each state once, applies the same per-token Cube
        // recurrence in the same order, and commits the final state once.
        // Mode 26 alone uses the persistent packed-FP16 carrier.
        if (recurrentMode_ == 7U) {
            const uint32_t firstHead = 2U * keyHead;
            const uint32_t secondHead = firstHead + 1U;
            const uint32_t firstStateBase = firstHead * kStatePerHead;
            const uint32_t secondStateBase = secondHead * kStatePerHead;
            LoadResidentStateFp16To(StateHalf(), firstStateBase);
            LoadResidentStateFp16To(LargeHalf(), secondStateBase);
            for (uint32_t step = 0; step < steps_; ++step) {
                LoadPreparedStep(keyHead, step, 0U);
                RecurrentStepCubeResidentFp16ValuePair(
                    keyHead, step, firstHead, secondHead);
            }
            StoreResidentStateFp16From(StateHalf(), firstStateBase);
            StoreResidentStateFp16From(LargeHalf(), secondStateBase);
            return;
        }
        if (recurrentMode_ == 8U) {
            for (uint32_t valueIndex = 0; valueIndex < 2U;
                 ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                const uint32_t stateBase = head * kStatePerHead;
                LoadResidentStateFp16(stateBase);
                RecurrentChunkLowRankT16(
                    keyHead, valueIndex, head);
                StoreResidentStateFp16(stateBase);
            }
            return;
        }
        if (recurrentMode_ == 25U) {
            for (uint32_t valueIndex = 0U; valueIndex < 2U;
                 ++valueIndex) {
                const uint32_t head =
                    2U * keyHead + valueIndex;
                const uint32_t stateBase =
                    head * kStatePerHead;
                LoadResidentStatePacked(stateBase);
                LoadLowRankBasis(keyHead);
                ProjectLowRankEntryState();
                RecurrentChunkLocalLastT16(
                    keyHead, valueIndex, head);
                StoreResidentStatePacked(stateBase);
            }
            return;
        }
        if (recurrentMode_ == 26U) {
            for (uint32_t valueIndex = 0U; valueIndex < 2U;
                 ++valueIndex) {
                const uint32_t head =
                    2U * keyHead + valueIndex;
                const uint32_t stateBase =
                    head * kStatePerHead;
                LoadResidentStatePacked(stateBase);
                LoadPreparedStep(keyHead, 0U, valueIndex);
                RecurrentStepCubeResidentFp16(0U, head);
                StoreResidentStatePacked(stateBase);
            }
            return;
        }
        if (recurrentMode_ == 15U || recurrentMode_ == 16U ||
            recurrentMode_ == 17U || recurrentMode_ == 18U ||
            recurrentMode_ == 19U || recurrentMode_ == 20U ||
            recurrentMode_ == 21U || recurrentMode_ == 22U) {
            ProcessLowRankValuePairT16(keyHead);
            return;
        }
        if (recurrentMode_ == 9U || recurrentMode_ == 10U ||
            recurrentMode_ == 11U || recurrentMode_ == 12U ||
            recurrentMode_ == 13U ||
            recurrentMode_ == 14U) {
            // K/Q histories and their Gram matrix are identical for the two
            // value heads owned by this key-head block.  The first final-state
            // Cube overwrites the aliased large-half scratch, so preserve only
            // the immutable 16 KiB basis in the unused T16 workspace tail,
            // restore it once, and skip the second Gram construction.
            if (recurrentMode_ == 14U) {
                StageMode14Dynamic(keyHead);
            }
            uint32_t head = 2U * keyHead;
            uint32_t stateBase = head * kStatePerHead;
            if (recurrentMode_ >= 10U) {
                LoadResidentStatePacked(stateBase);
            } else {
                LoadResidentStateFp16(stateBase);
            }
            PrepareLowRankBatch(keyHead);
            if (recurrentMode_ == 12U) {
                SaveLowRankStaticL1();
            } else {
                SaveLowRankStatic(keyHead);
            }
            RecurrentChunkLowRankT16(keyHead, 0U, head);
            if (recurrentMode_ >= 10U) {
                StoreResidentStatePacked(stateBase);
            } else {
                StoreResidentStateFp16(stateBase);
            }

            if (recurrentMode_ == 12U) {
                RestoreLowRankStaticL1();
            } else {
                RestoreLowRankStatic(keyHead);
            }
            head += 1U;
            stateBase = head * kStatePerHead;
            if (recurrentMode_ >= 10U) {
                LoadResidentStatePacked(stateBase);
            } else {
                LoadResidentStateFp16(stateBase);
            }
            ProjectLowRankEntryState();
            RecurrentChunkLowRankT16(keyHead, 1U, head);
            if (recurrentMode_ >= 10U) {
                StoreResidentStatePacked(stateBase);
            } else {
                StoreResidentStateFp16(stateBase);
            }
            return;
        }
        for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
            const uint32_t head = 2U * keyHead + valueIndex;
            const uint32_t stateBase = head * kStatePerHead;
            if (recurrentMode_ == 5U || recurrentMode_ == 6U) {
                LoadResidentStateFp16(stateBase);
                for (uint32_t step = 0; step < steps_; ++step) {
                    LoadPreparedStep(keyHead, step, valueIndex);
                    if (recurrentMode_ == 6U) {
                        RecurrentStepCubeResidentFp16Pair(step, head);
                    } else {
                        RecurrentStepCubeResidentFp16(step, head);
                    }
                }
                StoreResidentStateFp16(stateBase);
            } else {
                PrepareCopyIn();
                DataCopy(State(), recurrentInGm_[stateBase], kStatePerHead);
                FinishCopyIn();
                for (uint32_t step = 0; step < steps_; ++step) {
                    LoadPreparedStep(keyHead, step, valueIndex);
                    RecurrentStepCubeResident(step, head);
                }
                PrepareCopyOut();
                DataCopy(recurrentOutGm_[stateBase], State(), kStatePerHead);
                FinishCopyOut();
            }
        }
    }

    __aicore__ inline __cbuf__ half *Mode15L1(
        uint32_t halfOffset)
    {
        return reinterpret_cast<__cbuf__ half *>(0) + halfOffset;
    }

    __aicore__ inline void SaveMode15L1(
        LocalTensor<half> source,
        uint32_t l1HalfOffset,
        uint32_t count)
    {
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        copy_ubuf_to_cbuf(
            Mode15L1(l1HalfOffset),
            UbHalf(source),
            0,
            1,
            static_cast<uint16_t>(count * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE3_S>();
    }

    __aicore__ inline void RestoreMode15L1(
        LocalTensor<half> target,
        uint32_t l1HalfOffset,
        uint32_t count)
    {
        FenceAll();
        SyncEvent<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(UbHalf(target)),
            reinterpret_cast<__cbuf__ void *>(
                Mode15L1(l1HalfOffset)),
            0,
            1,
            static_cast<uint16_t>(count * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE1_V>();
        SyncEvent<HardEvent::MTE1_MTE3>();
    }

    __aicore__ inline void LoadMode15BasePair(uint32_t step)
    {
        FenceAll();
        SyncEvent<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(
                UbHalf(LowRankBatchBase())),
            reinterpret_cast<__cbuf__ void *>(
                Mode15L1(
                    kMode15L1Base0HalfOffset +
                    2U * step * kHeadDim)),
            0,
            1,
            static_cast<uint16_t>(
                2U * kHeadDim * sizeof(half) / 32U),
            0,
            0);
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(
                UbHalf(LowRankBatchBase()[
                    2U * kHeadDim])),
            reinterpret_cast<__cbuf__ void *>(
                Mode15L1(
                    kMode15L1Base1HalfOffset +
                    2U * step * kHeadDim)),
            0,
            1,
            static_cast<uint16_t>(
                2U * kHeadDim * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE1_V>();
        SyncEvent<HardEvent::MTE1_MTE3>();
    }

    __aicore__ inline void LoadMode15PreparedStep(
        uint32_t keyHead,
        uint32_t step)
    {
        if (recurrentMode_ == 22U) {
            const uint32_t valueOffset =
                kMode22L1ValueHalfOffset +
                step * kMode15PairCount;
            const uint32_t scalarOffset =
                kMode22L1ScalarHalfOffset +
                2U * step * kHeads;
            FenceAll();
            SyncEvent<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void *>(
                    UbHalf(Mode15ValuePairHalf())),
                reinterpret_cast<__cbuf__ void *>(
                    Mode15L1(valueOffset)),
                0,
                1,
                static_cast<uint16_t>(
                    kMode15PairCount * sizeof(half) / 32U),
                0,
                0);
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void *>(
                    UbHalf(ABf())),
                reinterpret_cast<__cbuf__ void *>(
                    Mode15L1(scalarOffset)),
                0,
                1,
                static_cast<uint16_t>(
                    2U * kHeads * sizeof(half) / 32U),
                0,
                0);
            SyncEvent<HardEvent::MTE1_V>();
            SyncEvent<HardEvent::MTE1_MTE3>();
            Cast(
                Mode15ValuePair(),
                Mode15ValuePairHalf(),
                RoundMode::CAST_NONE,
                kMode15PairCount);
            Cast(
                Decay(),
                ABf(),
                RoundMode::CAST_NONE,
                2U * kHeads);
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            return;
        }
        const uint32_t halfBase =
            PreparedHalfBase(keyHead, step);
        const uint32_t floatBase =
            PreparedFloatBase(keyHead, step);
        PrepareCopyIn();
        DataCopy(
            Mode15ValuePairHalf(),
            workspaceHalfGm_[
                halfBase + 2U * kHeadDim],
            kMode15PairCount);
        DataCopy(
            Decay(),
            workspaceFloatGm_[
                floatBase + kPreparedDecayFloatOffset],
            kHeads);
        DataCopy(
            Beta(),
            workspaceFloatGm_[
                floatBase + kPreparedBetaFloatOffset],
            kHeads);
        FinishCopyIn();
        Cast(
            Mode15ValuePair(),
            Mode15ValuePairHalf(),
            RoundMode::CAST_NONE,
            kMode15PairCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void CubeMaterializeMode15State(
        uint32_t valueIndex)
    {
        __cbuf__ half *l1A =
            reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A,
            UbHalf(LowRankKHistory()),
            kLowRankSteps,
            kHeadDim,
            kHeadDim,
            kCubeBlock);
        for (uint32_t row = 0; row < kLowRankSteps; ++row) {
            StageNdFromUb(
                l1B + row * kCubeBlock,
                UbHalf(
                    Mode15DeltaPair()[
                        row * kMode15PairCount +
                        valueIndex * kHeadDim]),
                1U,
                kHeadDim,
                kHeadDim,
                kCubeBlock);
        }
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeATransposed(
            l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(
            l1B, l0B, kCubeBlock, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(
            UbHalf(LargeHalf()),
            l0A,
            l0B,
            l0C,
            kHeadDim,
            kLowRankSteps,
            kHeadDim,
            kHeadDim);
    }

    __aicore__ inline void FinalizeMode15State(
        uint32_t valueIndex,
        uint32_t stateBase,
        float cumulativeDecay)
    {
        RestoreMode15L1(
            StateHalf(),
            valueIndex == 0U ?
                kMode15L1State0HalfOffset :
                kMode15L1State1HalfOffset,
            kStatePerHead);
        Muls(
            StateHalf(),
            StateHalf(),
            static_cast<half>(cumulativeDecay),
            kStatePerHead);
        FenceAll();
        CubeMaterializeMode15State(valueIndex);
        Add(
            StateHalf(),
            StateHalf(),
            LargeHalf(),
            kStatePerHead);
        FenceAll();
        StoreResidentStatePacked(stateBase);
    }

    __aicore__ inline void ProcessLowRankValuePairT16(
        uint32_t keyHead)
    {
        const uint32_t firstHead = 2U * keyHead;
        const uint32_t secondHead = firstHead + 1U;
        const uint32_t firstStateBase =
            firstHead * kStatePerHead;
        const uint32_t secondStateBase =
            secondHead * kStatePerHead;

        LoadResidentStatePacked(firstStateBase);
        SaveMode15L1(
            StateHalf(),
            kMode15L1State0HalfOffset,
            kStatePerHead);
        PrepareLowRankBatch(keyHead);
        SaveMode15L1(
            LowRankBatchBase(),
            kMode15L1Base0HalfOffset,
            kLowRankBatchCount);
        Adds(
            Mode15Gram(),
            LowRankGram(),
            static_cast<half>(0.0f),
            kLowRankGramCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();

        LoadResidentStatePacked(secondStateBase);
        SaveMode15L1(
            StateHalf(),
            kMode15L1State1HalfOffset,
            kStatePerHead);
        ProjectLowRankEntryState();
        SaveMode15L1(
            LowRankBatchBase(),
            kMode15L1Base1HalfOffset,
            kLowRankBatchCount);

        Duplicate(
            Mode15DeltaPair(),
            static_cast<half>(0.0f),
            kMode15DeltaPairCount);
        if (recurrentMode_ == 20U) {
            Duplicate(
                Mode20DeltaHeadMajor(),
                static_cast<half>(0.0f),
                2U * kMode20DeltaHeadCount);
        } else if (recurrentMode_ == 21U) {
            Duplicate(
                Mode21DeltaScale(),
                static_cast<half>(1.0f),
                2U * kLowRankSteps);
        }
        FenceAll();

        float firstCumulativeDecay = 1.0f;
        float secondCumulativeDecay = 1.0f;
        for (uint32_t step = 0; step < steps_; ++step) {
            LoadMode15BasePair(step);
            Cast(
                Mode15KvPair(),
                LowRankBatchBase(),
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                Mode15OutPair(),
                LowRankBatchBase()[kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                Mode15KvPair()[kHeadDim],
                LowRankBatchBase()[2U * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                Mode15OutPair()[kHeadDim],
                LowRankBatchBase()[3U * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            LoadMode15PreparedStep(keyHead, step);

            const half firstDecay =
                static_cast<half>(
                    Decay().GetValue(firstHead));
            const half secondDecay =
                static_cast<half>(
                    Decay().GetValue(secondHead));
            const float firstBeta =
                Beta().GetValue(firstHead);
            const float secondBeta =
                Beta().GetValue(secondHead);
            firstCumulativeDecay *=
                static_cast<float>(firstDecay);
            secondCumulativeDecay *=
                static_cast<float>(secondDecay);

            if (recurrentMode_ == 21U) {
                if (step != 0U) {
                    Muls(
                        Mode21DeltaScale(),
                        Mode21DeltaScale(),
                        firstDecay,
                        kLowRankSteps);
                    Muls(
                        Mode21DeltaScale()[kLowRankSteps],
                        Mode21DeltaScale()[kLowRankSteps],
                        secondDecay,
                        kLowRankSteps);
                    FenceAll();
                }
                Mode21DeltaScale().SetValue(
                    step, static_cast<half>(1.0f));
                Mode21DeltaScale().SetValue(
                    kLowRankSteps + step,
                    static_cast<half>(1.0f));
            } else if (recurrentMode_ == 20U && step != 0U) {
                const uint32_t historyCount =
                    step * kHeadDim;
                Muls(
                    Mode20DeltaHeadMajor(),
                    Mode20DeltaHeadMajor(),
                    firstDecay,
                    historyCount);
                Muls(
                    Mode20DeltaHeadMajor()[
                        kMode20DeltaHeadCount],
                    Mode20DeltaHeadMajor()[
                        kMode20DeltaHeadCount],
                    secondDecay,
                    historyCount);
                FenceAll();
                constexpr uint16_t rowBlocks =
                    kHeadDim * sizeof(half) / 32U;
                const DataCopyParams packRows(
                    static_cast<uint16_t>(step),
                    rowBlocks,
                    0U,
                    rowBlocks);
                DataCopy(
                    Mode15DeltaPair(),
                    Mode20DeltaHeadMajor(),
                    packRows);
                DataCopy(
                    Mode15DeltaPair()[kHeadDim],
                    Mode20DeltaHeadMajor()[
                        kMode20DeltaHeadCount],
                    packRows);
                FenceAll();
            } else {
                for (uint32_t previous = 0;
                     previous < step; ++previous) {
                    const uint32_t offset =
                        previous * kMode15PairCount;
                    Muls(
                        Mode15DeltaPair()[offset],
                        Mode15DeltaPair()[offset],
                        firstDecay,
                        kHeadDim);
                    Muls(
                        Mode15DeltaPair()[
                            offset + kHeadDim],
                        Mode15DeltaPair()[
                            offset + kHeadDim],
                        secondDecay,
                        kHeadDim);
                }
            }
            Muls(
                Mode15KvPair(),
                Mode15KvPair(),
                firstCumulativeDecay,
                kHeadDim);
            Muls(
                Mode15KvPair()[kHeadDim],
                Mode15KvPair()[kHeadDim],
                secondCumulativeDecay,
                kHeadDim);
            Muls(
                Mode15OutPair(),
                Mode15OutPair(),
                firstCumulativeDecay,
                kHeadDim);
            Muls(
                Mode15OutPair()[kHeadDim],
                Mode15OutPair()[kHeadDim],
                secondCumulativeDecay,
                kHeadDim);
            FenceAll();

            for (uint32_t previous = 0;
                 previous < step; ++previous) {
                const uint32_t offset =
                    previous * kMode15PairCount;
                const half kDot =
                    Mode15Gram().GetValue(
                        2U * step *
                            kLowRankGramWidth +
                        previous);
                if (recurrentMode_ == 21U) {
                    const half firstKDot =
                        static_cast<half>(
                            static_cast<float>(kDot) *
                            static_cast<float>(
                                Mode21DeltaScale().GetValue(
                                    previous)));
                    const half secondKDot =
                        static_cast<half>(
                            static_cast<float>(kDot) *
                            static_cast<float>(
                                Mode21DeltaScale().GetValue(
                                    kLowRankSteps + previous)));
                    Axpy(
                        Mode15KvPair(),
                        Mode15DeltaPair()[offset],
                        firstKDot,
                        static_cast<int32_t>(kHeadDim));
                    Axpy(
                        Mode15KvPair()[kHeadDim],
                        Mode15DeltaPair()[
                            offset + kHeadDim],
                        secondKDot,
                        static_cast<int32_t>(kHeadDim));
                } else {
                    Axpy(
                        Mode15KvPair(),
                        Mode15DeltaPair()[offset],
                        kDot,
                        static_cast<int32_t>(
                            kMode15PairCount));
                }
                const half qDot =
                    Mode15Gram().GetValue(
                        (2U * step + 1U) *
                            kLowRankGramWidth +
                        previous);
                if (recurrentMode_ == 21U) {
                    const half firstQDot =
                        static_cast<half>(
                            static_cast<float>(qDot) *
                            static_cast<float>(
                                Mode21DeltaScale().GetValue(
                                    previous)));
                    const half secondQDot =
                        static_cast<half>(
                            static_cast<float>(qDot) *
                            static_cast<float>(
                                Mode21DeltaScale().GetValue(
                                    kLowRankSteps + previous)));
                    Axpy(
                        Mode15OutPair(),
                        Mode15DeltaPair()[offset],
                        firstQDot,
                        static_cast<int32_t>(kHeadDim));
                    Axpy(
                        Mode15OutPair()[kHeadDim],
                        Mode15DeltaPair()[
                            offset + kHeadDim],
                        secondQDot,
                        static_cast<int32_t>(kHeadDim));
                } else {
                    Axpy(
                        Mode15OutPair(),
                        Mode15DeltaPair()[offset],
                        qDot,
                        static_cast<int32_t>(
                            kMode15PairCount));
                }
            }

            Sub(
                Mode15ValuePair(),
                Mode15ValuePair(),
                Mode15KvPair(),
                kMode15PairCount);
            Muls(
                Mode15ValuePair(),
                Mode15ValuePair(),
                firstBeta,
                kHeadDim);
            Muls(
                Mode15ValuePair()[kHeadDim],
                Mode15ValuePair()[kHeadDim],
                secondBeta,
                kHeadDim);
            Cast(
                Mode15DeltaPair()[
                    step * kMode15PairCount],
                Mode15ValuePair(),
                RoundMode::CAST_RINT,
                kMode15PairCount);
            FenceAll();
            if (recurrentMode_ == 20U) {
                const uint32_t pairOffset =
                    step * kMode15PairCount;
                const uint32_t headOffset =
                    step * kHeadDim;
                DataCopy(
                    Mode20DeltaHeadMajor()[headOffset],
                    Mode15DeltaPair()[pairOffset],
                    kHeadDim);
                DataCopy(
                    Mode20DeltaHeadMajor()[
                        kMode20DeltaHeadCount + headOffset],
                    Mode15DeltaPair()[
                        pairOffset + kHeadDim],
                    kHeadDim);
                FenceAll();
            }

            const half qDotCurrent =
                Mode15Gram().GetValue(
                    (2U * step + 1U) *
                        kLowRankGramWidth +
                    step);
            Axpy(
                Mode15OutPair(),
                Mode15DeltaPair()[
                    step * kMode15PairCount],
                qDotCurrent,
                static_cast<int32_t>(
                    kMode15PairCount));
            if (scaledCoreOutput_) {
                Muls(
                    Mode15OutPair(),
                    Mode15OutPair(),
                    kDecodeOutputRecoveryScale,
                    kMode15PairCount);
            }
            Cast(
                Mode15ValuePairHalf(),
                Mode15OutPair(),
                RoundMode::CAST_RINT,
                kMode15PairCount);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                coreOutGm_[
                    (step * kHeads + firstHead) *
                    kHeadDim],
                Mode15ValuePairHalf(),
                kMode15PairCount);
            FinishCopyOut();
        }

        if (recurrentMode_ == 21U) {
            for (uint32_t step = 0U;
                 step < steps_; ++step) {
                const uint32_t offset =
                    step * kMode15PairCount;
                Muls(
                    Mode15DeltaPair()[offset],
                    Mode15DeltaPair()[offset],
                    Mode21DeltaScale().GetValue(step),
                    kHeadDim);
                Muls(
                    Mode15DeltaPair()[offset + kHeadDim],
                    Mode15DeltaPair()[offset + kHeadDim],
                    Mode21DeltaScale().GetValue(
                        kLowRankSteps + step),
                    kHeadDim);
            }
            FenceAll();
        }
        SaveMode15L1(
            LowRankKHistory(),
            kMode15L1KHistoryHalfOffset,
            kLowRankHistoryCount);
        SaveMode15L1(
            Mode15DeltaPair(),
            kMode15L1DeltaPairHalfOffset,
            kMode15DeltaPairCount);

        FinalizeMode15State(
            1U,
            secondStateBase,
            secondCumulativeDecay);
        RestoreMode15L1(
            LowRankKHistory(),
            kMode15L1KHistoryHalfOffset,
            kLowRankHistoryCount);
        RestoreMode15L1(
            Mode15DeltaPair(),
            kMode15L1DeltaPairHalfOffset,
            kMode15DeltaPairCount);
        FinalizeMode15State(
            0U,
            firstStateBase,
            firstCumulativeDecay);
    }

    __aicore__ inline void LoadResidentStateFp16(uint32_t stateBase)
    {
        LoadResidentStateFp16To(StateHalf(), stateBase);
    }

    __aicore__ inline void LoadResidentStatePacked(uint32_t stateBase)
    {
        PrepareCopyIn();
        DataCopy(
            StateHalf(),
            recurrentPackedInGm_[2U * stateBase],
            kStatePerHead);
        FinishCopyIn();
    }

    __aicore__ inline void LoadResidentStateFp16To(
        LocalTensor<half> target,
        uint32_t stateBase)
    {
        for (uint32_t offset = 0; offset < kStatePerHead;
             offset += kUpdateTileCount) {
            PrepareCopyIn();
            DataCopy(
                UpdateTile(),
                recurrentInGm_[stateBase + offset],
                kUpdateTileCount);
            FinishCopyIn();
            Cast(
                target[offset],
                UpdateTile(),
                RoundMode::CAST_RINT,
                kUpdateTileCount);
            FenceAll();
        }
    }

    __aicore__ inline void StoreResidentStateFp16(uint32_t stateBase)
    {
        StoreResidentStateFp16From(StateHalf(), stateBase);
    }

    __aicore__ inline void StoreResidentStatePacked(uint32_t stateBase)
    {
        PrepareCopyOut();
        DataCopy(
            recurrentPackedOutGm_[2U * stateBase],
            StateHalf(),
            kStatePerHead);
        FinishCopyOut();
    }

    __aicore__ inline void StoreResidentStateFp16From(
        LocalTensor<half> source,
        uint32_t stateBase)
    {
        for (uint32_t offset = 0; offset < kStatePerHead;
             offset += kUpdateTileCount) {
            Cast(
                UpdateTile(),
                source[offset],
                RoundMode::CAST_NONE,
                kUpdateTileCount);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                recurrentOutGm_[stateBase + offset],
                UpdateTile(),
                kUpdateTileCount);
            FinishCopyOut();
        }
    }

    __aicore__ inline void PrepareScalars(uint32_t step)
    {
        PrepareCopyIn();
        DataCopy(ABf(), aGm_[step * kHeads], kSmallCount);
        DataCopy(BBf(), bGm_[step * kHeads], kSmallCount);
        DataCopy(DtBf(), dtBiasGm_, kSmallCount);
        DataCopy(ALog(), aLogGm_, kSmallCount);
        FinishCopyIn();
        Cast(A(), ABf(), RoundMode::CAST_NONE, kSmallCount);
        Cast(B(), BBf(), RoundMode::CAST_NONE, kSmallCount);
        Cast(Dt(), DtBf(), RoundMode::CAST_NONE, kSmallCount);
        FenceAll();

        // softplus(a + dt) = log(1 + exp(a + dt)); the host contract limits
        // the argument to [-20,20], so this direct path remains finite.
        Add(SmallTmp(), A(), Dt(), kSmallCount);
        Exp(SmallTmp(), SmallTmp(), kSmallCount);
        Adds(SmallTmp(), SmallTmp(), 1.0f, kSmallCount);
        Ln(SmallTmp(), SmallTmp(), kSmallCount);
        Exp(Decay(), ALog(), kSmallCount);
        Mul(Decay(), Decay(), SmallTmp(), kSmallCount);
        Muls(Decay(), Decay(), -1.0f, kSmallCount);
        Exp(Decay(), Decay(), kSmallCount);

        Muls(Beta(), B(), -1.0f, kSmallCount);
        Exp(Beta(), Beta(), kSmallCount);
        Adds(Beta(), Beta(), 1.0f, kSmallCount);
        Reciprocal(Beta(), Beta(), kSmallCount);
        // The device ABI exposes beta to the recurrent rule as FP16.
        Cast(SmallBf(), Beta(), RoundMode::CAST_RINT, kSmallCount);
        FenceAll();
        Cast(Beta(), SmallBf(), RoundMode::CAST_NONE, kSmallCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline uint32_t ConvChannelBase(
        uint32_t keyHead,
        uint32_t group)
    {
        if (group == 0U) {
            return keyHead * kHeadDim;
        }
        if (group == 1U) {
            return kKeyDim + keyHead * kHeadDim;
        }
        return 2U * kKeyDim +
            (2U * keyHead + group - 2U) * kHeadDim;
    }

    __aicore__ inline void LoadResidentConvState(uint32_t keyHead)
    {
        PrepareCopyIn();
        if (recurrentMode_ == 19U) {
            constexpr uint16_t rowBlocks =
                kHeadDim * sizeof(half) / 32U;
            constexpr uint16_t sourceStride =
                (kConvDim - kHeadDim) *
                    sizeof(half) / 32U;
            const DataCopyParams tapRows(
                static_cast<uint16_t>(kConvWidth),
                rowBlocks,
                sourceStride,
                0U);
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t channelBase =
                    ConvChannelBase(keyHead, group);
                const uint32_t groupBase =
                    group * kConvTileCount;
                DataCopy(
                    ConvSourceHalf()[groupBase],
                    convInGm_[channelBase],
                    tapRows);
                DataCopy(
                    ConvWeightHalf()[groupBase],
                    convWeightGm_[channelBase],
                    tapRows);
            }
        } else {
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t channelBase =
                    ConvChannelBase(keyHead, group);
                const uint32_t groupBase =
                    group * kConvTileCount;
                for (uint32_t tap = 0; tap < kConvWidth;
                     ++tap) {
                    const uint32_t localBase =
                        groupBase + tap * kHeadDim;
                    DataCopy(
                        ConvSourceHalf()[localBase],
                        convInGm_[
                            tap * kConvDim + channelBase],
                        kHeadDim);
                    DataCopy(
                        ConvWeightHalf()[localBase],
                        convWeightGm_[
                            tap * kConvDim + channelBase],
                        kHeadDim);
                }
            }
        }
        FinishCopyIn();
        Cast(
            ConvWeightFloat(),
            ConvWeightHalf(),
            RoundMode::CAST_NONE,
            kConvBatchCount);
        FenceAll();
    }

    __aicore__ inline void LoadPreparedScalars(uint32_t step)
    {
        // Mode 11 reuses the a/b FP16 ports for decay/beta prepared by
        // Qwen35ProjectionTilePackedN32PairPrepared.  Keep the existing FP32
        // workspace layout so the recurrence phase and all later arithmetic
        // remain identical to mode 10 after the explicit FP16 boundary.
        PrepareCopyIn();
        DataCopy(ABf(), aGm_[step * kHeads], kSmallCount);
        DataCopy(BBf(), bGm_[step * kHeads], kSmallCount);
        FinishCopyIn();
        Cast(Decay(), ABf(), RoundMode::CAST_NONE, kSmallCount);
        Cast(Beta(), BBf(), RoundMode::CAST_NONE, kSmallCount);
        FenceAll();
    }

    __aicore__ inline void PrepareResidentConvStep(
        uint32_t step,
        uint32_t keyHead)
    {
        // Shift the three causal history rows in the same logical order as
        // the original convOut-GM path, then append the current mixed-QKV
        // carrier.  All values remain FP16 until the existing batched cast.
        if (recurrentMode_ == 18U) {
            constexpr uint16_t rowBlocks =
                kHeadDim * sizeof(half) / 32U;
            constexpr uint16_t shiftedBlocks =
                3U * rowBlocks;
            const DataCopyParams gather(
                static_cast<uint16_t>(kConvGroupCount),
                shiftedBlocks,
                rowBlocks,
                0U);
            const DataCopyParams scatter(
                static_cast<uint16_t>(kConvGroupCount),
                shiftedBlocks,
                0U,
                rowBlocks);
            DataCopy(
                OuterPack(),
                ConvSourceHalf()[kHeadDim],
                gather);
            FenceAll();
            DataCopy(
                ConvSourceHalf(),
                OuterPack(),
                scatter);
            FenceAll();
        } else {
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t groupBase =
                    group * kConvTileCount;
                Adds(
                    ConvSourceHalf()[groupBase],
                    ConvSourceHalf()[
                        groupBase + kHeadDim],
                    static_cast<half>(0.0f),
                    kHeadDim);
                Adds(
                    ConvSourceHalf()[
                        groupBase + kHeadDim],
                    ConvSourceHalf()[
                        groupBase + 2U * kHeadDim],
                    static_cast<half>(0.0f),
                    kHeadDim);
                Adds(
                    ConvSourceHalf()[
                        groupBase + 2U * kHeadDim],
                    ConvSourceHalf()[
                        groupBase + 3U * kHeadDim],
                    static_cast<half>(0.0f),
                    kHeadDim);
            }
        }
        PrepareCopyIn();
        if (recurrentMode_ == 19U) {
            constexpr uint16_t rowBlocks =
                kHeadDim * sizeof(half) / 32U;
            constexpr uint16_t qkSourceStride =
                (kKeyDim - kHeadDim) *
                    sizeof(half) / 32U;
            constexpr uint16_t destinationStride =
                (kConvTileCount - kHeadDim) *
                    sizeof(half) / 32U;
            const DataCopyParams qkRows(
                2U,
                rowBlocks,
                qkSourceStride,
                destinationStride);
            const DataCopyParams valueRows(
                2U,
                rowBlocks,
                0U,
                destinationStride);
            const uint32_t qBase = keyHead * kHeadDim;
            const uint32_t valueBase =
                2U * kKeyDim +
                2U * keyHead * kHeadDim;
            DataCopy(
                ConvSourceHalf()[3U * kHeadDim],
                mixedGm_[step * kConvDim + qBase],
                qkRows);
            DataCopy(
                ConvSourceHalf()[
                    2U * kConvTileCount +
                    3U * kHeadDim],
                mixedGm_[step * kConvDim + valueBase],
                valueRows);
        } else {
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t channelBase =
                    ConvChannelBase(keyHead, group);
                const uint32_t groupBase =
                    group * kConvTileCount;
                DataCopy(
                    ConvSourceHalf()[
                        groupBase + 3U * kHeadDim],
                    mixedGm_[
                        step * kConvDim + channelBase],
                    kHeadDim);
            }
        }
        FinishCopyIn();
        Cast(
            ConvSourceFloat(),
            ConvSourceHalf(),
            RoundMode::CAST_NONE,
            kConvBatchCount);
        FenceAll();
    }

    __aicore__ inline void StoreResidentConvState(uint32_t keyHead)
    {
        PrepareCopyOut();
        if (recurrentMode_ == 19U) {
            constexpr uint16_t rowBlocks =
                kHeadDim * sizeof(half) / 32U;
            constexpr uint16_t destinationStride =
                (kConvDim - kHeadDim) *
                    sizeof(half) / 32U;
            const DataCopyParams tapRows(
                static_cast<uint16_t>(kConvWidth),
                rowBlocks,
                0U,
                destinationStride);
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t channelBase =
                    ConvChannelBase(keyHead, group);
                const uint32_t groupBase =
                    group * kConvTileCount;
                DataCopy(
                    convOutGm_[channelBase],
                    ConvSourceHalf()[groupBase],
                    tapRows);
            }
        } else {
            for (uint32_t group = 0;
                 group < kConvGroupCount; ++group) {
                const uint32_t channelBase =
                    ConvChannelBase(keyHead, group);
                const uint32_t groupBase =
                    group * kConvTileCount;
                for (uint32_t tap = 0; tap < kConvWidth;
                     ++tap) {
                    DataCopy(
                        convOutGm_[
                            tap * kConvDim + channelBase],
                        ConvSourceHalf()[
                            groupBase + tap * kHeadDim],
                        kHeadDim);
                }
            }
        }
        FinishCopyOut();
    }

    __aicore__ inline void PrepareConvStep(
        uint32_t step,
        uint32_t keyHead)
    {
        PrepareCopyIn();
        for (uint32_t group = 0; group < kConvGroupCount; ++group) {
            const uint32_t channelBase = ConvChannelBase(keyHead, group);
            const uint32_t groupBase = group * kConvTileCount;
            for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
                const uint32_t localBase =
                    groupBase + tap * kHeadDim;
                if (tap < 3U) {
                    const uint32_t source =
                        (tap + 1U) * kConvDim + channelBase;
                    if (step == 0U) {
                        DataCopy(
                            ConvSourceHalf()[localBase],
                            convInGm_[source],
                            kHeadDim);
                    } else {
                        DataCopy(
                            ConvSourceHalf()[localBase],
                            convOutGm_[source],
                            kHeadDim);
                    }
                } else {
                    DataCopy(
                        ConvSourceHalf()[localBase],
                        mixedGm_[step * kConvDim + channelBase],
                        kHeadDim);
                }
                DataCopy(
                    ConvWeightHalf()[localBase],
                    convWeightGm_[tap * kConvDim + channelBase],
                    kHeadDim);
            }
        }
        FinishCopyIn();

        PrepareCopyOut();
        for (uint32_t group = 0; group < kConvGroupCount; ++group) {
            const uint32_t channelBase = ConvChannelBase(keyHead, group);
            const uint32_t groupBase = group * kConvTileCount;
            for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
                DataCopy(
                    convOutGm_[tap * kConvDim + channelBase],
                    ConvSourceHalf()[
                        groupBase + tap * kHeadDim],
                    kHeadDim);
            }
        }
        FinishCopyOut();

        Cast(
            ConvSourceFloat(),
            ConvSourceHalf(),
            RoundMode::CAST_NONE,
            kConvBatchCount);
        Cast(
            ConvWeightFloat(),
            ConvWeightHalf(),
            RoundMode::CAST_NONE,
            kConvBatchCount);
        FenceAll();
    }

    __aicore__ inline void ActivatePreparedConvGroup(
        uint32_t group,
        LocalTensor<float> result)
    {
        const uint32_t groupBase = group * kConvTileCount;
        Duplicate(Accum(), 0.0f, kHeadDim);
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            const uint32_t localBase =
                groupBase + tap * kHeadDim;
            Mul(
                Tmp(),
                ConvSourceFloat()[localBase],
                ConvWeightFloat()[localBase],
                kHeadDim);
            Add(Accum(), Accum(), Tmp(), kHeadDim);
        }
        FenceAll();
        Muls(Tmp(), Accum(), -1.0f, kHeadDim);
        Exp(Tmp(), Tmp(), kHeadDim);
        Adds(Tmp(), Tmp(), 1.0f, kHeadDim);
        Reciprocal(Tmp(), Tmp(), kHeadDim);
        Mul(Tmp(), Accum(), Tmp(), kHeadDim);
        FenceAll();
        Cast(BfQuant(), Tmp(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        Cast(result, BfQuant(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void ActivatePreparedConvGroups()
    {
        constexpr uint32_t activationCount =
            kConvGroupCount * kHeadDim;
        LocalTensor<float> activation = UpdateTile();
        LocalTensor<float> sigmoid =
            UpdateTile()[activationCount];

        // Preserve each group's four-tap accumulation order, but retain all
        // four accumulators so the elementwise SiLU sequence can issue once
        // over 512 elements instead of four times over 128 elements.
        for (uint32_t group = 0; group < kConvGroupCount; ++group) {
            const uint32_t groupBase = group * kConvTileCount;
            Duplicate(Accum(), 0.0f, kHeadDim);
            for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
                const uint32_t localBase =
                    groupBase + tap * kHeadDim;
                Mul(
                    Tmp(),
                    ConvSourceFloat()[localBase],
                    ConvWeightFloat()[localBase],
                    kHeadDim);
                Add(Accum(), Accum(), Tmp(), kHeadDim);
            }
            FenceAll();
            Adds(
                activation[group * kHeadDim],
                Accum(),
                0.0f,
                kHeadDim);
            FenceAll();
        }

        Muls(sigmoid, activation, -1.0f, activationCount);
        Exp(sigmoid, sigmoid, activationCount);
        Adds(sigmoid, sigmoid, 1.0f, activationCount);
        Reciprocal(sigmoid, sigmoid, activationCount);
        Mul(sigmoid, activation, sigmoid, activationCount);
        FenceAll();
        Cast(
            OuterPack(),
            sigmoid,
            RoundMode::CAST_RINT,
            activationCount);
        FenceAll();

        // Q/K are adjacent in OuterPack and in their FP32 destinations.
        Cast(
            Q(),
            OuterPack(),
            RoundMode::CAST_NONE,
            2U * kHeadDim);
        FenceAll();
    }

    __aicore__ inline void ConvGroup(uint32_t step, uint32_t channelBase, LocalTensor<float> result)
    {
        // Stage all four taps before any cache row is overwritten. Sources
        // and weights keep the same tap-major FP16 boundaries as the original
        // per-tap loop.
        PrepareCopyIn();
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            if (tap < 3U) {
                const uint32_t source = (tap + 1U) * kConvDim + channelBase;
                if (step == 0U) {
                    DataCopy(
                        ConvSourceHalf()[tap * kHeadDim],
                        convInGm_[source],
                        kHeadDim);
                } else {
                    DataCopy(
                        ConvSourceHalf()[tap * kHeadDim],
                        convOutGm_[source],
                        kHeadDim);
                }
            } else {
                DataCopy(
                    ConvSourceHalf()[tap * kHeadDim],
                    mixedGm_[step * kConvDim + channelBase],
                    kHeadDim);
            }
            DataCopy(
                ConvWeightHalf()[tap * kHeadDim],
                convWeightGm_[tap * kConvDim + channelBase],
                kHeadDim);
        }
        FinishCopyIn();

        // Commit the shifted cache in one MTE3 lifetime.
        PrepareCopyOut();
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            DataCopy(
                convOutGm_[tap * kConvDim + channelBase],
                ConvSourceHalf()[tap * kHeadDim],
                kHeadDim);
        }
        FinishCopyOut();

        Cast(
            ConvSourceFloat(),
            ConvSourceHalf(),
            RoundMode::CAST_NONE,
            kConvTileCount);
        Cast(
            ConvWeightFloat(),
            ConvWeightHalf(),
            RoundMode::CAST_NONE,
            kConvTileCount);
        FenceAll();
        Duplicate(Accum(), 0.0f, kHeadDim);
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            Mul(
                Tmp(),
                ConvSourceFloat()[tap * kHeadDim],
                ConvWeightFloat()[tap * kHeadDim],
                kHeadDim);
            Add(Accum(), Accum(), Tmp(), kHeadDim);
        }
        FenceAll();
        // SiLU(x) = x / (1 + exp(-x)).  Spell this out with base vector
        // intrinsics because the Kirin L311 kernel_api umbrella does not
        // expose the optional Silu helper.
        Muls(Tmp(), Accum(), -1.0f, kHeadDim);
        Exp(Tmp(), Tmp(), kHeadDim);
        Adds(Tmp(), Tmp(), 1.0f, kHeadDim);
        Reciprocal(Tmp(), Tmp(), kHeadDim);
        Mul(Tmp(), Accum(), Tmp(), kHeadDim);
        FenceAll();
        Cast(BfQuant(), Tmp(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        Cast(result, BfQuant(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void Normalize(LocalTensor<float> value, float postScale)
    {
        Mul(Tmp(), value, value, kHeadDim);
        ReduceSum(Reduce(), Tmp(), ReduceWork(), kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float sum = Reduce().GetValue(0);
        Duplicate(Reduce(), sum + kNormEpsilon, kReduceCount);
        Rsqrt(Reduce(), Reduce(), kReduceCount);
        FenceAll();
        const float inverse = Reduce().GetValue(0) * postScale;
        Muls(value, value, inverse, kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline __ubuf__ half *UbHalf(LocalTensor<half> tensor)
    {
        return reinterpret_cast<__ubuf__ half *>(tensor.GetPhyAddr());
    }

    // Gather row-major FP16 UB data into the NZ/fractal L1 layout used by
    // load_cbuf_to_ca/cb.  Burst and stride units are 32-byte blocks.
    __aicore__ inline void StageNdFromUb(
        __cbuf__ half *dst,
        __ubuf__ half *src,
        uint32_t rows,
        uint32_t cols,
        uint32_t srcRowStride,
        uint32_t paddedRows)
    {
        for (uint32_t colBlock = 0; colBlock < cols / kCubeBlock; ++colBlock) {
            copy_ubuf_to_cbuf(
                dst + colBlock * paddedRows * kCubeBlock,
                src + colBlock * kCubeBlock,
                0,
                static_cast<uint16_t>(rows),
                1,
                static_cast<uint16_t>((srcRowStride / kCubeBlock) - 1U),
                0);
        }
    }

    __aicore__ inline void LoadCubeA(
        __cbuf__ half *l1A,
        uint64_t l0A,
        uint32_t paddedM,
        uint32_t paddedK)
    {
        const uint32_t mBlocks = paddedM / kCubeBlock;
        const uint32_t kBlocks = paddedK / kCubeBlock;
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(l0A), l1A,
            0, 0,
            static_cast<uint8_t>(mBlocks),
            static_cast<uint8_t>(kBlocks),
            static_cast<int16_t>(mBlocks),
            static_cast<uint16_t>(mBlocks), false);
    }

    __aicore__ inline void LoadCubeATransposed(
        __cbuf__ half *l1A,
        uint64_t l0A,
        uint32_t sourceRows,
        uint32_t sourceCols)
    {
        const uint32_t sourceMBlocks = sourceRows / kCubeBlock;
        const uint32_t sourceKBlocks = sourceCols / kCubeBlock;
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(l0A), l1A,
            0, 0,
            static_cast<uint8_t>(sourceMBlocks),
            static_cast<uint8_t>(sourceKBlocks),
            static_cast<int16_t>(sourceMBlocks),
            static_cast<uint16_t>(sourceMBlocks), true);
    }

    __aicore__ inline void LoadCubeB(
        __cbuf__ half *l1B,
        uint64_t l0B,
        uint32_t paddedK,
        uint32_t paddedN)
    {
        const uint32_t kBlocks = paddedK / kCubeBlock;
        const uint32_t nBlocks = paddedN / kCubeBlock;
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(l0B), l1B,
            0, 0,
            static_cast<uint8_t>(kBlocks),
            static_cast<uint8_t>(nBlocks),
            static_cast<int16_t>(kBlocks),
            static_cast<uint16_t>(nBlocks), true);
    }

    __aicore__ inline void LoadCubeBTransposed(
        __cbuf__ half *l1B,
        uint64_t l0B,
        uint32_t sourceRows,
        uint32_t sourceCols)
    {
        const uint32_t sourceRowBlocks =
            sourceRows / kCubeBlock;
        const uint32_t sourceColBlocks =
            sourceCols / kCubeBlock;
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(l0B), l1B,
            0, 0,
            static_cast<uint8_t>(sourceRowBlocks),
            static_cast<uint8_t>(sourceColBlocks),
            static_cast<int16_t>(sourceRowBlocks),
            static_cast<uint16_t>(sourceRowBlocks), false);
    }

    __aicore__ inline void CubeMadFix(
        __ubuf__ half *result,
        uint64_t l0A,
        uint64_t l0B,
        uint64_t l0C,
        uint32_t actualM,
        uint32_t k,
        uint32_t n,
        uint32_t paddedM)
    {
        // Always issue the physical M geometry.  The isolated exact-M=1 run
        // compiled but was numerically rejected; FIX alone compacts tails.
        mad(reinterpret_cast<__cc__ half *>(l0C),
            reinterpret_cast<__ca__ half *>(l0A),
            reinterpret_cast<__cb__ half *>(l0B),
            paddedM, k, n, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1ULL));
        copy_matrix_cc_to_ub(
            result, reinterpret_cast<__cc__ half *>(l0C), 0,
            static_cast<int64_t>(n), static_cast<int64_t>(actualM),
            static_cast<int64_t>(n), static_cast<int64_t>(paddedM),
            0, 0, NoQuant, 0, false, true, false);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
    }

    __aicore__ inline void CubeMatvec(
        LocalTensor<half> vector,
        LocalTensor<half> matrix,
        LocalTensor<half> result)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        // Physical A is [16,128], with one valid logical row and 15 rows of
        // explicit zero padding.  This is the accepted DAV-L311 tail path.
        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            vector,
            static_cast<half>(0.0f),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kCubeBlock, kHeadDim, kHeadDim, kCubeBlock);
        StageNdFromUb(
            l1B, UbHalf(matrix), kHeadDim, kHeadDim, kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(l1B, l0B, kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(UbHalf(result), l0A, l0B, l0C,
            1U, kHeadDim, kHeadDim, kCubeBlock);
    }

    __aicore__ inline void CubeMatvecPair(
        LocalTensor<half> firstVector,
        LocalTensor<half> secondVector,
        LocalTensor<half> matrix)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        // Both logical rows share the same physical M16 Cube tile. The FIX
        // result is written back over the now-dead input pack as two
        // contiguous FP16 rows.
        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            firstVector,
            static_cast<half>(0.0f),
            kHeadDim);
        Adds(
            OuterPack()[kHeadDim],
            secondVector,
            static_cast<half>(0.0f),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kCubeBlock, kHeadDim,
            kHeadDim, kCubeBlock);
        StageNdFromUb(
            l1B, UbHalf(matrix), kHeadDim, kHeadDim,
            kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(l1B, l0B, kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(UbHalf(OuterPack()), l0A, l0B, l0C,
            2U, kHeadDim, kHeadDim, kCubeBlock);
    }

    __aicore__ inline void CubeMatvecValuePair(
        LocalTensor<half> vector,
        LocalTensor<half> firstMatrix,
        LocalTensor<half> secondMatrix)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;
        constexpr uint32_t pairDim = 2U * kHeadDim;

        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            vector,
            static_cast<half>(0.0f),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kCubeBlock, kHeadDim,
            kHeadDim, kCubeBlock);
        StageNdFromUb(
            l1B, UbHalf(firstMatrix), kHeadDim, kHeadDim,
            kHeadDim, kHeadDim);
        StageNdFromUb(
            l1B + kStatePerHead, UbHalf(secondMatrix),
            kHeadDim, kHeadDim, kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(l1B, l0B, kHeadDim, pairDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(UbHalf(OuterPack()), l0A, l0B, l0C,
            1U, kHeadDim, pairDim, kCubeBlock);
    }

    __aicore__ inline void CubeMadValuePair(
        uint64_t l0A,
        uint64_t l0B,
        uint64_t l0C,
        uint32_t k,
        uint32_t n,
        uint32_t paddedM)
    {
        mad(reinterpret_cast<__cc__ half *>(l0C),
            reinterpret_cast<__ca__ half *>(l0A),
            reinterpret_cast<__cb__ half *>(l0B),
            paddedM, k, n, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    }

    __aicore__ inline void CubeOuterProductValuePair()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;
        constexpr uint32_t pairDim = 2U * kHeadDim;

        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            KHalf(),
            static_cast<half>(0.0f),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kCubeBlock, kHeadDim,
            kHeadDim, kCubeBlock);

        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            DeltaPairHalf(),
            static_cast<half>(0.0f),
            pairDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        StageNdFromUb(
            l1B, UbHalf(OuterPack()), 1U, pairDim,
            pairDim, kCubeBlock);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeATransposed(l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(l1B, l0B, kCubeBlock, pairDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadValuePair(l0A, l0B, l0C, 1U, pairDim, kHeadDim);
    }

    __aicore__ inline void ApplyValuePairUpdateFromL0C()
    {
        constexpr uint32_t rowsPerTile = kCubeBlock;
        constexpr uint32_t valuesPerTile = rowsPerTile * kHeadDim;
        constexpr uint32_t nBlocksPerValue = kHeadDim / kCubeBlock;
        constexpr uint32_t mBlocks = kHeadDim / kCubeBlock;
        constexpr uint32_t fractalValues = kCubeBlock * kCubeBlock;
        for (uint32_t row = 0; row < kHeadDim; row += rowsPerTile) {
            const uint32_t mBlock = row / kCubeBlock;
            for (uint32_t valueIndex = 0; valueIndex < 2U;
                 ++valueIndex) {
                if (row != 0U || valueIndex != 0U) {
                    set_flag(
                        PIPE_V, PIPE_FIX, static_cast<event_t>(0));
                    wait_flag(
                        PIPE_V, PIPE_FIX, static_cast<event_t>(0));
                }
                const uint32_t sourceOffset =
                    valueIndex * nBlocksPerValue * mBlocks *
                        fractalValues +
                    mBlock * fractalValues;
                set_loop3_para(static_cast<uint64_t>(1ULL));
                copy_matrix_cc_to_ub(
                    UbHalf(UpdateTileHalf()),
                    reinterpret_cast<__cc__ half *>(0) + sourceOffset,
                    0,
                    static_cast<int64_t>(kHeadDim),
                    static_cast<int64_t>(rowsPerTile),
                    static_cast<int64_t>(kHeadDim),
                    static_cast<int64_t>(kHeadDim),
                    0, 0, NoQuant, 0, false, true, false);
                set_flag(
                    PIPE_FIX, PIPE_V, static_cast<event_t>(0));
                wait_flag(
                    PIPE_FIX, PIPE_V, static_cast<event_t>(0));
                LocalTensor<half> state =
                    valueIndex == 0U ? StateHalf() : LargeHalf();
                Add(
                    state[row * kHeadDim],
                    state[row * kHeadDim],
                    UpdateTileHalf(),
                    valuesPerTile);
            }
        }
        FenceAll();
    }

    __aicore__ inline void CubeOuterProduct()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        // Build one physical [16,128] tile with K in row zero using a vector
        // copy, then transpose it while loading L1->L0A.  The resulting
        // physical [128,16] has K in column zero and avoids 128 scalar
        // GetValue/SetValue pairs per recurrent step.
        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        Adds(
            OuterPack(),
            KHalf(),
            static_cast<half>(0.0f),
            kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kCubeBlock, kHeadDim,
            kHeadDim, kCubeBlock);
        StageNdFromUb(
            l1B, UbHalf(DeltaHalf()), 1U, kHeadDim, kHeadDim, kCubeBlock);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeATransposed(l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(l1B, l0B, kCubeBlock, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(UbHalf(LargeHalf()), l0A, l0B, l0C,
            kHeadDim, 1U, kHeadDim, kHeadDim);
    }

    __aicore__ inline void PrepareLowRankBatch(uint32_t keyHead)
    {
        LoadLowRankBasis(keyHead);
        ProjectLowRankEntryState();
        BuildLowRankGram();
    }

    __aicore__ inline void LoadLowRankBasis(uint32_t keyHead)
    {
        Duplicate(
            LowRankBatchInput(),
            static_cast<half>(0.0f),
            kLowRankBatchCount);
        Duplicate(
            LowRankKHistory(),
            static_cast<half>(0.0f),
            kLowRankHistoryCount);
        FenceAll();
        if (recurrentMode_ == 22U) {
            SyncEvent<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void *>(
                    UbHalf(LowRankBatchInput())),
                reinterpret_cast<__cbuf__ void *>(
                    Mode15L1(kMode22L1BasisHalfOffset)),
                0,
                1,
                static_cast<uint16_t>(
                    kMode22L1BasisCount *
                    sizeof(half) / 32U),
                0,
                0);
            SyncEvent<HardEvent::MTE1_V>();
            SyncEvent<HardEvent::MTE1_MTE3>();
        } else {
            PrepareCopyIn();
            for (uint32_t step = 0; step < steps_; ++step) {
                const uint32_t source =
                    PreparedHalfBase(keyHead, step);
                const uint32_t target =
                    2U * step * kHeadDim;
                DataCopy(
                    LowRankBatchInput()[target],
                    workspaceHalfGm_[source + kHeadDim],
                    kHeadDim);
                DataCopy(
                    LowRankBatchInput()[target + kHeadDim],
                    workspaceHalfGm_[source],
                    kHeadDim);
            }
            FinishCopyIn();
        }
        for (uint32_t step = 0; step < steps_; ++step) {
            Adds(
                LowRankKHistory()[step * kHeadDim],
                LowRankBatchInput()[2U * step * kHeadDim],
                static_cast<half>(0.0f),
                kHeadDim);
        }
        FenceAll();
    }

    __aicore__ inline void ProjectLowRankEntryState()
    {
        Duplicate(
            LowRankDeltaHistory(),
            static_cast<half>(0.0f),
            kLowRankHistoryCount);
        FenceAll();

        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(LowRankBatchInput()),
            kLowRankBatchRows, kHeadDim,
            kHeadDim, kLowRankBatchRows);
        StageNdFromUb(
            l1B, UbHalf(StateHalf()),
            kHeadDim, kHeadDim,
            kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(
            l1A, l0A, kLowRankBatchRows, kHeadDim);
        LoadCubeB(
            l1B, l0B, kHeadDim, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(
            UbHalf(LowRankBatchBase()),
            l0A, l0B, l0C,
            kLowRankBatchRows, kHeadDim,
            kHeadDim, kLowRankBatchRows);
    }

    __aicore__ inline uint32_t LowRankSaveBase(uint32_t keyHead)
    {
        return PreparedHalfBase(keyHead, kLowRankSteps);
    }

    __aicore__ inline void SaveLowRankStatic(uint32_t keyHead)
    {
        const uint32_t base = LowRankSaveBase(keyHead);
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[base],
            LowRankBatchInput(),
            kLowRankBatchCount);
        DataCopy(
            workspaceHalfGm_[base + kLowRankSavedKOffset],
            LowRankKHistory(),
            kLowRankHistoryCount);
        DataCopy(
            workspaceHalfGm_[base + kLowRankSavedGramOffset],
            LowRankGram(),
            kLowRankGramCount);
        FinishCopyOut();
    }

    __aicore__ inline void RestoreLowRankStatic(uint32_t keyHead)
    {
        const uint32_t base = LowRankSaveBase(keyHead);
        PrepareCopyIn();
        DataCopy(
            LowRankBatchInput(),
            workspaceHalfGm_[base],
            kLowRankBatchCount);
        DataCopy(
            LowRankKHistory(),
            workspaceHalfGm_[base + kLowRankSavedKOffset],
            kLowRankHistoryCount);
        DataCopy(
            LowRankGram(),
            workspaceHalfGm_[base + kLowRankSavedGramOffset],
            kLowRankGramCount);
        FinishCopyIn();
    }

    __aicore__ inline void SaveLowRankStaticL1()
    {
        __cbuf__ half *backup =
            reinterpret_cast<__cbuf__ half *>(0) +
            kLowRankL1BackupHalfOffset;
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        copy_ubuf_to_cbuf(
            backup,
            UbHalf(LowRankBatchInput()),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankBatchCount * sizeof(half) / 32U),
            0,
            0);
        copy_ubuf_to_cbuf(
            backup + kLowRankSavedKOffset,
            UbHalf(LowRankKHistory()),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankHistoryCount * sizeof(half) / 32U),
            0,
            0);
        copy_ubuf_to_cbuf(
            backup + kLowRankSavedGramOffset,
            UbHalf(LowRankGram()),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankGramCount * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE3_S>();
    }

    __aicore__ inline void RestoreLowRankStaticL1()
    {
        __cbuf__ half *backup =
            reinterpret_cast<__cbuf__ half *>(0) +
            kLowRankL1BackupHalfOffset;
        FenceAll();
        SyncEvent<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(
                UbHalf(LowRankBatchInput())),
            reinterpret_cast<__cbuf__ void *>(backup),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankBatchCount * sizeof(half) / 32U),
            0,
            0);
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(
                UbHalf(LowRankKHistory())),
            reinterpret_cast<__cbuf__ void *>(
                backup + kLowRankSavedKOffset),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankHistoryCount * sizeof(half) / 32U),
            0,
            0);
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(
                UbHalf(LowRankGram())),
            reinterpret_cast<__cbuf__ void *>(
                backup + kLowRankSavedGramOffset),
            0,
            1,
            static_cast<uint16_t>(
                kLowRankGramCount * sizeof(half) / 32U),
            0,
            0);
        SyncEvent<HardEvent::MTE1_V>();
        SyncEvent<HardEvent::MTE1_MTE3>();
    }

    __aicore__ inline void BuildLowRankGram()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        Duplicate(
            OuterPack(), static_cast<half>(0.0f),
            kOuterPackCount);
        FenceAll();
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(LowRankBatchInput()),
            kLowRankBatchRows, kHeadDim,
            kHeadDim, kLowRankBatchRows);
        for (uint32_t row = 0; row < kLowRankSteps; ++row) {
            StageNdFromUb(
                l1B + row * kCubeBlock,
                UbHalf(LowRankKHistory()[row * kHeadDim]),
                1U, kHeadDim, kHeadDim,
                kLowRankGramWidth);
        }
        for (uint32_t row = kLowRankSteps;
             row < kLowRankGramWidth;
             row += kCubeBlock) {
            StageNdFromUb(
                l1B + row * kCubeBlock,
                UbHalf(OuterPack()),
                kCubeBlock, kHeadDim, kHeadDim,
                kLowRankGramWidth);
        }
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(
            l1A, l0A, kLowRankBatchRows, kHeadDim);
        LoadCubeBTransposed(
            l1B, l0B, kLowRankGramWidth, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(
            UbHalf(LowRankGram()),
            l0A, l0B, l0C,
            kLowRankBatchRows, kHeadDim,
            kLowRankGramWidth, kLowRankBatchRows);
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void CubeMaterializeLowRankState()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(LowRankKHistory()),
            kLowRankSteps, kHeadDim,
            kHeadDim, kCubeBlock);
        StageNdFromUb(
            l1B, UbHalf(LowRankDeltaHistory()),
            kLowRankSteps, kHeadDim,
            kHeadDim, kCubeBlock);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeATransposed(
            l1A, l0A, kCubeBlock, kHeadDim);
        LoadCubeB(
            l1B, l0B, kCubeBlock, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(
            UbHalf(LargeHalf()),
            l0A, l0B, l0C,
            kHeadDim, kLowRankSteps,
            kHeadDim, kHeadDim);
    }

    __aicore__ inline void RecurrentChunkLocalLastT16(
        uint32_t keyHead,
        uint32_t valueIndex,
        uint32_t head)
    {
        float cumulativeDecay = 1.0f;
        for (uint32_t step = 0U; step < steps_; ++step) {
            LoadPreparedStep(keyHead, step, valueIndex);
            const half decay =
                static_cast<half>(Decay().GetValue(head));
            const float beta = Beta().GetValue(head);
            cumulativeDecay *= static_cast<float>(decay);

            Cast(
                Kv(),
                LowRankBatchBase()[
                    2U * step * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                Out(),
                LowRankBatchBase()[
                    (2U * step + 1U) * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                K(),
                LowRankBatchInput()[
                    2U * step * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Cast(
                Q(),
                LowRankBatchInput()[
                    (2U * step + 1U) * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
            Muls(Kv(), Kv(), cumulativeDecay, kHeadDim);
            Muls(Out(), Out(), cumulativeDecay, kHeadDim);
            Mul(Tmp(), Q(), K(), kHeadDim);
            ReduceSum(
                Reduce(), Tmp(), ReduceWork(), kHeadDim);
            FenceAll();

            Sub(Delta(), V(), Kv(), kHeadDim);
            Muls(Delta(), Delta(), beta, kHeadDim);
            Cast(
                DeltaHalf(), Delta(),
                RoundMode::CAST_RINT, kHeadDim);
            const half qDotCurrent =
                static_cast<half>(Reduce().GetValue(0));
            Axpy(
                Out(), DeltaHalf(), qDotCurrent,
                static_cast<int32_t>(kHeadDim));
            if (scaledCoreOutput_) {
                Muls(
                    Out(), Out(),
                    kDecodeOutputRecoveryScale, kHeadDim);
            }
            Cast(
                KvHalf(), Out(),
                RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                coreOutGm_[
                    (step * kHeads + head) * kHeadDim],
                KvHalf(), kHeadDim);
            FinishCopyOut();

            if (step + 1U == steps_) {
                Cast(
                    KHalf(), K(),
                    RoundMode::CAST_RINT, kHeadDim);
                Cast(
                    DeltaHalf(), Delta(),
                    RoundMode::CAST_RINT, kHeadDim);
                FenceAll();
            }
        }

        Muls(
            StateHalf(), StateHalf(),
            static_cast<half>(cumulativeDecay),
            kStatePerHead);
        FenceAll();
        CubeOuterProduct();
        Add(
            StateHalf(), StateHalf(),
            LargeHalf(), kStatePerHead);
        FenceAll();
    }

    __aicore__ inline void RecurrentChunkLowRankT16(
        uint32_t keyHead,
        uint32_t valueIndex,
        uint32_t head)
    {
        if (recurrentMode_ == 8U) {
            PrepareLowRankBatch(keyHead);
        }
        if (fusedGate_) {
            StageFusedGateHead(head);
        }
        float cumulativeDecay = 1.0f;
        for (uint32_t step = 0; step < steps_; ++step) {
            if (recurrentMode_ == 14U) {
                LoadMode14Step(
                    step, valueIndex);
            } else {
                LoadPreparedStep(
                    keyHead, step, valueIndex);
            }
            const uint32_t scalarHead =
                recurrentMode_ == 13U ||
                        recurrentMode_ == 14U ?
                    (head & 15U) : head;
            const half decay =
                static_cast<half>(Decay().GetValue(scalarHead));
            const float beta = Beta().GetValue(scalarHead);
            cumulativeDecay *= static_cast<float>(decay);
            if (step != 0U) {
                Muls(
                    LowRankDeltaHistory(),
                    LowRankDeltaHistory(),
                    decay,
                    step * kHeadDim);
            }

            Cast(
                Kv(),
                LowRankBatchBase()[
                    2U * step * kHeadDim],
                RoundMode::CAST_NONE, kHeadDim);
            Cast(
                Out(),
                LowRankBatchBase()[
                    (2U * step + 1U) * kHeadDim],
                RoundMode::CAST_NONE, kHeadDim);
            Muls(Kv(), Kv(), cumulativeDecay, kHeadDim);
            Muls(Out(), Out(), cumulativeDecay, kHeadDim);
            FenceAll();

            for (uint32_t previous = 0;
                 previous < step; ++previous) {
                const uint32_t offset = previous * kHeadDim;
                // DAV-L311 supports mixed FP16->FP32 Axpy in one vector
                // carrier.  The coefficients and delta history are already
                // FP16 at this contract boundary, so this preserves the
                // formula while replacing Cast + Muls + Add for each prior
                // token with one dst += src * scalar operation.
                const half kDot = LowRankGram().GetValue(
                    2U * step * kLowRankGramWidth + previous);
                Axpy(
                    Kv(),
                    LowRankDeltaHistory()[offset],
                    kDot,
                    static_cast<int32_t>(kHeadDim));
                const half qDot = LowRankGram().GetValue(
                    (2U * step + 1U) * kLowRankGramWidth +
                    previous);
                Axpy(
                    Out(),
                    LowRankDeltaHistory()[offset],
                    qDot,
                    static_cast<int32_t>(kHeadDim));
            }

            Sub(Delta(), V(), Kv(), kHeadDim);
            Muls(Delta(), Delta(), beta, kHeadDim);
            Cast(
                LowRankDeltaHistory()[step * kHeadDim],
                Delta(),
                RoundMode::CAST_RINT, kHeadDim);
            FenceAll();

            const half qDotCurrent = LowRankGram().GetValue(
                (2U * step + 1U) * kLowRankGramWidth + step);
            Axpy(
                Out(),
                LowRankDeltaHistory()[step * kHeadDim],
                qDotCurrent,
                static_cast<int32_t>(kHeadDim));
            if (scaledCoreOutput_) {
                Muls(
                    Out(), Out(),
                    kDecodeOutputRecoveryScale, kHeadDim);
            }
            if (recurrentMode_ == 14U) {
                Cast(
                    Mode14Output()[step * kHeadDim],
                    Out(),
                    RoundMode::CAST_RINT,
                    kHeadDim);
                FenceAll();
            } else {
                Cast(
                    KvHalf(), Out(),
                    RoundMode::CAST_RINT, kHeadDim);
                FenceAll();
                if (fusedGate_) {
                    GateCurrentCore(step);
                } else {
                    PrepareCopyOut();
                    DataCopy(
                        coreOutGm_[
                            (step * kHeads + head) * kHeadDim],
                        KvHalf(), kHeadDim);
                    FinishCopyOut();
                }
            }
        }
        if (recurrentMode_ == 14U) {
            StoreMode14Output(head);
        } else if (fusedGate_) {
            FinalizeFusedGateHead();
            StoreFusedGateHead(head);
        }

        Muls(
            StateHalf(), StateHalf(),
            static_cast<half>(cumulativeDecay),
            kStatePerHead);
        FenceAll();
        CubeMaterializeLowRankState();
        Add(
            StateHalf(), StateHalf(),
            LargeHalf(), kStatePerHead);
        FenceAll();
    }

    __aicore__ inline void RecurrentStepCubeResidentFp16ValuePair(
        uint32_t keyHead,
        uint32_t step,
        uint32_t firstHead,
        uint32_t secondHead)
    {
        const half firstDecay =
            static_cast<half>(Decay().GetValue(firstHead));
        const half secondDecay =
            static_cast<half>(Decay().GetValue(secondHead));
        const float firstBeta = Beta().GetValue(firstHead);
        const float secondBeta = Beta().GetValue(secondHead);

        Muls(StateHalf(), StateHalf(), firstDecay, kStatePerHead);
        Muls(LargeHalf(), LargeHalf(), secondDecay, kStatePerHead);
        FenceAll();
        CubeMatvecValuePair(KHalf(), StateHalf(), LargeHalf());

        Cast(Kv(), OuterPack(), RoundMode::CAST_NONE, kHeadDim);
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), firstBeta, kHeadDim);
        Cast(
            DeltaPairHalf(),
            Delta(),
            RoundMode::CAST_RINT,
            kHeadDim);
        FenceAll();

        LoadPreparedValueOnly(keyHead, step, 1U);
        Cast(
            Kv(),
            OuterPack()[kHeadDim],
            RoundMode::CAST_NONE,
            kHeadDim);
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), secondBeta, kHeadDim);
        Cast(
            DeltaPairHalf()[kHeadDim],
            Delta(),
            RoundMode::CAST_RINT,
            kHeadDim);
        FenceAll();

        CubeOuterProductValuePair();
        ApplyValuePairUpdateFromL0C();

        CubeMatvecValuePair(QHalf(), StateHalf(), LargeHalf());
        if (scaledCoreOutput_) {
            Muls(
                OuterPack(),
                OuterPack(),
                static_cast<half>(kDecodeOutputRecoveryScale),
                2U * kHeadDim);
            FenceAll();
        }
        PrepareCopyOut();
        DataCopy(
            coreOutGm_[(step * kHeads + firstHead) * kHeadDim],
            OuterPack(),
            kHeadDim);
        DataCopy(
            coreOutGm_[(step * kHeads + secondHead) * kHeadDim],
            OuterPack()[kHeadDim],
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepCubeResidentFp16(
        uint32_t step,
        uint32_t head)
    {
        const half decay = static_cast<half>(Decay().GetValue(head));
        const float beta = Beta().GetValue(head);

        // Accuracy-gated mode 5 keeps the state at the same FP16 boundary
        // consumed by both Cube projections.  This removes the two full
        // 128x128 FP32-to-FP16 casts and the FP32 state update per token.
        Muls(StateHalf(), StateHalf(), decay, kStatePerHead);
        FenceAll();
        CubeMatvec(KHalf(), StateHalf(), KvHalf());
        Cast(Kv(), KvHalf(), RoundMode::CAST_NONE, kHeadDim);
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), beta, kHeadDim);
        Cast(DeltaHalf(), Delta(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        CubeOuterProduct();
        Add(
            StateHalf(),
            StateHalf(),
            LargeHalf(),
            kStatePerHead);
        FenceAll();

        if (scaledCoreOutput_) {
            Muls(
                QHalf(), QHalf(),
                static_cast<half>(kDecodeOutputRecoveryScale), kHeadDim);
            FenceAll();
        }
        CubeMatvec(QHalf(), StateHalf(), KvHalf());
        PrepareCopyOut();
        DataCopy(
            coreOutGm_[(step * kHeads + head) * kHeadDim],
            KvHalf(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepCubeResidentFp16Pair(
        uint32_t step,
        uint32_t head)
    {
        const half decay = static_cast<half>(Decay().GetValue(head));
        const float beta = Beta().GetValue(head);

        // Project K and Q against the same decayed FP16 state in one physical
        // M16 Cube tile. The state update remains the mode-5 FP16 outer
        // product. Algebra then reconstructs Q*state' as
        // Q*state_decay + (Q.K)*delta, avoiding the third Cube launch.
        Muls(StateHalf(), StateHalf(), decay, kStatePerHead);
        FenceAll();
        CubeMatvecPair(KHalf(), QHalf(), StateHalf());
        Cast(Kv(), OuterPack(), RoundMode::CAST_NONE, kHeadDim);
        Cast(
            Out(),
            OuterPack()[kHeadDim],
            RoundMode::CAST_NONE,
            kHeadDim);
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), beta, kHeadDim);
        Cast(DeltaHalf(), Delta(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        CubeOuterProduct();
        Add(
            StateHalf(),
            StateHalf(),
            LargeHalf(),
            kStatePerHead);
        FenceAll();

        Cast(Q(), QHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(K(), KHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(Delta(), DeltaHalf(), RoundMode::CAST_NONE, kHeadDim);
        Mul(Tmp(), Q(), K(), kHeadDim);
        ReduceSum(Reduce(), Tmp(), ReduceWork(), kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float qDotK = Reduce().GetValue(0);
        Muls(Tmp(), Delta(), qDotK, kHeadDim);
        Add(Out(), Out(), Tmp(), kHeadDim);
        if (scaledCoreOutput_) {
            Muls(
                Out(), Out(),
                kDecodeOutputRecoveryScale, kHeadDim);
        }
        Cast(KvHalf(), Out(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        PrepareCopyOut();
        DataCopy(
            coreOutGm_[(step * kHeads + head) * kHeadDim],
            KvHalf(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepCubeResident(
        uint32_t step,
        uint32_t head)
    {
        const float decay = Decay().GetValue(head);
        const float beta = Beta().GetValue(head);

        Muls(State(), State(), decay, kStatePerHead);
        Cast(LargeHalf(), State(), RoundMode::CAST_RINT, kStatePerHead);
        if (recurrentMode_ != 3U && recurrentMode_ != 4U) {
            Cast(QHalf(), Q(), RoundMode::CAST_RINT, kHeadDim);
            Cast(KHalf(), K(), RoundMode::CAST_RINT, kHeadDim);
        }
        FenceAll();

        if (recurrentMode_ == 4U) {
            CubeMatvecPair(KHalf(), QHalf(), LargeHalf());
            Cast(Kv(), OuterPack(), RoundMode::CAST_NONE, kHeadDim);
            Cast(
                Out(),
                OuterPack()[kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
        } else {
            CubeMatvec(KHalf(), LargeHalf(), KvHalf());
            Cast(Kv(), KvHalf(), RoundMode::CAST_NONE, kHeadDim);
        }
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), beta, kHeadDim);
        Cast(DeltaHalf(), Delta(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        CubeOuterProduct();
        for (uint32_t offset = 0; offset < kStatePerHead; offset += kUpdateTileCount) {
            Cast(UpdateTile(), LargeHalf()[offset], RoundMode::CAST_NONE, kUpdateTileCount);
            Add(State()[offset], State()[offset], UpdateTile(), kUpdateTileCount);
        }
        FenceAll();

        if (recurrentMode_ == 4U) {
            // state' = state_decay + K*delta. Reuse the Q projection computed
            // with the K projection above, then apply the rank-one correction
            // (Q.K)*delta. This skips one full state FP16 cast, L1 stage and
            // Cube launch. The public FP32 state remains on the exact mode3
            // path; only core_attn_out crosses this verifier-only accuracy
            // gate because the exact path rounds state' before its last Cube.
            Cast(Q(), QHalf(), RoundMode::CAST_NONE, kHeadDim);
            Cast(K(), KHalf(), RoundMode::CAST_NONE, kHeadDim);
            Cast(Delta(), DeltaHalf(), RoundMode::CAST_NONE, kHeadDim);
            Mul(Tmp(), Q(), K(), kHeadDim);
            ReduceSum(Reduce(), Tmp(), ReduceWork(), kHeadDim);
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float qDotK = Reduce().GetValue(0);
            Muls(Tmp(), Delta(), qDotK, kHeadDim);
            Add(Out(), Out(), Tmp(), kHeadDim);
            if (scaledCoreOutput_) {
                Muls(
                    Out(), Out(),
                    kDecodeOutputRecoveryScale, kHeadDim);
            }
            Cast(KvHalf(), Out(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
        } else {
            Cast(LargeHalf(), State(), RoundMode::CAST_RINT, kStatePerHead);
            FenceAll();
            if (scaledCoreOutput_) {
                Muls(
                    QHalf(), QHalf(),
                    static_cast<half>(kDecodeOutputRecoveryScale), kHeadDim);
                FenceAll();
            }
            CubeMatvec(QHalf(), LargeHalf(), KvHalf());
        }

        PrepareCopyOut();
        DataCopy(coreOutGm_[(step * kHeads + head) * kHeadDim], KvHalf(), kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepCube(uint32_t step, uint32_t head)
    {
        const uint32_t stateBase = head * kStatePerHead;
        PrepareCopyIn();
        if (step == 0U) {
            DataCopy(State(), recurrentInGm_[stateBase], kStatePerHead);
        } else {
            DataCopy(State(), recurrentOutGm_[stateBase], kStatePerHead);
        }
        FinishCopyIn();
        RecurrentStepCubeResident(step, head);
        PrepareCopyOut();
        DataCopy(recurrentOutGm_[stateBase], State(), kStatePerHead);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepVector(uint32_t step, uint32_t head)
    {
        const uint32_t stateBase = head * kStatePerHead;
        PrepareCopyIn();
        if (step == 0U) {
            DataCopy(State(), recurrentInGm_[stateBase], kStatePerHead);
        } else {
            DataCopy(State(), recurrentOutGm_[stateBase], kStatePerHead);
        }
        FinishCopyIn();
        const float decay = Decay().GetValue(head);
        const float beta = Beta().GetValue(head);
        Muls(State(), State(), decay, kStatePerHead);
        Duplicate(Kv(), 0.0f, kHeadDim);

        // kv_mem[v] = sum_k state[k,v] * key[k]
        for (uint32_t row = 0; row < kHeadDim; ++row) {
            const float key = K().GetValue(row);
            Muls(Tmp(), State()[row * kHeadDim], key, kHeadDim);
            Add(Kv(), Kv(), Tmp(), kHeadDim);
        }
        FenceAll();
        Sub(Delta(), V(), Kv(), kHeadDim);
        Muls(Delta(), Delta(), beta, kHeadDim);

        // state[k,v] += key[k] * delta[v]
        for (uint32_t row = 0; row < kHeadDim; ++row) {
            const float key = K().GetValue(row);
            Muls(Tmp(), Delta(), key, kHeadDim);
            Add(State()[row * kHeadDim], State()[row * kHeadDim], Tmp(), kHeadDim);
        }
        FenceAll();

        // out[v] = sum_k state[k,v] * query[k]
        Duplicate(Out(), 0.0f, kHeadDim);
        for (uint32_t row = 0; row < kHeadDim; ++row) {
            const float query = Q().GetValue(row);
            Muls(Tmp(), State()[row * kHeadDim], query, kHeadDim);
            Add(Out(), Out(), Tmp(), kHeadDim);
        }
        FenceAll();
        if (scaledCoreOutput_) {
            Muls(Out(), Out(), kDecodeOutputRecoveryScale, kHeadDim);
            FenceAll();
        }
        Cast(BfQuant(), Out(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        PrepareCopyOut();
        DataCopy(coreOutGm_[(step * kHeads + head) * kHeadDim], BfQuant(), kHeadDim);
        FinishCopyOut();
        PrepareCopyOut();
        DataCopy(recurrentOutGm_[stateBase], State(), kStatePerHead);
        FinishCopyOut();
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> mixedGm_;
    GlobalTensor<half> aGm_;
    GlobalTensor<half> bGm_;
    GlobalTensor<half> convInGm_;
    GlobalTensor<half> convWeightGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<half> dtBiasGm_;
    GlobalTensor<float> recurrentInGm_;
    GlobalTensor<half> recurrentPackedInGm_;
    GlobalTensor<half> coreOutGm_;
    GlobalTensor<half> convOutGm_;
    GlobalTensor<float> recurrentOutGm_;
    GlobalTensor<half> recurrentPackedOutGm_;
    GlobalTensor<half> workspaceHalfGm_;
    GlobalTensor<float> workspaceFloatGm_;
    GlobalTensor<half> gateZGm_;
    GlobalTensor<half> normWeightGm_;
    GlobalTensor<half> gatedOutGm_;
    uint32_t steps_;
    uint32_t physicalSteps_;
    uint32_t validSteps_;
    uint32_t recurrentMode_;
    bool scaledCoreOutput_;
    bool fusedGate_;
};

extern "C" __global__ __aicore__ void qwen35_gdn_decode(
    GM_ADDR mixedQkv,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR convStateIn,
    GM_ADDR convWeight,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR recurrentStateIn,
    GM_ADDR coreAttnOut,
    GM_ADDR convStateOut,
    GM_ADDR recurrentStateOut,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35GdnDecode op;
    op.Init(
        mixedQkv,
        a,
        b,
        convStateIn,
        convWeight,
        aLog,
        dtBias,
        recurrentStateIn,
        coreAttnOut,
        convStateOut,
        recurrentStateOut,
        workspace,
        tilingData.steps,
        tilingData.recurrentMode,
        tilingData.coreScaleLog2);
    op.Process();
}

extern "C" __global__ __aicore__ void qwen35_gdn_decode_padded(
    GM_ADDR mixedQkv,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR convStateIn,
    GM_ADDR convWeight,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR recurrentStateIn,
    GM_ADDR validStepsCarrier,
    GM_ADDR coreAttnOut,
    GM_ADDR convStateOut,
    GM_ADDR recurrentStateOut,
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
    uint32_t validSteps = 0U;
    if ((rawBits & 0x8000U) == 0U &&
        exponent >= 15U && exponent <= 19U) {
        const uint32_t significand = 1024U + (rawBits & 0x03ffU);
        const uint32_t shift = 25U - exponent;
        const uint32_t fractionalMask = (1U << shift) - 1U;
        if ((significand & fractionalMask) == 0U) {
            validSteps = significand >> shift;
        }
    }
    for (uint32_t lane = 1U; lane < 16U; ++lane) {
        if (static_cast<uint32_t>(validStepsGm.GetValue(lane)) != rawBits) {
            validSteps = 0U;
        }
    }
    KernelQwen35GdnDecode op;
    op.InitPadded(
        mixedQkv,
        a,
        b,
        convStateIn,
        convWeight,
        aLog,
        dtBias,
        recurrentStateIn,
        coreAttnOut,
        convStateOut,
        recurrentStateOut,
        workspace,
        tilingData.steps,
        validSteps,
        tilingData.recurrentMode,
        tilingData.coreScaleLog2);
    op.Process();
}

extern "C" __global__ __aicore__ void
qwen35_gdn_decode_rms_norm_gate_h128(
    GM_ADDR mixedQkv,
    GM_ADDR a,
    GM_ADDR b,
    GM_ADDR convStateIn,
    GM_ADDR convWeight,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR recurrentStateIn,
    GM_ADDR gateZ,
    GM_ADDR normWeight,
    GM_ADDR gatedOutput,
    GM_ADDR convStateOut,
    GM_ADDR recurrentStateOut,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35GdnDecode op;
    op.InitGated(
        mixedQkv,
        a,
        b,
        convStateIn,
        convWeight,
        aLog,
        dtBias,
        recurrentStateIn,
        gateZ,
        normWeight,
        gatedOutput,
        convStateOut,
        recurrentStateOut,
        workspace,
        tilingData.steps,
        tilingData.recurrentMode,
        tilingData.coreScaleLog2);
    op.Process();
}
