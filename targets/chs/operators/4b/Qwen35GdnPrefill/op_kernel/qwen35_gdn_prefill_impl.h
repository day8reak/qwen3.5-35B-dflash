#pragma once

#include "kernel_operator.h"

using namespace AscendC;

// E3 keeps P0 sequential FP32-vector recurrence as mode 0, the E2-qualified
// physical-M16 recurrent Cube schedule as mode 1, and stages true chunk
// execution as mode 2. Persistent state, decay, and state accumulation remain
// FP32. Production builds use chunk 64. Explicit comparison builds may select
// chunk 32 or 16 without changing the operator tensor ABI or inserting a
// token-recurrent loop into the chunk body. Every later chunk reuses scratch
// only after the previous chunk's state/cache/output are committed.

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
constexpr float kNormEpsilon = 1.0e-6f;
constexpr float kQueryScale = 0.08838834764831845f;  // 1/sqrt(128)
// DAV-L311 physically flushes FP16 L0C subnormal results.  For the mode2
// true-chunk path, carry the final core output to the paired H128 RMSNorm at an exact
// 2^10 scale.  The paired RMSNorm scales epsilon by 2^20, so its normalized
// result and every external graph scale are unchanged while subnormal core
// values cross the physical FP16 boundary as normal values.
constexpr float kChunkOutputRecoveryScale = 1024.0f;
constexpr MicroAPI::CastTrait kChunkBetaF16ToF32 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kChunkBetaF32ToF16 = {
    MicroAPI::RegLayout::ZERO,
    MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT};

// Mode2 build-locked chunk/workspace contract. Workspace offsets are in half
// elements unless explicitly named Float.  One logical key-head block owns a
// disjoint 256-KiB slot; its two value heads reuse the scratch sequentially.
#ifndef QWEN35_GDN_EXPERIMENT_CHUNK_SIZE
#define QWEN35_GDN_EXPERIMENT_CHUNK_SIZE 64
#endif
constexpr uint32_t kChunk =
    static_cast<uint32_t>(QWEN35_GDN_EXPERIMENT_CHUNK_SIZE);
static_assert(
    kChunk == 16U || kChunk == 32U || kChunk == 64U,
    "Qwen35GdnPrefill true chunk size must be 16, 32, or 64");
#ifndef QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2
#define QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2 0
#endif
constexpr uint32_t kChunkStateUpdateScaleLog2 =
    static_cast<uint32_t>(
        QWEN35_GDN_EXPERIMENT_STATE_UPDATE_SCALE_LOG2);
static_assert(
    kChunkStateUpdateScaleLog2 == 0U ||
    kChunkStateUpdateScaleLog2 == 10U,
    "Qwen35GdnPrefill state-update scale log2 must be 0 or 10");
constexpr float kChunkStateUpdateScale =
    kChunkStateUpdateScaleLog2 == 10U ? 1024.0f : 1.0f;
constexpr float kChunkStateUpdateInverseScale =
    kChunkStateUpdateScaleLog2 == 10U ? (1.0f / 1024.0f) : 1.0f;
constexpr uint32_t kChunkMatrixCount = kChunk * kHeadDim;
constexpr uint32_t kChunkCorrectionCount = kChunk * kChunk;
constexpr uint32_t kChunkSlotHalfCount = 131072;  // 256 KiB.
constexpr uint32_t kChunkQueryOffset = 0;
constexpr uint32_t kChunkKeyOffset = 16384;
constexpr uint32_t kChunkValue0Offset = 32768;
constexpr uint32_t kChunkValue1Offset = 49152;
// Each block owns two contiguous gate arrays. The scalar stores execute before
// the board-qualified row-tiled convolution and let the recurrent phase load
// one build-locked chunk without row-times-stride scalar addressing.
constexpr uint32_t kChunkG0FloatOffset = 32768;  // 131072 bytes / 4.
constexpr uint32_t kChunkG1FloatOffset = 32896;
constexpr uint32_t kChunkBeta0Offset = 66048;
constexpr uint32_t kChunkBeta1Offset = 66176;
// Exact cumulative/exp gate spill carriers live in the unused slot header.
// Float offsets map to half offsets [66240,66496), below scratch base 67584.
constexpr uint32_t kChunkExpG0FloatOffset = 33120;
constexpr uint32_t kChunkExpG1FloatOffset = 33184;
constexpr uint32_t kChunkScratchBase = 67584;
constexpr uint32_t kChunkKbOffset = 0;
constexpr uint32_t kChunkVbOffset = kChunkKbOffset + kChunkMatrixCount;
constexpr uint32_t kChunkTransformOffset = kChunkVbOffset + kChunkMatrixCount;
constexpr uint32_t kChunkValueTOffset = kChunkTransformOffset + kChunkCorrectionCount;
constexpr uint32_t kChunkKCumOffset = kChunkValueTOffset + kChunkMatrixCount;
constexpr uint32_t kChunkQkOffset = kChunkKCumOffset + kChunkMatrixCount;
constexpr uint32_t kChunkVNewOffset = kChunkQkOffset + kChunkCorrectionCount;
constexpr uint32_t kChunkTempOffset = kChunkVNewOffset + kChunkMatrixCount;
constexpr uint32_t kChunkScratchUsed = kChunkTempOffset + kChunkMatrixCount;

// DAV-L311 reserves [112,120) KiB as TMP_UB for library implementations.
// TPipe accepts TOTAL_UB_SIZE, so keep every mode2-owned byte below the
// stricter TOTAL_VEC_LOCAL_SIZE boundary explicitly.
constexpr uint32_t kChunkVecLocalBytes = 114688;
constexpr uint32_t kChunkMatrixFOffset = 65536;
constexpr uint32_t kChunkResultHalfOffset = 81920;
constexpr uint32_t kChunkAuxHalfOffset = 98304;
constexpr uint32_t kChunkScalarOffset = kChunkAuxHalfOffset;
constexpr uint32_t kChunkUbBytes = kChunkVecLocalBytes;
constexpr uint32_t kChunkLargeHalfOffset = 65536;
constexpr uint32_t kChunkStateResultHalfOffset = 98304;
constexpr uint32_t kChunkL1BOffset = 32768;  // half elements; 64 KiB.
// Mode2 staging overlays the same UB before the recurrent chunk phase.  One
// chunk-by-128 group is convolved across all time rows at once, replacing the
// CAModel-hostile step/tap sequence of tiny vector and MTE transactions.
constexpr uint32_t kChunkBatchAccumOffset = 0;
constexpr uint32_t kChunkBatchSourceOffset = 32768;
constexpr uint32_t kChunkBatchTempOffset = 65536;
constexpr uint32_t kChunkBatchHalfOffset = 98304;
// Once the input tile has been converted to FP32, its FP16 carrier is dead for
// the current tap and safely stages the FP32/FP16 convolution weights.
constexpr uint32_t kChunkBatchWeightOffset = kChunkBatchHalfOffset;
constexpr uint32_t kChunkBatchWeightHalfOffset = kChunkBatchWeightOffset + 512;
// Recurrent scalar scratch phase-overlays ChunkAuxHalf. Full matrix results
// are spilled exactly to the existing block-owned GM workspace before reuse.
constexpr uint32_t kChunkBetaUbOffset = kChunkScalarOffset + 1792;
constexpr uint32_t kChunkSmallHalf0Offset = kChunkScalarOffset + 1920;
constexpr uint32_t kChunkSmallHalf1Offset = kChunkScalarOffset + 2176;
constexpr uint32_t kChunkRowBlocks = kHeadDim * sizeof(half) / 32U;
constexpr uint32_t kChunkInputRowBlocks = kConvDim * sizeof(half) / 32U;
// The final state update no longer needs g/row/vector scratch.  Reuse the
// qualified single-head probe's final 8-KiB scalar region for one FP32 tile,
// keeping it disjoint from the 32-KiB FP16 W^T@V result at [64,96) KiB.
constexpr uint32_t kChunkUpdateTileOffset = kChunkScalarOffset;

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
// Cube scratch starts after the scalar/conv working set.  The same schedule
// has independent microprobe and E2 integration evidence on DAV-L311.
constexpr uint32_t kLargeHalfOffset = 73728;
constexpr uint32_t kOuterPackOffset = kLargeHalfOffset + kStatePerHead * sizeof(half);
constexpr uint32_t kUpdateTileOffset = kOuterPackOffset + kOuterPackCount * sizeof(half);
constexpr uint32_t kUbBytes = kUpdateTileOffset + kUpdateTileCount * sizeof(float);
constexpr uint32_t kL1BOffset = 4096;  // half elements; 8 KiB aligned.

static_assert(kSmallBfOffset + 64 <= kLargeHalfOffset,
    "Qwen35GdnPrefill scalar/conv scratch overlaps Cube matrix scratch");
static_assert(kUbBytes == 118784, "Qwen35GdnPrefill Cube UB layout changed unexpectedly");
static_assert(kUbBytes <= 122880, "Qwen35GdnPrefill exceeds Kirin9030 usable UB");
static_assert(kStatePerHead * sizeof(half) <= 32768, "Qwen35GdnPrefill L0B overflow");
static_assert(kStatePerHead * sizeof(float) <= 65536, "Qwen35GdnPrefill L0C overflow");
static_assert((kStateOffset % 32) == 0 && (kSmallBfOffset % 32) == 0, "UB offsets must be aligned");
static_assert(kChunkScratchBase + kChunkScratchUsed <= kChunkSlotHalfCount,
    "Qwen35GdnPrefill mode2 workspace slot overflow");
static_assert(kChunkUbBytes == kChunkVecLocalBytes,
    "Qwen35GdnPrefill mode2 must stop at DAV-L311 TMP_UB_OFFSET");
static_assert(kChunkStateResultHalfOffset + kChunkMatrixCount * sizeof(half) <=
    kChunkVecLocalBytes, "Qwen35GdnPrefill mode2 matrix exceeds vector-local UB");
static_assert(kChunkBatchWeightHalfOffset + kHeadDim * sizeof(half) <= kChunkUbBytes,
    "Qwen35GdnPrefill mode2 batched staging exceeds vector-local UB");
static_assert(kChunkSmallHalf1Offset + kHeadDim * sizeof(half) <= kChunkUbBytes,
    "Qwen35GdnPrefill mode2 scalar scratch exceeds vector-local UB");
static_assert(kChunkUpdateTileOffset + kUpdateTileCount * sizeof(float) <= kChunkUbBytes,
    "Qwen35GdnPrefill mode2 update tile exceeds vector-local UB");
}  // namespace

class KernelQwen35GdnPrefill {
public:
    __aicore__ inline KernelQwen35GdnPrefill() {}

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
        uint32_t validSteps,
        uint32_t recurrentMode)
    {
        steps_ = steps;
        validSteps_ = validSteps;
        recurrentMode_ = recurrentMode;
        mixedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(mixedQkv), steps_ * kConvDim);
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a), steps_ * kHeads);
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b), steps_ * kHeads);
        convInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(convStateIn), kConvWidth * kConvDim);
        convWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(convWeight), kConvWidth * kConvDim);
        aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog), kHeads);
        dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(dtBias), kHeads);
        recurrentInGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(recurrentStateIn), kHeads * kStatePerHead);
        coreOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(coreAttnOut), steps_ * kHeads * kHeadDim);
        convOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(convStateOut), kConvWidth * kConvDim);
        recurrentOutGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(recurrentStateOut), kHeads * kStatePerHead);
        if (recurrentMode_ == 2U) {
            workspaceHalfGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half *>(workspace), 16U * kChunkSlotHalfCount);
            workspaceFloatGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ float *>(workspace), 8U * kChunkSlotHalfCount);
        }
        pipe_.InitBuffer(
            workBuf_,
            recurrentMode_ == 2U ? kChunkUbBytes : kUbBytes);
    }

    __aicore__ inline void Process()
    {
        const uint32_t keyHead = AscendC::GetBlockIdx();
        if (validSteps_ == 0U || validSteps_ > steps_) {
            return;
        }
        if (recurrentMode_ == 2U) {
            // Chunk mode needs at least four valid rows because its final
            // causal-convolution cache is copied from validSteps-4. Any final
            // remainder of one to three rows is deliberately routed by the
            // model scheduler through reusable T1 calls instead.
            const uint32_t finalRemainder = validSteps_ % kChunk;
            if (validSteps_ < kConvWidth ||
                (finalRemainder != 0U &&
                 finalRemainder < kConvWidth)) {
                return;
            }
            uint32_t rowBase = 0U;
            bool readOutputState = false;
            bool readOutputConv = false;
            while (rowBase < validSteps_) {
                const uint32_t remaining = validSteps_ - rowBase;
                const uint32_t chunkRows =
                    remaining < kChunk ? remaining : kChunk;
                ProcessChunk(
                    keyHead,
                    rowBase,
                    chunkRows,
                    readOutputState,
                    readOutputConv);
                rowBase += chunkRows;
                readOutputState = true;
                readOutputConv = true;
                if (rowBase < validSteps_) {
                    // Each chunk writes recurrentOut/convOut/coreOut through
                    // MTE3. The hard-event ledgers inside each store retire
                    // individual writes; this full boundary additionally
                    // prevents scratch reuse or the next chunk's MTE2 reads
                    // from crossing the state/cache handoff.
                    FenceAll();
                }
            }
            if (validSteps_ < steps_) {
                ZeroPaddedCoreRows(keyHead);
            }
            FenceAll();
            return;
        }
        for (uint32_t step = 0; step < validSteps_; ++step) {
            PrepareScalars(step);
            ConvGroup(step, keyHead * kHeadDim, Q());
            ConvGroup(step, kKeyDim + keyHead * kHeadDim, K());
            Normalize(Q(), kQueryScale);
            Normalize(K(), 1.0f);
            for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                ConvGroup(step, 2U * kKeyDim + head * kHeadDim, V());
                if (recurrentMode_ == 1U) {
                    RecurrentStepCube(step, head);
                } else {
                    RecurrentStepVector(step, head);
                }
            }
        }
        FenceAll();
    }

private:
    __aicore__ inline void ZeroPaddedCoreRows(uint32_t keyHead)
    {
        Duplicate(
            ChunkSmallHalf(), static_cast<half>(0.0f), kHeadDim);
        FenceAll();
        for (uint32_t step = validSteps_; step < steps_; ++step) {
            for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                PrepareCopyOut();
                DataCopy(
                    coreOutGm_[(step * kHeads + head) * kHeadDim],
                    ChunkSmallHalf(),
                    kHeadDim);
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
    __aicore__ inline LocalTensor<float> Reduce() { return Local<float>(kReduceCount, kReduceOffset); }
    __aicore__ inline LocalTensor<float> ReduceWork() { return Local<float>(kHeadDim, kReduceWorkOffset); }
    __aicore__ inline LocalTensor<float> A() { return Local<float>(kSmallCount, kAOffset); }
    __aicore__ inline LocalTensor<float> G() { return A(); }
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
    __aicore__ inline LocalTensor<half> LargeHalf()
    {
        return Local<half>(kStatePerHead, kLargeHalfOffset);
    }
    __aicore__ inline LocalTensor<half> OuterPack()
    {
        return Local<half>(kOuterPackCount, kOuterPackOffset);
    }
    __aicore__ inline LocalTensor<float> UpdateTile()
    {
        return Local<float>(kUpdateTileCount, kUpdateTileOffset);
    }

    // Mode2 phase-overlaid UB aliases.  They are never touched by mode0/1.
    __aicore__ inline LocalTensor<float> ChunkMatrixF()
    {
        return Local<float>(kChunkCorrectionCount, kChunkMatrixFOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkResultHalf()
    {
        return Local<half>(kChunkMatrixCount, kChunkResultHalfOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkAuxHalf()
    {
        return Local<half>(kChunkMatrixCount, kChunkAuxHalfOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkIdentityHalf() { return ChunkAuxHalf(); }
    __aicore__ inline LocalTensor<half> ChunkFactorHalf()
    {
        return ChunkAuxHalf()[kChunkCorrectionCount];
    }
    __aicore__ inline LocalTensor<half> ChunkLargeHalf()
    {
        return Local<half>(kStatePerHead, kChunkLargeHalfOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkStateResultHalf()
    {
        return Local<half>(kChunkMatrixCount, kChunkStateResultHalfOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkUpdateTile()
    {
        return Local<float>(kUpdateTileCount, kChunkUpdateTileOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkGcum()
    {
        return Local<float>(kChunk, kChunkScalarOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkExpG()
    {
        return Local<float>(kChunk, kChunkScalarOffset + 256);
    }
    __aicore__ inline LocalTensor<float> ChunkExpRow()
    {
        return Local<float>(kChunk, kChunkScalarOffset + 512);
    }
    __aicore__ inline LocalTensor<float> ChunkVecF0()
    {
        return Local<float>(kHeadDim, kChunkScalarOffset + 768);
    }
    __aicore__ inline LocalTensor<float> ChunkVecF1()
    {
        return Local<float>(kHeadDim, kChunkScalarOffset + 1280);
    }
    __aicore__ inline LocalTensor<half> ChunkSmallHalf()
    {
        return Local<half>(kHeadDim, kChunkSmallHalf0Offset);
    }
    __aicore__ inline LocalTensor<half> ChunkSmallHalf1()
    {
        return Local<half>(kHeadDim, kChunkSmallHalf1Offset);
    }
    __aicore__ inline LocalTensor<half> ChunkBetaHalf()
    {
        return Local<half>(kChunk, kChunkBetaUbOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkBatchAccum()
    {
        return Local<float>(kChunkMatrixCount, kChunkBatchAccumOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkBatchSource()
    {
        return Local<float>(kChunkMatrixCount, kChunkBatchSourceOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkBatchTemp()
    {
        return Local<float>(kChunkMatrixCount, kChunkBatchTempOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkBatchHalf()
    {
        return Local<half>(kChunkMatrixCount, kChunkBatchHalfOffset);
    }
    __aicore__ inline LocalTensor<float> ChunkBatchWeight()
    {
        return Local<float>(kHeadDim, kChunkBatchWeightOffset);
    }
    __aicore__ inline LocalTensor<half> ChunkBatchWeightHalf()
    {
        return Local<half>(kHeadDim, kChunkBatchWeightHalfOffset);
    }

    __aicore__ inline __gm__ half *ChunkPtr(uint32_t relativeHalfOffset)
    {
        return const_cast<__gm__ half *>(workspaceHalfGm_.GetPhyAddr()) +
            chunkSlotHalfBase_ + relativeHalfOffset;
    }

    __aicore__ inline void StoreChunkVector(
        LocalTensor<float> source,
        uint32_t relativeHalfOffset,
        uint32_t step)
    {
        Cast(BfQuant(), source, RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[chunkSlotHalfBase_ + relativeHalfOffset + step * kHeadDim],
            BfQuant(),
            kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void ProcessChunk(
        uint32_t keyHead,
        uint32_t rowBase,
        uint32_t validSteps,
        bool readOutputState,
        bool readOutputConv)
    {
        chunkSlotHalfBase_ = keyHead * kChunkSlotHalfCount;
        chunkSlotFloatBase_ = keyHead * (kChunkSlotHalfCount / 2U);

        // Gates stay per-step because all 32 scalar heads fit one vector. The
        // two block-owned value heads are stored as contiguous per-head arrays
        // before the four row-tiled chunk-by-128 convolution groups.
        for (uint32_t step = 0; step < validSteps; ++step) {
            PrepareScalars(rowBase + step);
            for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
                const uint32_t head = 2U * keyHead + valueIndex;
                const uint32_t gOffset = valueIndex == 0U ?
                    kChunkG0FloatOffset : kChunkG1FloatOffset;
                const uint32_t betaOffset = valueIndex == 0U ?
                    kChunkBeta0Offset : kChunkBeta1Offset;
                workspaceFloatGm_.SetValue(
                    chunkSlotFloatBase_ + gOffset + step,
                    G().GetValue(head));
                workspaceHalfGm_.SetValue(
                    chunkSlotHalfBase_ + betaOffset + step,
                    SmallBf().GetValue(head));
            }
        }
        // A final partial chunk initializes every unused workspace carrier
        // without reading past the public input. g=0 and beta=0 make each
        // padded row state-neutral.
        for (uint32_t step = validSteps; step < kChunk; ++step) {
            for (uint32_t valueIndex = 0; valueIndex < 2U; ++valueIndex) {
                const uint32_t gOffset = valueIndex == 0U ?
                    kChunkG0FloatOffset : kChunkG1FloatOffset;
                const uint32_t betaOffset = valueIndex == 0U ?
                    kChunkBeta0Offset : kChunkBeta1Offset;
                workspaceFloatGm_.SetValue(
                    chunkSlotFloatBase_ + gOffset + step,
                    0.0f);
                workspaceHalfGm_.SetValue(
                    chunkSlotHalfBase_ + betaOffset + step,
                    static_cast<half>(0.0f));
            }
        }
        SyncEvent<HardEvent::S_MTE2>();
        FenceAll();

        ChunkConvGroup(keyHead * kHeadDim, rowBase, validSteps, readOutputConv);
        NormalizeChunkRows(kQueryScale);
        StoreChunkBatch(kChunkQueryOffset);

        ChunkConvGroup(
            kKeyDim + keyHead * kHeadDim,
            rowBase,
            validSteps,
            readOutputConv);
        NormalizeChunkRows(1.0f);
        StoreChunkBatch(kChunkKeyOffset);

        ChunkConvGroup(
            2U * kKeyDim + (2U * keyHead) * kHeadDim,
            rowBase,
            validSteps,
            readOutputConv);
        StoreChunkBatch(kChunkValue0Offset);

        ChunkConvGroup(
            2U * kKeyDim + (2U * keyHead + 1U) * kHeadDim,
            rowBase,
            validSteps,
            readOutputConv);
        StoreChunkBatch(kChunkValue1Offset);

        // The two value heads share Q/K and the scratch region but own
        // independent V/g/beta/state/output tensors.
        ChunkRunHead(keyHead, 0U, rowBase, validSteps, readOutputState);
        ChunkRunHead(keyHead, 1U, rowBase, validSteps, readOutputState);
    }

    __aicore__ inline void LoadChunkConvTap(
        uint32_t tap,
        uint32_t channelBase,
        uint32_t rowBase,
        uint32_t validSteps,
        bool readOutputConv)
    {
        const uint32_t delay = kConvWidth - 1U - tap;
        // Zero the full physical tile first. For T32/T63 the unused raw-input
        // rows are intentionally absent; later we also zero post-convolution
        // activation rows so left context cannot make padding non-neutral.
        if (validSteps < kChunk) {
            DuplicateChunkHalfRows(
                ChunkBatchHalf(), static_cast<half>(0.0f));
            FenceAll();
        }
        PrepareCopyIn();
        for (uint32_t row = 0; row < delay; ++row) {
            const uint32_t stateRow = kConvWidth - delay + row;
            if (readOutputConv) {
                DataCopy(
                    ChunkBatchHalf()[row * kHeadDim],
                    convOutGm_[stateRow * kConvDim + channelBase],
                    kHeadDim);
            } else {
                DataCopy(
                    ChunkBatchHalf()[row * kHeadDim],
                    convInGm_[stateRow * kConvDim + channelBase],
                    kHeadDim);
            }
        }
        const uint32_t sourceRows = validSteps - delay;
        DataCopyParams sequenceCopy(
            static_cast<uint16_t>(sourceRows),
            static_cast<uint16_t>(kChunkRowBlocks),
            static_cast<uint16_t>(kChunkInputRowBlocks - kChunkRowBlocks),
            0U);
        DataCopy(
            ChunkBatchHalf()[delay * kHeadDim],
            mixedGm_[rowBase * kConvDim + channelBase],
            sequenceCopy);
        FinishCopyIn();
    }

    // The physical Kirin9030 path used by this operator rejects the long-count
    // predicate sequence emitted for an 8192-element continuous Cast.  Keep
    // the chunk-by-128 layout and exact elementwise arithmetic, but issue the same
    // Level-2 operations one board-qualified 128-element row at a time.
    __aicore__ inline void DuplicateChunkHalfRows(
        LocalTensor<half> destination,
        half value)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Duplicate(destination[row * kHeadDim], value, kHeadDim);
        }
    }

    __aicore__ inline void DuplicateChunkFloatRows(
        LocalTensor<float> destination,
        float value)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Duplicate(destination[row * kHeadDim], value, kHeadDim);
        }
    }

    __aicore__ inline void CastChunkHalfToFloatRows(
        LocalTensor<float> destination,
        LocalTensor<half> source)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Cast(
                destination[row * kHeadDim],
                source[row * kHeadDim],
                RoundMode::CAST_NONE,
                kHeadDim);
        }
    }

    __aicore__ inline void CastChunkFloatToHalfRows(
        LocalTensor<half> destination,
        LocalTensor<float> source)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Cast(
                destination[row * kHeadDim],
                source[row * kHeadDim],
                RoundMode::CAST_RINT,
                kHeadDim);
        }
    }

    __aicore__ inline void AddChunkFloatRows(
        LocalTensor<float> destination,
        LocalTensor<float> source0,
        LocalTensor<float> source1)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Add(
                destination[row * kHeadDim],
                source0[row * kHeadDim],
                source1[row * kHeadDim],
                kHeadDim);
        }
    }

    __aicore__ inline void SiluChunkFloatNoDiv(
        LocalTensor<float> destination,
        LocalTensor<float> source)
    {
        // The public locked DAV-L311 Silu helper is VectorCore-only; calling
        // its internal VDIV implementation from this mixed AiCore kernel
        // raises vec_div0 on physical Kirin9030 even though every denominator
        // is positive.  Use the exact identity
        //   x / (1 + exp(-x)) == x * exp(-ln(1 + exp(-x)))
        // in one register dependency chain.  All 8,192 elements form complete
        // 64-lane FP32 vectors, so no tail or dynamic predicate is required.
        __ubuf__ float *destinationUb = reinterpret_cast<__ubuf__ float *>(
            destination.GetPhyAddr());
        __ubuf__ float *sourceUb = reinterpret_cast<__ubuf__ float *>(
            source.GetPhyAddr());
        constexpr uint16_t kVectorElements = VECTOR_REG_WIDTH / sizeof(float);
        constexpr uint16_t kRepeatCount = kChunkMatrixCount / kVectorElements;
        static_assert(kChunkMatrixCount % kVectorElements == 0,
            "mode2 SiLU must contain complete FP32 vector registers");
        __VEC_SCOPE__
        {
            for (uint16_t repeat = 0; repeat < kRepeatCount; ++repeat) {
                MicroAPI::RegTensor<float> input;
                MicroAPI::RegTensor<float> factor;
                MicroAPI::MaskReg mask =
                    MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                const uint32_t offset = repeat * kVectorElements;
                MicroAPI::DataCopy(input, sourceUb + offset);
                MicroAPI::Muls(factor, input, -1.0f, mask);
                MicroAPI::Exp(factor, factor, mask);
                MicroAPI::Adds(factor, factor, 1.0f, mask);
                MicroAPI::Ln(factor, factor, mask);
                MicroAPI::Muls(factor, factor, -1.0f, mask);
                MicroAPI::Exp(factor, factor, mask);
                MicroAPI::Mul(factor, input, factor, mask);
                MicroAPI::DataCopy(destinationUb + offset, factor, mask);
            }
        }
    }

    __aicore__ inline void MultiplyChunkRowsByWeight()
    {
        // One float vector repeat covers 64 elements.  Two calls cover both
        // halves of every 128-wide row while src1RepStride=0 broadcasts the
        // same convolution-weight row over all 64 time positions.
        const BinaryRepeatParams broadcast(
            1U, 1U, 1U,
            16U, 16U, 0U);
        Mul(
            ChunkBatchTemp(),
            ChunkBatchSource(),
            ChunkBatchWeight(),
            static_cast<uint64_t>(64U),
            static_cast<uint8_t>(kChunk),
            broadcast);
        Mul(
            ChunkBatchTemp()[64U],
            ChunkBatchSource()[64U],
            ChunkBatchWeight()[64U],
            static_cast<uint64_t>(64U),
            static_cast<uint8_t>(kChunk),
            broadcast);
    }

    __aicore__ inline void StoreFinalChunkConvState(
        uint32_t channelBase,
        uint32_t rowBase,
        uint32_t validSteps)
    {
        PrepareCopyIn();
        DataCopyParams finalRowsIn(
            static_cast<uint16_t>(kConvWidth),
            static_cast<uint16_t>(kChunkRowBlocks),
            static_cast<uint16_t>(kChunkInputRowBlocks - kChunkRowBlocks),
            0U);
        DataCopy(
            ChunkBatchHalf(),
            mixedGm_[(rowBase + validSteps - kConvWidth) * kConvDim + channelBase],
            finalRowsIn);
        FinishCopyIn();

        PrepareCopyOut();
        DataCopyParams finalRowsOut(
            static_cast<uint16_t>(kConvWidth),
            static_cast<uint16_t>(kChunkRowBlocks),
            0U,
            static_cast<uint16_t>(kChunkInputRowBlocks - kChunkRowBlocks));
        DataCopy(
            convOutGm_[channelBase],
            ChunkBatchHalf(),
            finalRowsOut);
        FinishCopyOut();
    }

    __aicore__ inline void ChunkConvGroup(
        uint32_t channelBase,
        uint32_t rowBase,
        uint32_t validSteps,
        bool readOutputConv)
    {
        DuplicateChunkFloatRows(ChunkBatchAccum(), 0.0f);
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            LoadChunkConvTap(
                tap, channelBase, rowBase, validSteps, readOutputConv);
            CastChunkHalfToFloatRows(
                ChunkBatchSource(), ChunkBatchHalf());
            FenceAll();
            // The complete FP16 source tile is dead after the row casts.
            // Reuse its first 768 bytes for this tap's weight carriers rather
            // than entering the DDK-reserved [112,120) KiB temporary region.
            PrepareCopyIn();
            DataCopy(
                ChunkBatchWeightHalf(),
                convWeightGm_[tap * kConvDim + channelBase],
                kHeadDim);
            FinishCopyIn();
            Cast(
                ChunkBatchWeight(), ChunkBatchWeightHalf(),
                RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            MultiplyChunkRowsByWeight();
            FenceAll();
            AddChunkFloatRows(
                ChunkBatchAccum(), ChunkBatchAccum(), ChunkBatchTemp());
            FenceAll();
        }

        // SiLU and the production FP16 activation boundary, applied to the
        // complete chunk-by-128 group through an exact no-VDIV identity.
        SiluChunkFloatNoDiv(ChunkBatchTemp(), ChunkBatchAccum());
        FenceAll();
        CastChunkFloatToHalfRows(ChunkBatchHalf(), ChunkBatchTemp());
        FenceAll();
        CastChunkHalfToFloatRows(ChunkBatchAccum(), ChunkBatchHalf());
        FenceAll();
        if (validSteps < kChunk) {
            Duplicate(
                ChunkBatchAccum()[validSteps * kHeadDim],
                0.0f,
                (kChunk - validSteps) * kHeadDim);
            FenceAll();
        }
        StoreFinalChunkConvState(channelBase, rowBase, validSteps);
    }

    __aicore__ inline void NormalizeChunkRows(float postScale)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Normalize(ChunkBatchAccum()[row * kHeadDim], postScale);
        }
    }

    __aicore__ inline void StoreChunkBatch(uint32_t relativeHalfOffset)
    {
        CastChunkFloatToHalfRows(ChunkBatchHalf(), ChunkBatchAccum());
        FenceAll();
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[chunkSlotHalfBase_ + relativeHalfOffset],
            ChunkBatchHalf(),
            kChunkMatrixCount);
        FinishCopyOut();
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

        // Stable softplus(x) = max(x, 0) + log(1 + exp(-abs(x))).  The
        // exponential argument is never positive, so every finite FP16 a/dt
        // pair is accepted without an artificial upper-range restriction.
        Add(SmallTmp(), A(), Dt(), kSmallCount);
        // The physical Kirin9030 rejects the direct FP32 sign/absolute
        // instructions accepted by the DAV-L311 compiler. Recover abs(x)
        // through the locked DDK's high-precision inverse-square-root seed,
        // one reciprocal Newton step, and two square-root residual steps.
        // For the finite FP16 ABI, x*x is normal whenever x is nonzero;
        // FLT_MIN therefore rounds away except at zero, where it guards log.
        Mul(Decay(), SmallTmp(), SmallTmp(), kSmallCount);
        Adds(Dt(), Decay(), 1.1754943508222875e-38f, kSmallCount);
        Ln(Dt(), Dt(), kSmallCount);
        Muls(Dt(), Dt(), -0.5f, kSmallCount);
        Exp(Dt(), Dt(), kSmallCount);

        // inverse <- seed * (1.5 - 0.5 * square * seed * seed)
        Mul(A(), Dt(), Dt(), kSmallCount);
        Mul(A(), Decay(), A(), kSmallCount);
        Muls(A(), A(), 0.5f, kSmallCount);
        Duplicate(Beta(), 1.5f, kSmallCount);
        Sub(A(), Beta(), A(), kSmallCount);
        Mul(Dt(), Dt(), A(), kSmallCount);

        // z <- z + 0.5 * (square - z*z) * inverse. Two corrections recover
        // abs(x) bit-exactly across the locked finite-FP16 sum proof domain.
        Mul(A(), Decay(), Dt(), kSmallCount);
        Mul(Beta(), A(), A(), kSmallCount);
        Sub(Beta(), Decay(), Beta(), kSmallCount);
        Mul(Beta(), Beta(), Dt(), kSmallCount);
        Muls(Beta(), Beta(), 0.5f, kSmallCount);
        Add(A(), A(), Beta(), kSmallCount);
        Mul(Beta(), A(), A(), kSmallCount);
        Sub(Beta(), Decay(), Beta(), kSmallCount);
        Mul(Beta(), Beta(), Dt(), kSmallCount);
        Muls(Beta(), Beta(), 0.5f, kSmallCount);
        Add(A(), A(), Beta(), kSmallCount);

        Add(Dt(), SmallTmp(), A(), kSmallCount);
        Muls(Dt(), Dt(), 0.5f, kSmallCount);
        Muls(A(), A(), -1.0f, kSmallCount);
        Exp(A(), A(), kSmallCount);
        Adds(A(), A(), 1.0f, kSmallCount);
        Ln(A(), A(), kSmallCount);
        Add(SmallTmp(), Dt(), A(), kSmallCount);
        Exp(Decay(), ALog(), kSmallCount);
        Mul(Decay(), Decay(), SmallTmp(), kSmallCount);
        Muls(Decay(), Decay(), -1.0f, kSmallCount);
        // Mode2 needs the additive log gate g, while modes 0/1 consume
        // exp(g).  A is dead after softplus input preparation and safely
        // carries the raw gate until the current step has been staged.
        Muls(G(), Decay(), 1.0f, kSmallCount);
        Exp(Decay(), Decay(), kSmallCount);

        Muls(Beta(), B(), -1.0f, kSmallCount);
        Exp(Beta(), Beta(), kSmallCount);
        Adds(Beta(), Beta(), 1.0f, kSmallCount);
        // This mixed AiCore's executed mode2 path reports vec_div0 on the
        // otherwise positive beta VREC denominator.  Preserve the exact
        // sigmoid identity while removing the remaining executed reciprocal:
        // 1 / denominator == exp(-ln(denominator)).
        Ln(Beta(), Beta(), kSmallCount);
        Muls(Beta(), Beta(), -1.0f, kSmallCount);
        Exp(Beta(), Beta(), kSmallCount);
        // The device ABI exposes beta to the recurrent rule as FP16.
        Cast(SmallBf(), Beta(), RoundMode::CAST_RINT, kSmallCount);
        FenceAll();
        Cast(Beta(), SmallBf(), RoundMode::CAST_NONE, kSmallCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline void ConvGroup(uint32_t step, uint32_t channelBase, LocalTensor<float> result)
    {
        Duplicate(Accum(), 0.0f, kHeadDim);
        for (uint32_t tap = 0; tap < kConvWidth; ++tap) {
            PrepareCopyIn();
            if (tap < 3U) {
                const uint32_t source = (tap + 1U) * kConvDim + channelBase;
                if (step == 0U) {
                    DataCopy(BfSrc(), convInGm_[source], kHeadDim);
                } else {
                    DataCopy(BfSrc(), convOutGm_[source], kHeadDim);
                }
            } else {
                DataCopy(BfSrc(), mixedGm_[step * kConvDim + channelBase], kHeadDim);
            }
            DataCopy(BfWeight(), convWeightGm_[tap * kConvDim + channelBase], kHeadDim);
            FinishCopyIn();

            // The persistent cache is shifted into its next-step BKC layout.
            PrepareCopyOut();
            DataCopy(convOutGm_[tap * kConvDim + channelBase], BfSrc(), kHeadDim);
            FinishCopyOut();
            Cast(SrcF(), BfSrc(), RoundMode::CAST_NONE, kHeadDim);
            Cast(WeightF(), BfWeight(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            Mul(Tmp(), SrcF(), WeightF(), kHeadDim);
            Add(Accum(), Accum(), Tmp(), kHeadDim);
            // Full fence is the conservative E3-P0 correctness ledger: it closes
            // MTE3 before BfSrc is overwritten and V before Accum is reused.
            FenceAll();
        }
        // SiLU(x) = x / (1 + exp(-x)).  Keep the legacy mode0/1 path free of
        // VDIV/VREC as well as mode2: the mixed physical AiCore reports
        // vec_div0 for the otherwise positive VREC denominator.  The exact
        // identity below preserves the existing FP32 arithmetic and FP16
        // activation boundary while removing the final explicit reciprocal
        // from the complete translation unit.
        Muls(Tmp(), Accum(), -1.0f, kHeadDim);
        Exp(Tmp(), Tmp(), kHeadDim);
        Adds(Tmp(), Tmp(), 1.0f, kHeadDim);
        Ln(Tmp(), Tmp(), kHeadDim);
        Muls(Tmp(), Tmp(), -1.0f, kHeadDim);
        Exp(Tmp(), Tmp(), kHeadDim);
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

    // Gather row-major FP16 UB data into the NZ/fractal L1 layout consumed by
    // load_cbuf_to_ca/cb. Burst and stride units are 32-byte blocks.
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
        // Always issue the physical M geometry. Exact M=1 compiled on this
        // target but was numerically rejected by the isolated E2 probe.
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

        // Physical A is [16,128], with one valid logical row and 15 explicit
        // zero rows. FIX compacts the single logical result row.
        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        SyncEvent<HardEvent::V_S>();
        for (uint32_t col = 0; col < kHeadDim; ++col) {
            OuterPack().SetValue(col, vector.GetValue(col));
        }
        SyncEvent<HardEvent::S_MTE3>();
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

    __aicore__ inline void CubeOuterProduct()
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        const uint64_t l0A = 0;
        const uint64_t l0B = 0;
        const uint64_t l0C = 0;

        // Physical A is [128,16] with K in column zero; the remaining columns
        // are explicit zeros and the logical K dimension is one.
        Duplicate(OuterPack(), static_cast<half>(0.0f), kOuterPackCount);
        SyncEvent<HardEvent::V_S>();
        for (uint32_t row = 0; row < kHeadDim; ++row) {
            OuterPack().SetValue(row * kCubeBlock, KHalf().GetValue(row));
        }
        SyncEvent<HardEvent::S_MTE3>();
        SyncEvent<HardEvent::V_MTE3>();
        StageNdFromUb(
            l1A, UbHalf(OuterPack()), kHeadDim, kCubeBlock, kCubeBlock, kHeadDim);
        StageNdFromUb(
            l1B, UbHalf(DeltaHalf()), 1U, kHeadDim, kHeadDim, kCubeBlock);
        SyncEvent<HardEvent::MTE3_MTE1>();
        LoadCubeA(l1A, l0A, kHeadDim, kCubeBlock);
        LoadCubeB(l1B, l0B, kCubeBlock, kHeadDim);
        SyncEvent<HardEvent::MTE1_M>();
        CubeMadFix(UbHalf(LargeHalf()), l0A, l0B, l0C,
            kHeadDim, 1U, kHeadDim, kHeadDim);
    }

    __aicore__ inline void ChunkLoadPersistentInputs(
        uint32_t head,
        uint32_t valueIndex,
        bool readOutputState)
    {
        const uint32_t stateBase = head * kStatePerHead;
        const uint32_t gOffset = valueIndex == 0U ?
            kChunkG0FloatOffset : kChunkG1FloatOffset;
        const uint32_t betaOffset = valueIndex == 0U ?
            kChunkBeta0Offset : kChunkBeta1Offset;
        PrepareCopyIn();
        if (readOutputState) {
            DataCopy(State(), recurrentOutGm_[stateBase], kStatePerHead);
        } else {
            DataCopy(State(), recurrentInGm_[stateBase], kStatePerHead);
        }
        DataCopy(
            ChunkGcum(),
            workspaceFloatGm_[chunkSlotFloatBase_ + gOffset],
            kChunk);
        DataCopy(
            ChunkBetaHalf(),
            workspaceHalfGm_[chunkSlotHalfBase_ + betaOffset],
            kChunk);
        // Load one matrix carrier at a time. State, K, and scalar scratch now
        // end exactly at the 112-KiB vector-local boundary; V reuses K's tile
        // after Kb has been committed to the block-owned GM workspace.
        DataCopy(
            ChunkResultHalf(),
            workspaceHalfGm_[chunkSlotHalfBase_ + kChunkKeyOffset],
            kChunkMatrixCount);
        FinishCopyIn();
        SyncEvent<HardEvent::MTE2_S>();
        float cumulative = 0.0f;
        for (uint32_t row = 0; row < kChunk; ++row) {
            cumulative += ChunkGcum().GetValue(row);
            ChunkGcum().SetValue(row, cumulative);
        }
        SyncEvent<HardEvent::S_V>();
        // The Level-2 calCount overload creates a b32 predicate with plt_b32
        // on DAV-L311. The locked v14 physical stop maps to that predicate
        // sequence. Use the equivalent Level-0 bit-mask overload and activate
        // exactly the build-locked 16/32/64 rows.
        constexpr uint64_t kChunkMask =
            FULL_MASK >> (64U - kChunk);
        uint64_t expMask[2] = {kChunkMask, 0ULL};
        const UnaryRepeatParams expRepeat;
        Exp(ChunkExpG(), ChunkGcum(), expMask, 1U, expRepeat);
        FenceAll();
        ChunkStoreGateFactors(valueIndex);
    }

    __aicore__ inline void ChunkStoreGateFactors(uint32_t valueIndex)
    {
        const uint32_t gOffset = valueIndex == 0U ?
            kChunkG0FloatOffset : kChunkG1FloatOffset;
        const uint32_t expOffset = valueIndex == 0U ?
            kChunkExpG0FloatOffset : kChunkExpG1FloatOffset;
        PrepareCopyOut();
        DataCopy(
            workspaceFloatGm_[chunkSlotFloatBase_ + gOffset],
            ChunkGcum(),
            kChunk);
        DataCopy(
            workspaceFloatGm_[chunkSlotFloatBase_ + expOffset],
            ChunkExpG(),
            kChunk);
        FinishCopyOut();
    }

    __aicore__ inline void ChunkLoadGateFactors(uint32_t valueIndex)
    {
        const uint32_t gOffset = valueIndex == 0U ?
            kChunkG0FloatOffset : kChunkG1FloatOffset;
        const uint32_t expOffset = valueIndex == 0U ?
            kChunkExpG0FloatOffset : kChunkExpG1FloatOffset;
        PrepareCopyIn();
        DataCopy(
            ChunkGcum(),
            workspaceFloatGm_[chunkSlotFloatBase_ + gOffset],
            kChunk);
        DataCopy(
            ChunkExpG(),
            workspaceFloatGm_[chunkSlotFloatBase_ + expOffset],
            kChunk);
        FinishCopyIn();
    }

    __aicore__ inline void ChunkStoreHalf(
        uint32_t scratchOffset,
        LocalTensor<half> source,
        uint32_t count)
    {
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase + scratchOffset],
            source,
            count);
        FinishCopyOut();
    }

    __aicore__ inline void ChunkScaleBetaMatrix()
    {
        SyncEvent<HardEvent::V_S>();
        // v18 proved that replacing only Muls leaves the exact v17 failed
        // plt_b16 word in the surrounding LocalTensor Cast.  A row is exactly
        // two 64-element FP16 halves, so spell out the complete
        // FP16->FP32->Muls->FP16 boundary under one static FP32 predicate.
        // CAST_RINT and SAT match the original DAV-L311 float-to-half Cast.
        for (uint32_t row = 0; row < kChunk; ++row) {
            const float beta = static_cast<float>(ChunkBetaHalf().GetValue(row));
            __ubuf__ half *betaRow = reinterpret_cast<__ubuf__ half *>(
                ChunkResultHalf().GetPhyAddr()) + row * kHeadDim;
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<half> betaHalf;
                MicroAPI::RegTensor<float> betaFloat;
                MicroAPI::MaskReg betaMask =
                    MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    betaHalf, betaRow);
                MicroAPI::Cast<float, half, kChunkBetaF16ToF32>(
                    betaFloat, betaHalf, betaMask);
                MicroAPI::Muls(betaFloat, betaFloat, beta, betaMask);
                MicroAPI::Cast<half, float, kChunkBetaF32ToF16>(
                    betaHalf, betaFloat, betaMask);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    betaRow, betaHalf, betaMask);

                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    betaHalf, betaRow + kReduceCount);
                MicroAPI::Cast<float, half, kChunkBetaF16ToF32>(
                    betaFloat, betaHalf, betaMask);
                MicroAPI::Muls(betaFloat, betaFloat, beta, betaMask);
                MicroAPI::Cast<half, float, kChunkBetaF32ToF16>(
                    betaHalf, betaFloat, betaMask);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    betaRow + kReduceCount, betaHalf, betaMask);
            }
            FenceAll();
        }
    }

    __aicore__ inline void ChunkBuildBetaProducts(uint32_t valueOffset)
    {
        // K and V retain their per-row Cast/Muls/Cast order and FP16 rounding
        // boundary, but use one matrix carrier sequentially to leave the
        // scalar region below TMP_UB_OFFSET.
        ChunkScaleBetaMatrix();
        ChunkStoreHalf(kChunkKbOffset, ChunkResultHalf(), kChunkMatrixCount);

        PrepareCopyIn();
        DataCopy(
            ChunkResultHalf(),
            workspaceHalfGm_[chunkSlotHalfBase_ + valueOffset],
            kChunkMatrixCount);
        FinishCopyIn();
        ChunkScaleBetaMatrix();
        PrepareCopyOut();
        DataCopy(
            workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase + kChunkVbOffset],
            ChunkResultHalf(),
            kChunkMatrixCount);
        FinishCopyOut();
    }

    __aicore__ inline void ChunkScaleRows(
        uint32_t sourceRelativeOffset,
        uint32_t destinationRelativeOffset,
        LocalTensor<float> factors,
        float outputScale = 1.0f)
    {
        SyncEvent<HardEvent::V_S>();
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(
                ChunkSmallHalf(),
                workspaceHalfGm_[chunkSlotHalfBase_ + sourceRelativeOffset + row * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ChunkVecF0(), ChunkSmallHalf(), RoundMode::CAST_NONE, kHeadDim);
            FenceAll();
            const float factor = factors.GetValue(row);
            Muls(ChunkVecF0(), ChunkVecF0(), factor, kHeadDim);
            // The paired scaled-core path must apply its exact power-of-two
            // carrier scale before the Cube boundary.  Scaling the Cube
            // result afterwards cannot recover first-state contributions
            // that DAV-L311 already flushed at the FP16 L0C boundary.
            if (outputScale != 1.0f) {
                Muls(ChunkVecF0(), ChunkVecF0(), outputScale, kHeadDim);
            }
            Cast(ChunkSmallHalf(), ChunkVecF0(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                workspaceHalfGm_[chunkSlotHalfBase_ + destinationRelativeOffset +
                    row * kHeadDim],
                ChunkSmallHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ChunkBuildCausalMatrix(bool strictLower)
    {
        // Keep the causal predicate register-resident for its complete
        // lifetime.  v28 and v29 proved that two different UB-backed packed
        // selectors produce the same rejected physical result.  This path
        // creates the column indices and causal MaskReg in one MicroAPI scope,
        // selects inactive Exp inputs to exact zero, executes fixed-width
        // arithmetic only over this build's chunk lanes, and selects inactive
        // outputs back to zero.
        SyncEvent<HardEvent::V_S>();
        float activeLast = strictLower ? -1.0f : 0.0f;
        for (uint32_t row = 0; row < kChunk; ++row) {
            const float rowGcum = ChunkGcum().GetValue(row);
            SyncEvent<HardEvent::S_V>();
            __ubuf__ float *gcumUb = reinterpret_cast<__ubuf__ float *>(
                ChunkGcum().GetPhyAddr());
            __ubuf__ float *matrixRowUb = reinterpret_cast<__ubuf__ float *>(
                ChunkMatrixF().GetPhyAddr()) + row * kChunk;
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<float> columns;
                MicroAPI::RegTensor<float> gcum;
                MicroAPI::RegTensor<float> expInput;
                MicroAPI::RegTensor<float> zeros;
                MicroAPI::RegTensor<float> matrix;
                uint32_t active = kChunk;
                MicroAPI::MaskReg activeMask =
                    MicroAPI::UpdateMask<float>(active);
                MicroAPI::MaskReg causalMask;

                MicroAPI::Arange<float>(columns, 0.0f);
                MicroAPI::CompareScalar<float, CMPMODE::LE>(
                    causalMask, columns, activeLast, activeMask);
                MicroAPI::DataCopy(gcum, gcumUb);
                MicroAPI::Duplicate(expInput, rowGcum, activeMask);
                MicroAPI::Sub(expInput, expInput, gcum, activeMask);
                MicroAPI::Duplicate(zeros, 0.0f, activeMask);
                MicroAPI::Select(
                    expInput, expInput, zeros, causalMask);
                MicroAPI::Exp(expInput, expInput, activeMask);
                MicroAPI::DataCopy(matrix, matrixRowUb);
                MicroAPI::Mul(matrix, matrix, expInput, activeMask);
                if (strictLower) {
                    MicroAPI::Muls(matrix, matrix, -1.0f, activeMask);
                }
                MicroAPI::Select(matrix, matrix, zeros, causalMask);
                MicroAPI::DataCopy(matrixRowUb, matrix, activeMask);
            }
            activeLast += 1.0f;
        }
        FenceAll();
    }

    __aicore__ inline void ChunkBuildStableTransform()
    {
        // Execute the official strict-lower row recurrence in FP32, using the
        // original correction row as coefficients and already-completed prior
        // rows as the triangular submatrix.  v31 physically localized the
        // production error to five FP16 Cube squarings: small boundary
        // differences became catastrophic on heads 26/27.  One fixed-mask
        // FP32 AXPY per prior row preserves the qualified source formula and
        // keeps the complete transform in the existing 16-KiB UB carrier.
        // v34 CAModel diagnosis attributes 74.1% of block-0 task ticks to the
        // scalar issue path.  Seven leading vector PCs each execute 4,032
        // times, exactly 2 * sum(1..63), localizing the launch chain to the
        // per-source-row AXPY below.  Keep one target row resident in vector
        // registers and execute the same source-row order in one vector scope.
        // The coefficient is loaded from the untouched row copy with an exact
        // FP32 broadcast.  Mul+Add retains the qualified mathematical rule;
        // numerical and physical promotion gates cover its hardware rounding.
        __ubuf__ float *matrixUb = reinterpret_cast<__ubuf__ float *>(
            ChunkMatrixF().GetPhyAddr());
        __ubuf__ float *factorUb = reinterpret_cast<__ubuf__ float *>(
            ChunkVecF0().GetPhyAddr());
        for (uint32_t row = 1U; row < kChunk; ++row) {
            Adds(
                ChunkVecF0(),
                ChunkMatrixF()[row * kChunk],
                0.0f,
                kChunk);
            FenceAll();
            const uint16_t sourceRows = static_cast<uint16_t>(row);
            __ubuf__ float *destinationRow = matrixUb + row * kChunk;
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<float> accumulation;
                MicroAPI::RegTensor<float> source;
                MicroAPI::RegTensor<float> factor;
                uint32_t active = kChunk;
                MicroAPI::MaskReg activeMask =
                    MicroAPI::UpdateMask<float>(active);
                MicroAPI::DataCopy(accumulation, destinationRow);
                for (uint16_t sourceRow = 0U; sourceRow < sourceRows; ++sourceRow) {
                    MicroAPI::DataCopy(source, matrixUb + sourceRow * kChunk);
                    MicroAPI::DataCopy<
                        float,
                        MicroAPI::LoadDist::DIST_BRC_B32>(
                        factor,
                        factorUb + sourceRow);
                    MicroAPI::Mul(source, source, factor, activeMask);
                    MicroAPI::Add(
                        accumulation, accumulation, source, activeMask);
                }
                MicroAPI::DataCopy(
                    destinationRow, accumulation, activeMask);
            }
            FenceAll();
        }
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        for (uint32_t diagonal = 0U; diagonal < kChunk; ++diagonal) {
            ChunkMatrixF().SetValue(diagonal * kChunk + diagonal, 1.0f);
        }
        SyncEvent<HardEvent::S_V>();
        Cast(
            ChunkResultHalf(),
            ChunkMatrixF(),
            RoundMode::CAST_RINT,
            kChunkCorrectionCount);
        FenceAll();
        ChunkStoreHalf(
            kChunkTransformOffset,
            ChunkResultHalf(),
            kChunkCorrectionCount);
    }

    __aicore__ inline void ChunkBuildVNew()
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(
                ChunkSmallHalf(),
                workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase +
                    kChunkValueTOffset + row * kHeadDim],
                kHeadDim);
            DataCopy(
                ChunkSmallHalf1(),
                workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase +
                    kChunkTempOffset + row * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            Cast(ChunkVecF0(), ChunkSmallHalf(), RoundMode::CAST_NONE, kHeadDim);
            Cast(
                ChunkVecF1(),
                ChunkSmallHalf1(),
                RoundMode::CAST_NONE,
                kHeadDim);
            Sub(ChunkVecF0(), ChunkVecF0(), ChunkVecF1(), kHeadDim);
            Cast(ChunkSmallHalf(), ChunkVecF0(), RoundMode::CAST_RINT, kHeadDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase +
                    kChunkVNewOffset + row * kHeadDim],
                ChunkSmallHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ChunkScaleOutputRecoveryQk(
        LocalTensor<half> qk)
    {
        // qk has shape chunk-by-chunk. Its normalized-query construction bounds the
        // finite unscaled magnitude, and multiplication by 2^10 is exact in
        // FP32 before the existing FP16 boundary.  Operate in registers so
        // the qk carrier can phase-overlay recurrent scalar scratch safely.
        __ubuf__ half *qkUb = UbHalf(qk);
        constexpr uint16_t kRepeatCount =
            kChunkCorrectionCount / kReduceCount;
        static_assert(kChunkCorrectionCount % kReduceCount == 0,
            "mode2 recovery qk must contain complete vector registers");
        __VEC_SCOPE__
        {
            for (uint16_t repeat = 0; repeat < kRepeatCount; ++repeat) {
                MicroAPI::RegTensor<half> qkHalf;
                MicroAPI::RegTensor<float> qkFloat;
                MicroAPI::MaskReg mask =
                    MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                const uint32_t offset = repeat * kReduceCount;
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                    qkHalf, qkUb + offset);
                MicroAPI::Cast<float, half, kChunkBetaF16ToF32>(
                    qkFloat, qkHalf, mask);
                MicroAPI::Muls(
                    qkFloat, qkFloat, kChunkOutputRecoveryScale, mask);
                MicroAPI::Cast<half, float, kChunkBetaF32ToF16>(
                    qkHalf, qkFloat, mask);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    qkUb + offset, qkHalf, mask);
            }
        }
        FenceAll();
    }

    __aicore__ inline void ChunkStoreFinalScaledOutput(
        uint32_t head,
        uint32_t rowBase,
        uint32_t validSteps)
    {
        for (uint32_t row = 0; row < validSteps; ++row) {
            PrepareCopyIn();
            DataCopy(
                ChunkSmallHalf(),
                workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase +
                    kChunkTempOffset + row * kHeadDim],
                kHeadDim);
            FinishCopyIn();
            __ubuf__ half *firstOutputUb = UbHalf(ChunkSmallHalf());
            __ubuf__ half *recoveryUb =
                UbHalf(ChunkLargeHalf()) + row * kHeadDim;
            static_assert(kHeadDim == 2U * kReduceCount,
                "mode2 output row must use two complete vector registers");
            __VEC_SCOPE__
            {
                for (uint16_t repeat = 0; repeat < 2U; ++repeat) {
                    MicroAPI::RegTensor<half> firstHalf;
                    MicroAPI::RegTensor<half> recoveryHalf;
                    MicroAPI::RegTensor<half> outputHalf;
                    MicroAPI::RegTensor<float> firstFloat;
                    MicroAPI::RegTensor<float> recoveryFloat;
                    MicroAPI::MaskReg allMask =
                        MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                    const uint32_t offset = repeat * kReduceCount;
                    MicroAPI::DataCopy<
                        half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        firstHalf, firstOutputUb + offset);
                    MicroAPI::DataCopy<
                        half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        recoveryHalf, recoveryUb + offset);
                    MicroAPI::Cast<float, half, kChunkBetaF16ToF32>(
                        firstFloat, firstHalf, allMask);
                    MicroAPI::Cast<float, half, kChunkBetaF16ToF32>(
                        recoveryFloat, recoveryHalf, allMask);
                    // firstFloat is already in the exact 2^10 carrier domain:
                    // its query operand was scaled before the FP16 Cube.
                    MicroAPI::Add(
                        recoveryFloat, recoveryFloat, firstFloat, allMask);
                    MicroAPI::Cast<half, float, kChunkBetaF32ToF16>(
                        outputHalf, recoveryFloat, allMask);
                    MicroAPI::DataCopy<
                        half, MicroAPI::StoreDist::DIST_PACK_B32>(
                        firstOutputUb + offset, outputHalf, allMask);
                }
            }
            FenceAll();
            PrepareCopyOut();
            DataCopy(
                coreOutGm_[((rowBase + row) * kHeads + head) * kHeadDim],
                ChunkSmallHalf(),
                kHeadDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ChunkBuildLastDecayFactors()
    {
        SyncEvent<HardEvent::V_S>();
        const float last = ChunkGcum().GetValue(kChunk - 1U);
        __ubuf__ float *gcumUb = reinterpret_cast<__ubuf__ float *>(
            ChunkGcum().GetPhyAddr());
        __ubuf__ float *outputUb = reinterpret_cast<__ubuf__ float *>(
            ChunkExpRow().GetPhyAddr());
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> gcum;
            MicroAPI::RegTensor<float> factors;
            uint32_t active = kChunk;
            MicroAPI::MaskReg activeMask =
                MicroAPI::UpdateMask<float>(active);
            MicroAPI::DataCopy(gcum, gcumUb);
            MicroAPI::Duplicate(factors, last, activeMask);
            MicroAPI::Sub(factors, factors, gcum, activeMask);
            MicroAPI::Exp(factors, factors, activeMask);
            MicroAPI::DataCopy(outputUb, factors, activeMask);
        }
        FenceAll();
    }

    __aicore__ inline void ChunkUpdateAndStoreState(uint32_t head)
    {
        SyncEvent<HardEvent::V_S>();
        const float finalDecay = ChunkExpG().GetValue(kChunk - 1U);
        Muls(State(), State(), finalDecay, kStatePerHead);
        FenceAll();
        for (uint32_t offset = 0; offset < kStatePerHead; offset += kUpdateTileCount) {
            Cast(
                ChunkUpdateTile(),
                ChunkLargeHalf()[offset],
                RoundMode::CAST_NONE,
                kUpdateTileCount);
            FenceAll();
            if (kChunkStateUpdateScaleLog2 != 0U) {
                Muls(
                    ChunkUpdateTile(),
                    ChunkUpdateTile(),
                    kChunkStateUpdateInverseScale,
                    kUpdateTileCount);
                FenceAll();
            }
            Add(
                State()[offset],
                State()[offset],
                ChunkUpdateTile(),
                kUpdateTileCount);
            FenceAll();
            // Keep the MTE3 read of this state tile complete before the next
            // vector tile reuses the shared update scratch.  This also avoids
            // relying on one maximum-size 64-KiB UB->GM transaction at the
            // end of the kernel.
            PrepareCopyOut();
            DataCopy(
                recurrentOutGm_[head * kStatePerHead + offset],
                State()[offset],
                kUpdateTileCount);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ChunkRunHead(
        uint32_t keyHead,
        uint32_t valueIndex,
        uint32_t rowBase,
        uint32_t validSteps,
        bool readOutputState)
    {
        const uint32_t head = 2U * keyHead + valueIndex;
        const uint32_t valueOffset = valueIndex == 0U ?
            kChunkValue0Offset : kChunkValue1Offset;
        ChunkLoadPersistentInputs(head, valueIndex, readOutputState);
        ChunkBuildBetaProducts(valueOffset);

        ChunkCubeGmGm<false, false>(
            ChunkResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkKbOffset),
            ChunkPtr(kChunkKeyOffset),
            kChunk, kHeadDim, kChunk, kHeadDim,
            kChunk, kHeadDim, kChunk);
        Cast(
            ChunkMatrixF(),
            ChunkResultHalf(),
            RoundMode::CAST_NONE,
            kChunkCorrectionCount);
        ChunkBuildCausalMatrix(true);
        ChunkBuildStableTransform();
        ChunkLoadGateFactors(valueIndex);

        ChunkCubeGmGm<false, true>(
            ChunkResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkTransformOffset),
            ChunkPtr(kChunkScratchBase + kChunkVbOffset),
            kChunk, kChunk, kChunk, kHeadDim,
            kChunk, kChunk, kHeadDim);
        ChunkStoreHalf(kChunkValueTOffset, ChunkResultHalf(), kChunkMatrixCount);
        ChunkScaleRows(
            kChunkScratchBase + kChunkKbOffset,
            kChunkScratchBase + kChunkKbOffset,
            ChunkExpG());
        ChunkCubeGmGm<false, true>(
            ChunkResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkTransformOffset),
            ChunkPtr(kChunkScratchBase + kChunkKbOffset),
            kChunk, kChunk, kChunk, kHeadDim,
            kChunk, kChunk, kHeadDim);
        ChunkStoreHalf(kChunkKCumOffset, ChunkResultHalf(), kChunkMatrixCount);

        ChunkCubeGmGm<false, false>(
            ChunkResultHalf(),
            ChunkPtr(kChunkQueryOffset),
            ChunkPtr(kChunkKeyOffset),
            kChunk, kHeadDim, kChunk, kHeadDim,
            kChunk, kHeadDim, kChunk);
        Cast(
            ChunkMatrixF(),
            ChunkResultHalf(),
            RoundMode::CAST_NONE,
            kChunkCorrectionCount);
        ChunkBuildCausalMatrix(false);
        Cast(
            ChunkResultHalf(),
            ChunkMatrixF(),
            RoundMode::CAST_RINT,
            kChunkCorrectionCount);
        ChunkStoreHalf(kChunkQkOffset, ChunkResultHalf(), kChunkCorrectionCount);

        Cast(ChunkLargeHalf(), State(), RoundMode::CAST_RINT, kStatePerHead);
        FenceAll();
        ChunkCubeGmUbB(
            ChunkStateResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkKCumOffset),
            ChunkLargeHalf(),
            kHeadDim, kHeadDim,
            kChunk, kHeadDim, kHeadDim);
        ChunkStoreHalf(
            kChunkTempOffset, ChunkStateResultHalf(), kChunkMatrixCount);
        ChunkBuildVNew();

        ChunkLoadGateFactors(valueIndex);
        ChunkScaleRows(
            kChunkQueryOffset,
            kChunkScratchBase + kChunkKbOffset,
            ChunkExpG(),
            kChunkOutputRecoveryScale);
        ChunkCubeGmUbB(
            ChunkStateResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkKbOffset),
            ChunkLargeHalf(),
            kHeadDim, kHeadDim,
            kChunk, kHeadDim, kHeadDim);
        ChunkStoreHalf(kChunkTempOffset, ChunkStateResultHalf(), kChunkMatrixCount);
        // Keep the ordinary pass in this bounded experiment so recurrence and
        // scratch lifetime stay unchanged.  The paired graph consumes the
        // exactly 2^10-scaled pass below; its H128 RMSNorm scales epsilon by
        // 2^20 and therefore preserves the original normalized value.
        ChunkCubeGmGm<false, true>(
            ChunkResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkQkOffset),
            ChunkPtr(kChunkScratchBase + kChunkVNewOffset),
            kChunk, kChunk, kChunk, kHeadDim,
            kChunk, kChunk, kHeadDim);
        PrepareCopyIn();
        DataCopy(
            ChunkStateResultHalf(),
            workspaceHalfGm_[chunkSlotHalfBase_ + kChunkScratchBase +
                kChunkQkOffset],
            kChunkCorrectionCount);
        FinishCopyIn();
        ChunkScaleOutputRecoveryQk(ChunkStateResultHalf());
        ChunkCubeUbGm<true>(
            ChunkLargeHalf(),
            ChunkStateResultHalf(),
            ChunkPtr(kChunkScratchBase + kChunkVNewOffset),
            kChunk, kChunk, kChunk, kHeadDim,
            kChunk, kChunk, kHeadDim);
        ChunkStoreFinalScaledOutput(head, rowBase, validSteps);

        ChunkLoadGateFactors(valueIndex);
        ChunkBuildLastDecayFactors();
        ChunkScaleRows(
            kChunkKeyOffset,
            kChunkScratchBase + kChunkKbOffset,
            ChunkExpRow(),
            kChunkStateUpdateScale);
        ChunkCubeGmGm<true, true>(
            ChunkLargeHalf(),
            ChunkPtr(kChunkScratchBase + kChunkKbOffset),
            ChunkPtr(kChunkScratchBase + kChunkVNewOffset),
            kChunk, kHeadDim, kChunk, kHeadDim,
            kHeadDim, kChunk, kHeadDim);
        ChunkUpdateAndStoreState(head);
    }

    __aicore__ inline void ChunkStageGm(
        __cbuf__ half *destination,
        __gm__ half *source,
        uint32_t rows,
        uint32_t cols)
    {
        const uint64_t nzPara = (static_cast<uint64_t>(rows) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1;
        set_mte2_nz_para(nzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            destination, source, 0,
            static_cast<uint64_t>(cols * sizeof(half)), rows, cols,
            static_cast<uint64_t>(0), false, false);
    }

    __aicore__ inline void ChunkStageUb(
        __cbuf__ half *destination,
        __ubuf__ half *source,
        uint32_t rows,
        uint32_t cols)
    {
        for (uint32_t colBlock = 0; colBlock < cols / kCubeBlock; ++colBlock) {
            copy_ubuf_to_cbuf(
                destination + colBlock * rows * kCubeBlock,
                source + colBlock * kCubeBlock,
                0, static_cast<uint16_t>(rows), 1,
                static_cast<uint16_t>((cols / kCubeBlock) - 1U), 0);
        }
    }

    template <bool transpose>
    __aicore__ inline void ChunkLoadA(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceCols,
        uint32_t logicalM)
    {
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceCols / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalM / kCubeBlock), transpose);
    }

    template <bool hardwareTranspose>
    __aicore__ inline void ChunkLoadB(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceCols,
        uint32_t logicalN)
    {
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceCols / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalN / kCubeBlock), hardwareTranspose);
    }

    __aicore__ inline void ChunkMadFix(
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

    template <bool transposeA, bool hardwareTransposeB>
    __aicore__ inline void ChunkCubeGmGm(
        LocalTensor<half> output,
        __gm__ half *a,
        __gm__ half *b,
        uint32_t aRows,
        uint32_t aCols,
        uint32_t bRows,
        uint32_t bCols,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kChunkL1BOffset;
        FenceAll();
        ChunkStageGm(l1A, a, aRows, aCols);
        ChunkStageGm(l1B, b, bRows, bCols);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        ChunkLoadA<transposeA>(l1A, aRows, aCols, m);
        ChunkLoadB<hardwareTransposeB>(l1B, bRows, bCols, n);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        ChunkMadFix(output, m, k, n);
    }

    template <bool hardwareTransposeB>
    __aicore__ inline void ChunkCubeUbGm(
        LocalTensor<half> output,
        LocalTensor<half> a,
        __gm__ half *b,
        uint32_t aRows,
        uint32_t aCols,
        uint32_t bRows,
        uint32_t bCols,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kChunkL1BOffset;
        FenceAll();
        ChunkStageUb(l1A, UbHalf(a), aRows, aCols);
        ChunkStageGm(l1B, b, bRows, bCols);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        ChunkLoadA<false>(l1A, aRows, aCols, m);
        ChunkLoadB<hardwareTransposeB>(l1B, bRows, bCols, n);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        ChunkMadFix(output, m, k, n);
    }

    __aicore__ inline void ChunkCubeGmUbB(
        LocalTensor<half> output,
        __gm__ half *a,
        LocalTensor<half> b,
        uint32_t bRows,
        uint32_t bCols,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kChunkL1BOffset;
        FenceAll();
        ChunkStageGm(l1A, a, m, k);
        ChunkStageUb(l1B, UbHalf(b), bRows, bCols);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        ChunkLoadA<false>(l1A, m, k, m);
        ChunkLoadB<true>(l1B, bRows, bCols, n);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        ChunkMadFix(output, m, k, n);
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
        const float decay = Decay().GetValue(head);
        const float beta = Beta().GetValue(head);

        Muls(State(), State(), decay, kStatePerHead);
        Cast(LargeHalf(), State(), RoundMode::CAST_RINT, kStatePerHead);
        Cast(QHalf(), Q(), RoundMode::CAST_RINT, kHeadDim);
        Cast(KHalf(), K(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        CubeMatvec(KHalf(), LargeHalf(), KvHalf());
        Cast(Kv(), KvHalf(), RoundMode::CAST_NONE, kHeadDim);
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

        Cast(LargeHalf(), State(), RoundMode::CAST_RINT, kStatePerHead);
        FenceAll();
        CubeMatvec(QHalf(), LargeHalf(), KvHalf());

        PrepareCopyOut();
        DataCopy(coreOutGm_[(step * kHeads + head) * kHeadDim], KvHalf(), kHeadDim);
        FinishCopyOut();
        PrepareCopyOut();
        DataCopy(recurrentOutGm_[stateBase], State(), kStatePerHead);
        FinishCopyOut();
    }

    __aicore__ inline void RecurrentStepVector(
        uint32_t step,
        uint32_t head,
        bool scaledOutput = false)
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
        if (scaledOutput) {
            Muls(
                Out(),
                Out(),
                kChunkOutputRecoveryScale,
                kHeadDim);
        }
        FenceAll();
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
    GlobalTensor<half> coreOutGm_;
    GlobalTensor<half> convOutGm_;
    GlobalTensor<float> recurrentOutGm_;
    GlobalTensor<half> workspaceHalfGm_;
    GlobalTensor<float> workspaceFloatGm_;
    uint32_t steps_;
    uint32_t validSteps_;
    uint32_t recurrentMode_;
    uint32_t chunkSlotHalfBase_;
    uint32_t chunkSlotFloatBase_;
};

extern "C" __global__ __aicore__ void qwen35_gdn_prefill(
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
    KernelQwen35GdnPrefill op;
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
        tilingData.steps,
        tilingData.recurrentMode);
    op.Process();
}

extern "C" __global__ __aicore__ void qwen35_gdn_prefill_padded(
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
    // DAV-L311 forbids a scalar FP16-to-uint cast in an AICore function.
    // Decode the positive, exact-integer FP16 carrier from its bits instead.
    // The declared range 1..128 has unbiased exponents 0..7, so the shift is
    // always in 3..10 and never needs a floating-point operation.
    GlobalTensor<uint16_t> validStepsGm;
    validStepsGm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint16_t *>(validStepsCarrier), 16U);
    const uint32_t rawBits =
        static_cast<uint32_t>(validStepsGm.GetValue(0));
    const uint32_t exponent = (rawBits >> 10U) & 0x1fU;
    uint32_t validSteps = 0U;
    if ((rawBits & 0x8000U) == 0U &&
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
            validSteps = 0U;
        }
    }
    KernelQwen35GdnPrefill op;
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
        validSteps,
        tilingData.recurrentMode);
    op.Process();
}
