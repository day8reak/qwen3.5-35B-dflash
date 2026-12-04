#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kQueryRows = 16;
constexpr uint32_t kContextRows = 128;
constexpr uint32_t kTotalRows = 144;
constexpr uint32_t kQueryHeads = 32;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kHalfHeadDim = kHeadDim / 2;
constexpr uint32_t kReduceCount = 64;
constexpr float kReciprocalHeadDim = 0.0078125f;
constexpr float kEpsilon = 1.0e-6f;

// The one-core correctness baseline holds one 128-lane vector in each UB
// region. Normalization and RoPE arithmetic stay FP32; OutputHalf is the
// frozen FP16 boundary between RMSNorm and RoPE as well as the final boundary.
constexpr uint32_t kSourceHalfOffset = 0;
constexpr uint32_t kSourceHalfBytes = kHeadDim * sizeof(half);
constexpr uint32_t kWeightHalfOffset =
    kSourceHalfOffset + kSourceHalfBytes;
constexpr uint32_t kWeightHalfBytes = kHeadDim * sizeof(half);
constexpr uint32_t kCosHalfOffset = kWeightHalfOffset + kWeightHalfBytes;
constexpr uint32_t kCosHalfBytes = kHeadDim * sizeof(half);
constexpr uint32_t kSinHalfOffset = kCosHalfOffset + kCosHalfBytes;
constexpr uint32_t kSinHalfBytes = kHeadDim * sizeof(half);
constexpr uint32_t kOutputHalfOffset = kSinHalfOffset + kSinHalfBytes;
constexpr uint32_t kOutputHalfBytes = kHeadDim * sizeof(half);
constexpr uint32_t kSourceFOffset = kOutputHalfOffset + kOutputHalfBytes;
constexpr uint32_t kSourceFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kWeightFOffset = kSourceFOffset + kSourceFBytes;
constexpr uint32_t kWeightFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kCosFOffset = kWeightFOffset + kWeightFBytes;
constexpr uint32_t kCosFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kSinFOffset = kCosFOffset + kCosFBytes;
constexpr uint32_t kSinFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kTmpFOffset = kSinFOffset + kSinFBytes;
constexpr uint32_t kTmpFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kAuxFOffset = kTmpFOffset + kTmpFBytes;
constexpr uint32_t kAuxFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kRopeFOffset = kAuxFOffset + kAuxFBytes;
constexpr uint32_t kRopeFBytes = kHeadDim * sizeof(float);
constexpr uint32_t kReduceOffset = kRopeFOffset + kRopeFBytes;
constexpr uint32_t kReduceBytes = kReduceCount * sizeof(float);
constexpr uint32_t kReduceWorkOffset = kReduceOffset + kReduceBytes;
constexpr uint32_t kReduceWorkBytes = kHeadDim * sizeof(float);
constexpr uint32_t kUbBytes = kReduceWorkOffset + kReduceWorkBytes;

static_assert(kHeadDim == 2U * kHalfHeadDim, "RoPE half-head geometry changed");
static_assert(kUbBytes == 5632U, "unexpected QKV-prepare UB map");
static_assert(kUbBytes <= 120U * 1024U, "QKV-prepare exceeds usable UB");
static_assert(
    (kSourceHalfOffset % 32U) == 0U &&
        (kWeightHalfOffset % 32U) == 0U &&
        (kCosHalfOffset % 32U) == 0U &&
        (kSinHalfOffset % 32U) == 0U &&
        (kOutputHalfOffset % 32U) == 0U &&
        (kSourceFOffset % 32U) == 0U &&
        (kWeightFOffset % 32U) == 0U &&
        (kCosFOffset % 32U) == 0U &&
        (kSinFOffset % 32U) == 0U &&
        (kTmpFOffset % 32U) == 0U &&
        (kAuxFOffset % 32U) == 0U &&
        (kRopeFOffset % 32U) == 0U &&
        (kReduceOffset % 32U) == 0U &&
        (kReduceWorkOffset % 32U) == 0U,
    "QKV-prepare UB offsets must be 32-byte aligned");
}  // namespace

class KernelQwen35DFlashQkvPrepare {
public:
    __aicore__ inline KernelQwen35DFlashQkvPrepare() {}

    __aicore__ inline void Init(
        GM_ADDR queryFlat,
        GM_ADDR keyFlat,
        GM_ADDR valueFlat,
        GM_ADDR qNormWeightDelta,
        GM_ADDR kNormWeightDelta,
        GM_ADDR rotaryCos,
        GM_ADDR rotarySin,
        GM_ADDR queryRope,
        GM_ADDR keyContext128Noise16,
        GM_ADDR valueContext128Noise16,
        GM_ADDR keyCommittableContext128,
        GM_ADDR valueCommittableContext128)
    {
        queryFlatGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(queryFlat),
            kQueryRows * kQueryHeads * kHeadDim);
        keyFlatGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(keyFlat),
            kTotalRows * kKvHeads * kHeadDim);
        valueFlatGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(valueFlat),
            kTotalRows * kKvHeads * kHeadDim);
        qNormWeightDeltaGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(qNormWeightDelta), kHeadDim);
        kNormWeightDeltaGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(kNormWeightDelta), kHeadDim);
        rotaryCosGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(rotaryCos),
            kTotalRows * kHeadDim);
        rotarySinGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(rotarySin),
            kTotalRows * kHeadDim);

        queryRopeGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(queryRope),
            kQueryHeads * kQueryRows * kHeadDim);
        keyContext128Noise16Gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(keyContext128Noise16),
            kKvHeads * kTotalRows * kHeadDim);
        valueContext128Noise16Gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(valueContext128Noise16),
            kKvHeads * kTotalRows * kHeadDim);
        keyCommittableContext128Gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(keyCommittableContext128),
            kKvHeads * kContextRows * kHeadDim);
        valueCommittableContext128Gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(valueCommittableContext128),
            kKvHeads * kContextRows * kHeadDim);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        if (AscendC::GetBlockIdx() != 0U) {
            return;
        }

        LoadWeight(qNormWeightDeltaGm_);
        for (uint32_t head = 0; head < kQueryHeads; ++head) {
            for (uint32_t row = 0; row < kQueryRows; ++row) {
                const uint32_t sourceOffset =
                    (row * kQueryHeads + head) * kHeadDim;
                const uint32_t destinationOffset =
                    (head * kQueryRows + row) * kHeadDim;
                const uint32_t rotaryOffset =
                    (kContextRows + row) * kHeadDim;
                NormalizeRopeAndStore(
                    queryFlatGm_, sourceOffset, rotaryOffset,
                    queryRopeGm_, destinationOffset);
            }
        }

        LoadWeight(kNormWeightDeltaGm_);
        for (uint32_t head = 0; head < kKvHeads; ++head) {
            for (uint32_t position = 0; position < kTotalRows; ++position) {
                const uint32_t sourceOffset =
                    (position * kKvHeads + head) * kHeadDim;
                const uint32_t destinationOffset =
                    (head * kTotalRows + position) * kHeadDim;
                const uint32_t rotaryOffset = position * kHeadDim;
                NormalizeRopeAndStore(
                    keyFlatGm_, sourceOffset, rotaryOffset,
                    keyContext128Noise16Gm_, destinationOffset);
                if (position < kContextRows) {
                    StoreOutput(
                        keyCommittableContext128Gm_,
                        (head * kContextRows + position) * kHeadDim);
                }
            }
        }

        for (uint32_t head = 0; head < kKvHeads; ++head) {
            for (uint32_t position = 0; position < kTotalRows; ++position) {
                const uint32_t sourceOffset =
                    (position * kKvHeads + head) * kHeadDim;
                const uint32_t destinationOffset =
                    (head * kTotalRows + position) * kHeadDim;
                CopyValueAndStore(
                    sourceOffset, valueContext128Noise16Gm_,
                    destinationOffset);
                if (position < kContextRows) {
                    StoreSource(
                        valueCommittableContext128Gm_,
                        (head * kContextRows + position) * kHeadDim);
                }
            }
        }
        FenceAll();
    }

private:
    template <typename T>
    __aicore__ inline LocalTensor<T> Local(uint32_t count, uint32_t offset)
    {
        return workBuf_.GetWithOffset<T>(count, offset);
    }

    __aicore__ inline LocalTensor<half> SourceHalf()
    {
        return Local<half>(kHeadDim, kSourceHalfOffset);
    }

    __aicore__ inline LocalTensor<half> WeightHalf()
    {
        return Local<half>(kHeadDim, kWeightHalfOffset);
    }

    __aicore__ inline LocalTensor<half> CosHalf()
    {
        return Local<half>(kHeadDim, kCosHalfOffset);
    }

    __aicore__ inline LocalTensor<half> SinHalf()
    {
        return Local<half>(kHeadDim, kSinHalfOffset);
    }

    __aicore__ inline LocalTensor<half> OutputHalf()
    {
        return Local<half>(kHeadDim, kOutputHalfOffset);
    }

    __aicore__ inline LocalTensor<float> SourceF()
    {
        return Local<float>(kHeadDim, kSourceFOffset);
    }

    __aicore__ inline LocalTensor<float> WeightF()
    {
        return Local<float>(kHeadDim, kWeightFOffset);
    }

    __aicore__ inline LocalTensor<float> CosF()
    {
        return Local<float>(kHeadDim, kCosFOffset);
    }

    __aicore__ inline LocalTensor<float> SinF()
    {
        return Local<float>(kHeadDim, kSinFOffset);
    }

    __aicore__ inline LocalTensor<float> TmpF()
    {
        return Local<float>(kHeadDim, kTmpFOffset);
    }

    __aicore__ inline LocalTensor<float> AuxF()
    {
        return Local<float>(kHeadDim, kAuxFOffset);
    }

    __aicore__ inline LocalTensor<float> RopeF()
    {
        return Local<float>(kHeadDim, kRopeFOffset);
    }

    __aicore__ inline LocalTensor<float> Reduce()
    {
        return Local<float>(kReduceCount, kReduceOffset);
    }

    __aicore__ inline LocalTensor<float> ReduceWork()
    {
        return Local<float>(kHeadDim, kReduceWorkOffset);
    }

    __aicore__ inline void FenceAll()
    {
        PipeBarrier<PIPE_ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t eventId =
            static_cast<event_t>(pipe_.FetchEventID<event>());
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

    __aicore__ inline void LoadWeight(GlobalTensor<half> &weight)
    {
        PrepareCopyIn();
        DataCopy(WeightHalf(), weight, kHeadDim);
        FinishCopyIn();
        Cast(WeightF(), WeightHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
        Adds(WeightF(), WeightF(), 1.0f, kHeadDim);
        FenceAll();
    }

    __aicore__ inline void NormalizeRopeAndStore(
        GlobalTensor<half> &source,
        uint32_t sourceOffset,
        uint32_t rotaryOffset,
        GlobalTensor<half> &destination,
        uint32_t destinationOffset)
    {
        PrepareCopyIn();
        DataCopy(SourceHalf(), source[sourceOffset], kHeadDim);
        DataCopy(CosHalf(), rotaryCosGm_[rotaryOffset], kHeadDim);
        DataCopy(SinHalf(), rotarySinGm_[rotaryOffset], kHeadDim);
        FinishCopyIn();

        Cast(SourceF(), SourceHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(CosF(), CosHalf(), RoundMode::CAST_NONE, kHeadDim);
        Cast(SinF(), SinHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();

        Mul(TmpF(), SourceF(), SourceF(), kHeadDim);
        ReduceSum(Reduce(), TmpF(), ReduceWork(), kHeadDim);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float meanSquare =
            Reduce().GetValue(0) * kReciprocalHeadDim + kEpsilon;
        Duplicate(Reduce(), meanSquare, kReduceCount);
        Sqrt(Reduce(), Reduce(), kReduceCount);
        FenceAll();
        Duplicate(AuxF(), 1.0f, kReduceCount);
        Div(Reduce(), AuxF(), Reduce(), kReduceCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        const float inverseRms = Reduce().GetValue(0);

        Muls(SourceF(), SourceF(), inverseRms, kHeadDim);
        Mul(SourceF(), SourceF(), WeightF(), kHeadDim);
        FenceAll();
        Cast(OutputHalf(), SourceF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();

        // Freeze the normalized FP16 boundary before all RoPE arithmetic.
        Cast(SourceF(), OutputHalf(), RoundMode::CAST_NONE, kHeadDim);
        FenceAll();
        Mul(RopeF(), SourceF(), CosF(), kHeadDim);
        Mul(
            TmpF(), SourceF()[kHalfHeadDim], SinF(), kHalfHeadDim);
        Mul(
            AuxF(), SourceF(), SinF()[kHalfHeadDim], kHalfHeadDim);
        FenceAll();
        Sub(RopeF(), RopeF(), TmpF(), kHalfHeadDim);
        Add(
            RopeF()[kHalfHeadDim], RopeF()[kHalfHeadDim],
            AuxF(), kHalfHeadDim);
        FenceAll();
        Cast(OutputHalf(), RopeF(), RoundMode::CAST_RINT, kHeadDim);
        FenceAll();
        StoreOutput(destination, destinationOffset);
    }

    __aicore__ inline void CopyValueAndStore(
        uint32_t sourceOffset,
        GlobalTensor<half> &destination,
        uint32_t destinationOffset)
    {
        PrepareCopyIn();
        DataCopy(SourceHalf(), valueFlatGm_[sourceOffset], kHeadDim);
        FinishCopyIn();
        StoreSource(destination, destinationOffset);
    }

    __aicore__ inline void StoreOutput(
        GlobalTensor<half> &destination,
        uint32_t destinationOffset)
    {
        PrepareCopyOut();
        DataCopy(destination[destinationOffset], OutputHalf(), kHeadDim);
        FinishCopyOut();
    }

    __aicore__ inline void StoreSource(
        GlobalTensor<half> &destination,
        uint32_t destinationOffset)
    {
        PrepareCopyOut();
        DataCopy(destination[destinationOffset], SourceHalf(), kHeadDim);
        FinishCopyOut();
    }

private:
    GlobalTensor<half> queryFlatGm_;
    GlobalTensor<half> keyFlatGm_;
    GlobalTensor<half> valueFlatGm_;
    GlobalTensor<half> qNormWeightDeltaGm_;
    GlobalTensor<half> kNormWeightDeltaGm_;
    GlobalTensor<half> rotaryCosGm_;
    GlobalTensor<half> rotarySinGm_;
    GlobalTensor<half> queryRopeGm_;
    GlobalTensor<half> keyContext128Noise16Gm_;
    GlobalTensor<half> valueContext128Noise16Gm_;
    GlobalTensor<half> keyCommittableContext128Gm_;
    GlobalTensor<half> valueCommittableContext128Gm_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
};

extern "C" __global__ __aicore__ void qwen35_d_flash_qkv_prepare(
    GM_ADDR queryFlat,
    GM_ADDR keyFlat,
    GM_ADDR valueFlat,
    GM_ADDR qNormWeightDelta,
    GM_ADDR kNormWeightDelta,
    GM_ADDR rotaryCos,
    GM_ADDR rotarySin,
    GM_ADDR queryRope,
    GM_ADDR keyContext128Noise16,
    GM_ADDR valueContext128Noise16,
    GM_ADDR keyCommittableContext128,
    GM_ADDR valueCommittableContext128,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)tilingData;
    (void)workspace;
    KernelQwen35DFlashQkvPrepare op;
    op.Init(
        queryFlat,
        keyFlat,
        valueFlat,
        qNormWeightDelta,
        kNormWeightDelta,
        rotaryCos,
        rotarySin,
        queryRope,
        keyContext128Noise16,
        valueContext128Noise16,
        keyCommittableContext128,
        valueCommittableContext128);
    op.Process();
}
