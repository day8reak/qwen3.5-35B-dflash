#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHeads = 32;
constexpr uint32_t kHidden = 128;
constexpr uint32_t kTileRows = 16;
constexpr uint32_t kTileElements = kTileRows * kHidden;
constexpr uint32_t kReduceCount = 64;
constexpr float kReciprocalHidden = 0.0078125f;
constexpr float kEpsilon = 1.0e-6f;
constexpr float kScaledCoreEpsilon = 1.048576f;  // 1e-6 * 2^20.

constexpr uint32_t kCoreHalfOffset = 0;
constexpr uint32_t kCoreHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kGateHalfOffset = kCoreHalfOffset + kCoreHalfBytes;
constexpr uint32_t kGateHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kWeightHalfOffset = kGateHalfOffset + kGateHalfBytes;
constexpr uint32_t kWeightHalfBytes = kHidden * sizeof(half);
constexpr uint32_t kOutputHalfOffset = kWeightHalfOffset + kWeightHalfBytes;
constexpr uint32_t kOutputHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kCoreFloatOffset = kOutputHalfOffset + kOutputHalfBytes;
constexpr uint32_t kCoreFloatBytes = kTileElements * sizeof(float);
constexpr uint32_t kGateFloatOffset = kCoreFloatOffset + kCoreFloatBytes;
constexpr uint32_t kGateFloatBytes = kTileElements * sizeof(float);
constexpr uint32_t kTmpFloatOffset = kGateFloatOffset + kGateFloatBytes;
constexpr uint32_t kTmpFloatBytes = kTileElements * sizeof(float);
constexpr uint32_t kReduceOffset = kTmpFloatOffset + kTmpFloatBytes;
constexpr uint32_t kReduceBytes = kReduceCount * sizeof(float);
constexpr uint32_t kReduceWorkOffset = kReduceOffset + kReduceBytes;
constexpr uint32_t kReduceWorkBytes = kHidden * sizeof(float);
constexpr uint32_t kUbBytes = kReduceWorkOffset + kReduceWorkBytes;

static_assert(kHeads * kHidden == 4096, "unexpected Qwen3.5 value width");
static_assert(kUbBytes == 37888, "unexpected H128 RMSNormGated UB size");
static_assert(kUbBytes <= 120 * 1024, "H128 RMSNormGated exceeds usable UB");
static_assert(
    (kCoreHalfOffset % 32) == 0 && (kGateHalfOffset % 32) == 0 &&
        (kWeightHalfOffset % 32) == 0 && (kOutputHalfOffset % 32) == 0 &&
        (kCoreFloatOffset % 32) == 0 && (kGateFloatOffset % 32) == 0 &&
        (kTmpFloatOffset % 32) == 0 && (kReduceOffset % 32) == 0 &&
        (kReduceWorkOffset % 32) == 0,
    "all H128 RMSNormGated UB offsets must be 32-byte aligned");
}  // namespace

class KernelQwen35GdnRmsNormGateH128 {
public:
    __aicore__ inline KernelQwen35GdnRmsNormGateH128() {}

    __aicore__ inline void Init(
        GM_ADDR coreAttnOut,
        GM_ADDR gateZ,
        GM_ADDR normWeight,
        GM_ADDR gatedOutput,
        uint32_t rows,
        uint32_t coreScaleLog2)
    {
        rows_ = rows;
        // A producer may explicitly carry core values at 2^10 across the
        // physical FP16 boundary. Scaling epsilon by 2^20 preserves
        // x/sqrt(mean(x^2)+eps) at the paired mathematical boundary.
        const bool scaledCore = coreScaleLog2 == 10U;
        epsilon_ = scaledCore ? kScaledCoreEpsilon : kEpsilon;
        const uint32_t elements = rows * kHidden;
        coreGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(coreAttnOut), elements);
        gateGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gateZ), elements);
        weightGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(normWeight), kHidden);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gatedOutput), elements);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        // Every supported shape has a row count divisible by 16. Keep the
        // learned weight resident and batch the independent row transfers and
        // FP32 SiLU vector work. RMS reduction and all public FP16 boundaries
        // retain their original per-row order.
        PrepareCopyIn();
        DataCopy(WeightHalf(), weightGm_, kHidden);
        FinishCopyIn();

        for (uint32_t rowBase = 0; rowBase < rows_; rowBase += kTileRows) {
        const uint32_t gmOffset = rowBase * kHidden;
        PrepareCopyIn();
        DataCopy(CoreHalf(), coreGm_[gmOffset], kTileElements);
        DataCopy(GateHalf(), gateGm_[gmOffset], kTileElements);
        FinishCopyIn();

        for (uint32_t localRow = 0; localRow < kTileRows; ++localRow) {
            const uint32_t offset = localRow * kHidden;
            Cast(
                CoreFloat()[offset],
                CoreHalf()[offset],
                RoundMode::CAST_NONE,
                kHidden);
            FenceAll();
            Mul(
                TmpFloat()[offset],
                CoreFloat()[offset],
                CoreFloat()[offset],
                kHidden);
            ReduceSum(
                Reduce(),
                TmpFloat()[offset],
                ReduceWork(),
                kHidden);
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float meanSquare =
                Reduce().GetValue(0) * kReciprocalHidden + epsilon_;

            Duplicate(Reduce(), meanSquare, kReduceCount);
            Rsqrt(Reduce(), Reduce(), kReduceCount);
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseRmsEstimate = Reduce().GetValue(0);
            const float inverseRms = inverseRmsEstimate *
                (1.5f - 0.5f * meanSquare * inverseRmsEstimate *
                    inverseRmsEstimate);

            Muls(
                CoreFloat()[offset],
                CoreFloat()[offset],
                inverseRms,
                kHidden);
            FenceAll();
            Cast(
                CoreHalf()[offset],
                CoreFloat()[offset],
                RoundMode::CAST_RINT,
                kHidden);
            FenceAll();
            Mul(
                OutputHalf()[offset],
                CoreHalf()[offset],
                WeightHalf(),
                kHidden);
            FenceAll();
        }

        // Match the official operation order under the FP16 graph ABI:
        // normalize and weight per row, then evaluate the same FP32 SiLU and
        // final product over one contiguous 16-row vector batch.
        Cast(CoreFloat(), OutputHalf(), RoundMode::CAST_NONE, kTileElements);
        Cast(GateFloat(), GateHalf(), RoundMode::CAST_NONE, kTileElements);
        FenceAll();
        Muls(TmpFloat(), GateFloat(), -1.0f, kTileElements);
        Exp(TmpFloat(), TmpFloat(), kTileElements);
        Adds(TmpFloat(), TmpFloat(), 1.0f, kTileElements);
        Reciprocal(TmpFloat(), TmpFloat(), kTileElements);
        Mul(GateFloat(), GateFloat(), TmpFloat(), kTileElements);
        Mul(CoreFloat(), CoreFloat(), GateFloat(), kTileElements);
        FenceAll();
        Cast(OutputHalf(), CoreFloat(), RoundMode::CAST_RINT, kTileElements);
        FenceAll();

        PrepareCopyOut();
        DataCopy(outputGm_[gmOffset], OutputHalf(), kTileElements);
        FinishCopyOut();
        FenceAll();
        }
    }

private:
    __aicore__ inline void FenceAll() { PipeBarrier<PIPE_ALL>(); }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t id = static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(id);
        WaitFlag<event>(id);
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
    __aicore__ inline LocalTensor<half> CoreHalf()
    {
        return Local<half>(kTileElements, kCoreHalfOffset);
    }
    __aicore__ inline LocalTensor<half> GateHalf()
    {
        return Local<half>(kTileElements, kGateHalfOffset);
    }
    __aicore__ inline LocalTensor<half> WeightHalf()
    {
        return Local<half>(kHidden, kWeightHalfOffset);
    }
    __aicore__ inline LocalTensor<half> OutputHalf()
    {
        return Local<half>(kTileElements, kOutputHalfOffset);
    }
    __aicore__ inline LocalTensor<float> CoreFloat()
    {
        return Local<float>(kTileElements, kCoreFloatOffset);
    }
    __aicore__ inline LocalTensor<float> GateFloat()
    {
        return Local<float>(kTileElements, kGateFloatOffset);
    }
    __aicore__ inline LocalTensor<float> TmpFloat()
    {
        return Local<float>(kTileElements, kTmpFloatOffset);
    }
    __aicore__ inline LocalTensor<float> Reduce()
    {
        return Local<float>(kReduceCount, kReduceOffset);
    }
    __aicore__ inline LocalTensor<float> ReduceWork()
    {
        return Local<float>(kHidden, kReduceWorkOffset);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> coreGm_;
    GlobalTensor<half> gateGm_;
    GlobalTensor<half> weightGm_;
    GlobalTensor<half> outputGm_;
    uint32_t rows_;
    float epsilon_;
};

extern "C" __global__ __aicore__ void qwen35_gdn_rms_norm_gate_h128(
    GM_ADDR coreAttnOut,
    GM_ADDR gateZ,
    GM_ADDR normWeight,
    GM_ADDR gatedOutput,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    KernelQwen35GdnRmsNormGateH128 op;
    op.Init(
        coreAttnOut,
        gateZ,
        normWeight,
        gatedOutput,
        tilingData.rows,
        tilingData.coreScaleLog2);
    op.Process();
}
