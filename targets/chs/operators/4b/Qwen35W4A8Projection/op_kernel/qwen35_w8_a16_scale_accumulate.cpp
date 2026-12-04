#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kGroups = 20U;
constexpr uint32_t kM = 16U;
constexpr uint32_t kN = 128U;

constexpr uint32_t kDotOffset = 0U;
constexpr uint32_t kDotBytes = kN * sizeof(int32_t);
constexpr uint32_t kDotFloatOffset = kDotOffset + kDotBytes;
constexpr uint32_t kDotFloatBytes = kN * sizeof(float);
constexpr uint32_t kWeightScaleOffset = kDotFloatOffset + kDotFloatBytes;
constexpr uint32_t kWeightScaleBytes = kN * sizeof(half);
constexpr uint32_t kWeightScaleFloatOffset =
    kWeightScaleOffset + kWeightScaleBytes;
constexpr uint32_t kWeightScaleFloatBytes = kN * sizeof(float);
constexpr uint32_t kPartialFloatOffset =
    kWeightScaleFloatOffset + kWeightScaleFloatBytes;
constexpr uint32_t kPartialFloatBytes = kN * sizeof(float);
constexpr uint32_t kPartialHalfOffset =
    kPartialFloatOffset + kPartialFloatBytes;
constexpr uint32_t kPartialHalfBytes = kN * sizeof(half);
constexpr uint32_t kAccumulatorFloatOffset =
    kPartialHalfOffset + kPartialHalfBytes;
constexpr uint32_t kAccumulatorFloatBytes = kN * sizeof(float);
constexpr uint32_t kAccumulatorHalfOffset =
    kAccumulatorFloatOffset + kAccumulatorFloatBytes;
constexpr uint32_t kAccumulatorHalfBytes = kN * sizeof(half);
constexpr uint32_t kScaleRowOffset =
    kAccumulatorHalfOffset + kAccumulatorHalfBytes;
constexpr uint32_t kScaleRowBytes = 32U * sizeof(half);
constexpr uint32_t kUbBytes = kScaleRowOffset + kScaleRowBytes;
static_assert(kUbBytes <= 8U * 1024U);
}  // namespace

class KernelQwen35W8A16ScaleAccumulate {
public:
    __aicore__ inline KernelQwen35W8A16ScaleAccumulate() {}

    __aicore__ inline void Init(
        GM_ADDR groupDot, GM_ADDR activationScale,
        GM_ADDR weightScale, GM_ADDR groupPartial, GM_ADDR output)
    {
        dotGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(groupDot),
            kGroups * kM * kN);
        activationScaleGm_ =
            reinterpret_cast<__gm__ uint16_t *>(activationScale);
        weightScaleGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(weightScale),
            kGroups * kN);
        partialGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(groupPartial),
            kGroups * kM * kN);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(output), kM * kN);
        pipe_.InitBuffer(work_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t row = 0U; row < kM; ++row) {
            CopyScaleRow(row);
            Duplicate(AccumulatorHalf(), static_cast<half>(0.0f), kN);
            FenceAll();
            for (uint32_t group = 0U; group < kGroups; ++group) {
                CopyInputs(group, row);
                const float activationScale =
                    static_cast<float>(ScaleRow().GetValue(group));
                ComputeGroup(activationScale);
                CopyPartial(group, row);
            }
            CopyOutput(row);
        }
        FenceAll();
    }

private:
    __aicore__ inline void CopyScaleRow(uint32_t row)
    {
        SyncEvent<HardEvent::S_MTE2>();
        SyncEvent<HardEvent::MTE3_MTE2>();
        copy_gm_to_ubuf_align_v2(
            reinterpret_cast<__ubuf__ uint16_t *>(
                ScaleRow().GetPhyAddr()),
            activationScaleGm_ + row * kGroups,
            static_cast<uint8_t>(0), 1,
            kGroups * sizeof(half),
            0, 0, false,
            kGroups * sizeof(half),
            kGroups * sizeof(half));
        SyncEvent<HardEvent::MTE2_S>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void CopyInputs(
        uint32_t group, uint32_t row)
    {
        SyncEvent<HardEvent::V_MTE2>();
        SyncEvent<HardEvent::MTE3_MTE2>();
        DataCopy(
            Dot(),
            dotGm_[(group * kM + row) * kN],
            kN);
        DataCopy(
            WeightScale(),
            weightScaleGm_[group * kN],
            kN);
        SyncEvent<HardEvent::MTE2_V>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void ComputeGroup(float activationScale)
    {
        Cast(DotFloat(), Dot(), RoundMode::CAST_NONE, kN);
        Cast(
            WeightScaleFloat(), WeightScale(),
            RoundMode::CAST_NONE, kN);
        FenceAll();
        Muls(
            PartialFloat(), DotFloat(), activationScale, kN);
        FenceAll();
        Mul(
            PartialFloat(), PartialFloat(),
            WeightScaleFloat(), kN);
        FenceAll();
        Cast(
            PartialHalf(), PartialFloat(),
            RoundMode::CAST_RINT, kN);
        FenceAll();

        Cast(
            AccumulatorFloat(), AccumulatorHalf(),
            RoundMode::CAST_NONE, kN);
        Cast(
            DotFloat(), PartialHalf(),
            RoundMode::CAST_NONE, kN);
        FenceAll();
        Add(
            AccumulatorFloat(), AccumulatorFloat(),
            DotFloat(), kN);
        FenceAll();
        Cast(
            AccumulatorHalf(), AccumulatorFloat(),
            RoundMode::CAST_RINT, kN);
        FenceAll();
    }

    __aicore__ inline void CopyPartial(
        uint32_t group, uint32_t row)
    {
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        DataCopy(
            partialGm_[(group * kM + row) * kN],
            PartialHalf(),
            kN);
        SyncEvent<HardEvent::MTE3_MTE2>();
        SyncEvent<HardEvent::MTE3_V>();
    }

    __aicore__ inline void CopyOutput(uint32_t row)
    {
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        DataCopy(
            outputGm_[row * kN], AccumulatorHalf(), kN);
        SyncEvent<HardEvent::MTE3_MTE2>();
        SyncEvent<HardEvent::MTE3_V>();
    }

    __aicore__ inline void FenceAll()
    {
        PipeBarrier<PIPE_ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t id =
            static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> Local(
        uint32_t count, uint32_t offset)
    {
        return work_.GetWithOffset<T>(count, offset);
    }

    __aicore__ inline LocalTensor<int32_t> Dot()
    {
        return Local<int32_t>(kN, kDotOffset);
    }

    __aicore__ inline LocalTensor<float> DotFloat()
    {
        return Local<float>(kN, kDotFloatOffset);
    }

    __aicore__ inline LocalTensor<half> WeightScale()
    {
        return Local<half>(kN, kWeightScaleOffset);
    }

    __aicore__ inline LocalTensor<float> WeightScaleFloat()
    {
        return Local<float>(kN, kWeightScaleFloatOffset);
    }

    __aicore__ inline LocalTensor<float> PartialFloat()
    {
        return Local<float>(kN, kPartialFloatOffset);
    }

    __aicore__ inline LocalTensor<half> PartialHalf()
    {
        return Local<half>(kN, kPartialHalfOffset);
    }

    __aicore__ inline LocalTensor<float> AccumulatorFloat()
    {
        return Local<float>(kN, kAccumulatorFloatOffset);
    }

    __aicore__ inline LocalTensor<half> AccumulatorHalf()
    {
        return Local<half>(kN, kAccumulatorHalfOffset);
    }

    __aicore__ inline LocalTensor<half> ScaleRow()
    {
        return Local<half>(32U, kScaleRowOffset);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> work_;
    GlobalTensor<int32_t> dotGm_;
    __gm__ uint16_t *activationScaleGm_;
    GlobalTensor<half> weightScaleGm_;
    GlobalTensor<half> partialGm_;
    GlobalTensor<half> outputGm_;
};

extern "C" __global__ __aicore__ void qwen35_w8_a16_scale_accumulate(
    GM_ADDR groupDot, GM_ADDR activationScale, GM_ADDR weightScale,
    GM_ADDR groupPartial, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    KernelQwen35W8A16ScaleAccumulate op;
    op.Init(
        groupDot, activationScale, weightScale,
        groupPartial, output);
    op.Process();
}
