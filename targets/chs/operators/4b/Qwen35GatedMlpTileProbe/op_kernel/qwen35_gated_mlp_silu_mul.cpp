#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kColumns = 9216;
constexpr uint32_t kTileElements = 1024;
constexpr uint32_t kGateHalfOffset = 0;
constexpr uint32_t kGateHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kUpHalfOffset = kGateHalfOffset + kGateHalfBytes;
constexpr uint32_t kUpHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kDstHalfOffset = kUpHalfOffset + kUpHalfBytes;
constexpr uint32_t kDstHalfBytes = kTileElements * sizeof(half);
constexpr uint32_t kGateFOffset = kDstHalfOffset + kDstHalfBytes;
constexpr uint32_t kGateFBytes = kTileElements * sizeof(float);
constexpr uint32_t kUpFOffset = kGateFOffset + kGateFBytes;
constexpr uint32_t kUpFBytes = kTileElements * sizeof(float);
constexpr uint32_t kTmpFOffset = kUpFOffset + kUpFBytes;
constexpr uint32_t kTmpFBytes = kTileElements * sizeof(float);
constexpr uint32_t kUbBytes = kTmpFOffset + kTmpFBytes;

static_assert(kColumns % kTileElements == 0,
              "every full-width row must contain exact tiles");
static_assert(kUbBytes == 18432 && kUbBytes <= 120 * 1024,
              "gated MLP tile exceeds usable UB");
static_assert(
    (kGateHalfOffset % 32) == 0 && (kUpHalfOffset % 32) == 0 &&
        (kDstHalfOffset % 32) == 0 && (kGateFOffset % 32) == 0 &&
        (kUpFOffset % 32) == 0 && (kTmpFOffset % 32) == 0,
    "all UB offsets must be 32-byte aligned");
}  // namespace

class KernelQwen35GatedMlpSiluMul {
public:
    __aicore__ inline KernelQwen35GatedMlpSiluMul() {}

    __aicore__ inline void Init(
        GM_ADDR gate,
        GM_ADDR up,
        GM_ADDR output,
        uint32_t rows,
        uint32_t tileCount)
    {
        tileCount_ = tileCount;
        const uint32_t totalElements = rows * kColumns;
        gateGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(gate), totalElements);
        upGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(up), totalElements);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(output), totalElements);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t tile = 0; tile < tileCount_; ++tile) {
            const uint32_t offset = tile * kTileElements;
            PrepareCopyIn();
            DataCopy(GateHalf(), gateGm_[offset], kTileElements);
            DataCopy(UpHalf(), upGm_[offset], kTileElements);
            FinishCopyIn();

            Cast(GateF(), GateHalf(), RoundMode::CAST_NONE, kTileElements);
            Cast(UpF(), UpHalf(), RoundMode::CAST_NONE, kTileElements);
            FenceAll();

            // FP32(gate) / (1 + exp(-FP32(gate))) * FP32(up), then one
            // round-to-nearest FP16 cast at the down-projection boundary.
            Muls(TmpF(), GateF(), -1.0f, kTileElements);
            Exp(TmpF(), TmpF(), kTileElements);
            Adds(TmpF(), TmpF(), 1.0f, kTileElements);
            Reciprocal(TmpF(), TmpF(), kTileElements);
            Mul(GateF(), GateF(), TmpF(), kTileElements);
            Mul(GateF(), GateF(), UpF(), kTileElements);
            FenceAll();
            Cast(DstHalf(), GateF(), RoundMode::CAST_RINT, kTileElements);
            FenceAll();

            PrepareCopyOut();
            DataCopy(outputGm_[offset], DstHalf(), kTileElements);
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
    __aicore__ inline LocalTensor<half> GateHalf()
    {
        return Local<half>(kTileElements, kGateHalfOffset);
    }
    __aicore__ inline LocalTensor<half> UpHalf()
    {
        return Local<half>(kTileElements, kUpHalfOffset);
    }
    __aicore__ inline LocalTensor<half> DstHalf()
    {
        return Local<half>(kTileElements, kDstHalfOffset);
    }
    __aicore__ inline LocalTensor<float> GateF()
    {
        return Local<float>(kTileElements, kGateFOffset);
    }
    __aicore__ inline LocalTensor<float> UpF()
    {
        return Local<float>(kTileElements, kUpFOffset);
    }
    __aicore__ inline LocalTensor<float> TmpF()
    {
        return Local<float>(kTileElements, kTmpFOffset);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> gateGm_;
    GlobalTensor<half> upGm_;
    GlobalTensor<half> outputGm_;
    uint32_t tileCount_;
};

extern "C" __global__ __aicore__ void qwen35_gated_mlp_silu_mul(
    GM_ADDR gate,
    GM_ADDR up,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    KernelQwen35GatedMlpSiluMul op;
    op.Init(
        gate, up, output, tilingData.rows, tilingData.tile_count);
    op.Process();
}
