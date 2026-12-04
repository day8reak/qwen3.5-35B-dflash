#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 16;
constexpr uint32_t kColumns = 64;
constexpr uint32_t kElements = kRows * kColumns;
constexpr uint32_t kGateHalfOffset = 0;
constexpr uint32_t kGateHalfBytes = kElements * sizeof(half);
constexpr uint32_t kUpHalfOffset = kGateHalfOffset + kGateHalfBytes;
constexpr uint32_t kUpHalfBytes = kElements * sizeof(half);
constexpr uint32_t kDstHalfOffset = kUpHalfOffset + kUpHalfBytes;
constexpr uint32_t kDstHalfBytes = kElements * sizeof(half);
constexpr uint32_t kGateFOffset = kDstHalfOffset + kDstHalfBytes;
constexpr uint32_t kGateFBytes = kElements * sizeof(float);
constexpr uint32_t kUpFOffset = kGateFOffset + kGateFBytes;
constexpr uint32_t kUpFBytes = kElements * sizeof(float);
constexpr uint32_t kTmpFOffset = kUpFOffset + kUpFBytes;
constexpr uint32_t kTmpFBytes = kElements * sizeof(float);
constexpr uint32_t kUbBytes = kTmpFOffset + kTmpFBytes;

static_assert(kElements == 1024, "unexpected M16/N64 tile");
static_assert(kUbBytes == 18432 && kUbBytes <= 120 * 1024,
              "gated MLP tile exceeds usable UB");
static_assert(
    (kGateHalfOffset % 32) == 0 && (kUpHalfOffset % 32) == 0 &&
        (kDstHalfOffset % 32) == 0 && (kGateFOffset % 32) == 0 &&
        (kUpFOffset % 32) == 0 && (kTmpFOffset % 32) == 0,
    "all UB offsets must be 32-byte aligned");
}  // namespace

class KernelQwen35GatedMlpTileProbe {
public:
    __aicore__ inline KernelQwen35GatedMlpTileProbe() {}

    __aicore__ inline void Init(GM_ADDR gate, GM_ADDR up, GM_ADDR output)
    {
        gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), kElements);
        upGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(up), kElements);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output), kElements);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        PrepareCopyIn();
        DataCopy(GateHalf(), gateGm_, kElements);
        DataCopy(UpHalf(), upGm_, kElements);
        FinishCopyIn();
        Cast(GateF(), GateHalf(), RoundMode::CAST_NONE, kElements);
        Cast(UpF(), UpHalf(), RoundMode::CAST_NONE, kElements);
        FenceAll();

        // Exact product contract for the FP16 projection boundary:
        // FP32(gate) / (1 + exp(-FP32(gate))) * FP32(up), then one FP16 cast.
        Muls(TmpF(), GateF(), -1.0f, kElements);
        Exp(TmpF(), TmpF(), kElements);
        Adds(TmpF(), TmpF(), 1.0f, kElements);
        Reciprocal(TmpF(), TmpF(), kElements);
        Mul(GateF(), GateF(), TmpF(), kElements);
        Mul(GateF(), GateF(), UpF(), kElements);
        FenceAll();
        Cast(DstHalf(), GateF(), RoundMode::CAST_RINT, kElements);
        FenceAll();

        PrepareCopyOut();
        DataCopy(outputGm_, DstHalf(), kElements);
        FinishCopyOut();
        FenceAll();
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
    __aicore__ inline LocalTensor<half> GateHalf() { return Local<half>(kElements, kGateHalfOffset); }
    __aicore__ inline LocalTensor<half> UpHalf() { return Local<half>(kElements, kUpHalfOffset); }
    __aicore__ inline LocalTensor<half> DstHalf() { return Local<half>(kElements, kDstHalfOffset); }
    __aicore__ inline LocalTensor<float> GateF() { return Local<float>(kElements, kGateFOffset); }
    __aicore__ inline LocalTensor<float> UpF() { return Local<float>(kElements, kUpFOffset); }
    __aicore__ inline LocalTensor<float> TmpF() { return Local<float>(kElements, kTmpFOffset); }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> gateGm_;
    GlobalTensor<half> upGm_;
    GlobalTensor<half> outputGm_;
};

extern "C" __global__ __aicore__ void qwen35_gated_mlp_tile_probe(
    GM_ADDR gate, GM_ADDR up, GM_ADDR output)
{
    KernelQwen35GatedMlpTileProbe op;
    op.Init(gate, up, output);
    op.Process();
}
