#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kCarrierElements = 1U * 32U * 128U * 256U;
constexpr uint32_t kBlockCount = 16U;
constexpr uint32_t kExpectedElementsPerBlock =
    kCarrierElements / kBlockCount;
constexpr uint32_t kExpectedTileElements = 16384U;
constexpr uint32_t kTileBytes =
    kExpectedTileElements * sizeof(half);

static_assert(kCarrierElements == 1048576U);
static_assert(kExpectedElementsPerBlock == 65536U);
static_assert(kTileBytes == 32768U);
}  // namespace

class KernelQwen35RecurrentCarrierCopy {
public:
    __aicore__ inline KernelQwen35RecurrentCarrierCopy() {}

    __aicore__ inline void Init(
        GM_ADDR carrierIn,
        GM_ADDR carrierOut,
        uint32_t elementsPerBlock,
        uint32_t tileElements)
    {
        elementsPerBlock_ = elementsPerBlock;
        tileElements_ = tileElements;
        const uint32_t blockOffset =
            AscendC::GetBlockIdx() * elementsPerBlock_;
        inputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(carrierIn) + blockOffset,
            elementsPerBlock_);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(carrierOut) + blockOffset,
            elementsPerBlock_);
        pipe_.InitBuffer(workBuf_, kTileBytes);
    }

    __aicore__ inline void Process()
    {
        if (elementsPerBlock_ != kExpectedElementsPerBlock ||
            tileElements_ != kExpectedTileElements) {
            return;
        }
        LocalTensor<half> tile =
            workBuf_.Get<half>(tileElements_);
        const uint32_t tileCount =
            elementsPerBlock_ / tileElements_;
        for (uint32_t tileIndex = 0U;
             tileIndex < tileCount;
             ++tileIndex) {
            const uint32_t offset = tileIndex * tileElements_;
            DataCopy(tile, inputGm_[offset], tileElements_);
            SyncEvent<HardEvent::MTE2_MTE3>();
            DataCopy(outputGm_[offset], tile, tileElements_);
            SyncEvent<HardEvent::MTE3_MTE2>();
        }
    }

private:
    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t eventId =
            static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> inputGm_;
    GlobalTensor<half> outputGm_;
    uint32_t elementsPerBlock_;
    uint32_t tileElements_;
};

extern "C" __global__ __aicore__ void qwen35_recurrent_carrier_copy(
    GM_ADDR carrierIn,
    GM_ADDR carrierOut,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelQwen35RecurrentCarrierCopy op;
    op.Init(
        carrierIn,
        carrierOut,
        tilingData.elementsPerBlock,
        tilingData.tileElements);
    op.Process();
}
