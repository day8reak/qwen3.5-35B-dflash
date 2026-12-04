#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kRows = 16U;
constexpr uint32_t kVocab = 248320U;
constexpr uint32_t kTile = 8192U;
constexpr uint32_t kContractTag = 0x3516A001U;
static_assert(kVocab % 16U == 0U);
static_assert(kTile % 16U == 0U);
static_assert(kTile * sizeof(half) <= 122880U);
}  // namespace

class KernelQwen35Top1T16Vocab {
public:
    __aicore__ inline KernelQwen35Top1T16Vocab() {}

    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR tokenIds)
    {
        logitsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(logits), kRows * kVocab);
        tokenIdsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(tokenIds), kRows);
        pipe_.InitBuffer(tileBuffer_, kTile * sizeof(half));
        pipe_.InitBuffer(outputBuffer_, kRows * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0U) {
            return;
        }

        for (uint32_t row = 0U; row < kRows; ++row) {
            Output().SetValue(row, static_cast<int32_t>(FindBestIndex(row)));
        }

        // int32[16] is exactly 64 bytes, so one aligned MTE3 transfer publishes
        // the complete result. This avoids v1's sixteen disjoint 4-byte scalar
        // GM stores while preserving output order and the public ABI.
        SyncEvent<HardEvent::S_MTE3>();
        DataCopy(tokenIdsGm_, Output(), kRows);
        SyncEvent<HardEvent::MTE3_S>();
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline uint32_t FindBestIndex(uint32_t row)
    {
        uint32_t bestIndex = 0U;
        float bestValue = 0.0f;
        bool initialized = false;
        for (uint32_t offset = 0U; offset < kVocab; offset += kTile) {
            const uint32_t count =
                offset + kTile <= kVocab ? kTile : kVocab - offset;
            SyncEvent<HardEvent::S_MTE2>();
            DataCopy(Tile(), logitsGm_[row * kVocab + offset], count);
            SyncEvent<HardEvent::MTE2_S>();

            // The frozen input domain is finite FP16. Converting an FP16
            // value to FP32 preserves its exact order. Updating only on a
            // strict greater-than keeps the first (lowest) token ID on ties.
            for (uint32_t element = 0U; element < count; ++element) {
                const float value =
                    static_cast<float>(Tile().GetValue(element));
                if (!initialized || value > bestValue) {
                    bestValue = value;
                    bestIndex = offset + element;
                    initialized = true;
                }
            }
        }
        return bestIndex;
    }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t id =
            static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    __aicore__ inline LocalTensor<half> Tile()
    {
        return tileBuffer_.Get<half>();
    }

    __aicore__ inline LocalTensor<int32_t> Output()
    {
        return outputBuffer_.Get<int32_t>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> tileBuffer_;
    TBuf<TPosition::VECCALC> outputBuffer_;
    GlobalTensor<half> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
};

extern "C" __global__ __aicore__ void qwen35_top1_t16_vocab(
    GM_ADDR logits, GM_ADDR tokenIds, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.contract_tag != kContractTag) {
        return;
    }
    KernelQwen35Top1T16Vocab op;
    op.Init(logits, tokenIds);
    op.Process();
}
