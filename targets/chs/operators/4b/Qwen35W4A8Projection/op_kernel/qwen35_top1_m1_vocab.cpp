#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kVocab = 248320U;
constexpr uint32_t kTile = 8192U;
constexpr uint32_t kContractTag = 0x3511A001U;
static_assert(kVocab % 16U == 0U);
static_assert(kTile % 16U == 0U);
static_assert(kTile * sizeof(half) <= 122880U);
}  // namespace

class KernelQwen35Top1M1Vocab {
public:
    __aicore__ inline KernelQwen35Top1M1Vocab() {}

    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR tokenIds)
    {
        logitsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(logits), kVocab);
        tokenIdsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(tokenIds), 1U);
        pipe_.InitBuffer(tileBuffer_, kTile * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0U) {
            return;
        }
        tokenIdsGm_.SetValue(0U, static_cast<int32_t>(FindBestIndex()));
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline uint32_t FindBestIndex()
    {
        uint32_t bestIndex = 0U;
        float bestValue = 0.0f;
        bool initialized = false;
        for (uint32_t offset = 0U; offset < kVocab; offset += kTile) {
            const uint32_t count =
                offset + kTile <= kVocab ? kTile : kVocab - offset;
            SyncEvent<HardEvent::S_MTE2>();
            DataCopy(Tile(), logitsGm_[offset], count);
            SyncEvent<HardEvent::MTE2_S>();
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

    TPipe pipe_;
    TBuf<TPosition::VECCALC> tileBuffer_;
    GlobalTensor<half> logitsGm_;
    GlobalTensor<int32_t> tokenIdsGm_;
};

extern "C" __global__ __aicore__ void qwen35_top1_m1_vocab(
    GM_ADDR logits, GM_ADDR tokenIds, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.contract_tag != kContractTag) {
        return;
    }
    KernelQwen35Top1M1Vocab op;
    op.Init(logits, tokenIds);
    op.Process();
}
