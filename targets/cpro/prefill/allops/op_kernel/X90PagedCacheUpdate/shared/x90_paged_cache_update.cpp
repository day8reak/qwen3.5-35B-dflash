#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t CORE_NUM = 1;

class CacheUpdateKernel {
public:
    __aicore__ inline CacheUpdateKernel() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR updates, GM_ADDR targetBlock, GM_ADDR offsetInBlock, GM_ADDR input_ref,
                                const X90PagedCacheUpdateTilingData &tilingIn,
                                TPipe *pipeIn);
    __aicore__ inline void Process();

private:
    GlobalTensor<half> inputG;
    GlobalTensor<half> updatesG;
    GlobalTensor<uint32_t> targetBlockG;
    GlobalTensor<uint32_t> offsetInBlockG;

    GlobalTensor<half> outputG;

    uint32_t input_dim0;
    uint32_t input_dim1;
    uint32_t input_dim2;
    uint32_t input_dim3;
    uint32_t updates_dim0;
    uint32_t target_block;
    uint32_t offset_in_block;

    uint32_t block_id;
    uint32_t local_start;
    uint32_t local_end;

    LocalTensor<half> ubBuf[2];

    TPipe *pipe;
};

__aicore__ inline void CacheUpdateKernel::Init(GM_ADDR input, GM_ADDR updates, GM_ADDR targetBlock, GM_ADDR offsetInBlock, GM_ADDR input_ref,
                                const X90PagedCacheUpdateTilingData &tilingIn,
                                TPipe *pipeIn)
{
    pipe = pipeIn;

    input_dim0 = tilingIn.input_dim0; // 400
    input_dim1 = tilingIn.input_dim1; // 32
    input_dim2 = tilingIn.input_dim2; // 128
    input_dim3 = tilingIn.input_dim3; // 16 
    updates_dim0 = tilingIn.updates_dim0;  //  总数，有 265 个 32*16 的小块循环 ，这个在128->400 维度上遍历
    // target_block = tilingIn.target_block;  // 150
    // offset_in_block = tilingIn.offset_in_block;  // 5

    // block_id = GetBlockIdx();
    block_id = 0;

    uint32_t per_core = updates_dim0 / CORE_NUM;  // 33
    uint32_t remainder = updates_dim0 % CORE_NUM;  // 1
    if (block_id < remainder) { 
        //                0      * (33 + 1)  = 0 
        local_start = block_id * (per_core + 1);
        //                0     +  (33 + 1)  = 34
        local_end = local_start + (per_core + 1);
    } else { //在此情况下核0多做1个
        //               1 * (33 + 1) + (0~7 - 1) * 33     id=1时，local_start = 33 + 1 = 34
        //               1 * (33 + 1)  + (7 - 1) * 33      id=7时，local_start = 232
        local_start = remainder * (per_core + 1) + (block_id - remainder) * per_core;
        //              34     +     33    =    67      
        //              232    +     33    =    265
        local_end = local_start + per_core;
    }

    TBuf<TPosition::VECCALC> ubBufTemp0, ubBufTemp1;
    pipe->InitBuffer(ubBufTemp0, input_dim1 * input_dim3 * sizeof(half)); // 32*16 *(fp16)
    pipe->InitBuffer(ubBufTemp1, input_dim1 * input_dim3 * sizeof(half)); // 32*16 *(fp16)
    ubBuf[0] = ubBufTemp0.Get<half>();
    ubBuf[1] = ubBufTemp1.Get<half>();

    inputG.SetGlobalBuffer((__gm__ half *)input);
    updatesG.SetGlobalBuffer((__gm__ half *)updates);
    targetBlockG.SetGlobalBuffer((__gm__ uint32_t *)targetBlock);
    offsetInBlockG.SetGlobalBuffer((__gm__ uint32_t *)offsetInBlock);

    outputG.SetGlobalBuffer((__gm__ half *)input_ref);

    target_block = targetBlockG.GetValue(0);
    offset_in_block = offsetInBlockG.GetValue(0);

    // A functional cache output may have a different physical buffer from its input.
    // Copy ONLY live prefix pages [0 .. live_pages) before applying the new row updates!
    // When input == input_ref (single-bank in-place KV), zero bytes are copied.
    if (input != input_ref) {
        const uint32_t live_pages = (target_block < input_dim0)
            ? (target_block + (offset_in_block > 0U ? 1U : 0U))
            : input_dim0;
        const uint32_t copy_pages = (live_pages < input_dim0) ? live_pages : input_dim0;
        if (copy_pages > 0U) {
            // Double-buffer 48 KiB x 2 = 96 KiB to saturate LPDDR copy bandwidth.
            constexpr uint32_t chunk = 24576;
            TBuf<TPosition::VECIN> staging;
            pipe->InitBuffer(staging, 2 * chunk * sizeof(half));
            LocalTensor<half> base = staging.Get<half>();
            LocalTensor<half> tile[2] = {base[0], base[chunk]};
            const uint64_t count = static_cast<uint64_t>(copy_pages) * input_dim1 * input_dim2 * input_dim3;
            SetFlag<HardEvent::MTE3_MTE2>(0);
            SetFlag<HardEvent::MTE3_MTE2>(1);
            uint32_t step = 0;
            for (uint64_t offset = 0; offset < count; offset += chunk, ++step) {
                const uint32_t slot = step & 1;
                const uint32_t len = static_cast<uint32_t>((count - offset) < chunk ? (count - offset) : chunk);
                WaitFlag<HardEvent::MTE3_MTE2>(slot);
                DataCopy(tile[slot], inputG[offset], len);
                SetFlag<HardEvent::MTE2_MTE3>(slot);
                WaitFlag<HardEvent::MTE2_MTE3>(slot);
                DataCopy(outputG[offset], tile[slot], len);
                SetFlag<HardEvent::MTE3_MTE2>(slot);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(1);
        }
    }
}

__aicore__ inline void CacheUpdateKernel::Process()
{
    // 初始 PipeBarrier，确保所有流水起始状态一致
    PipeBarrier<PIPE_ALL>();
    uint32_t block_len = input_dim3 * sizeof(half) / 32;
    uint32_t head_stride = input_dim2 * block_len;
    DataCopyParams params;
    params.blockCount = static_cast<uint16_t>(input_dim1);
    params.blockLen = static_cast<uint16_t>(block_len);
    // params.srcGap = 0;
    params.srcStride = 0;
    // params.dstGap = static_cast<uint16_t>(head_stride - block_len);
    params.dstStride = static_cast<uint16_t>(head_stride - block_len);

    // 循环变量
    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);
    for (uint32_t t = local_start; t <= local_end; t++) { //local_end
        if (t != local_start) {
            uint32_t idx = t - 1;
            uint32_t buf_idx = idx % 2;
            uint32_t seq_idx = (offset_in_block + idx) % input_dim2;
            uint32_t batch_idx = (target_block + (offset_in_block + idx) / input_dim2) % input_dim0;
            uint64_t in_off = static_cast<uint64_t>(batch_idx) * input_dim1 * input_dim2 * input_dim3 + seq_idx * input_dim3;

            WaitFlag<HardEvent::MTE2_MTE3>(buf_idx);
            // DataCopy(inputG[in_off], ubBuf[buf_idx], params);
            DataCopy(outputG[in_off], ubBuf[buf_idx], params);
            SetFlag<HardEvent::MTE3_MTE2>(buf_idx);
        }
        if (t != local_end) {
            uint32_t idx = t;
            uint32_t buf_idx = idx % 2;
            uint32_t up_off = idx * input_dim1 * input_dim3;

            WaitFlag<HardEvent::MTE3_MTE2>(buf_idx);
            DataCopy(ubBuf[buf_idx], updatesG[up_off], input_dim3 * input_dim1);
            SetFlag<HardEvent::MTE2_MTE3>(buf_idx);
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
}

extern "C" __global__ __aicore__ void x90_paged_cache_update(GM_ADDR x, GM_ADDR updates, GM_ADDR targetBlock, GM_ADDR offsetInBlock, GM_ADDR x_ref, GM_ADDR workspace, GM_ADDR tiling) {
    if (GetBlockIdx() != 0) { return; }
    GET_TILING_DATA(tiling_data, tiling);
    CacheUpdateKernel kernel;
    AscendC::TPipe pipe;
    kernel.Init(x, updates, targetBlock, offsetInBlock, x_ref, tiling_data, &pipe);
    kernel.Process();
    PipeBarrier<PIPE_ALL>();
}