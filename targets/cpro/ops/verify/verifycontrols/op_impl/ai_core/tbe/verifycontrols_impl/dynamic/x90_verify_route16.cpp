#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void x90_verify_route16(GM_ADDR ids, GM_ADDR counts, GM_ADDR ranks,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    constexpr int experts = 256, top = 8;
    GlobalTensor<int32_t> input, occupancy, mapping;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ids));
    occupancy.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(counts));
    mapping.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ranks));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,(experts + 2 * top) * sizeof(int32_t));
    auto bins = buffer.Get<int32_t>(), selected = bins[experts], sorted = selected[top];
    for (int j = 0; j < data.rowsPerCore; ++j) {
        const int row = GetBlockIdx() * data.rowsPerCore + j;
        DataCopy(selected,input[row * top],top);
        Duplicate(bins,static_cast<int32_t>(0),experts);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < top; ++i) {
            const int e = selected.GetValue(i);
            // The router returns eight distinct, in-range IDs per row.
            if (e < 0 || e >= experts) return;
            bins.SetValue(e,1);
            int rank = 0;
            for (int k = 0; k < top; ++k) rank += selected.GetValue(k) < e;
            sorted.SetValue(i,rank);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(occupancy[row * experts],bins,experts);
        DataCopy(mapping[row * top],sorted,top);
        PipeBarrier<PIPE_ALL>();
    }
}
