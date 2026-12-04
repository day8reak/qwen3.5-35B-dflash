// FP16 Draft projection with full-K zN weights [N/16, K, 16].
// M=16, N=2048. Each 2048-wide K slice updates the same resident L0C tile.
#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows = 16;
constexpr uint32_t Cols = 2048;
constexpr uint32_t Depth = 2048;
constexpr uint32_t HalfDepth = Depth / 2;
constexpr uint32_t Tile = 16;
constexpr uint32_t ColumnTiles = Cols / Tile;

class DraftSplitGemmKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR result, uint32_t k, TPipe& pipe)
    {
        k_ = k;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), Rows * k);
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), Cols * k);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result), Rows * Cols);
        pipe.InitBuffer(ub_, Rows * Depth * sizeof(half));
        pipe.InitBuffer(l1_, 2 * Tile * Depth * sizeof(half));
        pipe.InitBuffer(l0a_, Rows * Depth * sizeof(half));
        pipe.InitBuffer(l0b_, Tile * Depth * sizeof(half));
        pipe.InitBuffer(l0c_, 128 * 1024);
    }

    __aicore__ inline void Run()
    {
        for (uint32_t kBase = 0; kBase < k_; kBase += Depth) {
            LoadInput(kBase);
            AccumulateSlice(kBase);
            // All tiles have finished consuming A and both B slots before the next slice.
            PipeBarrier<PIPE_ALL>();
        }
        StoreResult();
    }

private:
    __aicore__ inline void LoadInput(uint32_t kBase)
    {
        auto ub = ub_.Get<half>();
        auto l1 = l1_.Get<half>();
        auto l0a = l0a_.Get<half>();
        DataCopyParams input;
        input.blockCount = Rows;
        input.blockLen = Depth / Tile;
        input.srcStride = (k_ - Depth) / Tile;
        input.dstStride = 0;
        DataCopy(ub, x_[kBase], input);
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyParams fractal;
        fractal.blockCount = Rows;
        fractal.blockLen = 1;
        fractal.srcStride = Depth / Tile - 1;
        fractal.dstStride = 0;
        for (uint32_t i = 0; i < Depth / Tile; ++i) {
            DataCopy(l1[i * Rows * Tile], ub[i * Tile], fractal);
        }
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        load_cbuf_to_ca(reinterpret_cast<__ca__ half*>(l0a.GetPhyAddr()),
                        reinterpret_cast<__cbuf__ half*>(l1.GetPhyAddr()), 0, Depth / Tile, 1, 0, false, inc);
        SetFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
    }

    __aicore__ inline void FetchWeight(uint32_t tile, uint32_t kBase, uint32_t id)
    {
        auto l1 = l1_.Get<half>();
        WaitFlag<HardEvent::MTE1_MTE2>(id);
        DataCopyParams p;
        p.blockCount = Depth / Tile;
        p.blockLen = Tile;
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopy(l1[(tile % 2) * Depth * Tile], w_[(tile * k_ + kBase) * Tile], p);
        SetFlag<HardEvent::MTE2_MTE1>(id);
    }

    __aicore__ inline void LoadWeightHalf(uint32_t tile, uint32_t halfIndex, uint32_t event)
    {
        auto l1 = l1_.Get<half>();
        auto l0b = l0b_.Get<half>();
        const uint32_t destBase = halfIndex * HalfDepth * Tile;
        const uint32_t srcBase = (tile % 2) * Depth * Tile + destBase;
        WaitFlag<HardEvent::M_MTE1>(event);
        for (uint32_t i = 0; i < HalfDepth / Tile; ++i) {
            const uint32_t offset = i * Tile * Tile;
            load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(l0b[destBase + offset].GetPhyAddr()),
                            reinterpret_cast<__cbuf__ half*>(l1[srcBase + offset].GetPhyAddr()),
                            0, 1, HalfDepth / Tile, 0, true, inc);
        }
        SetFlag<HardEvent::MTE1_M>(event);
    }

    __aicore__ inline void ComputeHalf(uint32_t tile, uint32_t halfIndex, uint32_t event, bool initialize)
    {
        auto a = l0a_.Get<half>();
        auto b = l0b_.Get<half>();
        auto c = l0c_.Get<half>();
        const uint32_t offset = halfIndex * HalfDepth * Tile;
        WaitFlag<HardEvent::MTE1_M>(event);
        mad(reinterpret_cast<__cc__ half*>(c[tile * Tile * Rows].GetPhyAddr()),
            reinterpret_cast<__ca__ half*>(a[offset].GetPhyAddr()),
            reinterpret_cast<__cb__ half*>(b[offset].GetPhyAddr()),
            static_cast<uint16_t>(Rows), static_cast<uint16_t>(HalfDepth), static_cast<uint16_t>(Tile),
            static_cast<uint8_t>(0), false, false, initialize);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(event);
    }

    __aicore__ inline void AccumulateSlice(uint32_t kBase)
    {
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(2);
        for (uint32_t id = 0; id < 4; ++id) {
            SetFlag<HardEvent::M_MTE1>(id);
        }
        for (uint32_t step = 0; step < ColumnTiles + 2; ++step) {
            if (step < ColumnTiles) {
                FetchWeight(step, kBase, (step % 2) * 2);
            }
            if (step >= 2) {
                const uint32_t tile = step - 2;
                ComputeHalf(tile, 1, (tile % 2) * 2 + 1, false);
            }
            if (step >= 1 && step <= ColumnTiles) {
                const uint32_t tile = step - 1;
                const uint32_t id = (tile % 2) * 2;
                WaitFlag<HardEvent::MTE2_MTE1>(id);
                LoadWeightHalf(tile, 0, id);
                LoadWeightHalf(tile, 1, id + 1);
                SetFlag<HardEvent::MTE1_MTE2>(id);
                ComputeHalf(tile, 0, id, kBase == 0);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(2);
        for (uint32_t id = 0; id < 4; ++id) {
            WaitFlag<HardEvent::M_MTE1>(id);
        }
    }

    __aicore__ inline void StoreResult()
    {
        auto l1 = l1_.Get<half>();
        auto ub = ub_.Get<half>();
        auto c = l0c_.Get<half>();
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half*>(l1.GetPhyAddr()),
                               reinterpret_cast<__cc__ half*>(c.GetPhyAddr()), 0, Cols, Rows,
                               Rows * Tile, Rows, 0, 0, 0, 0, 0, 0, 0);
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        DataCopyParams row;
        row.blockLen = 1;
        row.blockCount = ColumnTiles;
        row.srcStride = Rows - 1;
        row.dstStride = 0;
        for (uint32_t r = 0; r < Rows; ++r) {
            DataCopy(ub[r * Cols], l1[r * Tile], row);
        }
        SetFlag<HardEvent::MTE1_MTE3>(0);
        WaitFlag<HardEvent::MTE1_MTE3>(0);
        DataCopy(y_, ub, Rows * Cols);
        PipeBarrier<PIPE_ALL>();
    }

    GlobalTensor<half> x_, w_, y_;
    TBuf<TPosition::VECCALC> ub_;
    TBuf<TPosition::B1> l1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    uint32_t k_;
};
}

extern "C" __global__ __aicore__ void draft_split_gemm(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                                        GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    DraftSplitGemmKernel kernel;
    kernel.Init(x1, x2, y, data.k, pipe);
    kernel.Run();
}
