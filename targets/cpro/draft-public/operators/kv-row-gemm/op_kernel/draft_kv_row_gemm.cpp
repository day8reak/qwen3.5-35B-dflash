// custom_matmul: y[M,N] = x1[M,K] @ x2[K,N], FP16, no transpose, no bias.
//
// Data path:
//   A:  GM -> UB -> L1 (NZ) -> L0A (ZZ)
//   B:  GM -----------------> L1 (NZ) -> L0B (ZN)      (straight to L1, no UB)
//   out: L0C -> L1 -> UB -> GM
//
// A takes the UB detour because UB2L1_ND2NZ does the layout change there; it is
// small and loaded once, so the extra hop is free. B is already NZ in GM, so a
// column block is one contiguous run and DataCopy writes it straight into L1
// (the __cbuf__ destination is what selects the GM -> L1 instruction).
//
// A lands in L0A untransposed because ZZ keeps each fractal as-is; B lands in
// L0B transposed because ZN stores every 16x16 fractal transposed.
//
// The fixpipe behind copy_matrix_cc_to_cbuf writes to L1, never to UB: it
// stores the result as NZ, so the L1 -> UB hop both moves and converts to
// row-major.
//
// The tile loop is a three-stage software pipeline. Each iteration drives one
// tile's GM -> L1 copy, the previous tile's L1 -> L0B copy plus first mad, and
// the tile before that's second mad, all at once:
//
//   stepi        fetch   GM -> L1 (the future)
//   stepi - 1    load    L1 -> L0B, then mad over the first half of K
//   stepi - 2    mad     mad over the second half of K (the past)
//
// The stages appear in the order 1, 3, 2 -- not 1, 2, 3. l0b is a single 64 KB
// block shared by both consumers, so hoisting the trailing mad is what frees
// the second half of l0b in time for the next stage 2 to refill it. See
// PERFORMANCE.md v009 for the long version.
//
// Every stage boundary waits on the specific pipe pair that follows it rather
// than a global barrier, so the waits stay meaningful now that this is
// pipelined. The one exception is PipeBarrier<PIPE_M> between the two mads --
// see there.
#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"

namespace AscendC {
namespace CustomMatmulOp {

using namespace AscendC;

namespace {
constexpr uint32_t kTile = 16;  // one Cube fractal, 16 halves

constexpr uint32_t kUbBytes = 131072;  // 128 KB
constexpr uint32_t kL0cCols = 4080;    // 255 L0C blocks x 16 columns
constexpr uint32_t kUbCols = 2048;     // 16 x 2048 x 2 = 64 KB per UB pass
constexpr uint32_t kL1Cols = 28672;    // 128 KB of B slots + 896 KB of results = 1024 KB of L1
constexpr uint32_t kM = 16;            // compute is always 16 rows; real M may be smaller
}  // namespace

class CustomMatmulKernel {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, uint32_t m, uint32_t k, uint32_t n, TPipe* pipe) {
        mReal_ = m;
        k_ = k;
        n_ = n;
        pipe_ = pipe;
        x1_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x1), m * k);
        x2_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x2), k * n);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), m * n);
        pipe_->InitBuffer(ub_, kUbBytes);
        pipe_->InitBuffer(l1_, 1024 * 1024);
        pipe_->InitBuffer(l0a_, 1024 * 64);
        pipe_->InitBuffer(l0b_, 1024 * 64);
        pipe_->InitBuffer(l0c_, 1024 * 128);
    }

    // Continuous row-major [row, column] at src -> NZ layout in dst.
    //
    //   blockCount = row          one burst per source row
    //   blockLen   = 1            each burst takes 16 halves = 32 B
    //   srcStride  = column/16-1  skip the rest of the source row
    //   dstStride  = 0            destination rows are adjacent inside a fractal
    //
    // Destination pitch is row*kTile halves per column fractal -- NOT 16*16.
    // The two agree only when row == 16, so hard-coding 256 here silently works
    // for every shape up to 16 rows and breaks beyond it.
    __aicore__ inline void UB2L1_ND2NZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
        DataCopyParams p;
        p.blockLen = 1;
        p.srcStride = static_cast<uint16_t>(column / kTile - 1);
        p.dstStride = 0;
        p.blockCount = row;
        for (uint16_t i = 0; i < column / kTile; ++i) {
            DataCopy(dst[row * kTile * i], src[kTile * i], p);
        }
    }

    // L1 (NZ packed fractals) -> L0 (ZZ for A, ZN for B).
    //
    // The tile is row x column with row/16 iterations, one per row fractal.
    // Each instruction moves column/16 fractals at once; inside that group the
    // source fractals are row/16 apart, which is why srcStride takes row and
    // not column.
    //   dst fragment i -> dst[i * kTile * column]   one L0 tile is 16 x column
    //   src fragment i -> src[i * 256]              source fractals are packed
    //                                               (kTile * kTile, always 256)
    // transpose = true for L0B only: ZN transposes every 16x16 fractal.
    __aicore__ inline void LoadL1ToL0(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column,
                                      bool transpose) {
        const uint16_t steps = static_cast<uint16_t>(column / kTile);
        const uint16_t srcStride = static_cast<uint16_t>(row / kTile);
        const uint16_t rowFracs = static_cast<uint16_t>(row / kTile);
        for (uint16_t i = 0; i < rowFracs; ++i) {
            const uint32_t dstOff = static_cast<uint32_t>(i) * kTile * column;
            const uint32_t srcOff = static_cast<uint32_t>(i) * kTile * kTile;
            if (transpose) {
                load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(dst[dstOff].GetPhyAddr()),
                                reinterpret_cast<__cbuf__ half*>(src[srcOff].GetPhyAddr()), 0, steps, srcStride, 0,
                                true, inc);
            } else {
                load_cbuf_to_ca(reinterpret_cast<__ca__ half*>(dst[dstOff].GetPhyAddr()),
                                reinterpret_cast<__cbuf__ half*>(src[srcOff].GetPhyAddr()), 0, steps, srcStride, 0,
                                false, inc);
            }
        }
    }

    __aicore__ inline void Process() {
        // K and N must be multiples of the 16-wide fractal. M only has to fit
        // inside one fractal: the shortfall is zero-padded below, so any M in
        // 1..16 works and the extra rows compute zeros that are never written.
        if ((mReal_ == 0) || (mReal_ > kM) || (k_ % kTile) || (n_ % kTile)) {
            WriteSentinel(static_cast<half>(-1));
            return;
        }
        // UB is used twice, never at the same time: A passes through it on the
        // way in, and the result batch passes through it on the way out.
        //   ub      : [0, 64 KB)       A staged from GM
        //   ubResult: [64 KB, 128 KB)  the L1 result batch on its way to GM
        const uint32_t ubRegionHalves = (kUbBytes / sizeof(half)) / 4;  // 32 KB each
        auto ub = ub_.Get<half>();
        auto ubResult = ub[2 * ubRegionHalves];  // [64 KB, 128 KB)  result batch
        auto l1 = l1_.Get<half>();
        auto l0a = l0a_.Get<half>();
        auto l0b = l0b_.Get<half>();
        auto l0c = l0c_.Get<half>();

        LocalTensor<half> ubDB[2];
        ubDB[0] = ub;
        ubDB[1] = ub[kUbBytes / sizeof(half) / 2];

        // L1 layout, 1 MB total:
        //   [0, 128 KB)        B, two 64 KB slots that stage 3 ping-pongs
        //   [128 KB, 1 MB)     results; A is staged into the head of this zone
        //                      and read out of it once, after which the results
        //                      own the lot
        // Giving A an area of its own would cost 64 KB of result space for a
        // buffer that is only ever read once.
        auto l1A = l1;
        auto l1B = l1;
        auto l1C = l1[k_ * kTile * 2];  // result landing zone, from column 0

        LocalTensor<half> l1BDB[2];
        l1BDB[0] = l1B;
        l1BDB[1] = l1B[k_ * kTile];

        // ---- A: GM -> UB -> L1 (B skips UB entirely) ----
        // A is small (m * k halves) and arrives once per kernel, so the extra
        // hop costs nothing; the ND -> NZ conversion happens in UB2L1_ND2NZ.
        //
        // Only mReal_ rows exist in GM. Rows mReal_..kM-1 are zeroed here so
        // everything downstream can work with a full kM-row tile, which keeps
        // mad, L0C and the fixpipe free of partial-tile special cases. Those
        // rows multiply zeroes and produce zeroes, which the output store then
        // simply never writes.
        DataCopy(ub, x1_, mReal_ * k_);

        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);

        if (mReal_ < kM) {
            Duplicate(ub[mReal_ * k_], static_cast<half>(0), (kM - mReal_) * k_);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
        }

        UB2L1_ND2NZ(l1A, ub, kM, k_);

        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);

        LoadL1ToL0(l0a, l1A, kM, k_, false);

        // l1A now overlaps the head of l1C. Nothing reads it again, but the
        // copy above has to finish before the first result write overwrites it.
        SetFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(0);

        // ---- outermost pass: how much of N fits in L1 at once ----
        // Pass A writes results into L1 and pass B drains them, but L1 cannot
        // hold the whole result: 16 x N x 2 bytes plus the A and B staging
        // areas overflow 1 MB somewhere past N=26624. So A and B run as a
        // pair, once per L1-sized slice of N, and L1 is reused from column 0
        // on every slice.
        const int totalCols = n_;
        const int l1Passes = (totalCols + kL1Cols - 1) / kL1Cols;
        for (int l1Pass = 0; l1Pass < l1Passes; ++l1Pass) {
            PipeBarrier<PIPE_ALL>();

            const int l1Cols = (l1Pass == l1Passes - 1) ? (totalCols - kL1Cols * l1Pass) : static_cast<int>(kL1Cols);
            const int l1Base = kL1Cols * l1Pass;

            // ---- pass A: compute, writing results into L1 ----
            // N is walked in L0C-sized batches: L0C only holds kL0cCols
            // columns, so each batch is flushed to L1 before the next starts.
            // Inside a batch the tile loop below is the software pipeline.
            const int l0cPasses = (l1Cols + kL0cCols - 1) / kL0cCols;
            for (int l0cPass = 0; l0cPass < l0cPasses; ++l0cPass) {
                const int l0cCols =
                    (l0cPass == l0cPasses - 1) ? (l1Cols - kL0cCols * l0cPass) : static_cast<int>(kL0cCols);
                const int l0cTiles = l0cCols / kTile;

                // Prime one "this L1 slot is free" flag per slot. The drain at
                // the bottom of the pass consumes these two extra signals.
                SetFlag<HardEvent::MTE1_MTE2>(0);
                SetFlag<HardEvent::MTE1_MTE2>(2);

                // One release flag per half of l0b, primed for the first tile.
                SetFlag<HardEvent::M_MTE1>(0);
                SetFlag<HardEvent::M_MTE1>(1);
                SetFlag<HardEvent::M_MTE1>(2);
                SetFlag<HardEvent::M_MTE1>(3);

                for (int stepi = 0; stepi < l0cTiles + 2; ++stepi) {
                    {
                        int tile = stepi;
                        if (tile < l0cTiles) {
                            int id = (tile % 2) * 2;
                            WaitFlag<HardEvent::MTE1_MTE2>(id);

                            DataCopyParams p;
                            p.blockLen = 16;
                            p.srcStride = 0;
                            p.dstStride = 0;
                            p.blockCount = k_ / 16;
                            DataCopy(l1BDB[tile % 2], x2_[(l1Base + l0cPass * kL0cCols + tile * kTile) * k_], p);

                            SetFlag<HardEvent::MTE2_MTE1>(id);
                        }
                    }

                    {
                        int tile = stepi - 2;
                        if (tile < l0cTiles && tile >= 0) {
                            int id = (tile % 2) * 2;

                            // ---- Cube, second half of K ----
                            // K is walked in two halves so L0B only ever has to hold half a
                            // column block. cmatrixInitVal=false means "keep C and add",
                            // which is what joins the two halves; the PipeBarrier above is
                            // what makes the first mad's result visible to this one.
                            WaitFlag<HardEvent::MTE1_M>(id + 1);
                            mad(reinterpret_cast<__cc__ half*>(l0c[tile * kTile * kM].GetPhyAddr()),
                                reinterpret_cast<__ca__ half*>(l0a[k_ / 2 * kTile].GetPhyAddr()),
                                reinterpret_cast<__cb__ half*>(l0b[k_ / 2 * kTile].GetPhyAddr()),
                                static_cast<uint16_t>(kM), static_cast<uint16_t>(k_ / 2), static_cast<uint16_t>(kTile),
                                static_cast<uint8_t>(0), false, false, false);
                            PipeBarrier<PIPE_M>();
                            // Both halves of l0b are free once this mad has read them, so
                            // the next tile's LoadL1ToL0 can refill without waiting.
                            SetFlag<HardEvent::M_MTE1>(id + 1);
                        }
                    }

                    {
                        int tile = stepi - 1;
                        if (tile < l0cTiles && tile >= 0) {
                            int id = (tile % 2) * 2;
                            WaitFlag<HardEvent::MTE2_MTE1>(id);

                            WaitFlag<HardEvent::M_MTE1>(id);
                            LoadL1ToL0(l0b, l1BDB[tile % 2], k_ / 2, kTile, true);
                            SetFlag<HardEvent::MTE1_M>(id);

                            WaitFlag<HardEvent::M_MTE1>(id + 1);
                            LoadL1ToL0(l0b[k_ / 2 * kTile], l1BDB[tile % 2][k_ / 2 * kTile], k_ / 2, kTile, true);
                            SetFlag<HardEvent::MTE1_M>(id + 1);

                            SetFlag<HardEvent::MTE1_MTE2>(id);

                            WaitFlag<HardEvent::MTE1_M>(id);

                            // ---- Cube, first half of K ----
                            // cmatrixInitVal=true clears C, so the second half can accumulate.
                            mad(reinterpret_cast<__cc__ half*>(l0c[tile * kTile * kM].GetPhyAddr()),
                                reinterpret_cast<__ca__ half*>(l0a.GetPhyAddr()),
                                reinterpret_cast<__cb__ half*>(l0b.GetPhyAddr()), static_cast<uint16_t>(kM),
                                static_cast<uint16_t>(k_ / 2), static_cast<uint16_t>(kTile), static_cast<uint8_t>(0),
                                false, false, true);
                            // mad is async: without this the second mad reads C before the
                            // first has written it, and the output silently becomes just
                            // the first half (relL2 ~71%). See PERFORMANCE.md v006.
                            PipeBarrier<PIPE_M>();
                            SetFlag<HardEvent::M_MTE1>(id);
                        }
                    }
                }

                // Drain the two slot-release flags primed at the top of this pass.
                WaitFlag<HardEvent::MTE1_MTE2>(0);
                WaitFlag<HardEvent::MTE1_MTE2>(2);

                WaitFlag<HardEvent::M_MTE1>(0);
                WaitFlag<HardEvent::M_MTE1>(1);
                WaitFlag<HardEvent::M_MTE1>(2);
                WaitFlag<HardEvent::M_MTE1>(3);
                // Matrix -> Fixpipe. The fixpipe is asynchronous, so without this wait
                // it can read L0C before mad has written it -- and a small shape hides
                // that, because the producer usually finishes first anyway.
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0);

                // ---- result path ----
                copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half*>(l1C[l0cPass * kM * kL0cCols].GetPhyAddr()),
                                       reinterpret_cast<__cc__ half*>(l0c.GetPhyAddr()), static_cast<uint8_t>(0),
                                       static_cast<uint16_t>(l0cCols), static_cast<uint16_t>(kM),
                                       static_cast<uint32_t>(kM * kTile), static_cast<uint16_t>(kM), 0, 0, 0, 0, 0, 0,
                                       0);

                SetFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::FIX_M>(0);
            }

            PipeBarrier<PIPE_ALL>();

            SetFlag<HardEvent::FIX_MTE1>(0);
            WaitFlag<HardEvent::FIX_MTE1>(0);

            SetFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_MTE1>(1);
            // ---- pass B: flush this slice's results out of L1 ----
            // L1 is walked in UB-sized batches; each batch is copied L1 -> UB
            // and then UB -> GM at its own column offset, so UB never holds
            // more than kUbCols columns at a time.
            const int ubPasses = (l1Cols + kUbCols - 1) / kUbCols;
            for (int tile = 0; tile < ubPasses + 1; ++tile) {
                {
                    // L1 -> UB: one 16-column band at a time, into the row-major slot
                    // that matches this batch.
                    int ubPass = tile;
                    if (ubPass < ubPasses) {
                        const int ubCols =
                            (ubPass == ubPasses - 1) ? (l1Cols - kUbCols * ubPass) : static_cast<int>(kUbCols);
                        WaitFlag<HardEvent::MTE3_MTE1>(ubPass % 2);
                        DataCopyParams out;
                        out.blockLen = 1;  // one 32 B = 16 halves
                        out.srcStride = static_cast<uint16_t>(kTile - 1);
                        out.dstStride = 0;
                        out.blockCount = static_cast<uint16_t>(ubCols / kTile);
                        for (uint32_t tile = 0; tile < kM; ++tile) {
                            DataCopy(ubDB[ubPass % 2][ubCols * tile], l1C[kTile * tile + ubPass * kM * kUbCols], out);
                        }
                        SetFlag<HardEvent::MTE1_MTE3>(ubPass % 2);
                    }
                }
                {
                    int ubPass = tile - 1;
                    if (ubPass < ubPasses && ubPass >= 0) {
                        const int ubCols =
                            (ubPass == ubPasses - 1) ? (l1Cols - kUbCols * ubPass) : static_cast<int>(kUbCols);
                        WaitFlag<HardEvent::MTE1_MTE3>(ubPass % 2);
                        // UB -> GM: one burst per row, ubCols wide, skipping the columns
                        // that belong to the next batch.
                        DataCopyParams store;
                        store.blockLen = static_cast<uint16_t>(ubCols / kTile);
                        store.srcStride = 0;
                        store.dstStride = static_cast<uint16_t>((n_ - ubCols) / kTile);
                        store.blockCount = static_cast<uint16_t>(mReal_);  // padded rows are never written
                        DataCopy(y_[l1Base + ubPass * kUbCols], ubDB[ubPass % 2], store);

                        SetFlag<HardEvent::MTE3_MTE1>(ubPass % 2);
                    }
                }
            }

            WaitFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(1);

            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }

private:
    __aicore__ inline void WriteSentinel(half value) {
        // Error path only (misaligned shape). Full barriers here are fine: this
        // never runs on the hot path.
        const uint32_t regionHalves = (kUbBytes / sizeof(half)) / 4;
        auto ub = ub_.Get<half>();
        auto ubC = ub[2 * regionHalves];
        Duplicate(ubC, value, mReal_ * n_);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y_, ubC, mReal_ * n_);
        PipeBarrier<PIPE_ALL>();
    }

    TPipe* pipe_ = nullptr;
    TBuf<TPosition::VECCALC> ub_;
    TBuf<TPosition::B1> l1_;
    TBuf<TPosition::A2> l0a_;
    TBuf<TPosition::B2> l0b_;
    TBuf<TPosition::CO1> l0c_;
    GlobalTensor<half> x1_;
    GlobalTensor<half> x2_;
    GlobalTensor<half> y_;
    uint32_t mReal_, k_, n_;  // mReal_ is the caller's M; compute always uses kM
};

}  // namespace CustomMatmulOp
}  // namespace AscendC

using namespace AscendC::CustomMatmulOp;

// One proven M=16 kernel per work block. Both blocks read the same static zN
// weight; the input and output tensor ranges are disjoint.
extern "C" __global__ __aicore__ void draft_kv_row_gemm(
        GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(data, tiling);
    constexpr uint32_t rowsPerBlock = 16;
    const uint32_t block = AscendC::GetBlockIdx();
    if (block >= 2) return;
    const uint32_t firstRow = block * rowsPerBlock;
    TPipe pipe;
    CustomMatmulKernel kernel;
    kernel.Init(x + firstRow * data.k * sizeof(half), weight,
                y + firstRow * data.n * sizeof(half), rowsPerBlock, data.k, data.n, &pipe);
    kernel.Process();
}
