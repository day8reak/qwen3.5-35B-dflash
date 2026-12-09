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

    __aicore__ inline void LoadAChunk(uint32_t kc, uint32_t kStep, uint32_t kChunks,
                                      LocalTensor<half>& ub, LocalTensor<half>& l1A, LocalTensor<half>& l0a) {
        if (kChunks == 1) {
            DataCopy(ub, x1_, mReal_ * kStep);
        } else {
            DataCopyParams ap;
            ap.blockCount = static_cast<uint16_t>(mReal_);
            ap.blockLen = static_cast<uint16_t>(kStep / kTile);
            ap.srcStride = static_cast<uint16_t>((k_ - kStep) / kTile);
            ap.dstStride = 0;
            DataCopy(ub, x1_[kc * kStep], ap);
        }
        SetFlag<HardEvent::MTE2_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE3>(0);
        if (mReal_ < kM) {
            Duplicate(ub[mReal_ * kStep], static_cast<half>(0), (kM - mReal_) * kStep);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
        }
        UB2L1_ND2NZ(l1A, ub, kM, kStep);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        LoadL1ToL0(l0a, l1A, kM, kStep, false);
        SetFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::MTE1_MTE2>(0);
    }

    __aicore__ inline void Process() {
        const uint32_t kStep = (k_ > 2048u) ? 2048u : k_;
        const uint32_t kChunks = k_ / kStep;
        if ((mReal_ == 0) || (mReal_ > kM) || (k_ % kStep) || (kStep % kTile) || (n_ % kTile) ||
            (kChunks > 1 && n_ > kL0cCols)) {
            WriteSentinel(static_cast<half>(-1));
            return;
        }
        const uint32_t ubRegionHalves = (kUbBytes / sizeof(half)) / 4;  // 32 KB each
        auto ub = ub_.Get<half>();
        auto l1 = l1_.Get<half>();
        auto l0a = l0a_.Get<half>();
        auto l0b = l0b_.Get<half>();
        auto l0c = l0c_.Get<half>();

        LocalTensor<half> ubDB[2];
        ubDB[0] = ub;
        ubDB[1] = ub[kUbBytes / sizeof(half) / 2];

        auto l1A = l1;
        auto l1B = l1;
        auto l1C = l1[kStep * kTile * 2];  // result landing zone, from column 0

        LocalTensor<half> l1BDB[2];
        l1BDB[0] = l1B;
        l1BDB[1] = l1B[kStep * kTile];

        // Load A chunk [mReal_, kStep] at offset kc*kStep into l0a
        if (kChunks == 1) {
            LoadAChunk(0, kStep, kChunks, ub, l1A, l0a);
        }

        const int totalCols = n_;
        const int l1Passes = (totalCols + kL1Cols - 1) / kL1Cols;
        for (int l1Pass = 0; l1Pass < l1Passes; ++l1Pass) {
            PipeBarrier<PIPE_ALL>();

            const int l1Cols = (l1Pass == l1Passes - 1) ? (totalCols - kL1Cols * l1Pass) : static_cast<int>(kL1Cols);
            const int l1Base = kL1Cols * l1Pass;

            const int l0cPasses = (l1Cols + kL0cCols - 1) / kL0cCols;
            for (int l0cPass = 0; l0cPass < l0cPasses; ++l0cPass) {
                const int l0cCols =
                    (l0cPass == l0cPasses - 1) ? (l1Cols - kL0cCols * l0cPass) : static_cast<int>(kL0cCols);
                const int l0cTiles = l0cCols / kTile;

                for (uint32_t kc = 0; kc < kChunks; ++kc) {
                    if (kChunks > 1) {
                        PipeBarrier<PIPE_ALL>();
                        LoadAChunk(kc, kStep, kChunks, ub, l1A, l0a);
                    }
                    const uint64_t x2ChunkOff = static_cast<uint64_t>(kc) * n_ * kStep;
                    // For kChunks > 1, compute each K-chunk independently into l1C[kc * kM * n_] and reduce in FP32 in UB!
                    const bool initC = true;

                    SetFlag<HardEvent::MTE1_MTE2>(0);
                    SetFlag<HardEvent::MTE1_MTE2>(2);
                    SetFlag<HardEvent::M_MTE1>(0);
                    SetFlag<HardEvent::M_MTE1>(1);
                    SetFlag<HardEvent::M_MTE1>(2);
                    SetFlag<HardEvent::M_MTE1>(3);

                    for (int stepi = 0; stepi < l0cTiles + 2; ++stepi) {
                        {
                            if (stepi < l0cTiles) {
                                const int id = (stepi % 2) * 2;
                                WaitFlag<HardEvent::MTE1_MTE2>(id);

                                DataCopyParams p;
                                p.blockLen = 16;
                                p.srcStride = 0;
                                p.dstStride = 0;
                                p.blockCount = kStep / 16;
                                DataCopy(l1BDB[stepi % 2],
                                         x2_[x2ChunkOff + static_cast<uint64_t>(l1Base + l0cPass * kL0cCols + stepi * kTile) * kStep], p);

                                SetFlag<HardEvent::MTE2_MTE1>(id);
                            }
                        }

                        {
                            const int tile = stepi - 2;
                            if (tile < l0cTiles && tile >= 0) {
                                const int id = (tile % 2) * 2;
                                WaitFlag<HardEvent::MTE1_M>(id + 1);
                                mad(reinterpret_cast<__cc__ half*>(l0c[tile * kTile * kM].GetPhyAddr()),
                                    reinterpret_cast<__ca__ half*>(l0a[kStep / 2 * kTile].GetPhyAddr()),
                                    reinterpret_cast<__cb__ half*>(l0b[kStep / 2 * kTile].GetPhyAddr()),
                                    static_cast<uint16_t>(kM), static_cast<uint16_t>(kStep / 2), static_cast<uint16_t>(kTile),
                                    static_cast<uint8_t>(0), false, false, false);
                                PipeBarrier<PIPE_M>();
                                SetFlag<HardEvent::M_MTE1>(id + 1);
                            }
                        }

                        {
                            const int tile = stepi - 1;
                            if (tile < l0cTiles && tile >= 0) {
                                const int id = (tile % 2) * 2;
                                WaitFlag<HardEvent::MTE2_MTE1>(id);

                                WaitFlag<HardEvent::M_MTE1>(id);
                                LoadL1ToL0(l0b, l1BDB[tile % 2], kStep / 2, kTile, true);
                                SetFlag<HardEvent::MTE1_M>(id);

                                WaitFlag<HardEvent::M_MTE1>(id + 1);
                                LoadL1ToL0(l0b[kStep / 2 * kTile], l1BDB[tile % 2][kStep / 2 * kTile], kStep / 2, kTile, true);
                                SetFlag<HardEvent::MTE1_M>(id + 1);

                                SetFlag<HardEvent::MTE1_MTE2>(id);

                                WaitFlag<HardEvent::MTE1_M>(id);

                                mad(reinterpret_cast<__cc__ half*>(l0c[tile * kTile * kM].GetPhyAddr()),
                                    reinterpret_cast<__ca__ half*>(l0a.GetPhyAddr()),
                                    reinterpret_cast<__cb__ half*>(l0b.GetPhyAddr()), static_cast<uint16_t>(kM),
                                    static_cast<uint16_t>(kStep / 2), static_cast<uint16_t>(kTile), static_cast<uint8_t>(0),
                                    false, false, initC);
                                PipeBarrier<PIPE_M>();
                                SetFlag<HardEvent::M_MTE1>(id);
                            }
                        }
                    }

                    WaitFlag<HardEvent::MTE1_MTE2>(0);
                    WaitFlag<HardEvent::MTE1_MTE2>(2);
                    WaitFlag<HardEvent::M_MTE1>(0);
                    WaitFlag<HardEvent::M_MTE1>(1);
                    WaitFlag<HardEvent::M_MTE1>(2);
                    WaitFlag<HardEvent::M_MTE1>(3);

                    if (kChunks > 1) {
                        SetFlag<HardEvent::M_FIX>(0);
                        WaitFlag<HardEvent::M_FIX>(0);
                        copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half*>(l1C[kc * kM * n_].GetPhyAddr()),
                                               reinterpret_cast<__cc__ half*>(l0c.GetPhyAddr()), static_cast<uint8_t>(0),
                                               static_cast<uint16_t>(l0cCols), static_cast<uint16_t>(kM),
                                               static_cast<uint32_t>(kM * kTile), static_cast<uint16_t>(kM), 0, 0, 0, 0,
                                               0, 0, 0);
                        SetFlag<HardEvent::FIX_M>(0);
                        WaitFlag<HardEvent::FIX_M>(0);
                    }
                }

                if (kChunks == 1) {
                    SetFlag<HardEvent::M_FIX>(0);
                    WaitFlag<HardEvent::M_FIX>(0);
                    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half*>(l1C[l0cPass * kM * kL0cCols].GetPhyAddr()),
                                           reinterpret_cast<__cc__ half*>(l0c.GetPhyAddr()), static_cast<uint8_t>(0),
                                           static_cast<uint16_t>(l0cCols), static_cast<uint16_t>(kM),
                                           static_cast<uint32_t>(kM * kTile), static_cast<uint16_t>(kM), 0, 0, 0, 0, 0,
                                           0, 0);
                    SetFlag<HardEvent::FIX_M>(0);
                    WaitFlag<HardEvent::FIX_M>(0);
                }
            }

            PipeBarrier<PIPE_ALL>();

            if (kChunks > 1) {
                // FP32 reduction across kChunks in UB (512 cols = 8192 elements per pass: partH 16KB + accF 32KB + tmpF 32KB = 80KB <= 128KB)
                constexpr int kRedCols = 512;
                constexpr uint32_t kRedEle = kM * kRedCols; // 8192
                auto partH = ub_.Get<half>();                             // [0 .. 16KB)
                auto accF  = ub_.Get<float>()[4096];                      // [16KB .. 48KB)
                auto tmpF  = ub_.Get<float>()[12288];                     // [48KB .. 80KB)
                const int redPasses = (l1Cols + kRedCols - 1) / kRedCols;
                for (int rp = 0; rp < redPasses; ++rp) {
                    const int rc = (rp == redPasses - 1) ? (l1Cols - rp * kRedCols) : kRedCols;
                    DataCopyParams outP;
                    outP.blockLen = 1;
                    outP.srcStride = static_cast<uint16_t>(kTile - 1);
                    outP.dstStride = 0;
                    outP.blockCount = static_cast<uint16_t>(rc / kTile);
                    for (uint32_t kc = 0; kc < kChunks; ++kc) {
                        for (uint32_t row = 0; row < kM; ++row) {
                            DataCopy(partH[rc * row], l1C[kc * kM * n_ + rp * kM * kRedCols + kTile * row], outP);
                        }
                        PipeBarrier<PIPE_ALL>();
                        if (kc == 0) {
                            Cast(accF, partH, RoundMode::CAST_NONE, kM * rc);
                        } else {
                            Cast(tmpF, partH, RoundMode::CAST_NONE, kM * rc);
                            PipeBarrier<PIPE_V>();
                            Add(accF, accF, tmpF, kM * rc);
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                    Cast(partH, accF, RoundMode::CAST_RINT, kM * rc);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyParams store;
                    store.blockLen = static_cast<uint16_t>(rc / kTile);
                    store.srcStride = 0;
                    store.dstStride = static_cast<uint16_t>((n_ - rc) / kTile);
                    store.blockCount = static_cast<uint16_t>(mReal_);
                    DataCopy(y_[l1Base + rp * kRedCols], partH, store);
                    PipeBarrier<PIPE_ALL>();
                }
                continue;
            }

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

extern "C" __global__ __aicore__ void custom_matmul(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace,
                                                    GM_ADDR tiling) {
    (void)workspace;
    TPipe tPipe;
    GET_TILING_DATA(data, tiling);
    CustomMatmulKernel kernel;
    kernel.Init(x1, x2, y, data.m, data.k, data.n, &tPipe);
    kernel.Process();
}
