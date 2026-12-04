#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kChunk = 64;
constexpr uint32_t kDim = 128;
constexpr uint32_t kMatrixCount = kChunk * kDim;
constexpr uint32_t kStateCount = kDim * kDim;
constexpr uint32_t kCorrectionCount = kChunk * kChunk;
constexpr uint32_t kCubeBlock = 16;

// One 128x128 FP32 state plus phase-overlaid correction/Cube/vector scratch.
constexpr uint32_t kStateOffset = 0;
constexpr uint32_t kMatrixFOffset = 65536;
constexpr uint32_t kResultHalfOffset = 81920;
constexpr uint32_t kAuxHalfOffset = 98304;
constexpr uint32_t kScalarOffset = 114688;
constexpr uint32_t kUbBytes = 122880;

// State phase aliases: FP16 state/update occupies 32 KiB and the 64x128 FIX
// output follows it.  The final 8 KiB keeps g vectors and FP32 row scratch.
constexpr uint32_t kLargeHalfOffset = 65536;
constexpr uint32_t kStateResultHalfOffset = 98304;

constexpr uint32_t kL1BOffset = 32768;  // half elements; 64 KiB.

// Explicit GM scratch, indexed in half elements.  The minimalist probe uses
// an input tensor as writable scratch; production mode2 maps the same regions
// into one block-owned workspace slot.
constexpr uint32_t kKbOffset = 0;
constexpr uint32_t kVbOffset = kKbOffset + kMatrixCount;
constexpr uint32_t kTransformOffset = kVbOffset + kMatrixCount;
constexpr uint32_t kValueTOffset = kTransformOffset + kCorrectionCount;
constexpr uint32_t kKCumOffset = kValueTOffset + kMatrixCount;
constexpr uint32_t kQkOffset = kKCumOffset + kMatrixCount;
constexpr uint32_t kVNewOffset = kQkOffset + kCorrectionCount;
constexpr uint32_t kTempOffset = kVNewOffset + kMatrixCount;
constexpr uint32_t kScratchHalfCount = 131072;

static_assert(kTempOffset + kStateCount <= kScratchHalfCount, "probe GM scratch overflow");
static_assert(kScalarOffset + 8192 == kUbBytes, "probe UB layout mismatch");
static_assert(kUbBytes <= 122880, "probe exceeds DAV-L311 usable UB");
}  // namespace

class KernelQwen35GdnChunk64Probe {
public:
    __aicore__ inline KernelQwen35GdnChunk64Probe() {}

    __aicore__ inline void Init(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR value,
        GM_ADDR g,
        GM_ADDR beta,
        GM_ADDR stateIn,
        GM_ADDR scratch,
        GM_ADDR coreOut,
        GM_ADDR stateOut)
    {
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), kMatrixCount);
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(key), kMatrixCount);
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(value), kMatrixCount);
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g), kChunk);
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(beta), kChunk);
        stateInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stateIn), kStateCount);
        scratchGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scratch), kScratchHalfCount);
        coreOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(coreOut), kMatrixCount);
        stateOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(stateOut), kStateCount);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        LoadPersistentInputs();
        BuildBetaProducts();

        // correction = -(K*beta) @ K^T * causal_decay
        CubeGmGm<false, false>(ResultHalf(), ScratchPtr(kKbOffset), KeyPtr(),
            kChunk, kDim, kChunk, kDim, kChunk, kDim, kChunk);
        Cast(MatrixF(), ResultHalf(), RoundMode::CAST_NONE, kCorrectionCount);
        BuildCausalMatrix(/*strictLower=*/true);
        BuildCubeDoublingTransform();

        // value_t and cumulative decayed key.
        CubeGmGm<false, true>(ResultHalf(), ScratchPtr(kTransformOffset), ScratchPtr(kVbOffset),
            kChunk, kChunk, kChunk, kDim, kChunk, kChunk, kDim);
        StoreHalf(kValueTOffset, ResultHalf(), kMatrixCount);
        ScaleRows(scratchGm_, kKbOffset, kKbOffset, ExpG());
        CubeGmGm<false, true>(ResultHalf(), ScratchPtr(kTransformOffset), ScratchPtr(kKbOffset),
            kChunk, kChunk, kChunk, kDim, kChunk, kChunk, kDim);
        StoreHalf(kKCumOffset, ResultHalf(), kMatrixCount);

        // qk carries the causal decay and is rounded only at the next Cube
        // operand boundary, matching the CPU all-large-products FIX16 model.
        CubeGmGm<false, false>(ResultHalf(), QueryPtr(), KeyPtr(),
            kChunk, kDim, kChunk, kDim, kChunk, kDim, kChunk);
        Cast(MatrixF(), ResultHalf(), RoundMode::CAST_NONE, kCorrectionCount);
        BuildCausalMatrix(/*strictLower=*/false);
        Cast(ResultHalf(), MatrixF(), RoundMode::CAST_RINT, kCorrectionCount);
        StoreHalf(kQkOffset, ResultHalf(), kCorrectionCount);

        // v_new = value_t - k_cumdecay @ initial_state.
        Cast(LargeHalf(), State(), RoundMode::CAST_RINT, kStateCount);
        FenceAll();
        CubeGmUbB(StateResultHalf(), ScratchPtr(kKCumOffset), LargeHalf(),
            kDim, kDim, kChunk, kDim, kDim);
        BuildVNew();

        // output = (q*exp(g_cum)) @ initial_state + qk @ v_new.
        ScaleRows(queryGm_, 0, kKbOffset, ExpG());
        CubeGmUbB(StateResultHalf(), ScratchPtr(kKbOffset), LargeHalf(),
            kDim, kDim, kChunk, kDim, kDim);
        StoreHalf(kTempOffset, StateResultHalf(), kMatrixCount);
        CubeGmGm<false, true>(StateResultHalf(), ScratchPtr(kQkOffset), ScratchPtr(kVNewOffset),
            kChunk, kChunk, kChunk, kDim, kChunk, kChunk, kDim);
        StoreFinalOutput();

        // state = state*exp(last_g) + weighted_key^T @ v_new.
        BuildLastDecayFactors();
        ScaleRows(keyGm_, 0, kKbOffset, ExpRow());
        CubeGmGm<true, true>(LargeHalf(), ScratchPtr(kKbOffset), ScratchPtr(kVNewOffset),
            kChunk, kDim, kChunk, kDim, kDim, kChunk, kDim);
        UpdateAndStoreState();
    }

private:
    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t id = static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    __aicore__ inline void FenceAll() { PipeBarrier<PIPE_ALL>(); }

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
    __aicore__ inline LocalTensor<T> Local(uint32_t count, uint32_t byteOffset)
    {
        return workBuf_.GetWithOffset<T>(count, byteOffset);
    }

    __aicore__ inline LocalTensor<float> State() { return Local<float>(kStateCount, kStateOffset); }
    __aicore__ inline LocalTensor<float> MatrixF() { return Local<float>(kCorrectionCount, kMatrixFOffset); }
    __aicore__ inline LocalTensor<half> ResultHalf() { return Local<half>(kMatrixCount, kResultHalfOffset); }
    __aicore__ inline LocalTensor<half> AuxHalf() { return Local<half>(kMatrixCount, kAuxHalfOffset); }
    __aicore__ inline LocalTensor<half> IdentityHalf() { return AuxHalf(); }
    __aicore__ inline LocalTensor<half> FactorHalf() { return AuxHalf()[kCorrectionCount]; }
    __aicore__ inline LocalTensor<half> LargeHalf() { return Local<half>(kStateCount, kLargeHalfOffset); }
    __aicore__ inline LocalTensor<half> StateResultHalf() { return Local<half>(kMatrixCount, kStateResultHalfOffset); }
    __aicore__ inline LocalTensor<float> Gcum() { return Local<float>(kChunk, kScalarOffset); }
    __aicore__ inline LocalTensor<float> ExpG() { return Local<float>(kChunk, kScalarOffset + 256); }
    __aicore__ inline LocalTensor<float> ExpRow() { return Local<float>(kChunk, kScalarOffset + 512); }
    __aicore__ inline LocalTensor<float> VecF0() { return Local<float>(kDim, kScalarOffset + 768); }
    __aicore__ inline LocalTensor<float> VecF1() { return Local<float>(kDim, kScalarOffset + 1280); }
    __aicore__ inline LocalTensor<half> SmallHalf() { return Local<half>(kDim, kUbBytes - 256); }
    __aicore__ inline LocalTensor<half> BetaHalf() { return AuxHalf()[kMatrixCount - kChunk]; }

    __aicore__ inline __ubuf__ half *UbHalf(LocalTensor<half> tensor)
    {
        return reinterpret_cast<__ubuf__ half *>(tensor.GetPhyAddr());
    }

    __aicore__ inline __gm__ half *QueryPtr()
    {
        return const_cast<__gm__ half *>(queryGm_.GetPhyAddr());
    }

    __aicore__ inline __gm__ half *KeyPtr()
    {
        return const_cast<__gm__ half *>(keyGm_.GetPhyAddr());
    }

    __aicore__ inline __gm__ half *ScratchPtr(uint32_t offset)
    {
        return const_cast<__gm__ half *>(scratchGm_.GetPhyAddr()) + offset;
    }

    __aicore__ inline void LoadPersistentInputs()
    {
        PrepareCopyIn();
        DataCopy(State(), stateInGm_, kStateCount);
        DataCopy(Gcum(), gGm_, kChunk);
        DataCopy(BetaHalf(), betaGm_, kChunk);
        FinishCopyIn();
        SyncEvent<HardEvent::MTE2_S>();
        float cumulative = 0.0f;
        for (uint32_t row = 0; row < kChunk; ++row) {
            cumulative += Gcum().GetValue(row);
            Gcum().SetValue(row, cumulative);
        }
        SyncEvent<HardEvent::S_V>();
        Exp(ExpG(), Gcum(), kChunk);
        FenceAll();
    }

    __aicore__ inline void BuildBetaProducts()
    {
        SyncEvent<HardEvent::V_S>();
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(SmallHalf(), keyGm_[row * kDim], kDim);
            DataCopy(AuxHalf(), valueGm_[row * kDim], kDim);
            FinishCopyIn();
            Cast(VecF0(), SmallHalf(), RoundMode::CAST_NONE, kDim);
            Cast(VecF1(), AuxHalf(), RoundMode::CAST_NONE, kDim);
            FenceAll();
            const float beta = static_cast<float>(BetaHalf().GetValue(row));
            Muls(VecF0(), VecF0(), beta, kDim);
            Muls(VecF1(), VecF1(), beta, kDim);
            Cast(SmallHalf(), VecF0(), RoundMode::CAST_RINT, kDim);
            Cast(AuxHalf(), VecF1(), RoundMode::CAST_RINT, kDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(scratchGm_[kKbOffset + row * kDim], SmallHalf(), kDim);
            DataCopy(scratchGm_[kVbOffset + row * kDim], AuxHalf(), kDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void ScaleRows(
        GlobalTensor<half> source,
        uint32_t sourceOffset,
        uint32_t destinationOffset,
        LocalTensor<float> factors)
    {
        SyncEvent<HardEvent::V_S>();
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(SmallHalf(), source[sourceOffset + row * kDim], kDim);
            FinishCopyIn();
            Cast(VecF0(), SmallHalf(), RoundMode::CAST_NONE, kDim);
            FenceAll();
            const float factor = factors.GetValue(row);
            Muls(VecF0(), VecF0(), factor, kDim);
            Cast(SmallHalf(), VecF0(), RoundMode::CAST_RINT, kDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(scratchGm_[destinationOffset + row * kDim], SmallHalf(), kDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void BuildCausalMatrix(bool strictLower)
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            Duplicate(ExpRow(), Gcum().GetValue(row), kChunk);
            Sub(ExpRow(), ExpRow(), Gcum(), kChunk);
            Exp(ExpRow(), ExpRow(), kChunk);
            Mul(MatrixF()[row * kChunk], MatrixF()[row * kChunk], ExpRow(), kChunk);
            if (strictLower) {
                Muls(MatrixF()[row * kChunk], MatrixF()[row * kChunk], -1.0f, kChunk);
            }
            const uint32_t firstZero = strictLower ? row : row + 1U;
            if (firstZero < kChunk) {
                Duplicate(
                    MatrixF()[row * kChunk + firstZero],
                    0.0f,
                    kChunk - firstZero);
            }
        }
        FenceAll();
    }

    __aicore__ inline void BuildCubeDoublingTransform()
    {
        // For strictly lower A, A^64=0 and
        //   (I-A)^-1 = product_{k=0..5}(I + A^(2^k)).
        // Keeping power/transform in FP16 GM maps the recurrence to ten
        // 64x64 Cube products and removes CAModel-hostile scalar inner loops.
        Duplicate(IdentityHalf(), static_cast<half>(0.0f), kCorrectionCount);
        FenceAll();
        SyncEvent<HardEvent::V_S>();
        for (uint32_t diagonal = 0; diagonal < kChunk; ++diagonal) {
            IdentityHalf().SetValue(diagonal * kChunk + diagonal, static_cast<half>(1.0f));
        }
        SyncEvent<HardEvent::S_V>();

        // power=A and transform=I+A.
        Cast(ResultHalf(), MatrixF(), RoundMode::CAST_RINT, kCorrectionCount);
        Add(FactorHalf(), ResultHalf(), IdentityHalf(), kCorrectionCount);
        FenceAll();
        StoreHalf(kValueTOffset, ResultHalf(), kCorrectionCount);
        StoreHalf(kTransformOffset, FactorHalf(), kCorrectionCount);

        // A^2/A^4/A^8/A^16/A^32 and the corresponding product factors.
        // kKCumOffset is only temporary here and is overwritten by its named
        // tensor after the transform has completed.
        for (uint32_t stage = 0; stage < 5U; ++stage) {
            CubeGmGm<false, true>(ResultHalf(), ScratchPtr(kValueTOffset), ScratchPtr(kValueTOffset),
                kChunk, kChunk, kChunk, kChunk, kChunk, kChunk, kChunk);
            StoreHalf(kValueTOffset, ResultHalf(), kCorrectionCount);
            Add(FactorHalf(), ResultHalf(), IdentityHalf(), kCorrectionCount);
            FenceAll();
            StoreHalf(kKCumOffset, FactorHalf(), kCorrectionCount);
            CubeGmGm<false, true>(ResultHalf(), ScratchPtr(kTransformOffset), ScratchPtr(kKCumOffset),
                kChunk, kChunk, kChunk, kChunk, kChunk, kChunk, kChunk);
            StoreHalf(kTransformOffset, ResultHalf(), kCorrectionCount);
        }
    }

    __aicore__ inline void BuildVNew()
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(SmallHalf(), scratchGm_[kValueTOffset + row * kDim], kDim);
            FinishCopyIn();
            Cast(VecF0(), SmallHalf(), RoundMode::CAST_NONE, kDim);
            Cast(VecF1(), StateResultHalf()[row * kDim], RoundMode::CAST_NONE, kDim);
            Sub(VecF0(), VecF0(), VecF1(), kDim);
            Cast(SmallHalf(), VecF0(), RoundMode::CAST_RINT, kDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(scratchGm_[kVNewOffset + row * kDim], SmallHalf(), kDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void StoreFinalOutput()
    {
        for (uint32_t row = 0; row < kChunk; ++row) {
            PrepareCopyIn();
            DataCopy(SmallHalf(), scratchGm_[kTempOffset + row * kDim], kDim);
            FinishCopyIn();
            Cast(VecF0(), SmallHalf(), RoundMode::CAST_NONE, kDim);
            Cast(VecF1(), StateResultHalf()[row * kDim], RoundMode::CAST_NONE, kDim);
            Add(VecF0(), VecF0(), VecF1(), kDim);
            Cast(SmallHalf(), VecF0(), RoundMode::CAST_RINT, kDim);
            FenceAll();
            PrepareCopyOut();
            DataCopy(coreOutGm_[row * kDim], SmallHalf(), kDim);
            FinishCopyOut();
        }
    }

    __aicore__ inline void BuildLastDecayFactors()
    {
        SyncEvent<HardEvent::V_S>();
        const float last = Gcum().GetValue(kChunk - 1U);
        Duplicate(ExpRow(), last, kChunk);
        Sub(ExpRow(), ExpRow(), Gcum(), kChunk);
        Exp(ExpRow(), ExpRow(), kChunk);
        FenceAll();
    }

    __aicore__ inline void UpdateAndStoreState()
    {
        SyncEvent<HardEvent::V_S>();
        const float finalDecay = ExpG().GetValue(kChunk - 1U);
        Muls(State(), State(), finalDecay, kStateCount);
        for (uint32_t offset = 0; offset < kStateCount; offset += 2048U) {
            Cast(Local<float>(2048U, kScalarOffset), LargeHalf()[offset], RoundMode::CAST_NONE, 2048U);
            Add(State()[offset], State()[offset], Local<float>(2048U, kScalarOffset), 2048U);
        }
        FenceAll();
        PrepareCopyOut();
        DataCopy(stateOutGm_, State(), kStateCount);
        FinishCopyOut();
    }

    __aicore__ inline void StoreHalf(uint32_t offset, LocalTensor<half> source, uint32_t count)
    {
        PrepareCopyOut();
        DataCopy(scratchGm_[offset], source, count);
        FinishCopyOut();
    }

    __aicore__ inline void StageGm(
        __cbuf__ half *destination,
        __gm__ half *source,
        uint32_t rows,
        uint32_t cols)
    {
        const uint64_t nzPara = (static_cast<uint64_t>(rows) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1;
        set_mte2_nz_para(nzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            destination, source, 0,
            static_cast<uint64_t>(cols * sizeof(half)), rows, cols,
            static_cast<uint64_t>(0), false, false);
    }

    __aicore__ inline void StageUb(
        __cbuf__ half *destination,
        __ubuf__ half *source,
        uint32_t rows,
        uint32_t cols)
    {
        for (uint32_t colBlock = 0; colBlock < cols / kCubeBlock; ++colBlock) {
            copy_ubuf_to_cbuf(
                destination + colBlock * rows * kCubeBlock,
                source + colBlock * kCubeBlock,
                0, static_cast<uint16_t>(rows), 1,
                static_cast<uint16_t>((cols / kCubeBlock) - 1U), 0);
        }
    }

    template <bool transpose>
    __aicore__ inline void LoadA(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceCols,
        uint32_t logicalM)
    {
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceCols / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalM / kCubeBlock), transpose);
    }

    // For L0B the hardware bit is the inverse of the logical source
    // transpose convention: ordinary KxN loading uses true, while consuming
    // an NxK source as B^T uses false.  Pass the hardware bit directly so the
    // DAV-L311 compiler sees a compile-time literal expression at the API.
    template <bool hardwareTranspose>
    __aicore__ inline void LoadB(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceCols,
        uint32_t logicalN)
    {
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceCols / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalN / kCubeBlock), hardwareTranspose);
    }

    __aicore__ inline void MadFix(
        LocalTensor<half> output,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        mad(reinterpret_cast<__cc__ half *>(0),
            reinterpret_cast<__ca__ half *>(0),
            reinterpret_cast<__cb__ half *>(0),
            m, k, n, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            UbHalf(output), reinterpret_cast<__cc__ half *>(0), 0,
            n, m, n, m, 0, 0, NoQuant, 0, false, true, false);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        FenceAll();
    }

    template <bool transposeA, bool hardwareTransposeB>
    __aicore__ inline void CubeGmGm(
        LocalTensor<half> output,
        __gm__ half *a,
        __gm__ half *b,
        uint32_t aRows,
        uint32_t aCols,
        uint32_t bRows,
        uint32_t bCols,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        FenceAll();
        StageGm(l1A, a, aRows, aCols);
        StageGm(l1B, b, bRows, bCols);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        LoadA<transposeA>(l1A, aRows, aCols, m);
        LoadB<hardwareTransposeB>(l1B, bRows, bCols, n);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        MadFix(output, m, k, n);
    }

    __aicore__ inline void CubeGmUbB(
        LocalTensor<half> output,
        __gm__ half *a,
        LocalTensor<half> b,
        uint32_t bRows,
        uint32_t bCols,
        uint32_t m,
        uint32_t k,
        uint32_t n)
    {
        __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1B = l1A + kL1BOffset;
        FenceAll();
        StageGm(l1A, a, m, k);
        StageUb(l1B, UbHalf(b), bRows, bCols);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        LoadA<false>(l1A, m, k, m);
        LoadB<true>(l1B, bRows, bCols, n);
        set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
        MadFix(output, m, k, n);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> keyGm_;
    GlobalTensor<half> valueGm_;
    GlobalTensor<float> gGm_;
    GlobalTensor<half> betaGm_;
    GlobalTensor<float> stateInGm_;
    GlobalTensor<half> scratchGm_;
    GlobalTensor<half> coreOutGm_;
    GlobalTensor<float> stateOutGm_;
};

extern "C" __global__ __aicore__ void qwen35_gdn_chunk64_probe(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR g,
    GM_ADDR beta,
    GM_ADDR stateIn,
    GM_ADDR scratch,
    GM_ADDR coreOut,
    GM_ADDR stateOut)
{
    KernelQwen35GdnChunk64Probe op;
    op.Init(query, key, value, g, beta, stateIn, scratch, coreOut, stateOut);
    op.Process();
}
