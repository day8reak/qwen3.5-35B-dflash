#pragma once

#include "kernel_operator.h"
#include "lib/matmul/matmul_intf.h"
#include "api/impl/matmul/Kirin/modules/custom_matmul_policy.h"

// int4b_t is a packed four-bit element even though its public C++ carrier has
// sizeof(T) == 1.  The generic matmul helper therefore reports K0=32 (the
// int8 value), while DAV-L311 signed-S4 L0B movement requires K0=64.  Correct
// the trait locally before the per-group Matmul templates are instantiated;
// the shared target DDK remains immutable.
namespace matmul_asc {
template <>
__aicore__ inline constexpr int32_t GetC0Size<AscendC::int4b_t>()
{
    return 64;
}
}  // namespace matmul_asc

using namespace AscendC;

// DAV-L311 exposes native signed int8 x signed int4 through mad_s8s4, but the
// generic Mmad wrapper in the locked next-6.0.1.0 headers does not list that
// pair yet.  Keep the adaptation local to this operator instead of modifying
// the shared, read-only DDK.
namespace AscendC {
// The weight has already been converted offline to packed NZ.  A target
// instruction probe showed that DAV-L311's signed-S4 GM->L1 2dv2 instruction
// returns zero for this payload, while a byte DMA into L1 followed by the
// native signed-S4 L1->L0B instruction is exact.  Preserve the packed bytes on
// GM->L1 and use the S4-aware instruction only where its interpretation is
// needed, at L1->L0B.  The shared target DDK remains read-only.
template <>
__aicore__ inline void LoadData2DGM2L1Cal<int4b_t>(
    __cbuf__ int4b_t *dst, __gm__ int4b_t *src,
    const LoadData2DParamsV2 &params)
{
    // The production tiler fixes B tiles to 128x128, so the regular NZ path
    // supplies a contiguous run (start=0, kStep=1, zero strides).  Each S4
    // 16x64 fractal occupies 512 bytes, or sixteen 32-byte DMA blocks.
    DataCopyParams rawCopy;
    rawCopy.blockCount = static_cast<uint16_t>(params.mStep);
    rawCopy.blockLen = 16;
    rawCopy.srcStride = 0;
    rawCopy.dstStride = 0;
    rawCopy.sid = params.sid;
    DataCopyGM2L1Impl(
        reinterpret_cast<__cbuf__ int8_t *>(dst),
        reinterpret_cast<__gm__ int8_t *>(src), rawCopy);
}

template <>
__aicore__ inline void LoadData2DGM2L0BCal<int4b_t>(
    __cb__ int4b_t *dst, __gm__ int4b_t *src,
    const LoadData2DParamsV2 &params)
{
    load_gm_to_cb_2dv2_s4(
        reinterpret_cast<__cb__ void *>(dst),
        reinterpret_cast<__gm__ void *>(src), params.mStartPosition,
        params.kStartPosition, params.srcStride, params.dstStride,
        params.mStep, params.kStep, params.sid);
}

template <>
__aicore__ inline void LoadData2DL12L0BCal<int4b_t>(
    __cb__ int4b_t *dst, __cbuf__ int4b_t *src,
    const LoadData2DParamsV2 &params)
{
    load_cbuf_to_cb_s4(
        reinterpret_cast<__cb__ void *>(dst),
        reinterpret_cast<__cbuf__ void *>(src),
        static_cast<uint16_t>(params.mStartPosition),
        static_cast<uint16_t>(params.kStartPosition),
        static_cast<uint8_t>(params.mStep),
        static_cast<uint8_t>(params.kStep),
        static_cast<int16_t>(params.srcStride), params.dstStride, false);
}

template <>
__aicore__ inline void MmadCal<int32_t, int8_t, int4b_t>(
    __cc__ int32_t *c, __ca__ int8_t *a, __cb__ int4b_t *b,
    const MmadParams &params)
{
    mad_s8s4(c, a, reinterpret_cast<__cb__ void *>(b), 0,
             static_cast<uint16_t>(params.m),
             static_cast<uint16_t>(params.k),
             static_cast<uint16_t>(params.n), params.unitFlag,
             params.isWeightOffset, params.cmatrixSource,
             params.cmatrixInitVal);
}

template <>
__aicore__ inline void MmadCal<int32_t, int8_t, int4b_t>(
    __cc__ int32_t *c, __ca__ int8_t *a, __cb__ int4b_t *b,
    uint64_t bias, const MmadParams &params, bool cmatrixSource)
{
    // The BT/bias address occupies the upper half of XD for the native
    // instruction, matching the regular Mmad-with-bias ABI.
    mad_s8s4(c, a, reinterpret_cast<__cb__ void *>(b), bias,
             static_cast<uint16_t>(params.m),
             static_cast<uint16_t>(params.k),
             static_cast<uint16_t>(params.n), params.unitFlag,
             params.isWeightOffset, cmatrixSource,
             params.cmatrixInitVal);
}

// CFG_MOBILE_PERGROUP contains a guarded S16 dummy-matmul implementation.
// This operator selects FP16 partial sums and never sets the dummy-matmul bit,
// but the compiler still instantiates the dormant template.  Provide a local
// inert specialization so unsupported S16 x S4 code is not emitted.
template <>
__aicore__ inline void MmadCal<int32_t, int16_t, int4b_t>(
    __cc__ int32_t *c, __ca__ int16_t *a, __cb__ int4b_t *b,
    const MmadParams &params)
{
    (void)c;
    (void)a;
    (void)b;
    (void)params;
}

template <>
__aicore__ inline void MmadCal<int32_t, int16_t, int4b_t>(
    __cc__ int32_t *c, __ca__ int16_t *a, __cb__ int4b_t *b,
    uint64_t bias, const MmadParams &params, bool cmatrixSource)
{
    (void)c;
    (void)a;
    (void)b;
    (void)bias;
    (void)params;
    (void)cmatrixSource;
}

template <typename IMPL, class INPUT_TYPE, const auto &MM_CFG>
class S4PerGroupCopyCubeIn
    : public CustomMatmulCopyCubeIn<IMPL, INPUT_TYPE, MM_CFG> {
public:
    using BASE_MODULE = CustomMatmulCopyCubeIn<IMPL, INPUT_TYPE, MM_CFG>;

    // The same unreachable dummy path also assumes an int8 physical weight.
    // Mask only that path; all real S4 GM->L1 movement stays in the DDK base.
    __aicore__ inline void CopyDummyWeightTensor(LocalTensor<int8_t> &dummy)
    {
        (void)dummy;
    }
};

template <typename IMPL, class INPUT_TYPE, const auto &MM_CFG>
class S8S4MatmulContext
    : public CustomMatmulContext<IMPL, INPUT_TYPE, MM_CFG> {
public:
    using BASE_MODULE = CustomMatmulContext<IMPL, INPUT_TYPE, MM_CFG>;
    MATMUL_USE_MODULE(QuantProcessor);
    MATMUL_USE_MODULE(Co1Buffer);

    __aicore__ inline S8S4MatmulContext() : BASE_MODULE() {}

    __aicore__ inline LocalTensor<int16_t> GetFinalPartialSum()
    {
        return MATMUL_MODULE(QuantProcessor)->GetPartialSumTensor();
    }

    __aicore__ inline LocalTensor<int32_t> GetRawCo1()
    {
        return MATMUL_MODULE(Co1Buffer)->GetTensor();
    }

    __aicore__ inline uint32_t GetTileM() const
    {
        return static_cast<uint32_t>(MATMUL_CONST_PARAM_VAR.baseUseM_);
    }

    __aicore__ inline uint32_t GetTileN() const
    {
        return static_cast<uint32_t>(MATMUL_CONST_PARAM_VAR.baseUseN_);
    }

    __aicore__ inline uint32_t GetTileMOffset() const
    {
        return static_cast<uint32_t>(MATMUL_CONST_PARAM_VAR.curM_ *
                                     MATMUL_CONST_PARAM_VAR.tiling_.GetBaseM());
    }

    __aicore__ inline uint32_t GetTileNOffset() const
    {
        return static_cast<uint32_t>(MATMUL_CONST_PARAM_VAR.curN_ *
                                     MATMUL_CONST_PARAM_VAR.tiling_.GetBaseN());
    }

    __aicore__ inline uint32_t GetPanelM() const
    {
        return static_cast<uint32_t>(MATMUL_CONST_PARAM_VAR.tiling_.GetBaseM());
    }

    __aicore__ inline void ReleaseOutputC()
    {
        LocalTensor<int32_t> c = MATMUL_MODULE(Co1Buffer)->GetTensor();
        MATMUL_MODULE(Co1Buffer)->FreeTensor(c);
    }
};

template <const auto &MM_CFG, typename IMPL, typename A_TYPE,
          typename B_TYPE, typename C_TYPE, typename BIAS_TYPE,
          typename MM_CB>
struct S8S4PerGroupPolicy
    : public CustomMatmulPolicy<MM_CFG, IMPL, A_TYPE, B_TYPE, C_TYPE,
                                BIAS_TYPE, MM_CB> {
    using B_TRANS_T = typename QTableType<MM_CFG.qTableType,
                                          typename B_TYPE::T>::type;
    using CopyCubeInB = S4PerGroupCopyCubeIn<
        IMPL, MatmulInputBType<B_TYPE, B_TRANS_T>, MM_CFG>;
    using MatmulContext = S8S4MatmulContext<
        IMPL, MatmulInputBType<B_TYPE, typename B_TYPE::T>, MM_CFG>;
};
}  // namespace AscendC

namespace {
constexpr uint64_t kQuantPreScaleVector = 1ULL << 0;
constexpr uint64_t kScalePerGroup = 1ULL << 32;
constexpr uint64_t kS16IdentityAntiquant = 0x600000003c00ULL;
constexpr uint32_t kPanelN = 128;
constexpr uint32_t kGroupK = 128;
constexpr uint32_t kMaximumPanelM = 128;
constexpr uint32_t kElementsPerBlock = 16;
constexpr uint32_t kScaleCarrierWidth = 16;
constexpr uint32_t kPackedWeightTileBytes = kGroupK * kPanelN / 2;
constexpr uint32_t kRawL1AOffset = 0;
constexpr uint32_t kRawL1BOffset = 32 * 1024;
constexpr uint32_t kRawL1BBufferBytes = 32 * 1024;
constexpr uint32_t kRawL1DeqOffset = 96 * 1024;
// K=9216 has 72 K128 groups, so one N128 panel carries 72 KiB of uint64
// FIXPIPE scales.  The former 64-KiB banks silently overlapped their peer
// and the partial buffer at that shape.  Two 80-KiB banks retain alignment
// and cover the declared K<=9216 contract.
constexpr uint32_t kRawL1DeqBufferBytes = 80 * 1024;
constexpr uint32_t kRawL1PartialOffset = 256 * 1024;
constexpr uint32_t kRawL1Bytes = 512 * 1024;
// The M1/N3072 tails with K=2048 or K=3072 leave enough L1 after cached A
// for a third 32-KiB weight bank.  It lets the preceding panel queue the
// next panel's second weight batch after its latency-critical
// first-weight/deq pair.
// The M1 K<=3072 full-A cache ends below 308 KiB after the enlarged deq
// banks, leaving three aligned 32-KiB weight banks at 320..416 KiB.
constexpr uint32_t kRawTripleWeightL1BOffset = 320 * 1024;
static_assert(
    kRawL1DeqOffset + 2U * kRawL1DeqBufferBytes <=
    kRawL1PartialOffset);
static_assert(
    kRawTripleWeightL1BOffset +
        3U * kRawL1BBufferBytes <=
    kRawL1Bytes);
constexpr uint32_t kRawUbNzOffset = 0;
constexpr uint32_t kRawUbNdOffset = 32 * 1024;
constexpr uint32_t kRawUbBiasOffset = 64 * 1024;
// The asynchronous store candidate keeps two ND output banks so MTE3 may
// drain the preceding panel while Cube/FIX produce the next one. NZ is
// single-buffered and released by V->MTE1 after transpose; each 256-byte bias
// bank is released independently by V->MTE2. The highest byte is below the
// locked AICore usable-UB limit (122880 bytes).
constexpr uint32_t kRawUbAsyncNdBankBytes = 32 * 1024;
constexpr uint32_t kRawUbAsyncBiasOffset = 96 * 1024;
constexpr uint32_t kRawUbAsyncBiasBankBytes =
    kPanelN * sizeof(int16_t);
static_assert(kRawUbAsyncBiasOffset +
                  2U * kRawUbAsyncBiasBankBytes <=
              122880U);
// Instruction-level diagnostic: bypass the DDK Matmul templates and exercise
// exactly one 128x128x128 S8xS4 cube.  The active all-ones probe must produce
// S32 value 128 in every exported element.  This is removed after the native
// data path is established.
constexpr bool kDirectInstructionProbe = false;
constexpr bool kDirectS8ControlProbe = false;
constexpr bool kDirectRawPackedBProbe = true;
// The stock CFG_MOBILE_PERGROUP path assumes that an S16 partial sum is
// consumed by its dummy matmul.  S8 x S4 has no legal S16 dummy instruction
// on DAV-L311, so production uses the same native cube/FIXPIPE sequence
// explicitly and consumes the L1 S16 partial sum directly.
constexpr bool kManualPerGroupKernel = true;
// The measured baseline spends most CAModel ticks on scalar/template/event
// scheduling.  Keep the exact, proven N=128 layout and issue the same
// MTE/Cube/FIX/vector operations against an explicit local-memory map.  The
// older TPipe path remains below as a compile-time rollback implementation.
constexpr bool kRawManualKernel = true;
// M<=16 can retain four independent N=128 partials while a 4-panel x
// 12-group, panel-major weight/deq slab occupies the rest of L1.  The slab
// keeps every existing 128-column MMAD/FIX operation intact, but replaces
// many 8-KiB strided reads and repeated A conversions with a few large GM
// transfers and one A conversion per group per four panels.
constexpr bool kRawPanelSlabExperiment = false;
// Qwen's scaled FP16-result path keeps the same per-panel group order but
// stages four N128 panels together.  One ND2NZ activation conversion then
// feeds four MMADs, and weight/deq arrive as larger strided blocks.  This is
// an exact schedule-only experiment: packed weights, deq values, FP16 group
// accumulation, activation postscale, output layout and ABI are unchanged.
constexpr bool kRawScaledPanelSlabExperiment = false;
// The M<=16 scaled path can fit the complete activation, two 64-KiB weight
// banks, two exact-size deq panels and one FP16 partial in the 512-KiB L1
// budget even at K=9216. Retaining all A groups removes repeated ND2NZ. The
// group batch remains at the proven four-slot DAV-L311 limit; six/eight-slot
// candidates were rejected by the target runtime before producing output.
// MMAD/FIX order, groupwise FP16 accumulation, tensors and public ABI remain
// unchanged.
constexpr bool kRawScaledM16WideBatchExperiment = false;
// Convert the four resident L0C group slots to FP16 with one wide FIXPIPE
// command, then accumulate their FP16 contributions in UB in original group
// order. This preserves S8xS4 MMAD and deq values while avoiding four
// independent FIXPIPE setup/synchronization sequences per batch. The vector
// FP16 accumulation may differ by a small rounding amount from FIX eltwise.
constexpr bool kRawScaledWideFixUbExperiment = false;
// For M<=16 the four group slots already occupy one contiguous Mx512 L0C
// image.  Quantize that image once into UB, then reproduce the required
// group-ordered saturating S16 accumulation with the vector pipeline.  This
// tests whether one wide FIX can replace four serial FIX calls without any
// change to MMAD, scale, rounding, or saturation semantics.
constexpr bool kRawWideFixUbExperiment = false;
// DAV-L311 has no native saturating S16 vector add.  Preserve the model's
// group-by-group saturation exactly by widening the even and odd halves to
// S32, adding there, then packing them with saturating S32->S16 casts.
constexpr MicroAPI::CastTrait kRawWidenS16Even = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kRawWidenS16Odd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kRawNarrowSatS16Even = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kRawNarrowSatS16Odd = {
    MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
// Retained as a compile-time diagnostic switch for target bring-up.  Normal
// execution drains the per-group FIXPIPE result and writes numeric int16 ND.
constexpr bool kDumpRawCo1 = true;

using AType = matmul_asc::MatmulType<TPosition::GM, CubeFormat::ND,
                                     int8_t, false>;
using BType = matmul_asc::MatmulType<TPosition::GM, CubeFormat::NZ,
                                     int4b_t, false>;
// CFG_MOBILE_PERGROUP only instantiates its quant/deq processor and S16
// partial-sum storage for the FP16 C path on DAV-L311.  FP16 is therefore an
// internal Matmul API carrier only: this kernel never exposes that C tensor.
// It drains the numeric int16 partial sum below, adds the numeric int16 bias,
// and writes a numeric int16 ND output through yGlobal.
using CType = matmul_asc::MatmulType<TPosition::GM, CubeFormat::ND,
                                     half, false>;
using BiasType = matmul_asc::MatmulType<TPosition::GM, CubeFormat::ND,
                                        half, false>;
using PerGroupMatmul = matmul_asc::Matmul<
    AType, BType, CType, BiasType, CFG_MOBILE_PERGROUP,
    MatmulCallBackFunc<nullptr, nullptr, nullptr>, S8S4PerGroupPolicy>;

class Qwen35W4A8ProjectionKernel {
public:
    __aicore__ inline Qwen35W4A8ProjectionKernel() {}

    // The selected raw CCE path owns fixed physical addresses and does not
    // use TPipe, TBuf, or the retained high-level Matmul rollback members.
    // Enter it statically so production does not construct and destroy that
    // unused object graph on every kernel invocation.
    static __aicore__ inline void ProcessRaw(
        GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR deq, GM_ADDR y,
        uint32_t m, uint32_t k, uint32_t n, uint32_t groupSize)
    {
        if constexpr (kRawPanelSlabExperiment) {
            if (m <= 16U) {
                RawPanelSlabPerGroup(
                    reinterpret_cast<__gm__ int8_t *>(x),
                    reinterpret_cast<__gm__ uint8_t *>(weight),
                    reinterpret_cast<__gm__ int16_t *>(bias),
                    reinterpret_cast<__gm__ uint64_t *>(deq),
                    reinterpret_cast<__gm__ int16_t *>(y),
                    m, k, n, groupSize);
                return;
            }
        }
        RawManualPerGroup(
            reinterpret_cast<__gm__ int8_t *>(x),
            reinterpret_cast<__gm__ uint8_t *>(weight),
            reinterpret_cast<__gm__ int16_t *>(bias),
            reinterpret_cast<__gm__ uint64_t *>(deq),
            reinterpret_cast<__gm__ half *>(y),
            m, k, n, groupSize);
    }

    static __aicore__ inline void ProcessRawScaled(
        GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR deq,
        GM_ADDR activationScale, GM_ADDR y, uint32_t m, uint32_t k,
        uint32_t n, uint32_t groupSize)
    {
        // Decode/MTP admission path. Dynamic quantization publishes one
        // 16-half DMA carrier per row; lane zero is that row's scale.
        ASSERT(m >= 1U && m <= 16U);
        if constexpr (kRawScaledPanelSlabExperiment) {
            RawPanelSlabPerGroupScaled(
                reinterpret_cast<__gm__ int8_t *>(x),
                reinterpret_cast<__gm__ uint8_t *>(weight),
                reinterpret_cast<__gm__ int16_t *>(bias),
                reinterpret_cast<__gm__ uint64_t *>(deq),
                reinterpret_cast<__gm__ half *>(activationScale),
                reinterpret_cast<__gm__ half *>(y),
                m, k, n, groupSize);
            return;
        }
        RawManualPerGroupImpl<false, 0U, false, true>(
            reinterpret_cast<__gm__ int8_t *>(x),
            reinterpret_cast<__gm__ uint8_t *>(weight),
            reinterpret_cast<__gm__ int16_t *>(bias),
            reinterpret_cast<__gm__ uint64_t *>(deq),
            reinterpret_cast<__gm__ half *>(y),
            m, k, n, groupSize,
            reinterpret_cast<__gm__ half *>(activationScale));
    }

    // Tiling key 2 is an exact primary-shape experiment. It changes only the
    // output-tail dependency graph; weight movement, MMAD, per-group FIXPIPE
    // rounding/saturation, accumulation order, bias arithmetic and public
    // bytes remain identical to the selected v55 path.
    static __aicore__ inline void ProcessRawAsyncStore(
        GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR deq, GM_ADDR y,
        uint32_t m, uint32_t k, uint32_t n, uint32_t groupSize)
    {
        // The Qwen FP16-result path deliberately uses the already-qualified
        // synchronous store schedule first.  The rerank-only async store
        // specializes an S16 bias epilogue and is not part of this ABI.
        RawManualPerGroupImpl<false, 0U, false>(
            reinterpret_cast<__gm__ int8_t *>(x),
            reinterpret_cast<__gm__ uint8_t *>(weight),
            reinterpret_cast<__gm__ int16_t *>(bias),
            reinterpret_cast<__gm__ uint64_t *>(deq),
            reinterpret_cast<__gm__ half *>(y),
            m, k, n, groupSize);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                                  GM_ADDR deq, GM_ADDR y,
                                  uint32_t m, uint32_t k, uint32_t n,
                                  uint32_t groupSize,
        const TCubeTiling *cubeTiling)
    {
        if constexpr (kRawManualKernel) {
            if constexpr (kRawPanelSlabExperiment) {
                if (m <= 16U) {
                    RawPanelSlabPerGroup(
                        reinterpret_cast<__gm__ int8_t *>(x),
                        reinterpret_cast<__gm__ uint8_t *>(weight),
                        reinterpret_cast<__gm__ int16_t *>(bias),
                        reinterpret_cast<__gm__ uint64_t *>(deq),
                        reinterpret_cast<__gm__ int16_t *>(y),
                        m, k, n, groupSize);
                    return;
                }
            }
            RawManualPerGroup(
                reinterpret_cast<__gm__ int8_t *>(x),
                reinterpret_cast<__gm__ uint8_t *>(weight),
                reinterpret_cast<__gm__ int16_t *>(bias),
                reinterpret_cast<__gm__ uint64_t *>(deq),
                reinterpret_cast<__gm__ half *>(y),
                m, k, n, groupSize);
            return;
        }

        GlobalTensor<int8_t> xGlobal;
        GlobalTensor<int4b_t> weightGlobal;
        GlobalTensor<int16_t> biasGlobal;
        GlobalTensor<uint64_t> deqGlobal;
        GlobalTensor<int16_t> yGlobal;
        GlobalTensor<half> yScratchGlobal;
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x));
        weightGlobal.SetGlobalBuffer(
            reinterpret_cast<__gm__ int4b_t *>(weight));
        biasGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(bias));
        deqGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(deq));
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(y));
        yScratchGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

        if constexpr (kDirectInstructionProbe) {
            DirectInstructionProbe(xGlobal, weightGlobal, weight, y);
            return;
        }

        if constexpr (kManualPerGroupKernel) {
            InitOutputBuffers();
            ManualPerGroup(xGlobal, weight, biasGlobal, deqGlobal, yGlobal,
                           m, k, n, groupSize);
            return;
        }

        ConfigurePerGroup(deqGlobal);
        REGIST_MATMUL_OBJ(&pipe_, GetSysWorkSpacePtr(), matmul_,
                          cubeTiling);
        matmul_.SetOrgShape(static_cast<int32_t>(m),
                            static_cast<int32_t>(n),
                            static_cast<int32_t>(k));
        matmul_.SetTensorA(xGlobal, false);
        matmul_.SetTensorB(weightGlobal, false);
        InitOutputBuffers();

        while (matmul_.Iterate()) {
            pipe_barrier(PIPE_ALL);
            if constexpr (kDumpRawCo1) {
                // Exercise the library's normal copy-out path so all CO1,
                // FIXPIPE and queue events are retired before the next tile.
                // The FP16 carrier bits are diagnostic-only in this branch.
                matmul_.GetTensorC(yScratchGlobal);
            } else {
                // The per-group macro leaves the final S16 partial sum in L1.
                // Drain FIXPIPE before reading it and before releasing L0C.
                const uint32_t tileM = matmul_.GetTileM();
                const uint32_t tileN = matmul_.GetTileN();
                const uint32_t rowOffset = matmul_.GetTileMOffset();
                const uint32_t colOffset = matmul_.GetTileNOffset();
                const uint32_t panelM = matmul_.GetPanelM();
                LocalTensor<int16_t> partial = matmul_.GetFinalPartialSum();
                // GetTensorC is required even though its FP16 carrier output
                // is not the public result: it performs the Matmul API's
                // copy-out handshake and releases all per-tile events.  The
                // numeric S16 partial sum is then written over the same tile.
                matmul_.GetTensorC(yScratchGlobal);
                StoreTile(partial, biasGlobal, yGlobal, tileM, tileN,
                          panelM, rowOffset, colOffset, n);
            }
        }
        matmul_.End();
    }

private:
    static __aicore__ inline uint32_t RawNextWeightBank(
        uint32_t bank, bool tripleBuffered)
    {
        if (tripleBuffered) {
            return bank == 2U ? 0U : bank + 1U;
        }
        return bank ^ 1U;
    }

    static __aicore__ inline void RawTransposeNzToNd(
        __ubuf__ int16_t *dst, __ubuf__ int16_t *src,
        uint32_t tileM, uint32_t panelM)
    {
        constexpr uint32_t blockWidth = kPanelN / kElementsPerBlock;
        const uint32_t alignedRows = (tileM + 15U) & ~15U;
        UnaryRepeatParams params;
        params.dstBlkStride = blockWidth;
        params.srcBlkStride = 1;
        params.dstRepStride = blockWidth * 8U;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        for (uint32_t nb = 0; nb < blockWidth; ++nb) {
            const uint32_t srcOffset = nb * panelM * kElementsPerBlock;
            const uint32_t dstOffset = nb * kElementsPerBlock;
            if (nb == 0U) {
                MulsImpl<int16_t, true>(
                    dst + dstOffset, src + srcOffset,
                    static_cast<int16_t>(1), mask,
                    static_cast<uint8_t>(alignedRows / 8U), params);
            } else {
                MulsImpl<int16_t, false>(
                    dst + dstOffset, src + srcOffset,
                    static_cast<int16_t>(1), mask,
                    static_cast<uint8_t>(alignedRows / 8U), params);
            }
        }
    }

    static __aicore__ inline void RawTransposeNzToNdFp16(
        __ubuf__ half *dst, __ubuf__ half *src,
        uint32_t tileM, uint32_t panelM, half outputScale)
    {
        constexpr uint32_t blockWidth = kPanelN / kElementsPerBlock;
        const uint32_t alignedRows = (tileM + 15U) & ~15U;
        UnaryRepeatParams params;
        params.dstBlkStride = blockWidth;
        params.srcBlkStride = 1;
        params.dstRepStride = blockWidth * 8U;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        for (uint32_t nb = 0; nb < blockWidth; ++nb) {
            const uint32_t srcOffset = nb * panelM * kElementsPerBlock;
            const uint32_t dstOffset = nb * kElementsPerBlock;
            if (nb == 0U) {
                MulsImpl<half, true>(
                    dst + dstOffset, src + srcOffset,
                    outputScale, mask,
                    static_cast<uint8_t>(alignedRows / 8U), params);
            } else {
                MulsImpl<half, false>(
                    dst + dstOffset, src + srcOffset,
                    outputScale, mask,
                    static_cast<uint8_t>(alignedRows / 8U), params);
            }
        }
    }

    static __aicore__ inline void RawScaleNdRowsFp16(
        __ubuf__ half *data, __ubuf__ half *scaleCarrier,
        uint32_t tileM)
    {
        UnaryRepeatParams params;
        params.dstBlkStride = 1;
        params.srcBlkStride = 1;
        params.dstRepStride = 8;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        for (uint32_t row = 0U; row < tileM; ++row) {
            MulsImpl<half, true>(
                data + row * kPanelN,
                data + row * kPanelN,
                scaleCarrier[row * kScaleCarrierWidth],
                mask, 1U, params);
        }
    }

    static __aicore__ inline void RawAddBias(
        __ubuf__ int16_t *dst, __ubuf__ int16_t *bias, uint32_t tileM)
    {
        BinaryRepeatParams params;
        params.dstBlkStride = 1;
        params.src0BlkStride = 1;
        params.src1BlkStride = 1;
        params.dstRepStride = 8;
        params.src0RepStride = 8;
        params.src1RepStride = 0;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        AddImpl<int16_t, false>(dst, dst, bias, mask,
                                static_cast<uint8_t>(tileM), params);
    }

    static __aicore__ inline void RawStoreTile(
        __cbuf__ int16_t *partial, __gm__ int16_t *bias,
        __gm__ int16_t *y, uint32_t tileM, uint32_t panelM,
        uint32_t colOffset, uint32_t totalN,
        bool biasPrefetched = false)
    {
        __ubuf__ uint8_t *ubBase = reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ int16_t *nz = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbNzOffset);
        __ubuf__ int16_t *nd = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbNdOffset);
        __ubuf__ int16_t *biasUb = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbBiasOffset);

        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(nz),
            reinterpret_cast<__cbuf__ void *>(partial), 0, 1,
            static_cast<uint16_t>(panelM * kPanelN /
                                  kElementsPerBlock), 0, 0);
        if (!biasPrefetched) {
            copy_gm_to_ubuf_align_v2(
                biasUb, bias + colOffset, 0, 1,
                kPanelN * sizeof(int16_t), 0, 0, false,
                kPanelN * sizeof(int16_t),
                kPanelN * sizeof(int16_t));
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }
        set_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        if (biasPrefetched) {
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }

        RawTransposeNzToNd(nd, nz, tileM, panelM);
        RawAddBias(nd, biasUb, tileM);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm_align_v2(
            y + colOffset, nd, 0, static_cast<uint16_t>(tileM),
            // This intrinsic takes the GM row pitch before the UB row pitch,
            // the reverse of the high-level DataCopy stride order.
            kPanelN * sizeof(int16_t), totalN * sizeof(int16_t),
            kPanelN * sizeof(int16_t));
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }

    static __aicore__ inline void RawStoreTileFp16(
        __cbuf__ half *partial, __gm__ int16_t *bias,
        __gm__ half *y, uint32_t tileM, uint32_t panelM,
        uint32_t colOffset, uint32_t totalN,
        bool biasPrefetched = false,
        half outputScale = static_cast<half>(1.0f),
        __ubuf__ half *rowScaleCarrier = nullptr)
    {
        __ubuf__ uint8_t *ubBase = reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ half *nz = reinterpret_cast<__ubuf__ half *>(
            ubBase + kRawUbNzOffset);
        __ubuf__ half *nd = reinterpret_cast<__ubuf__ half *>(
            ubBase + kRawUbNdOffset);

        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(nz),
            reinterpret_cast<__cbuf__ void *>(partial), 0, 1,
            static_cast<uint16_t>(panelM * kPanelN /
                                  kElementsPerBlock), 0, 0);
        // The admission ABI retains rerank's zero INT16 bias carrier so the
        // proven four-input OMC runner can be reused.  Consume any prefetched
        // MTE2 event but do not round-trip the FP16 result through S16.
        if (!biasPrefetched) {
            __ubuf__ int16_t *biasSink =
                reinterpret_cast<__ubuf__ int16_t *>(
                    ubBase + kRawUbBiasOffset);
            copy_gm_to_ubuf_align_v2(
                biasSink, bias + colOffset, 0, 1,
                kPanelN * sizeof(int16_t), 0, 0, false,
                kPanelN * sizeof(int16_t),
                kPanelN * sizeof(int16_t));
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }
        set_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        if (biasPrefetched) {
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        }

        RawTransposeNzToNdFp16(
            nd, nz, tileM, panelM, outputScale);
        if (rowScaleCarrier != nullptr) {
            RawScaleNdRowsFp16(nd, rowScaleCarrier, tileM);
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm_align_v2(
            y + colOffset, nd, 0, static_cast<uint16_t>(tileM),
            kPanelN * sizeof(half), totalN * sizeof(half),
            kPanelN * sizeof(half));
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }

    static __aicore__ inline void RawStoreAccumUbTileFp16(
        __gm__ half *y, uint32_t tileM, uint32_t panelM,
        uint32_t colOffset, uint32_t totalN,
        half outputScale, __ubuf__ half *rowScaleCarrier)
    {
        __ubuf__ uint8_t *ubBase =
            reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ half *accum = reinterpret_cast<__ubuf__ half *>(
            ubBase + 16U * 1024U);
        __ubuf__ half *nd = reinterpret_cast<__ubuf__ half *>(
            ubBase + kRawUbNdOffset);

        // The normal last-group prefetch still consumes the retained zero
        // INT16 bias carrier. Its bytes are ABI-only for this FP16 output.
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(3));
        RawTransposeNzToNdFp16(
            nd, accum, tileM, panelM, outputScale);
        if (rowScaleCarrier != nullptr) {
            RawScaleNdRowsFp16(nd, rowScaleCarrier, tileM);
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm_align_v2(
            y + colOffset, nd, 0, static_cast<uint16_t>(tileM),
            kPanelN * sizeof(half), totalN * sizeof(half),
            kPanelN * sizeof(half));
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }

    template <uint32_t kStoreBank>
    static __aicore__ inline void RawStoreTileAsync(
        __cbuf__ int16_t *partial, __gm__ int16_t *y,
        uint32_t tileM, uint32_t panelM,
        uint32_t colOffset, uint32_t totalN)
    {
        static_assert(kStoreBank < 2U);
        __ubuf__ uint8_t *ubBase =
            reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ int16_t *nz = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbNzOffset);
        __ubuf__ int16_t *nd = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbNdOffset +
            kStoreBank * kRawUbAsyncNdBankBytes);
        __ubuf__ int16_t *biasUb =
            reinterpret_cast<__ubuf__ int16_t *>(
                ubBase + kRawUbAsyncBiasOffset +
                kStoreBank * kRawUbAsyncBiasBankBytes);

        // NZ can be overwritten after the previous vector transpose has
        // consumed it. The selected ND bank waits only for its own earlier
        // MTE3 reader, allowing the other bank to drain concurrently.
        wait_flag(PIPE_V, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(
            PIPE_MTE3, PIPE_V, static_cast<event_t>(kStoreBank));
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void *>(nz),
            reinterpret_cast<__cbuf__ void *>(partial), 0, 1,
            static_cast<uint16_t>(panelM * kPanelN /
                                  kElementsPerBlock), 0, 0);
        set_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        // FIX may reuse the L1 partial as soon as this copy completes, even
        // while V/MTE3 are still processing the detached UB image.
        set_flag(PIPE_MTE1, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE1, PIPE_V, static_cast<event_t>(0));
        wait_flag(
            PIPE_MTE2, PIPE_V,
            static_cast<event_t>(3U + kStoreBank));

        RawTransposeNzToNd(nd, nz, tileM, panelM);
        RawAddBias(nd, biasUb, tileM);
        set_flag(PIPE_V, PIPE_MTE1, static_cast<event_t>(0));
        set_flag(
            PIPE_V, PIPE_MTE2,
            static_cast<event_t>(3U + kStoreBank));
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm_align_v2(
            y + colOffset, nd, 0, static_cast<uint16_t>(tileM),
            kPanelN * sizeof(int16_t), totalN * sizeof(int16_t),
            kPanelN * sizeof(int16_t));
        set_flag(
            PIPE_MTE3, PIPE_V, static_cast<event_t>(kStoreBank));
        wait_flag(PIPE_MTE1, PIPE_S, static_cast<event_t>(0));
    }

    static __aicore__ inline void RawCopyUbS16(
        __ubuf__ int16_t *dst, __ubuf__ int16_t *src,
        uint32_t elements)
    {
        UnaryRepeatParams params;
        params.dstBlkStride = 1;
        params.srcBlkStride = 1;
        params.dstRepStride = 8;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        MulsImpl<int16_t, true>(
            dst, src, static_cast<int16_t>(1), mask,
            static_cast<uint8_t>(elements / 128U), params);
    }

    static __aicore__ inline void RawSaturatingAddUbS16(
        __ubuf__ int16_t *dst, __ubuf__ int16_t *src,
        uint32_t elements)
    {
        uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
        uint64_t srcAddr = reinterpret_cast<uint64_t>(src);
        __VEC_SCOPE__
        {
            constexpr uint32_t elementsPerRegister =
                VECTOR_REG_WIDTH / sizeof(int16_t);
            const uint16_t repeats = static_cast<uint16_t>(
                elements / elementsPerRegister);
            uint32_t remaining = elements;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                MicroAPI::MaskReg mask =
                    MicroAPI::UpdateMask<int16_t>(remaining);
                MicroAPI::RegTensor<int16_t> lhs;
                MicroAPI::RegTensor<int16_t> rhs;
                MicroAPI::RegTensor<int32_t> lhsEven;
                MicroAPI::RegTensor<int32_t> lhsOdd;
                MicroAPI::RegTensor<int32_t> rhsEven;
                MicroAPI::RegTensor<int32_t> rhsOdd;
                MicroAPI::RegTensor<int32_t> sumEven;
                MicroAPI::RegTensor<int32_t> sumOdd;
                MicroAPI::RegTensor<int16_t> packedEven;
                MicroAPI::RegTensor<int16_t> packedOdd;
                MicroAPI::RegTensor<int16_t> sum;
                MicroAPI::DataCopy(
                    lhs, (__ubuf__ int16_t *&)dstAddr +
                             repeat * elementsPerRegister);
                MicroAPI::DataCopy(
                    rhs, (__ubuf__ int16_t *&)srcAddr +
                             repeat * elementsPerRegister);
                MicroAPI::Cast<
                    int32_t, int16_t, kRawWidenS16Even>(
                    lhsEven, lhs, mask);
                MicroAPI::Cast<
                    int32_t, int16_t, kRawWidenS16Odd>(
                    lhsOdd, lhs, mask);
                MicroAPI::Cast<
                    int32_t, int16_t, kRawWidenS16Even>(
                    rhsEven, rhs, mask);
                MicroAPI::Cast<
                    int32_t, int16_t, kRawWidenS16Odd>(
                    rhsOdd, rhs, mask);
                MicroAPI::Add<
                    int32_t, MicroAPI::MaskMergeMode::ZEROING>(
                    sumEven, lhsEven, rhsEven, mask);
                MicroAPI::Add<
                    int32_t, MicroAPI::MaskMergeMode::ZEROING>(
                    sumOdd, lhsOdd, rhsOdd, mask);
                MicroAPI::Cast<
                    int16_t, int32_t, kRawNarrowSatS16Even>(
                    packedEven, sumEven, mask);
                MicroAPI::Cast<
                    int16_t, int32_t, kRawNarrowSatS16Odd>(
                    packedOdd, sumOdd, mask);
                MicroAPI::Or<
                    int16_t, MicroAPI::MaskMergeMode::ZEROING>(
                    sum, packedEven, packedOdd, mask);
                MicroAPI::DataCopy(
                    (__ubuf__ int16_t *&)dstAddr +
                        repeat * elementsPerRegister,
                    sum, mask);
            }
        }
    }

    static __aicore__ inline void RawCopyUbFp16(
        __ubuf__ half *dst, __ubuf__ half *src,
        uint32_t elements)
    {
        UnaryRepeatParams params;
        params.dstBlkStride = 1;
        params.srcBlkStride = 1;
        params.dstRepStride = 8;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        MulsImpl<half, true>(
            dst, src, static_cast<half>(1.0f), mask,
            static_cast<uint8_t>(elements / 128U), params);
    }

    static __aicore__ inline void RawAddUbFp16(
        __ubuf__ half *dst, __ubuf__ half *src,
        uint32_t elements)
    {
        BinaryRepeatParams params;
        params.dstBlkStride = 1;
        params.src0BlkStride = 1;
        params.src1BlkStride = 1;
        params.dstRepStride = 8;
        params.src0RepStride = 8;
        params.src1RepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        AddImpl<half, false>(
            dst, dst, src, mask,
            static_cast<uint8_t>(elements / 128U), params);
    }

    static __aicore__ inline void RawStoreAccumUbTile(
        __gm__ int16_t *bias, __gm__ int16_t *y,
        uint32_t tileM, uint32_t panelM,
        uint32_t colOffset, uint32_t totalN)
    {
        __ubuf__ uint8_t *ubBase =
            reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ int16_t *accum =
            reinterpret_cast<__ubuf__ int16_t *>(ubBase + 16U * 1024U);
        __ubuf__ int16_t *nd = reinterpret_cast<__ubuf__ int16_t *>(
            ubBase + kRawUbNdOffset);
        __ubuf__ int16_t *biasUb =
            reinterpret_cast<__ubuf__ int16_t *>(
                ubBase + kRawUbBiasOffset);

        copy_gm_to_ubuf_align_v2(
            biasUb, bias + colOffset, 0, 1,
            kPanelN * sizeof(int16_t), 0, 0, false,
            kPanelN * sizeof(int16_t),
            kPanelN * sizeof(int16_t));
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
        RawTransposeNzToNd(nd, accum, tileM, panelM);
        RawAddBias(nd, biasUb, tileM);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
        copy_ubuf_to_gm_align_v2(
            y + colOffset, nd, 0, static_cast<uint16_t>(tileM),
            kPanelN * sizeof(int16_t),
            totalN * sizeof(int16_t),
            kPanelN * sizeof(int16_t));
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    }

    static __aicore__ inline void RawFixGroup(
        __cbuf__ int16_t *partial, __cc__ int32_t *co1,
        __cbuf__ uint64_t *deqL1, uint32_t m, uint32_t panelM,
        uint32_t group, uint32_t partialOffset = kRawL1PartialOffset)
    {
        __fbuf__ void *deqFb = reinterpret_cast<__fbuf__ void *>(0);
        copy_cbuf_to_fbuf(deqFb, deqL1, 1, 16, 0, 0);
        pipe_barrier(PIPE_FIX);
        SetFixPipeConfig(0);

        FixpipeParams<int32_t> fixpipeParams(
            kPanelN, static_cast<uint16_t>(m),
            static_cast<uint16_t>(panelM),
            panelM * kElementsPerBlock);
        fixpipeParams.SetQuantCfg(kQuantPreScaleVector | kScalePerGroup);
        fixpipeParams.quantParams = {QuantMode_t::VDEQS16, 0};
        fixpipeParams.SetEltwiseOp(
            group == 0U ? eltwise_op_t::No_Eltwise
                        : eltwise_op_t::Add);
        fixpipeParams.SetEltwiseAntiqEnable(true);
        fixpipeParams.SetEltwiseAntiqMode(
            eltwise_antiq_t::S16ANTIQ_Scalar);
        fixpipeParams.SetNSize(kPanelN);
        fixpipeParams.SetMSize(static_cast<uint16_t>(m));

        FixpipeEltwiseAddrParams eltwiseAddr;
        eltwiseAddr.SetEltSrcAddr(partialOffset / 32U);
        eltwiseAddr.SetC0ChannelStride(static_cast<uint16_t>(panelM));
        SetFixpipeEltwiseAddr(eltwiseAddr);
        SetFixpipeEltAnitq(group == 0U ? 0x600000000000ULL
                                       : kS16IdentityAntiquant);
        FixpipeL0C2L1Impl(partial, co1, fixpipeParams);
    }

    static __aicore__ inline void RawFixGroupFp16(
        __cbuf__ half *partial, __cc__ int32_t *co1,
        __cbuf__ uint64_t *deqL1, uint32_t m, uint32_t panelM,
        uint32_t group, uint32_t partialOffset = kRawL1PartialOffset)
    {
        __fbuf__ void *deqFb = reinterpret_cast<__fbuf__ void *>(0);
        copy_cbuf_to_fbuf(deqFb, deqL1, 1, 16, 0, 0);
        pipe_barrier(PIPE_FIX);
        SetFixPipeConfig(0);

        FixpipeParams<int32_t> fixpipeParams(
            kPanelN, static_cast<uint16_t>(m),
            static_cast<uint16_t>(panelM),
            panelM * kElementsPerBlock);
        fixpipeParams.SetQuantCfg(kQuantPreScaleVector | kScalePerGroup);
        fixpipeParams.quantParams = {QuantMode_t::VDEQF16, 0};
        fixpipeParams.SetEltwiseOp(
            group == 0U ? eltwise_op_t::No_Eltwise
                        : eltwise_op_t::Add);
        // DAV-L311's FP16-to-FP16 partial-sum path is NO_ANTIQ.  The deq
        // vector already contains activation_scale * weight_scale.
        fixpipeParams.SetEltwiseAntiqEnable(false);
        fixpipeParams.SetNSize(kPanelN);
        fixpipeParams.SetMSize(static_cast<uint16_t>(m));

        FixpipeEltwiseAddrParams eltwiseAddr;
        eltwiseAddr.SetEltSrcAddr(partialOffset / 32U);
        eltwiseAddr.SetC0ChannelStride(static_cast<uint16_t>(panelM));
        SetFixpipeEltwiseAddr(eltwiseAddr);
        FixpipeL0C2L1Impl(partial, co1, fixpipeParams);
    }

    static __aicore__ inline void RawFixGroupBatchToUb(
        __cc__ int32_t *co1, __cbuf__ uint64_t *deqL1,
        uint32_t m, uint32_t panelM, uint32_t groupStart,
        uint32_t groupBatch)
    {
        __fbuf__ void *deqFb = reinterpret_cast<__fbuf__ void *>(0);
        copy_cbuf_to_fbuf(
            deqFb, deqL1, 1,
            static_cast<uint16_t>(groupBatch * 16U), 0, 0);
        pipe_barrier(PIPE_FIX);
        SetFixPipeConfig(0);

        const uint32_t batchN = groupBatch * kPanelN;
        FixpipeParams<int32_t> fixpipeParams(
            static_cast<uint16_t>(batchN),
            static_cast<uint16_t>(m),
            static_cast<uint16_t>(panelM),
            panelM * kElementsPerBlock);
        fixpipeParams.SetQuantCfg(
            kQuantPreScaleVector | kScalePerGroup);
        fixpipeParams.quantParams = {QuantMode_t::VDEQS16, 0};
        fixpipeParams.SetEltwiseOp(eltwise_op_t::No_Eltwise);
        fixpipeParams.SetEltwiseAntiqEnable(false);
        fixpipeParams.SetNSize(static_cast<uint16_t>(batchN));
        fixpipeParams.SetMSize(static_cast<uint16_t>(m));

        __ubuf__ uint8_t *ubBase =
            reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ int16_t *contributions =
            reinterpret_cast<__ubuf__ int16_t *>(ubBase);
        __ubuf__ int16_t *accum =
            reinterpret_cast<__ubuf__ int16_t *>(ubBase + 16U * 1024U);
        FixpipeL0C2UBImpl(contributions, co1, fixpipeParams);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));

        const uint32_t tileElements = panelM * kPanelN;
        uint32_t localGroup = 0U;
        if (groupStart == 0U) {
            RawCopyUbS16(accum, contributions, tileElements);
            localGroup = 1U;
        }
        for (; localGroup < groupBatch; ++localGroup) {
            RawSaturatingAddUbS16(
                accum,
                contributions + localGroup * tileElements,
                tileElements);
        }
        set_flag(PIPE_V, PIPE_S, static_cast<event_t>(2));
        wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(2));
    }

    static __aicore__ inline void RawFixGroupBatchFp16ToUb(
        __cc__ int32_t *co1, __cbuf__ uint64_t *deqL1,
        uint32_t m, uint32_t panelM, uint32_t groupStart,
        uint32_t groupBatch)
    {
        __fbuf__ void *deqFb = reinterpret_cast<__fbuf__ void *>(0);
        copy_cbuf_to_fbuf(
            deqFb, deqL1, 1,
            static_cast<uint16_t>(groupBatch * 16U), 0, 0);
        pipe_barrier(PIPE_FIX);
        SetFixPipeConfig(0);

        const uint32_t batchN = groupBatch * kPanelN;
        FixpipeParams<int32_t> fixpipeParams(
            static_cast<uint16_t>(batchN),
            static_cast<uint16_t>(m),
            static_cast<uint16_t>(panelM),
            panelM * kElementsPerBlock);
        fixpipeParams.SetQuantCfg(
            kQuantPreScaleVector | kScalePerGroup);
        fixpipeParams.quantParams = {QuantMode_t::VDEQF16, 0};
        fixpipeParams.SetEltwiseOp(eltwise_op_t::No_Eltwise);
        fixpipeParams.SetEltwiseAntiqEnable(false);
        fixpipeParams.SetNSize(static_cast<uint16_t>(batchN));
        fixpipeParams.SetMSize(static_cast<uint16_t>(m));

        __ubuf__ uint8_t *ubBase =
            reinterpret_cast<__ubuf__ uint8_t *>(0);
        __ubuf__ half *contributions =
            reinterpret_cast<__ubuf__ half *>(ubBase);
        __ubuf__ half *accum = reinterpret_cast<__ubuf__ half *>(
            ubBase + 16U * 1024U);
        FixpipeL0C2UBImpl(contributions, co1, fixpipeParams);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));

        const uint32_t tileElements = panelM * kPanelN;
        uint32_t localGroup = 0U;
        if (groupStart == 0U) {
            RawCopyUbFp16(accum, contributions, tileElements);
            localGroup = 1U;
        }
        for (; localGroup < groupBatch; ++localGroup) {
            RawAddUbFp16(
                accum,
                contributions + localGroup * tileElements,
                tileElements);
        }
        set_flag(PIPE_V, PIPE_S, static_cast<event_t>(2));
        wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(2));
    }

    static __aicore__ inline void RawManualPerGroup(
        __gm__ int8_t *x, __gm__ uint8_t *weight,
        __gm__ int16_t *bias, __gm__ uint64_t *deq,
        __gm__ half *y, uint32_t m, uint32_t k, uint32_t n,
        uint32_t groupSize)
    {
        if (m == 1U && n == 3072U && k == 2048U) {
            RawManualPerGroupImpl<true, 2048U>(
                x, weight, bias, deq, y, m, k, n, groupSize);
            return;
        }
        if (m == 1U && n == 3072U && k == 3072U) {
            RawManualPerGroupImpl<true, 3072U>(
                x, weight, bias, deq, y, m, k, n, groupSize);
            return;
        }
        RawManualPerGroupImpl<false, 0U>(
            x, weight, bias, deq, y, m, k, n, groupSize);
    }

    template <bool kPrefetchSecondPanelWeight, uint32_t kStaticK,
              bool kAsyncStore = false,
              bool kApplyActivationScale = false>
    static __aicore__ inline void RawManualPerGroupImpl(
        __gm__ int8_t *x, __gm__ uint8_t *weight,
        __gm__ int16_t *bias, __gm__ uint64_t *deq,
        __gm__ half *y, uint32_t m, uint32_t k, uint32_t n,
        uint32_t groupSize, __gm__ half *activationScale = nullptr)
    {
        const uint32_t activeK =
            kPrefetchSecondPanelWeight ? kStaticK : k;
        ASSERT(groupSize >= kGroupK && groupSize <= 512U &&
               groupSize % kGroupK == 0 &&
               activeK % groupSize == 0 &&
               n % kPanelN == 0 && m <= kMaximumPanelM);
        ASSERT(!kPrefetchSecondPanelWeight ||
               (m == 1U && n == 3072U && k == kStaticK));

        __cbuf__ uint8_t *l1Base = reinterpret_cast<__cbuf__ uint8_t *>(0);
        __cbuf__ uint8_t *a1Base = l1Base + kRawL1AOffset;
        __cbuf__ uint8_t *b1Base = l1Base + kRawL1BOffset;
        __cbuf__ uint64_t *deqL1 = reinterpret_cast<__cbuf__ uint64_t *>(
            l1Base + kRawL1DeqOffset);
        __cbuf__ half *partial = reinterpret_cast<__cbuf__ half *>(
            l1Base + kRawL1PartialOffset);
        __ca__ uint8_t *a2Base = reinterpret_cast<__ca__ uint8_t *>(0);
        __cb__ uint8_t *b2Base = reinterpret_cast<__cb__ uint8_t *>(0);
        __cc__ int32_t *co1Base = reinterpret_cast<__cc__ int32_t *>(0);

        const uint32_t groups = activeK / groupSize;
        const uint32_t nPanels = n / kPanelN;
        const uint32_t panelDeqElements = groups * kPanelN;
        const uint32_t panelDeqBytes =
            panelDeqElements * sizeof(uint64_t);
        constexpr bool prefetchSecondPanelWeight =
            kPrefetchSecondPanelWeight;
        if (prefetchSecondPanelWeight) {
            b1Base = l1Base + kRawTripleWeightL1BOffset;
        }
        const uint32_t panelM = (m + 15U) & ~15U;
        half outputScale = static_cast<half>(1.0f);
        __ubuf__ half *rowScaleCarrier = nullptr;
        if constexpr (kApplyActivationScale) {
            ASSERT(m >= 1U && m <= 16U &&
                   activationScale != nullptr);
            __ubuf__ half *scaleUb = reinterpret_cast<__ubuf__ half *>(
                reinterpret_cast<__ubuf__ uint8_t *>(0) +
                kRawUbAsyncBiasOffset);
            const uint32_t scaleBytes =
                m * kScaleCarrierWidth * sizeof(half);
            copy_gm_to_ubuf_align_v2(
                reinterpret_cast<__ubuf__ uint16_t *>(scaleUb),
                reinterpret_cast<__gm__ uint16_t *>(activationScale),
                0, 1, scaleBytes, 0, 0, false,
                scaleBytes, scaleBytes);
            set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(2));
            wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(2));
            if (m == 1U) {
                outputScale = scaleUb[0];
            } else {
                rowScaleCarrier = scaleUb;
            }
        }
        // DAV-L311's S8xS4 MMAD requires a complete 16-row M fractal.  A
        // native madM=1 probe produced incorrect board output, so M=1 keeps
        // the padded instruction extent while stores retain the valid row.
        const uint16_t madM = (m == 1U) ? 16U
                                         : static_cast<uint16_t>(m);
        const uint8_t mFractals = static_cast<uint8_t>(panelM / 16U);
        const uint64_t mte2NzPara =
            (static_cast<uint64_t>(panelM) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1ULL;
        const uint32_t aTileBytes = panelM * groupSize;
        const uint32_t packedWeightTileBytes =
            groupSize * kPanelN / 2U;
        // X is identical for every N panel.  Place its complete NZ image in
        // the otherwise-unused L1 tail after the S16 partial whenever it
        // fits.  The normal 32-KiB A staging region remains the fallback for
        // larger X, while weight/deq ping-pong addresses stay unchanged.
        const uint32_t fullABytes = panelM * activeK;
        const uint32_t cTileElements = panelM * kPanelN;
        const uint32_t cTileBytes = cTileElements * sizeof(int32_t);
        const uint32_t partialBytes =
            panelM * kPanelN * sizeof(int16_t);
        const uint32_t fixedFullAOffset =
            kRawL1PartialOffset + partialBytes;
        ASSERT(fixedFullAOffset <= kRawL1Bytes);
        bool cacheFullA =
            activeK <= 3072U &&
            fullABytes <= kRawL1Bytes - fixedFullAOffset;
        uint32_t weightBankBytes = kRawL1BBufferBytes;
        uint32_t deqBufferBytes = kRawL1DeqBufferBytes;
        uint32_t partialOffset = kRawL1PartialOffset;
        constexpr bool allowScaledM16WideBatch =
            kApplyActivationScale &&
            kRawScaledM16WideBatchExperiment;
        const bool useScaledM16WideBatch =
            allowScaledM16WideBatch && m <= 16U;
        if (useScaledM16WideBatch) {
            constexpr uint32_t l1Alignment = 32U * 1024U;
            constexpr uint32_t wideWeightBankBytes = 32U * 1024U;
            const uint32_t fullARegionBytes =
                (fullABytes + l1Alignment - 1U) &
                ~(l1Alignment - 1U);
            const uint32_t weightOffset = fullARegionBytes;
            const uint32_t deqOffset =
                weightOffset + 2U * wideWeightBankBytes;
            deqBufferBytes =
                (panelDeqBytes + 31U) & ~31U;
            partialOffset =
                deqOffset + 2U * deqBufferBytes;
            ASSERT(partialOffset + partialBytes <= kRawL1Bytes);
            a1Base = l1Base;
            b1Base = l1Base + weightOffset;
            deqL1 = reinterpret_cast<__cbuf__ uint64_t *>(
                l1Base + deqOffset);
            partial = reinterpret_cast<__cbuf__ half *>(
                l1Base + partialOffset);
            weightBankBytes = wideWeightBankBytes;
            cacheFullA = true;
        } else if (cacheFullA) {
            a1Base = l1Base + fixedFullAOffset;
        }

        // Weight/deq are panel-major and group-contiguous.  Batch adjacent K
        // groups so their GM reads stay linear while independent L0 slots let
        // one dependency chain cover several MMADs.  FIXPIPE visits the slots
        // in the original group order, preserving every S16 round/saturate/add.
        uint32_t groupBatchCapacity =
            4U;
        const uint32_t aSlotCapacity =
            (kRawL1BOffset - kRawL1AOffset) / aTileBytes;
        const uint32_t cSlotCapacity = (64U * 1024U) / cTileBytes;
        if (groupBatchCapacity > aSlotCapacity) {
            groupBatchCapacity = aSlotCapacity;
        }
        if (groupBatchCapacity > cSlotCapacity) {
            groupBatchCapacity = cSlotCapacity;
        }
        const uint32_t weightSlotCapacity =
            weightBankBytes / packedWeightTileBytes;
        if (groupBatchCapacity > weightSlotCapacity) {
            groupBatchCapacity = weightSlotCapacity;
        }
        ASSERT(groupBatchCapacity > 0U);
        ASSERT(groupBatchCapacity * packedWeightTileBytes <=
               weightBankBytes);
        ASSERT(!prefetchSecondPanelWeight ||
               kRawTripleWeightL1BOffset +
                       3U * kRawL1BBufferBytes <=
                   kRawL1Bytes);

        // Weight batches alternate between two 32-KiB L1 banks.  Events 6/7
        // match the locked Kirin Matmul implementation's MTE1->MTE2 L1
        // ping-pong protocol: MTE2 may refill a bank only after MTE1 has
        // consumed it.  A, deq and partial retain their original serial
        // lifetime, so FIXPIPE group order and exact S16 accumulation do not
        // change.
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(6));
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(7));
        if (prefetchSecondPanelWeight) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(5));
        }
        if constexpr (kAsyncStore) {
            ASSERT(m == 1U && activeK == 2048U && n == 8192U);
            set_flag(PIPE_V, PIPE_MTE1, static_cast<event_t>(0));
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(4));
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
        }

        if (cacheFullA) {
            set_mte2_nz_para(mte2NzPara);
            copy_gm_to_cbuf_multi_nd2nz(
                reinterpret_cast<__cbuf__ int8_t *>(a1Base), x, 0,
                static_cast<uint64_t>(activeK), static_cast<uint16_t>(m),
                static_cast<uint16_t>(activeK), 0, false, false);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        }

        ASSERT(panelDeqBytes <= deqBufferBytes);
        if (!useScaledM16WideBatch) {
            ASSERT(kRawL1DeqOffset +
                       2U * kRawL1DeqBufferBytes <=
                   kRawL1PartialOffset);
        }
        uint32_t deqBank = 0U;
        uint32_t panelFirstWeightBank = 0U;
        uint32_t panelSecondWeightBank = 0U;
        bool panelSecondWeightReady = false;
        for (uint32_t nPanel = 0; nPanel < nPanels; ++nPanel) {
            uint32_t weightBank = panelFirstWeightBank;
            const uint32_t weightReleaseEventBase =
                prefetchSecondPanelWeight ? 5U : 6U;
            __cbuf__ uint64_t *currentDeq =
                deqL1 + deqBank *
                    (deqBufferBytes / sizeof(uint64_t));
            const uint32_t firstGroupBatch =
                groups < groupBatchCapacity ? groups : groupBatchCapacity;
            const uint32_t firstWeightBytes =
                firstGroupBatch * packedWeightTileBytes;
            const uint32_t firstWeightOffset =
                nPanel * groups * packedWeightTileBytes;
            if (nPanel == 0U) {
                wait_flag(
                    PIPE_MTE1, PIPE_MTE2,
                    static_cast<event_t>(
                        weightReleaseEventBase + weightBank));
                copy_gm_to_cbuf_align_v2(
                    b1Base + weightBank * weightBankBytes,
                    weight + firstWeightOffset, SID_OUT_L1_FILTER,
                    1, firstWeightBytes, 0, 0, false,
                    firstWeightBytes, firstWeightBytes);
                copy_gm_to_cbuf_align_v2(
                    reinterpret_cast<__cbuf__ uint32_t *>(currentDeq),
                    reinterpret_cast<__gm__ uint32_t *>(deq),
                    SID_OUT_L1_SCALE, 1, panelDeqBytes, 0, 0, false,
                    panelDeqBytes, panelDeqBytes);
                set_flag(PIPE_MTE2, PIPE_MTE1,
                         static_cast<event_t>(0));
                wait_flag(PIPE_MTE2, PIPE_MTE1,
                          static_cast<event_t>(0));
                set_flag(PIPE_MTE2, PIPE_FIX,
                         static_cast<event_t>(1));
                wait_flag(PIPE_MTE2, PIPE_FIX,
                          static_cast<event_t>(1));
            } else {
                // The preceding panel issued both first-weight and deq bank
                // copies while its last cube/FIX batch was still active.
                wait_flag(PIPE_MTE2, PIPE_MTE1,
                          static_cast<event_t>(5));
                wait_flag(PIPE_MTE2, PIPE_FIX,
                          static_cast<event_t>(4));
            }

            for (uint32_t groupStart = 0; groupStart < groups;
                 groupStart += groupBatchCapacity) {
                if (groupStart != 0U) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1,
                              static_cast<event_t>(2));
                }
                const uint32_t remaining = groups - groupStart;
                const uint32_t groupBatch =
                    remaining < groupBatchCapacity ? remaining
                                                   : groupBatchCapacity;
                if (!cacheFullA) {
                    set_mte2_nz_para(mte2NzPara);
                    for (uint32_t batchGroup = 0;
                         batchGroup < groupBatch; ++batchGroup) {
                        const uint32_t group = groupStart + batchGroup;
                        __cbuf__ int8_t *a1Slot =
                            reinterpret_cast<__cbuf__ int8_t *>(
                                a1Base + batchGroup * aTileBytes);
                        copy_gm_to_cbuf_multi_nd2nz(
                            a1Slot, x + group * groupSize, 0,
                            static_cast<uint64_t>(activeK),
                            static_cast<uint16_t>(m), groupSize, 0,
                            false, false);
                    }
                    set_flag(PIPE_MTE2, PIPE_MTE1,
                             static_cast<event_t>(3));
                    wait_flag(PIPE_MTE2, PIPE_MTE1,
                              static_cast<event_t>(3));
                }

                // With the complete deq panel resident, the only MTE2 work
                // between group batches is the next contiguous weight bank.
                // This preserves the v18 32-KiB overlap without allowing a
                // deq dependency to sit behind the prefetched weight.
                const uint32_t nextGroupStart = groupStart + groupBatch;
                if (nextGroupStart < groups) {
                    const uint32_t nextRemaining = groups - nextGroupStart;
                    const uint32_t nextGroupBatch =
                        nextRemaining < groupBatchCapacity
                            ? nextRemaining
                            : groupBatchCapacity;
                    const uint32_t nextWeightBank = RawNextWeightBank(
                        weightBank, prefetchSecondPanelWeight);
                    const event_t nextWeightEvent = static_cast<event_t>(
                        weightReleaseEventBase + nextWeightBank);
                    const uint32_t nextWeightBytes =
                        nextGroupBatch * packedWeightTileBytes;
                    const uint32_t nextWeightOffset =
                        (nPanel * groups + nextGroupStart) *
                        packedWeightTileBytes;
                    const bool usePrefetchedSecondWeight =
                        prefetchSecondPanelWeight && groupStart == 0U &&
                        panelSecondWeightReady;
                    if (usePrefetchedSecondWeight) {
                        ASSERT(nextWeightBank == panelSecondWeightBank);
                        panelSecondWeightReady = false;
                    } else {
                        wait_flag(PIPE_MTE1, PIPE_MTE2,
                                  nextWeightEvent);
                        copy_gm_to_cbuf_align_v2(
                            b1Base +
                                nextWeightBank * weightBankBytes,
                            weight + nextWeightOffset,
                            SID_OUT_L1_FILTER, 1, nextWeightBytes,
                            0, 0, false, nextWeightBytes,
                            nextWeightBytes);
                        set_flag(PIPE_MTE2, PIPE_MTE1,
                                 static_cast<event_t>(2));
                    }
                }

                if (groupStart + groupBatch >= groups) {
                    __ubuf__ uint8_t *ubBase =
                        reinterpret_cast<__ubuf__ uint8_t *>(0);
                    const uint32_t storeBank = nPanel & 1U;
                    if constexpr (kAsyncStore) {
                        if (storeBank == 0U) {
                            __ubuf__ int16_t *biasUb =
                                reinterpret_cast<__ubuf__ int16_t *>(
                                    ubBase + kRawUbAsyncBiasOffset);
                            wait_flag(
                                PIPE_V, PIPE_MTE2,
                                static_cast<event_t>(3));
                            copy_gm_to_ubuf_align_v2(
                                biasUb, bias + nPanel * kPanelN,
                                0, 1, kPanelN * sizeof(int16_t),
                                0, 0, false,
                                kPanelN * sizeof(int16_t),
                                kPanelN * sizeof(int16_t));
                            set_flag(
                                PIPE_MTE2, PIPE_V,
                                static_cast<event_t>(3));
                        } else {
                            __ubuf__ int16_t *biasUb =
                                reinterpret_cast<__ubuf__ int16_t *>(
                                    ubBase + kRawUbAsyncBiasOffset +
                                    kRawUbAsyncBiasBankBytes);
                            wait_flag(
                                PIPE_V, PIPE_MTE2,
                                static_cast<event_t>(4));
                            copy_gm_to_ubuf_align_v2(
                                biasUb, bias + nPanel * kPanelN,
                                0, 1, kPanelN * sizeof(int16_t),
                                0, 0, false,
                                kPanelN * sizeof(int16_t),
                                kPanelN * sizeof(int16_t));
                            set_flag(
                                PIPE_MTE2, PIPE_V,
                                static_cast<event_t>(4));
                        }
                    } else {
                        __ubuf__ int16_t *biasUb =
                            reinterpret_cast<__ubuf__ int16_t *>(
                                ubBase + kRawUbBiasOffset);
                        copy_gm_to_ubuf_align_v2(
                            biasUb, bias + nPanel * kPanelN, 0, 1,
                            kPanelN * sizeof(int16_t), 0, 0, false,
                            kPanelN * sizeof(int16_t),
                            kPanelN * sizeof(int16_t));
                        set_flag(
                            PIPE_MTE2, PIPE_V,
                            static_cast<event_t>(3));
                    }
                }

                // The current deq bank remains live through this panel's
                // final FIX.  Its disjoint peer can receive the next panel
                // during that final compute/store tail, removing deq from
                // the next panel's critical path.
                if (groupStart + groupBatch >= groups &&
                    nPanel + 1U < nPanels) {
                    const uint32_t nextPanelWeightBank =
                        RawNextWeightBank(
                            weightBank, prefetchSecondPanelWeight);
                    const event_t nextPanelWeightEvent =
                        static_cast<event_t>(
                            weightReleaseEventBase +
                            nextPanelWeightBank);
                    const uint32_t nextPanelWeightOffset =
                        (nPanel + 1U) * groups *
                        packedWeightTileBytes;
                    wait_flag(PIPE_MTE1, PIPE_MTE2,
                              nextPanelWeightEvent);
                    copy_gm_to_cbuf_align_v2(
                        b1Base + nextPanelWeightBank *
                            weightBankBytes,
                        weight + nextPanelWeightOffset,
                        SID_OUT_L1_FILTER, 1, firstWeightBytes,
                        0, 0, false, firstWeightBytes,
                        firstWeightBytes);
                    set_flag(PIPE_MTE2, PIPE_MTE1,
                             static_cast<event_t>(5));
                    panelFirstWeightBank = nextPanelWeightBank;

                    const uint32_t nextDeqBank = deqBank ^ 1U;
                    __cbuf__ uint64_t *nextDeq =
                        deqL1 + nextDeqBank *
                            (deqBufferBytes / sizeof(uint64_t));
                    copy_gm_to_cbuf_align_v2(
                        reinterpret_cast<__cbuf__ uint32_t *>(nextDeq),
                        reinterpret_cast<__gm__ uint32_t *>(
                            deq + (nPanel + 1U) * panelDeqElements),
                        SID_OUT_L1_SCALE, 1, panelDeqBytes, 0, 0, false,
                        panelDeqBytes, panelDeqBytes);
                    set_flag(PIPE_MTE2, PIPE_FIX,
                             static_cast<event_t>(4));
                    if (prefetchSecondPanelWeight) {
                        const uint32_t nextPanelSecondWeightBank =
                            RawNextWeightBank(
                                nextPanelWeightBank, true);
                        const event_t nextPanelSecondWeightEvent =
                            static_cast<event_t>(
                                weightReleaseEventBase +
                                nextPanelSecondWeightBank);
                        const uint32_t nextPanelSecondWeightOffset =
                            nextPanelWeightOffset + firstGroupBatch *
                                packedWeightTileBytes;
                        ASSERT(!panelSecondWeightReady);
                        wait_flag(PIPE_MTE1, PIPE_MTE2,
                                  nextPanelSecondWeightEvent);
                        copy_gm_to_cbuf_align_v2(
                            b1Base + nextPanelSecondWeightBank *
                                weightBankBytes,
                            weight + nextPanelSecondWeightOffset,
                            SID_OUT_L1_FILTER, 1, firstWeightBytes,
                            0, 0, false, firstWeightBytes,
                            firstWeightBytes);
                        set_flag(PIPE_MTE2, PIPE_MTE1,
                                 static_cast<event_t>(2));
                        panelSecondWeightBank =
                            nextPanelSecondWeightBank;
                        panelSecondWeightReady = true;
                    }
                }

                for (uint32_t batchGroup = 0; batchGroup < groupBatch;
                     ++batchGroup) {
                    const uint32_t group = groupStart + batchGroup;
                    const uint32_t aSlot =
                        cacheFullA ? group : batchGroup;
                    __cbuf__ int8_t *a1Slot =
                        reinterpret_cast<__cbuf__ int8_t *>(
                            a1Base + aSlot * aTileBytes);
                    __ca__ int8_t *a2Slot =
                        reinterpret_cast<__ca__ int8_t *>(
                            a2Base + batchGroup * aTileBytes);
                    __cbuf__ uint8_t *b1Slot =
                        b1Base + weightBank * weightBankBytes +
                        batchGroup * packedWeightTileBytes;
                    __cb__ void *b2Slot = reinterpret_cast<__cb__ void *>(
                        b2Base + batchGroup * packedWeightTileBytes);
                    load_cbuf_to_ca(
                        a2Slot, a1Slot, 0, 0, mFractals,
                        static_cast<uint8_t>(groupSize / 32U),
                        static_cast<int16_t>(mFractals), mFractals, false);
                    load_cbuf_to_cb_s4(
                        b2Slot, b1Slot, 0, 0,
                        static_cast<uint8_t>(groupSize * kPanelN /
                                             (64U * 16U)),
                        1, 0, 0, false);
                }
                set_flag(
                    PIPE_MTE1, PIPE_MTE2,
                    static_cast<event_t>(
                        weightReleaseEventBase + weightBank));
                set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
                wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

                for (uint32_t batchGroup = 0; batchGroup < groupBatch;
                     ++batchGroup) {
                    __ca__ int8_t *a2Slot =
                        reinterpret_cast<__ca__ int8_t *>(
                            a2Base + batchGroup * aTileBytes);
                    __cb__ void *b2Slot = reinterpret_cast<__cb__ void *>(
                        b2Base + batchGroup * packedWeightTileBytes);
                    __cc__ int32_t *co1Slot =
                        co1Base + batchGroup * cTileElements;
                    mad_s8s4(co1Slot, a2Slot, b2Slot, 0, madM,
                             static_cast<uint16_t>(groupSize),
                             kPanelN, 0,
                             false, false, true);
                    if ((madM / 16U) * (kPanelN / 16U) < 10U) {
                        pipe_barrier(PIPE_M);
                    }
                }
                set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
                wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));

                if constexpr (
                    kApplyActivationScale &&
                    kRawScaledWideFixUbExperiment) {
                    for (uint32_t fixStart = 0U;
                         fixStart < groupBatch; fixStart += 2U) {
                        const uint32_t fixRemaining =
                            groupBatch - fixStart;
                        const uint32_t fixBatch =
                            fixRemaining < 2U ? fixRemaining : 2U;
                        RawFixGroupBatchFp16ToUb(
                            co1Base + fixStart * cTileElements,
                            currentDeq +
                                (groupStart + fixStart) * kPanelN,
                            m, panelM, groupStart + fixStart,
                            fixBatch);
                    }
                } else if constexpr (kRawWideFixUbExperiment) {
                    if (m <= 16U) {
                        RawFixGroupBatchToUb(
                            co1Base, currentDeq, m, panelM,
                            groupStart, groupBatch);
                    } else {
                        for (uint32_t batchGroup = 0;
                             batchGroup < groupBatch; ++batchGroup) {
                            const uint32_t group =
                                groupStart + batchGroup;
                            __cc__ int32_t *co1Slot =
                                co1Base + batchGroup * cTileElements;
                            __cbuf__ uint64_t *deqSlot =
                                currentDeq + group * kPanelN;
                            RawFixGroupFp16(partial, co1Slot, deqSlot,
                                            m, panelM, group,
                                            partialOffset);
                        }
                    }
                } else {
                    for (uint32_t batchGroup = 0;
                         batchGroup < groupBatch; ++batchGroup) {
                        const uint32_t group =
                            groupStart + batchGroup;
                        __cc__ int32_t *co1Slot =
                            co1Base + batchGroup * cTileElements;
                        __cbuf__ uint64_t *deqSlot =
                            currentDeq + group * kPanelN;
                        RawFixGroupFp16(partial, co1Slot, deqSlot,
                                        m, panelM, group,
                                        partialOffset);
                    }
                }
                set_flag(PIPE_FIX, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_FIX, PIPE_MTE1, static_cast<event_t>(0));
                weightBank = RawNextWeightBank(
                    weightBank, prefetchSecondPanelWeight);
            }

            if constexpr (
                kApplyActivationScale &&
                kRawScaledWideFixUbExperiment) {
                RawStoreAccumUbTileFp16(
                    y, m, panelM, nPanel * kPanelN, n,
                    outputScale, rowScaleCarrier);
            } else if constexpr (kAsyncStore) {
                RawStoreTileFp16(
                    partial, bias, y, m, panelM,
                    nPanel * kPanelN, n, true, outputScale,
                    rowScaleCarrier);
            } else if constexpr (kRawWideFixUbExperiment) {
                // The S16 wide-FIX experiment is intentionally not carried
                // into the Qwen FP16-result ABI.
                RawStoreTileFp16(
                    partial, bias, y, m, panelM,
                    nPanel * kPanelN, n, true, outputScale,
                    rowScaleCarrier);
            } else {
                RawStoreTileFp16(partial, bias, y, m, panelM,
                                 nPanel * kPanelN, n, true,
                                 outputScale, rowScaleCarrier);
            }
            deqBank ^= 1U;
        }
        if constexpr (kAsyncStore) {
            // Consume every seeded/final token exactly once before exit.
            wait_flag(PIPE_V, PIPE_MTE1, static_cast<event_t>(0));
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(4));
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
        }
        pipe_barrier(PIPE_ALL);
    }

    static __aicore__ inline void RawPanelSlabPerGroup(
        __gm__ int8_t *x, __gm__ uint8_t *weight,
        __gm__ int16_t *bias, __gm__ uint64_t *deq,
        __gm__ int16_t *y, uint32_t m, uint32_t k, uint32_t n,
        uint32_t groupSize)
    {
        ASSERT(groupSize == kGroupK && k % groupSize == 0 &&
               n % kPanelN == 0 && m <= 16U);

        __cbuf__ uint8_t *l1Base = reinterpret_cast<__cbuf__ uint8_t *>(0);
        constexpr uint32_t panelSlabCapacity = 4U;
        constexpr uint32_t groupBlockCapacity = 12U;
        constexpr uint32_t slabWeightOffset = 0U;
        constexpr uint32_t slabDeqOffset = 384U * 1024U;
        constexpr uint32_t slabAOffset = 432U * 1024U;
        constexpr uint32_t slabPartialOffset = 448U * 1024U;
        constexpr uint32_t deqTileBytes =
            kPanelN * sizeof(uint64_t);

        __cbuf__ uint8_t *weightSlab = l1Base + slabWeightOffset;
        __cbuf__ uint64_t *deqSlab =
            reinterpret_cast<__cbuf__ uint64_t *>(
                l1Base + slabDeqOffset);
        __cbuf__ int8_t *a1 = reinterpret_cast<__cbuf__ int8_t *>(
            l1Base + slabAOffset);
        __ca__ int8_t *a2 = reinterpret_cast<__ca__ int8_t *>(0);
        __cb__ uint8_t *b2Base = reinterpret_cast<__cb__ uint8_t *>(0);
        __cc__ int32_t *co1Base = reinterpret_cast<__cc__ int32_t *>(0);

        const uint32_t groups = k / groupSize;
        const uint32_t nPanels = n / kPanelN;
        const uint32_t panelM = (m + 15U) & ~15U;
        const uint16_t madM = (m == 1U) ? 16U
                                        : static_cast<uint16_t>(m);
        const uint8_t mFractals = static_cast<uint8_t>(panelM / 16U);
        const uint64_t mte2NzPara =
            (static_cast<uint64_t>(panelM) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1ULL;
        const uint32_t partialTileBytes =
            panelM * kPanelN * sizeof(int16_t);
        const uint32_t cTileElements = panelM * kPanelN;
        ASSERT(slabWeightOffset +
                   panelSlabCapacity * groupBlockCapacity *
                       kPackedWeightTileBytes <= slabDeqOffset &&
               slabDeqOffset +
                   panelSlabCapacity * groupBlockCapacity *
                       deqTileBytes <= slabAOffset &&
               slabAOffset + panelM * kGroupK <= slabPartialOffset &&
               slabPartialOffset +
                   panelSlabCapacity * partialTileBytes <=
                       kRawL1Bytes);

        for (uint32_t panelStart = 0; panelStart < nPanels;
             panelStart += panelSlabCapacity) {
            const uint32_t remainingPanels = nPanels - panelStart;
            const uint32_t panelSlab =
                remainingPanels < panelSlabCapacity
                    ? remainingPanels
                    : panelSlabCapacity;

            for (uint32_t groupBlockStart = 0;
                 groupBlockStart < groups;
                 groupBlockStart += groupBlockCapacity) {
                const uint32_t remainingGroups = groups - groupBlockStart;
                const uint32_t groupBlock =
                    remainingGroups < groupBlockCapacity
                        ? remainingGroups
                        : groupBlockCapacity;
                const uint32_t weightBlockBytes =
                    groupBlock * kPackedWeightTileBytes;
                const uint32_t firstWeightOffset =
                    (panelStart * groups + groupBlockStart) *
                    kPackedWeightTileBytes;
                copy_gm_to_cbuf_align_v2(
                    weightSlab, weight + firstWeightOffset,
                    SID_OUT_L1_FILTER, panelSlab, weightBlockBytes,
                    0, 0, false,
                    groups * kPackedWeightTileBytes,
                    weightBlockBytes);

                const uint32_t deqBlockBytes =
                    groupBlock * deqTileBytes;
                const uint32_t firstDeqOffset =
                    (panelStart * groups + groupBlockStart) * kPanelN;
                copy_gm_to_cbuf_align_v2(
                    reinterpret_cast<__cbuf__ uint32_t *>(deqSlab),
                    reinterpret_cast<__gm__ uint32_t *>(
                        deq + firstDeqOffset),
                    SID_OUT_L1_SCALE, panelSlab, deqBlockBytes,
                    0, 0, false, groups * deqTileBytes,
                    deqBlockBytes);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                set_flag(PIPE_MTE2, PIPE_FIX, static_cast<event_t>(1));
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_MTE2, PIPE_FIX, static_cast<event_t>(1));

                for (uint32_t localGroup = 0;
                     localGroup < groupBlock; ++localGroup) {
                    const uint32_t group =
                        groupBlockStart + localGroup;
                    set_mte2_nz_para(mte2NzPara);
                    copy_gm_to_cbuf_multi_nd2nz(
                        a1, x + group * kGroupK, 0,
                        static_cast<uint64_t>(k),
                        static_cast<uint16_t>(m), kGroupK, 0,
                        false, false);
                    set_flag(
                        PIPE_MTE2, PIPE_MTE1,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_MTE2, PIPE_MTE1,
                        static_cast<event_t>(0));
                    load_cbuf_to_ca(
                        a2, a1, 0, 0, mFractals,
                        static_cast<uint8_t>(kGroupK / 32U),
                        static_cast<int16_t>(mFractals),
                        mFractals, false);

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        const uint32_t slabTile =
                            localPanel * groupBlock + localGroup;
                        load_cbuf_to_cb_s4(
                            reinterpret_cast<__cb__ void *>(
                                b2Base + localPanel *
                                             kPackedWeightTileBytes),
                            weightSlab + slabTile *
                                             kPackedWeightTileBytes,
                            0, 0,
                            static_cast<uint8_t>(
                                kGroupK * kPanelN / (64U * 16U)),
                            1, 0, 0, false);
                    }
                    set_flag(
                        PIPE_MTE1, PIPE_M,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_MTE1, PIPE_M,
                        static_cast<event_t>(0));

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        mad_s8s4(
                            co1Base + localPanel * cTileElements,
                            a2,
                            reinterpret_cast<__cb__ void *>(
                                b2Base + localPanel *
                                             kPackedWeightTileBytes),
                            0, madM, kGroupK, kPanelN, 0,
                            false, false, true);
                        if ((madM / 16U) *
                                (kPanelN / 16U) < 10U) {
                            pipe_barrier(PIPE_M);
                        }
                    }
                    set_flag(
                        PIPE_M, PIPE_FIX,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_M, PIPE_FIX,
                        static_cast<event_t>(0));

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        const uint32_t partialOffset =
                            slabPartialOffset +
                            localPanel * partialTileBytes;
                        const uint32_t slabTile =
                            localPanel * groupBlock + localGroup;
                        RawFixGroup(
                            reinterpret_cast<__cbuf__ int16_t *>(
                                l1Base + partialOffset),
                            co1Base + localPanel * cTileElements,
                            deqSlab + slabTile * kPanelN,
                            m, panelM, group, partialOffset);
                    }
                    set_flag(
                        PIPE_FIX, PIPE_MTE1,
                        static_cast<event_t>(0));
                    set_flag(
                        PIPE_FIX, PIPE_MTE2,
                        static_cast<event_t>(1));
                    wait_flag(
                        PIPE_FIX, PIPE_MTE1,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_FIX, PIPE_MTE2,
                        static_cast<event_t>(1));
                }
            }

            for (uint32_t localPanel = 0;
                 localPanel < panelSlab; ++localPanel) {
                __cbuf__ int16_t *panelPartial =
                    reinterpret_cast<__cbuf__ int16_t *>(
                        l1Base + slabPartialOffset +
                        localPanel * partialTileBytes);
                RawStoreTile(
                    panelPartial, bias, y, m, panelM,
                    (panelStart + localPanel) * kPanelN, n);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    static __aicore__ inline void RawPanelSlabPerGroupScaled(
        __gm__ int8_t *x, __gm__ uint8_t *weight,
        __gm__ int16_t *bias, __gm__ uint64_t *deq,
        __gm__ half *activationScale, __gm__ half *y,
        uint32_t m, uint32_t k, uint32_t n, uint32_t groupSize)
    {
        ASSERT(groupSize == kGroupK && k % groupSize == 0 &&
               n % kPanelN == 0 && m >= 1U && m <= 16U &&
               activationScale != nullptr);

        __cbuf__ uint8_t *l1Base = reinterpret_cast<__cbuf__ uint8_t *>(0);
        constexpr uint32_t panelSlabCapacity = 4U;
        constexpr uint32_t groupBlockCapacity = 12U;
        constexpr uint32_t slabWeightOffset = 0U;
        constexpr uint32_t slabDeqOffset = 384U * 1024U;
        constexpr uint32_t slabAOffset = 432U * 1024U;
        constexpr uint32_t slabPartialOffset = 448U * 1024U;
        constexpr uint32_t deqTileBytes =
            kPanelN * sizeof(uint64_t);

        __cbuf__ uint8_t *weightSlab = l1Base + slabWeightOffset;
        __cbuf__ uint64_t *deqSlab =
            reinterpret_cast<__cbuf__ uint64_t *>(
                l1Base + slabDeqOffset);
        __cbuf__ int8_t *a1 = reinterpret_cast<__cbuf__ int8_t *>(
            l1Base + slabAOffset);
        __ca__ int8_t *a2 = reinterpret_cast<__ca__ int8_t *>(0);
        __cb__ uint8_t *b2Base = reinterpret_cast<__cb__ uint8_t *>(0);
        __cc__ int32_t *co1Base = reinterpret_cast<__cc__ int32_t *>(0);

        const uint32_t groups = k / groupSize;
        const uint32_t nPanels = n / kPanelN;
        const uint32_t panelM = (m + 15U) & ~15U;
        const uint16_t madM = (m == 1U) ? 16U
                                        : static_cast<uint16_t>(m);
        const uint8_t mFractals = static_cast<uint8_t>(panelM / 16U);
        const uint64_t mte2NzPara =
            (static_cast<uint64_t>(panelM) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1ULL;
        const uint32_t partialTileBytes =
            panelM * kPanelN * sizeof(half);
        const uint32_t cTileElements = panelM * kPanelN;
        ASSERT(slabWeightOffset +
                   panelSlabCapacity * groupBlockCapacity *
                       kPackedWeightTileBytes <= slabDeqOffset &&
               slabDeqOffset +
                   panelSlabCapacity * groupBlockCapacity *
                       deqTileBytes <= slabAOffset &&
               slabAOffset + panelM * kGroupK <= slabPartialOffset &&
               slabPartialOffset +
                   panelSlabCapacity * partialTileBytes <=
                       kRawL1Bytes);

        __ubuf__ half *scaleUb = reinterpret_cast<__ubuf__ half *>(
            reinterpret_cast<__ubuf__ uint8_t *>(0) +
            kRawUbAsyncBiasOffset);
        const uint32_t scaleBytes =
            m * kScaleCarrierWidth * sizeof(half);
        copy_gm_to_ubuf_align_v2(
            reinterpret_cast<__ubuf__ uint16_t *>(scaleUb),
            reinterpret_cast<__gm__ uint16_t *>(activationScale),
            0, 1, scaleBytes, 0, 0, false, scaleBytes, scaleBytes);
        set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(2));
        wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(2));
        const half outputScale =
            m == 1U ? scaleUb[0] : static_cast<half>(1.0f);
        __ubuf__ half *rowScaleCarrier =
            m == 1U ? nullptr : scaleUb;

        for (uint32_t panelStart = 0; panelStart < nPanels;
             panelStart += panelSlabCapacity) {
            const uint32_t remainingPanels = nPanels - panelStart;
            const uint32_t panelSlab =
                remainingPanels < panelSlabCapacity
                    ? remainingPanels
                    : panelSlabCapacity;

            for (uint32_t groupBlockStart = 0;
                 groupBlockStart < groups;
                 groupBlockStart += groupBlockCapacity) {
                const uint32_t remainingGroups = groups - groupBlockStart;
                const uint32_t groupBlock =
                    remainingGroups < groupBlockCapacity
                        ? remainingGroups
                        : groupBlockCapacity;
                const uint32_t weightBlockBytes =
                    groupBlock * kPackedWeightTileBytes;
                const uint32_t firstWeightOffset =
                    (panelStart * groups + groupBlockStart) *
                    kPackedWeightTileBytes;
                copy_gm_to_cbuf_align_v2(
                    weightSlab, weight + firstWeightOffset,
                    SID_OUT_L1_FILTER, panelSlab, weightBlockBytes,
                    0, 0, false,
                    groups * kPackedWeightTileBytes,
                    weightBlockBytes);

                const uint32_t deqBlockBytes =
                    groupBlock * deqTileBytes;
                const uint32_t firstDeqOffset =
                    (panelStart * groups + groupBlockStart) * kPanelN;
                copy_gm_to_cbuf_align_v2(
                    reinterpret_cast<__cbuf__ uint32_t *>(deqSlab),
                    reinterpret_cast<__gm__ uint32_t *>(
                        deq + firstDeqOffset),
                    SID_OUT_L1_SCALE, panelSlab, deqBlockBytes,
                    0, 0, false, groups * deqTileBytes,
                    deqBlockBytes);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                set_flag(PIPE_MTE2, PIPE_FIX, static_cast<event_t>(1));
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_MTE2, PIPE_FIX, static_cast<event_t>(1));

                for (uint32_t localGroup = 0;
                     localGroup < groupBlock; ++localGroup) {
                    const uint32_t group =
                        groupBlockStart + localGroup;
                    set_mte2_nz_para(mte2NzPara);
                    copy_gm_to_cbuf_multi_nd2nz(
                        a1, x + group * kGroupK, 0,
                        static_cast<uint64_t>(k),
                        static_cast<uint16_t>(m), kGroupK, 0,
                        false, false);
                    set_flag(
                        PIPE_MTE2, PIPE_MTE1,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_MTE2, PIPE_MTE1,
                        static_cast<event_t>(0));
                    load_cbuf_to_ca(
                        a2, a1, 0, 0, mFractals,
                        static_cast<uint8_t>(kGroupK / 32U),
                        static_cast<int16_t>(mFractals),
                        mFractals, false);

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        const uint32_t slabTile =
                            localPanel * groupBlock + localGroup;
                        load_cbuf_to_cb_s4(
                            reinterpret_cast<__cb__ void *>(
                                b2Base + localPanel *
                                             kPackedWeightTileBytes),
                            weightSlab + slabTile *
                                             kPackedWeightTileBytes,
                            0, 0,
                            static_cast<uint8_t>(
                                kGroupK * kPanelN / (64U * 16U)),
                            1, 0, 0, false);
                    }
                    set_flag(
                        PIPE_MTE1, PIPE_M,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_MTE1, PIPE_M,
                        static_cast<event_t>(0));

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        mad_s8s4(
                            co1Base + localPanel * cTileElements,
                            a2,
                            reinterpret_cast<__cb__ void *>(
                                b2Base + localPanel *
                                             kPackedWeightTileBytes),
                            0, madM, kGroupK, kPanelN, 0,
                            false, false, true);
                        if ((madM / 16U) *
                                (kPanelN / 16U) < 10U) {
                            pipe_barrier(PIPE_M);
                        }
                    }
                    set_flag(
                        PIPE_M, PIPE_FIX,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_M, PIPE_FIX,
                        static_cast<event_t>(0));

                    for (uint32_t localPanel = 0;
                         localPanel < panelSlab; ++localPanel) {
                        const uint32_t partialOffset =
                            slabPartialOffset +
                            localPanel * partialTileBytes;
                        const uint32_t slabTile =
                            localPanel * groupBlock + localGroup;
                        RawFixGroupFp16(
                            reinterpret_cast<__cbuf__ half *>(
                                l1Base + partialOffset),
                            co1Base + localPanel * cTileElements,
                            deqSlab + slabTile * kPanelN,
                            m, panelM, group, partialOffset);
                    }
                    set_flag(
                        PIPE_FIX, PIPE_MTE1,
                        static_cast<event_t>(0));
                    set_flag(
                        PIPE_FIX, PIPE_MTE2,
                        static_cast<event_t>(1));
                    wait_flag(
                        PIPE_FIX, PIPE_MTE1,
                        static_cast<event_t>(0));
                    wait_flag(
                        PIPE_FIX, PIPE_MTE2,
                        static_cast<event_t>(1));
                }
            }

            for (uint32_t localPanel = 0;
                 localPanel < panelSlab; ++localPanel) {
                __cbuf__ half *panelPartial =
                    reinterpret_cast<__cbuf__ half *>(
                        l1Base + slabPartialOffset +
                        localPanel * partialTileBytes);
                RawStoreTileFp16(
                    panelPartial, bias, y, m, panelM,
                    (panelStart + localPanel) * kPanelN, n,
                    false, outputScale, rowScaleCarrier);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    // Exact rollback candidate retained while the adjacent-group batch is
    // under target validation.
    static __aicore__ inline void RawGroupOuterPerGroup(
        __gm__ int8_t *x, __gm__ uint8_t *weight,
        __gm__ int16_t *bias, __gm__ uint64_t *deq,
        __gm__ int16_t *y, uint32_t m, uint32_t k, uint32_t n,
        uint32_t groupSize)
    {
        ASSERT(groupSize == kGroupK && k % groupSize == 0 &&
               n % kPanelN == 0 && m <= kMaximumPanelM);

        __cbuf__ uint8_t *l1Base = reinterpret_cast<__cbuf__ uint8_t *>(0);
        __cbuf__ int8_t *a1 = reinterpret_cast<__cbuf__ int8_t *>(
            l1Base + kRawL1AOffset);
        __cbuf__ uint8_t *b1 = l1Base + kRawL1BOffset;
        __cbuf__ uint64_t *deqL1 = reinterpret_cast<__cbuf__ uint64_t *>(
            l1Base + kRawL1DeqOffset);
        __ca__ int8_t *a2 = reinterpret_cast<__ca__ int8_t *>(0);
        __cb__ void *b2 = reinterpret_cast<__cb__ void *>(0);
        __cc__ int32_t *co1 = reinterpret_cast<__cc__ int32_t *>(0);
        __fbuf__ void *deqFb = reinterpret_cast<__fbuf__ void *>(0);

        const uint32_t groups = k / groupSize;
        const uint32_t nPanels = n / kPanelN;
        const uint32_t panelM = (m + 15U) & ~15U;
        const uint16_t madM = (m == 1U) ? 16U
                                        : static_cast<uint16_t>(m);
        const uint8_t mFractals = static_cast<uint8_t>(panelM / 16U);
        const uint64_t mte2NzPara =
            (static_cast<uint64_t>(panelM) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1ULL;

        // Keep as many panel partials resident in L1 as the physical M allows.
        // This preserves each panel's groupwise S16 accumulation order while
        // changing the traversal to slab -> group -> panel.  A is therefore
        // converted and loaded once per group/slab instead of once per panel.
        const uint32_t partialTileBytes =
            panelM * kPanelN * sizeof(int16_t);
        const uint32_t maxSlabPanels =
            (kRawL1Bytes - kRawL1PartialOffset) / partialTileBytes;
        ASSERT(maxSlabPanels > 0U);
        for (uint32_t slabStart = 0; slabStart < nPanels;
             slabStart += maxSlabPanels) {
            const uint32_t remainingPanels = nPanels - slabStart;
            const uint32_t slabPanels =
                remainingPanels < maxSlabPanels ? remainingPanels
                                                : maxSlabPanels;
            for (uint32_t group = 0; group < groups; ++group) {
                set_mte2_nz_para(mte2NzPara);
                copy_gm_to_cbuf_multi_nd2nz(
                    a1, x + group * kGroupK, 0,
                    static_cast<uint64_t>(k),
                    static_cast<uint16_t>(m), kGroupK, 0,
                    false, false);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
                load_cbuf_to_ca(
                    a2, a1, 0, 0, mFractals,
                    static_cast<uint8_t>(kGroupK / 32U),
                    static_cast<int16_t>(mFractals), mFractals, false);
                set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
                wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));

                for (uint32_t localPanel = 0; localPanel < slabPanels;
                     ++localPanel) {
                    const uint32_t nPanel = slabStart + localPanel;
                    const uint32_t weightOffset =
                        (nPanel * groups + group) * kPackedWeightTileBytes;
                    copy_gm_to_cbuf_align_v2(
                        b1, weight + weightOffset, SID_OUT_L1_FILTER,
                        1, kPackedWeightTileBytes, 0, 0, false,
                        kPackedWeightTileBytes, kPackedWeightTileBytes);

                    const uint32_t deqOffset =
                        (nPanel * groups + group) * kPanelN;
                    copy_gm_to_cbuf_align_v2(
                        reinterpret_cast<__cbuf__ uint32_t *>(deqL1),
                        reinterpret_cast<__gm__ uint32_t *>(deq + deqOffset),
                        SID_OUT_L1_SCALE, 1,
                        kPanelN * sizeof(uint64_t), 0, 0, false,
                        kPanelN * sizeof(uint64_t),
                        kPanelN * sizeof(uint64_t));
                    set_flag(PIPE_MTE2, PIPE_MTE1,
                             static_cast<event_t>(0));
                    set_flag(PIPE_MTE2, PIPE_FIX,
                             static_cast<event_t>(1));
                    wait_flag(PIPE_MTE2, PIPE_MTE1,
                              static_cast<event_t>(0));
                    wait_flag(PIPE_MTE2, PIPE_FIX,
                              static_cast<event_t>(1));

                    copy_cbuf_to_fbuf(deqFb, deqL1, 1, 16, 0, 0);
                    pipe_barrier(PIPE_FIX);
                    SetFixPipeConfig(0);
                    load_cbuf_to_cb_s4(
                        b2, b1, 0, 0,
                        static_cast<uint8_t>(kGroupK * kPanelN /
                                             (64U * 16U)),
                        1, 0, 0, false);
                    set_flag(PIPE_MTE1, PIPE_M,
                             static_cast<event_t>(0));
                    wait_flag(PIPE_MTE1, PIPE_M,
                              static_cast<event_t>(0));

                    mad_s8s4(co1, a2, b2, 0, madM, kGroupK, kPanelN,
                             0, false, false, true);
                    if ((madM / 16U) * (kPanelN / 16U) < 10U) {
                        pipe_barrier(PIPE_M);
                    }
                    set_flag(PIPE_M, PIPE_FIX,
                             static_cast<event_t>(0));
                    wait_flag(PIPE_M, PIPE_FIX,
                              static_cast<event_t>(0));

                    FixpipeParams<int32_t> fixpipeParams(
                        kPanelN, static_cast<uint16_t>(m),
                        static_cast<uint16_t>(panelM),
                        panelM * kElementsPerBlock);
                    fixpipeParams.SetQuantCfg(
                        kQuantPreScaleVector | kScalePerGroup);
                    fixpipeParams.quantParams = {QuantMode_t::VDEQS16, 0};
                    fixpipeParams.SetEltwiseOp(
                        group == 0U ? eltwise_op_t::No_Eltwise
                                    : eltwise_op_t::Add);
                    fixpipeParams.SetEltwiseAntiqEnable(true);
                    fixpipeParams.SetEltwiseAntiqMode(
                        eltwise_antiq_t::S16ANTIQ_Scalar);
                    fixpipeParams.SetNSize(kPanelN);
                    fixpipeParams.SetMSize(static_cast<uint16_t>(m));

                    const uint32_t partialOffset =
                        kRawL1PartialOffset + localPanel * partialTileBytes;
                    __cbuf__ int16_t *panelPartial =
                        reinterpret_cast<__cbuf__ int16_t *>(
                            l1Base + partialOffset);
                    FixpipeEltwiseAddrParams eltwiseAddr;
                    eltwiseAddr.SetEltSrcAddr(partialOffset / 32U);
                    eltwiseAddr.SetC0ChannelStride(
                        static_cast<uint16_t>(panelM));
                    SetFixpipeEltwiseAddr(eltwiseAddr);
                    SetFixpipeEltAnitq(
                        group == 0U ? 0x600000000000ULL
                                    : kS16IdentityAntiquant);
                    FixpipeL0C2L1Impl(panelPartial, co1, fixpipeParams);

                    set_flag(PIPE_FIX, PIPE_MTE1,
                             static_cast<event_t>(0));
                    set_flag(PIPE_FIX, PIPE_MTE2,
                             static_cast<event_t>(1));
                    wait_flag(PIPE_FIX, PIPE_MTE1,
                              static_cast<event_t>(0));
                    wait_flag(PIPE_FIX, PIPE_MTE2,
                              static_cast<event_t>(1));
                }
            }

            for (uint32_t localPanel = 0; localPanel < slabPanels;
                 ++localPanel) {
                __cbuf__ int16_t *panelPartial =
                    reinterpret_cast<__cbuf__ int16_t *>(
                        l1Base + kRawL1PartialOffset +
                        localPanel * partialTileBytes);
                RawStoreTile(panelPartial, bias, y, m, panelM,
                             (slabStart + localPanel) * kPanelN, n);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void InitOutputBuffers()
    {
        pipe_.InitBuffer(nzBuffer_, kMaximumPanelM * kPanelN *
                                      sizeof(int16_t));
        pipe_.InitBuffer(ndBuffer_, kMaximumPanelM * kPanelN *
                                      sizeof(int16_t));
        pipe_.InitBuffer(biasBuffer_, kPanelN * sizeof(int16_t));
    }

    __aicore__ inline void ManualPerGroup(
        const GlobalTensor<int8_t> &xGlobal, GM_ADDR weight,
        const GlobalTensor<int16_t> &biasGlobal,
        const GlobalTensor<uint64_t> &deqGlobal,
        const GlobalTensor<int16_t> &yGlobal, uint32_t m, uint32_t k,
        uint32_t n, uint32_t groupSize)
    {
        ASSERT(groupSize == kGroupK && k % groupSize == 0 &&
               n % kPanelN == 0 && m <= kMaximumPanelM);

        pipe_.InitBuffer(manualA1_, kMaximumPanelM * kGroupK);
        // int4b_t uses byte-addressed storage in TBuf allocation even though
        // only half of these bytes contain the packed tile payload.
        pipe_.InitBuffer(manualB1_, kGroupK * kPanelN);
        pipe_.InitBuffer(manualA2_, kMaximumPanelM * kGroupK);
        pipe_.InitBuffer(manualB2_, kGroupK * kPanelN);
        pipe_.InitBuffer(manualCo1_, kMaximumPanelM * kPanelN *
                                      sizeof(int32_t));
        pipe_.InitBuffer(manualPartial_, kMaximumPanelM * kPanelN *
                                          sizeof(int16_t));
        pipe_.InitBuffer(manualDeq_, kPanelN * sizeof(uint64_t));

        GlobalTensor<int8_t> weightBytes;
        weightBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(weight));
        const uint32_t groups = k / groupSize;
        const uint32_t nPanels = n / kPanelN;
        const uint32_t panelM = (m + 15U) & ~15U;

        for (uint32_t nPanel = 0; nPanel < nPanels; ++nPanel) {
            for (uint32_t group = 0; group < groups; ++group) {
                LoadManualGroup(xGlobal, weightBytes, deqGlobal, m, k,
                                panelM, nPanel, group, groups);
                ComputeManualGroup(m, panelM, group == 0);
            }

            // FIXPIPE has completed before ComputeManualGroup returns, so the
            // L1 partial can be copied to UB without the dummy matmul used by
            // the stock per-group macro.
            LocalTensor<int16_t> partial = manualPartial_.Get<int16_t>();
            StoreTile(partial, biasGlobal, yGlobal, m, kPanelN, panelM,
                      0, nPanel * kPanelN, n);
        }
    }

    __aicore__ inline void LoadManualGroup(
        const GlobalTensor<int8_t> &xGlobal,
        const GlobalTensor<int8_t> &weightBytes,
        const GlobalTensor<uint64_t> &deqGlobal, uint32_t m, uint32_t k,
        uint32_t panelM, uint32_t nPanel, uint32_t group,
        uint32_t groups)
    {
        LocalTensor<int8_t> a1 = manualA1_.Get<int8_t>();
        LocalTensor<int8_t> b1Bytes = manualB1_.Get<int8_t>();
        LocalTensor<uint64_t> deq = manualDeq_.Get<uint64_t>();

        // manualDeq_ is reused by every group.  FIXPIPE reads this L1 tensor
        // asynchronously while the next iteration's GM copies run on MTE2;
        // protect the overwrite exactly as QuantProcessorUser does.
        event_t fixToMte2 = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::FIX_MTE2));
        SetFlag<HardEvent::FIX_MTE2>(fixToMte2);
        WaitFlag<HardEvent::FIX_MTE2>(fixToMte2);

        Nd2NzParams aNd2Nz;
        aNd2Nz.SetNdNum(1);
        aNd2Nz.SetNValue(m);
        aNd2Nz.SetDValue(kGroupK);
        aNd2Nz.SetSrcNdMatrixStride(0);
        aNd2Nz.SetSrcDValue(k);
        aNd2Nz.SetDstNzNStride(1);
        aNd2Nz.SetDstNzMatrixStride(0);
        aNd2Nz.SetDstNzC0Stride(panelM);
        aNd2Nz.SetSid(SID_OUT_L1);
        DataCopy(a1, xGlobal[group * kGroupK], aNd2Nz);

        DataCopyParams weightCopy;
        weightCopy.blockCount = 1;
        weightCopy.blockLen = kPackedWeightTileBytes / 32;
        weightCopy.srcStride = 0;
        weightCopy.dstStride = 0;
        weightCopy.sid = SID_OUT_L1_FILTER;
        const uint32_t weightOffset =
            (nPanel * groups + group) * kPackedWeightTileBytes;
        DataCopy(b1Bytes, weightBytes[weightOffset], weightCopy);

        DataCopyParams deqCopy;
        deqCopy.blockCount = 1;
        deqCopy.blockLen = kPanelN * sizeof(uint64_t) / 32;
        deqCopy.srcStride = 0;
        deqCopy.dstStride = 0;
        deqCopy.sid = SID_OUT_L1_SCALE;
        const uint32_t deqOffset = (nPanel * groups + group) * kPanelN;
        DataCopy(deq, deqGlobal[deqOffset], deqCopy);

        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void ComputeManualGroup(uint32_t m,
                                              uint32_t panelM,
                                              bool firstGroup)
    {
        LocalTensor<int8_t> a1 = manualA1_.Get<int8_t>();
        LocalTensor<int4b_t> b1 = manualB1_.Get<int4b_t>();
        LocalTensor<int8_t> a2 = manualA2_.Get<int8_t>();
        LocalTensor<int4b_t> b2 = manualB2_.Get<int4b_t>();
        LocalTensor<int32_t> co1 = manualCo1_.Get<int32_t>();
        LocalTensor<int16_t> partial = manualPartial_.Get<int16_t>();
        LocalTensor<uint64_t> deq = manualDeq_.Get<uint64_t>();

        const uint32_t mFractals = panelM / 16U;
        LoadData2DParamsV2 aL1ToL0;
        aL1ToL0.SetMStartPosition(0);
        aL1ToL0.SetKStartPosition(0);
        aL1ToL0.SetMStep(mFractals);
        aL1ToL0.SetKStep(kGroupK / 32U);
        aL1ToL0.SetSrcStride(mFractals);
        aL1ToL0.SetDstStride(mFractals);
        LoadData(a2, a1, aL1ToL0);

        LoadData2DParamsV2 bL1ToL0;
        bL1ToL0.SetMStartPosition(0);
        bL1ToL0.SetKStartPosition(0);
        bL1ToL0.SetMStep(kGroupK * kPanelN / (64U * 16U));
        bL1ToL0.SetKStep(1);
        bL1ToL0.SetSrcStride(0);
        bL1ToL0.SetDstStride(0);
        LoadData(b2, b1, bL1ToL0);

        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        // A is an ND Matmul input, not the API's VECTOR-format GEMV type.
        // Kirin's macro therefore issues a 16-row MMAD when logical M is 1
        // and lets FIXPIPE retain only the valid row.  Passing M=1 directly
        // makes mad_s8s4 consume only one 32-byte K fragment.
        const uint16_t madM = (m == 1U) ? 16U
                                        : static_cast<uint16_t>(m);
        mad_s8s4(reinterpret_cast<__cc__ int32_t *>(co1.GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t *>(a2.GetPhyAddr()),
                 reinterpret_cast<__cb__ void *>(b2.GetPhyAddr()), 0,
                 madM, kGroupK, kPanelN, 0, false,
                 false, true);
        if ((madM / 16U) * (kPanelN / 16U) < 10U) {
            PipeBarrier<PIPE_M>();
        }

        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParams<int32_t> fixpipeParams(
            kPanelN, static_cast<uint16_t>(m),
            static_cast<uint16_t>(panelM), panelM * kElementsPerBlock);
        fixpipeParams.SetQuantCfg(kQuantPreScaleVector | kScalePerGroup);
        fixpipeParams.quantParams = {QuantMode_t::VDEQS16, 0};
        fixpipeParams.SetEltwiseOp(firstGroup ? eltwise_op_t::No_Eltwise
                                             : eltwise_op_t::Add);
        fixpipeParams.SetEltwiseAntiqEnable(true);
        fixpipeParams.SetEltwiseAntiqMode(eltwise_antiq_t::S16ANTIQ_Scalar);
        fixpipeParams.SetNSize(kPanelN);
        fixpipeParams.SetMSize(static_cast<uint16_t>(m));

        FixpipeEltwiseAddrParams eltwiseAddr;
        eltwiseAddr.SetEltSrcAddr(
            static_cast<uint64_t>(partial.GetPhyAddr()) / 32U);
        eltwiseAddr.SetC0ChannelStride(static_cast<uint16_t>(panelM));
        SetFixpipeEltwiseAddr(eltwiseAddr);
        SetFixpipeEltAnitq(firstGroup ? 0x600000000000ULL
                                     : kS16IdentityAntiquant);
        Fixpipe(partial, co1, deq, fixpipeParams);

        SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0);
    }

    __aicore__ inline void DirectInstructionProbe(
        const GlobalTensor<int8_t> &xGlobal,
        GlobalTensor<int4b_t> &weightGlobal, GM_ADDR weight, GM_ADDR y)
    {
        constexpr uint16_t kProbeM = 128;
        constexpr uint16_t kProbeK = 128;
        constexpr uint16_t kProbeN = 128;
        constexpr uint32_t kABytes = kProbeM * kProbeK;
        constexpr uint32_t kBBytes = kProbeK * kProbeN;
        constexpr uint32_t kCBytes = kProbeM * kProbeN * sizeof(int32_t);

        pipe_.InitBuffer(directA1_, kABytes);
        pipe_.InitBuffer(directB1_, kBBytes);
        pipe_.InitBuffer(directA2_, kABytes);
        pipe_.InitBuffer(directB2_, kBBytes);
        pipe_.InitBuffer(directCo1_, kCBytes);
        LocalTensor<int8_t> a1 = directA1_.Get<int8_t>();
        LocalTensor<int4b_t> b1 = directB1_.Get<int4b_t>();
        LocalTensor<int8_t> b1S8 = directB1_.Get<int8_t>();
        LocalTensor<int8_t> a2 = directA2_.Get<int8_t>();
        LocalTensor<int4b_t> b2 = directB2_.Get<int4b_t>();
        LocalTensor<int8_t> b2S8 = directB2_.Get<int8_t>();
        LocalTensor<int32_t> co1 = directCo1_.Get<int32_t>();

        // A is graph ND.  Convert it to the L1 NZ representation consumed by
        // the regular L1->L0A load.  For int8 A, each fractal is 16x32.
        Nd2NzParams aNd2Nz;
        aNd2Nz.SetNdNum(1);
        aNd2Nz.SetNValue(kProbeM);
        aNd2Nz.SetDValue(kProbeK);
        aNd2Nz.SetSrcNdMatrixStride(0);
        aNd2Nz.SetSrcDValue(kProbeK);
        aNd2Nz.SetDstNzNStride(1);
        aNd2Nz.SetDstNzMatrixStride(0);
        aNd2Nz.SetDstNzC0Stride(kProbeM);
        aNd2Nz.SetSid(SID_OUT_L1);
        DataCopy(a1, xGlobal, aNd2Nz);

        if constexpr (kDirectRawPackedBProbe) {
            // Copy the already-packed 0x11 bytes without any S4-aware
            // movement, then use the ordinary byte-wide L1->B2 path.  With
            // uniform bytes the resulting B2 is a valid all-+1 S4 payload;
            // this isolates mad_s8s4 from the signed-S4 load instructions.
            GlobalTensor<int8_t> weightBytes;
            weightBytes.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t *>(weight));
            DataCopyParams rawCopy;
            rawCopy.blockCount = 1;
            rawCopy.blockLen = kProbeK * kProbeN / 2 / 32;
            rawCopy.srcStride = 0;
            rawCopy.dstStride = 0;
            DataCopy(b1S8, weightBytes, rawCopy);
        } else if constexpr (kDirectS8ControlProbe) {
            // Control path: use the same all-ones graph x tensor as an S8 B
            // matrix.  A correct result proves A movement, L0C and raw
            // FIXPIPE independently of every signed-S4 detail.
            Nd2NzParams bNd2Nz;
            bNd2Nz.SetNdNum(1);
            bNd2Nz.SetNValue(kProbeK);
            bNd2Nz.SetDValue(kProbeN);
            bNd2Nz.SetSrcNdMatrixStride(0);
            bNd2Nz.SetSrcDValue(kProbeN);
            bNd2Nz.SetDstNzNStride(1);
            bNd2Nz.SetDstNzMatrixStride(0);
            bNd2Nz.SetDstNzC0Stride(kProbeK);
            bNd2Nz.SetSid(SID_OUT_L1_FILTER);
            DataCopy(b1S8, xGlobal, bNd2Nz);
        } else {
            // B is already offline-converted NZ.  Its signed-S4 fractal is
            // 16x64 packed into 512 bytes; copy all 16 fractals to L1.
            LoadData2DParamsV2 bGmToL1;
            bGmToL1.SetMStartPosition(0);
            bGmToL1.SetKStartPosition(0);
            bGmToL1.SetMStep(16);
            bGmToL1.SetKStep(1);
            bGmToL1.SetSrcStride(0);
            bGmToL1.SetDstStride(0);
            bGmToL1.SetSid(SID_OUT_L1_FILTER);
            LoadData(b1, weightGlobal, bGmToL1);
        }

        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        LoadData2DParamsV2 aL1ToL0;
        aL1ToL0.SetMStartPosition(0);
        aL1ToL0.SetKStartPosition(0);
        aL1ToL0.SetMStep(8);
        aL1ToL0.SetKStep(4);
        aL1ToL0.SetSrcStride(8);
        aL1ToL0.SetDstStride(8);
        LoadData(a2, a1, aL1ToL0);

        LoadData2DParamsV2 bL1ToL0;
        bL1ToL0.SetMStartPosition(0);
        bL1ToL0.SetKStartPosition(0);
        bL1ToL0.SetMStep(kDirectS8ControlProbe ? 32 : 16);
        bL1ToL0.SetKStep(1);
        bL1ToL0.SetSrcStride(0);
        bL1ToL0.SetDstStride(0);
        if constexpr (kDirectS8ControlProbe) {
            LoadData(b2S8, b1S8, bL1ToL0);
        } else {
            // The raw-packed probe deliberately bypasses only GM->L1 S4
            // movement.  Re-enter the signed-S4 path here so this run tests
            // L1->L0B in isolation.
            LoadData(b2, b1, bL1ToL0);
        }

        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        if constexpr (kDirectRawPackedBProbe) {
            mad_s8s4(reinterpret_cast<__cc__ int32_t *>(co1.GetPhyAddr()),
                     reinterpret_cast<__ca__ int8_t *>(a2.GetPhyAddr()),
                     reinterpret_cast<__cb__ void *>(b2.GetPhyAddr()), 0,
                     kProbeM, kProbeK, kProbeN, 0, false, false, true);
        } else if constexpr (kDirectS8ControlProbe) {
            mad(reinterpret_cast<__cc__ int32_t *>(co1.GetPhyAddr()),
                reinterpret_cast<__ca__ int8_t *>(a2.GetPhyAddr()),
                reinterpret_cast<__cb__ int8_t *>(b2S8.GetPhyAddr()), 0,
                kProbeM, kProbeK, kProbeN, 0, 0, 0, false, false, true);
        } else {
            mad_s8s4(reinterpret_cast<__cc__ int32_t *>(co1.GetPhyAddr()),
                     reinterpret_cast<__ca__ int8_t *>(a2.GetPhyAddr()),
                     reinterpret_cast<__cb__ void *>(b2.GetPhyAddr()), 0,
                     kProbeM, kProbeK, kProbeN, 0, false, false, true);
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        DumpRawCo1(co1, y, 64);
    }

    __aicore__ inline void DumpRawCo1(const LocalTensor<int32_t> &raw,
                                      GM_ADDR y, uint16_t dumpM)
    {
        GlobalTensor<int32_t> debugY;
        debugY.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(y));
        FixpipeParams<int32_t> params(kPanelN, dumpM, kMaximumPanelM,
                                      dumpM * (32 / sizeof(int32_t)));
        Fixpipe(debugY, raw, params);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void ConfigurePerGroup(
        const GlobalTensor<uint64_t> &deqGlobal)
    {
        // The registered int8 deq tensor is a raw-byte carrier.  FIXPIPE
        // consumes it as the DDK's uint64 vector scale representation.
        matmul_.SetQunatCfg(kQuantPreScaleVector | kScalePerGroup);
        matmul_.SetQuantPreMode(QuantMode_t::VDEQS16);
        matmul_.SetQuantPostMode(QuantMode_post::NoConv);
        matmul_.SetReluPreMode(ReluMode_t::NoRelu);
        matmul_.SetReluPostMode(ReluMode_t::NoRelu);
        matmul_.SetEltWiseOpMode(eltwise_op_t::Add);
        matmul_.SetEltWiseGmMode(eltwise_op_t::No_Eltwise);
        matmul_.SetEltWiseAntiQuantMode(
            eltwise_antiq_t::S16ANTIQ_Scalar);
        matmul_.SetAntiQuantScale(kS16IdentityAntiquant);
        matmul_.SetQuantPreScale(0);
        matmul_.SetParamsLoadMode(0);
        matmul_.SetBiasLoadMode(0);
        matmul_.SetScaleQMode(0);
        matmul_.SetL1LockType(0);
        matmul_.SetCTrans(0);
        matmul_.SetIsBankConflictSolved(0);
        // Do not set the dummy-matmul quant bit.  The operator consumes the
        // final S16 partial sum directly, so no unsupported S16 x S4 cleanup
        // matmul or second scale tensor is required.
        matmul_.SetPerGroupFp16PartialSumFlag(0);
        matmul_.SetQuantPreVec(deqGlobal);
    }

    __aicore__ inline void TransposeNzToNd(
        const LocalTensor<int16_t> &dst, const LocalTensor<int16_t> &src,
        uint32_t tileM, uint32_t tileN, uint32_t panelM)
    {
        ASSERT(tileN == kPanelN);
        const uint32_t blockWidth = tileN / kElementsPerBlock;
        const uint32_t alignedRows = (tileM + 15U) & ~15U;
        UnaryRepeatParams params;
        params.dstBlkStride = blockWidth;
        params.srcBlkStride = 1;
        params.dstRepStride = blockWidth * 8U;
        params.srcRepStride = 8;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        for (uint32_t nb = 0; nb < blockWidth; ++nb) {
            const uint32_t srcOffset = nb * panelM * kElementsPerBlock;
            const uint32_t dstOffset = nb * kElementsPerBlock;
            Muls<int16_t, false>(dst[dstOffset], src[srcOffset],
                                 static_cast<int16_t>(1), mask,
                                 static_cast<uint8_t>(alignedRows / 8U),
                                 params);
        }
    }

    __aicore__ inline void AddBias(const LocalTensor<int16_t> &dst,
                                   const LocalTensor<int16_t> &bias,
                                   uint32_t tileM)
    {
        BinaryRepeatParams params;
        params.dstBlkStride = 1;
        params.src0BlkStride = 1;
        params.src1BlkStride = 1;
        params.dstRepStride = 8;
        params.src0RepStride = 8;
        params.src1RepStride = 0;
        uint64_t mask[2] = {~0ULL, ~0ULL};
        Add<int16_t, false>(dst, dst, bias, mask,
                            static_cast<uint8_t>(tileM), params);
    }

    __aicore__ inline void StoreTile(
        const LocalTensor<int16_t> &partial,
        const GlobalTensor<int16_t> &biasGlobal,
        const GlobalTensor<int16_t> &yGlobal, uint32_t tileM,
        uint32_t tileN, uint32_t panelM, uint32_t rowOffset,
        uint32_t colOffset, uint32_t totalN)
    {
        ASSERT(tileM <= kMaximumPanelM && tileN == kPanelN &&
               panelM <= kMaximumPanelM);
        LocalTensor<int16_t> nz = nzBuffer_.Get<int16_t>();
        LocalTensor<int16_t> nd = ndBuffer_.Get<int16_t>();
        LocalTensor<int16_t> bias = biasBuffer_.Get<int16_t>();

        DataCopyL12UBIntf(
            nz, partial,
            {1, static_cast<uint16_t>(panelM * tileN /
                                      kElementsPerBlock), 0, 0});
        DataCopy(bias, biasGlobal[colOffset], tileN);
        pipe_barrier(PIPE_ALL);

        TransposeNzToNd(nd, nz, tileM, tileN, panelM);
        AddBias(nd, bias, tileM);
        pipe_barrier(PIPE_ALL);

        DataCopyParams outParams;
        outParams.blockCount = static_cast<uint16_t>(tileM);
        outParams.blockLen = static_cast<uint16_t>(tileN /
                                                   kElementsPerBlock);
        outParams.srcStride = 0;
        outParams.dstStride = static_cast<uint16_t>(
            (totalN - tileN) / kElementsPerBlock);
        DataCopy(yGlobal[rowOffset * totalN + colOffset], nd, outParams);
        // The partial-sum buffer and all three UB buffers are reused by the
        // next Iterate call; drain the store before that reuse.
        pipe_barrier(PIPE_ALL);
    }

    TPipe pipe_;
    TBuf<TPosition::A1> directA1_;
    TBuf<TPosition::B1> directB1_;
    TBuf<TPosition::A2> directA2_;
    TBuf<TPosition::B2> directB2_;
    TBuf<TPosition::CO1> directCo1_;
    TBuf<TPosition::A1> manualA1_;
    TBuf<TPosition::B1> manualB1_;
    TBuf<TPosition::A2> manualA2_;
    TBuf<TPosition::B2> manualB2_;
    TBuf<TPosition::CO1> manualCo1_;
    TBuf<TPosition::C1> manualPartial_;
    TBuf<TPosition::C1> manualDeq_;
    PerGroupMatmul matmul_;
    TBuf<TPosition::VECCALC> nzBuffer_;
    TBuf<TPosition::VECCALC> ndBuffer_;
    TBuf<TPosition::VECCALC> biasBuffer_;
};
}  // namespace

extern "C" __global__ __aicore__ void qwen35_w4_a8_projection(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR deq, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    // Tiling key 1 is emitted only for M1/K2048/N512.  Compile that short
    // case as the static raw entry so it does not construct the unused
    // TPipe/Matmul rollback object.  Tiling key 0 retains the v52 entry and
    // code layout for every other shape.
    if (TILING_KEY_IS(1)) {
        Qwen35W4A8ProjectionKernel::ProcessRaw(
            x, weight, bias, deq, y, tilingData.m, tilingData.k,
            tilingData.n, tilingData.groupSize);
        return;
    }
    if (TILING_KEY_IS(2)) {
        Qwen35W4A8ProjectionKernel::ProcessRawAsyncStore(
            x, weight, bias, deq, y, tilingData.m, tilingData.k,
            tilingData.n, tilingData.groupSize);
        return;
    }
    Qwen35W4A8ProjectionKernel kernel;
    kernel.Process(x, weight, bias, deq, y, tilingData.m, tilingData.k,
                   tilingData.n, tilingData.groupSize,
                   &tilingData.cubeTiling);
}

extern "C" __global__ __aicore__ void qwen35_w4_a8_projection_scaled(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR deq,
    GM_ADDR activationScale, GM_ADDR y, GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    Qwen35W4A8ProjectionKernel::ProcessRawScaled(
        x, weight, bias, deq, activationScale, y, tilingData.m,
        tilingData.k, tilingData.n, tilingData.groupSize);
}
