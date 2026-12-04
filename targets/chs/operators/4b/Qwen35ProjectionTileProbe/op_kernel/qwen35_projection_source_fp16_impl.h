#pragma once

// Source-oriented FP16 Q/K/V projection candidate for the approved DFlash
// repair.  The weight ABI is the official contiguous [N,K] (out,in) layout.
// Each K256 split is loaded from that source row-major carrier; products and
// the split dot reduction stay FP16, and the split result is accumulated into
// an FP16 scalar before the final store.  This is intentionally independent
// of both the rejected Cube output-major path and the packed-KxN FP32 vector
// family.

using namespace AscendC;

namespace qwen35_projection_source_fp16 {

constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kPanelN = 16;
constexpr uint16_t kVectorLanes = 128;
constexpr uint16_t kVectorCount = kTileK / kVectorLanes;
constexpr uint32_t kActivationElements = kM * kTileK;
constexpr uint32_t kWeightElements = kPanelN * kTileK;
constexpr uint32_t kAccumulatorElements = kM * kPanelN;
constexpr uint32_t kAccumulatorCarrierElements = 2 * kVectorLanes;
// The diagnostic reduction control uses a second 256-element FP16 carrier.
// Only the first 128 elements are live at any one tree level; the extra
// vector keeps the carrier aligned and leaves the UB geometry explicit.
constexpr uint32_t kPairwiseScratchElements = 2 * kVectorLanes;
constexpr uint32_t kUbBytes =
    (kActivationElements + kWeightElements + kAccumulatorCarrierElements
        + kPairwiseScratchElements)
    * sizeof(half);

static_assert(kK % kTileK == 0 && kTileK % kVectorLanes == 0,
    "source-oriented K2560 profile must use two FP16 vectors per split");
static_assert(kUbBytes < 112 * 1024,
    "source-oriented FP16 vector carrier must fit DAV-L311 UB");

__aicore__ inline void ZeroAccumulator(__ubuf__ half *accumulator)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> zero;
        MicroAPI::Duplicate(zero, static_cast<half>(0), mask);
        for (uint16_t offset = 0;
             offset < kAccumulatorElements;
             offset += kVectorLanes) {
            MicroAPI::DataCopy(accumulator + offset, zero, mask);
        }
    }
}

__aicore__ inline void AccumulateDot(
    __ubuf__ half *accumulator,
    __ubuf__ half *activation,
    __ubuf__ half *weight,
    uint32_t accumulatorOffset,
    uint32_t activationOffset,
    uint32_t weightOffset)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg allMask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg oneMask =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<half> acc;
        MicroAPI::RegTensor<half> a;
        MicroAPI::RegTensor<half> b;
        MicroAPI::RegTensor<half> product;
        MicroAPI::RegTensor<half> partial;
        MicroAPI::RegTensor<half> lhs;
        MicroAPI::RegTensor<half> rhs;
        MicroAPI::RegTensor<half> reduced;
        __ubuf__ half *reductionScratch =
            accumulator + kAccumulatorCarrierElements;

        // The previous schedule reloaded and stored this scalar lane for
        // every 128-lane partial.  On DAV-L311 that creates a vector
        // store-to-load dependency on UB without the local-memory ordering
        // primitive used by the shipped vector helpers.  Carry the scalar in
        // a register across both reductions and order the one remaining UB
        // load explicitly.  The arithmetic order and FP16 boundary stay
        // unchanged.
        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
            MicroAPI::MemType::VEC_LOAD>();
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(
            acc, accumulator + accumulatorOffset);
        for (uint16_t vector = 0; vector < kVectorCount; ++vector) {
            const uint32_t offset = vector * kVectorLanes;
            MicroAPI::DataCopy(a, activation + activationOffset + offset);
            MicroAPI::DataCopy(b, weight + weightOffset + offset);
            MicroAPI::Mul(product, a, b, allMask);

            // Diagnostic control: replace the vcadd lowering of ReduceSum
            // with an explicit VEC FP16 pairwise tree.  The store/load fence
            // is kept at each level because the same UB carrier is reused.
            MicroAPI::DataCopy(reductionScratch, product, allMask);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask64 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL64>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 64);
            MicroAPI::Add(reduced, lhs, rhs, mask64);
            MicroAPI::DataCopy(reductionScratch, reduced, mask64);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask32 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL32>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 32);
            MicroAPI::Add(reduced, lhs, rhs, mask32);
            MicroAPI::DataCopy(reductionScratch, reduced, mask32);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask16 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL16>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 16);
            MicroAPI::Add(reduced, lhs, rhs, mask16);
            MicroAPI::DataCopy(reductionScratch, reduced, mask16);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask8 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL8>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 8);
            MicroAPI::Add(reduced, lhs, rhs, mask8);
            MicroAPI::DataCopy(reductionScratch, reduced, mask8);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask4 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL4>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 4);
            MicroAPI::Add(reduced, lhs, rhs, mask4);
            MicroAPI::DataCopy(reductionScratch, reduced, mask4);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask2 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL2>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 2);
            MicroAPI::Add(reduced, lhs, rhs, mask2);
            MicroAPI::DataCopy(reductionScratch, reduced, mask2);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();

            MicroAPI::MaskReg mask1 =
                MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL1>();
            MicroAPI::DataCopy(lhs, reductionScratch);
            MicroAPI::DataCopy(rhs, reductionScratch + 1);
            MicroAPI::Add(reduced, lhs, rhs, mask1);
            MicroAPI::DataCopy(reductionScratch, reduced, mask1);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE,
                MicroAPI::MemType::VEC_LOAD>();
            MicroAPI::DataCopy(partial, reductionScratch);
            MicroAPI::Add(acc, acc, partial, oneMask);
        }

        // Only lane zero is live for a whole-vector reduction.  The final
        // masked store keeps the scalar accumulator independent of the
        // neighbouring output values in the panel.
        MicroAPI::DataCopy(accumulator + accumulatorOffset, acc, oneMask);
    }
}

template <uint16_t N>
__aicore__ inline void Run(
    __gm__ half *activation,
    __gm__ half *weight,
    __gm__ half *output)
{
    static_assert(N == 1024 || N == 4096,
        "only Qwen3.5 source-oriented N1024/N4096 profiles are allowed");
    constexpr uint16_t kSplitCount = kK / kTileK;
    __ubuf__ half *activationUb = reinterpret_cast<__ubuf__ half *>(0);
    __ubuf__ half *weightUb = activationUb + kActivationElements;
    __ubuf__ half *accumulator = weightUb + kWeightElements;

    for (uint32_t panel = 0; panel < N; panel += kPanelN) {
        ZeroAccumulator(accumulator);
        for (uint16_t split = 0; split < kSplitCount; ++split) {
            const uint32_t activationOffset = split * kTileK;
            copy_gm_to_ubuf_align_v2(
                activationUb, activation + activationOffset,
                static_cast<uint8_t>(0), kM,
                static_cast<uint32_t>(kTileK * sizeof(half)),
                0, 0, false,
                static_cast<uint64_t>(kK * sizeof(half)),
                static_cast<uint32_t>(kTileK * sizeof(half)));
            // The GM-to-UB copy is asynchronous with respect to the vector
            // pipeline on L311.  Make ownership explicit before the first
            // vector load instead of relying on PIPE_ALL ordering.
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

            // Source weight rows are contiguous [N,K].  The GM base advances
            // by the output panel and K split, while the burst stride retains
            // the full source K row width.
            __gm__ half *weightBase =
                weight + static_cast<uint64_t>(panel) * kK + split * kTileK;
            copy_gm_to_ubuf_align_v2(
                weightUb, weightBase, static_cast<uint8_t>(0), kPanelN,
                static_cast<uint32_t>(kTileK * sizeof(half)),
                0, 0, false,
                static_cast<uint64_t>(kK * sizeof(half)),
                static_cast<uint32_t>(kTileK * sizeof(half)));
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));

            for (uint16_t row = 0; row < kM; ++row) {
                for (uint16_t col = 0; col < kPanelN; ++col) {
                    AccumulateDot(
                        accumulator,
                        activationUb,
                        weightUb,
                        static_cast<uint32_t>(row) * kPanelN + col,
                        static_cast<uint32_t>(row) * kTileK,
                        static_cast<uint32_t>(col) * kTileK);
                }
            }
            if (split + 1U < kSplitCount) {
                // The next split overwrites both UB carriers.  Complete all
                // vector reads before MTE2 is allowed to reuse them.
                set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
                wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
            }
        }

        // The output copy consumes the accumulator written by the vector
        // pipeline.  Pair the ownership transfer with a completion edge and
        // retain a separate MTE3-to-S edge before the next output panel.
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(3));
        copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ uint16_t *>(output + panel),
            reinterpret_cast<__ubuf__ uint16_t *>(accumulator),
            0, kM,
            static_cast<uint16_t>(kPanelN * sizeof(half)),
            static_cast<uint64_t>(N * sizeof(half)),
            static_cast<uint32_t>(kPanelN * sizeof(half)));
        set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(4));
        wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(4));
    }
}

}  // namespace qwen35_projection_source_fp16
