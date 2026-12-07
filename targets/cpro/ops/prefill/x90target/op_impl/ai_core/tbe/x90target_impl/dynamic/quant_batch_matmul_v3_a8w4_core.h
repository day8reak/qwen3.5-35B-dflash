/*!
 * \file quant_batch_matmul_v3_a8w4_core.h
 * \brief Production A8W4 MSD QuantBatchMatmul core for Ascend 310B4.
 *
 * Validated production path:
 * - radix-7 signed-int8 decomposition with three MMADs per physical pass;
 * - direct packed-I4ZN K64/N1024 ping/pong scheduling, with K128/N512 tail;
 * - exact 122,880-byte UB lifetime layout and two-plane L0C accumulation;
 * - valid-row scalar-DEQ Fixpipe and FP16 channel accumulation; and
 * - cross-tile successor-X plus q0/q1 packed-scale prefetch.
 */

#pragma once

#include "quant_batch_matmul_v3_a8w4_utils.h"
#include "kernel_operator.h"
#define QBM_A8W4_FP16_SCALE_PANEL

namespace QBM_A8W4_CORE
{
    using namespace AscendC;

    struct QBMA8W4CoreParams
    {
        uint32_t groupNum;
        uint32_t n;
        uint32_t quantGroupNum;
        uint32_t k;
        uint32_t maxOneTurnToken;
        uint32_t maxWeightColOneTurn;
        uint32_t totalColBatch;
        uint32_t scaleIsScalar;
        // Public scale representation: 0=adapter-packed FP16,
        // 1=native FP32, 2=adapter-packed INT64,
        // 3=native FP16 [K/256,N].
        uint32_t scaleType;
        // Number of public [Q,N] scale groups. The Cube schedule always uses
        // K/256 internal channels and maps each channel to one public group.
        uint32_t sourceScaleGroupNum;
        uint32_t perTokenScaleIsScalar;
        uint32_t totalTokenNum;
    };

    using DT_Y_QBM_A8W4 = half;
    using DT_X_QBM_A8W4 = int8_t;
    using DT_WEIGHT_QBM_A8W4 = int8_t;
    using DT_SCALE_QBM_A8W4 = uint64_t;

    constexpr uint32_t MAX_L0A_SIZE_MSD = 65536;  // 64 KB
    constexpr uint32_t MAX_L0B_SIZE_MSD = 65536;  // 64 KB
    constexpr uint32_t MAX_L0C_SIZE_MSD = 131072; // 128 KiB
    constexpr uint32_t ROWS_FOR_MMAD_MSD = 16;    // Mmad M-tile
    constexpr uint32_t INT8_PER_FRAC_MSD = 512;   // bytes per fractal
    constexpr uint32_t INT8_PER_BLOCK_MSD = 32;   // bytes per block
    constexpr uint32_t PHASE_X_K_CAP_MSD = 512;   // maximum K decomposed per UB pass
    constexpr int8_t PHASE_X_LOW_OFFSET_MSD = 7;
    constexpr int16_t PHASE_X_PACKED_PAD_MSD =
        static_cast<int16_t>(0x7777);
    constexpr int16_t PHASE_X_PACKED_CORRECTION_MSD =
        static_cast<int16_t>(-26215); // packed signed-int4 0x9999 = -7
    constexpr uint32_t CUBE_COMPONENTS_PER_PASS_MSD = 3U;




    template <bool isZN = false>
    class QBMA8W4Core
    {
    public:
        using DTYPE_OUT = DT_Y_QBM_A8W4;

    public:
        __aicore__ inline QBMA8W4Core() {}
        __aicore__ inline void Init(
            GM_ADDR x, GM_ADDR weight, GM_ADDR groupTokens,
            GM_ADDR scale, GM_ADDR perTokenScale, GM_ADDR y,
            const QBMA8W4CoreParams *tilingData, TPipe *tPipeIn);
        __aicore__ inline void Process();

    private:
        __aicore__ inline void InitUbBuffer();
        __aicore__ inline void WaitWeightBankFree(bool ping);
        __aicore__ inline void ReleaseWeightBank(bool ping);
        __aicore__ inline void PublishWeightBank(bool ping);
        __aicore__ inline void WaitWeightBankReady(bool ping);
        __aicore__ inline void InitScalePanelUbBuffer();
        __aicore__ inline void LoadScalePanel(
            uint32_t firstChannel, uint32_t panelChannels,
            uint32_t nStart, uint32_t curColCount);
        __aicore__ inline void CopyXToL1ZZ(LocalTensor<int8_t> ubSrc, LocalTensor<int8_t> l1Dst,
                                           int64_t curTokenNum, int64_t curTokenAligned,
                                           uint32_t kOffset = 0, uint32_t effectiveK = 0,
                                           uint32_t l1FullK = 0);
        __aicore__ inline void ProducePhaseXToL1AfterXReady(
            uint32_t curTokenNum, uint32_t curTokenAligned);
        __aicore__ inline void LoadXInt4ToL0A(LocalTensor<int8_t> xL1,
                                              int64_t curTokenAligned,
                                              LocalTensor<int4b_t> l0aDst);
        __aicore__ inline void LoadFullQ8PlaneToL0A(
            LocalTensor<int8_t> xL1, uint32_t alignedRows,
            LocalTensor<int4b_t> l0aDst);
        __aicore__ inline void PrefetchWeightToL1(uint32_t curChannel, uint32_t colBatch,
                                                  uint32_t groupIdx, LocalTensor<int8_t> wL1);
        __aicore__ inline void DecomposeX(LocalTensor<int8_t> xSrc, uint32_t count,
                                          LocalTensor<int8_t> xHighDst,
                                          LocalTensor<int8_t> xLowDst);
        __aicore__ inline void DecomposeXInt8ThreePlanePack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst);
        __aicore__ inline void DecomposeXInt8ThreePlanePairStack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst,
            uint32_t sourceRowStride,
            uint32_t packedRowStride);
        __aicore__ inline void DecomposeXInt8ThreePlaneSingleStack(
            LocalTensor<int8_t> xSrc, uint32_t rowCount,
            LocalTensor<int8_t> xHighDst,
            LocalTensor<int8_t> xLowDst,
            uint32_t sourceRowStride,
            uint32_t packedRowStride);
        __aicore__ inline void LoadWeightToL0B(
            LocalTensor<int8_t> wL1, LocalTensor<int4b_t> l0bDst,
            uint32_t curColCount);
        __aicore__ inline void LoadWeightK128FromL1ToL0B(
            LocalTensor<int8_t> wL1, uint32_t directPass,
            uint32_t curColCount, LocalTensor<int4b_t> l0bDst);
        __aicore__ inline void LoadWeightDirectToL0B(
            uint32_t curChannel, uint32_t colBatch,
            uint32_t groupIdx, uint32_t directPass,
            uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);
        __aicore__ inline uint32_t DirectB2K128LoadCommandCount(
            uint32_t curColCount);
        __aicore__ inline void DequantAndAccumulateMSD(
            uint32_t curTokenAligned, uint32_t curColCount,
            bool isFirstChannel,
            LocalTensor<int32_t> l0cHigh, LocalTensor<int32_t> l0cLow,
            LocalTensor<int32_t> l0cWColSum);
        __aicore__ inline uint64_t DeqScalarBits(float scale);
        __aicore__ inline void DequantAndAccumulateScalarFp16(
            uint32_t curTokenNum, uint32_t curTokenAligned,
            uint32_t curColCount,
            bool isFirstChannel, bool isFinalChannel,
            int64_t tokenGmOffset,
            LocalTensor<int32_t> l0cHigh,
            LocalTensor<int32_t> l0cLow,
            LocalTensor<int32_t> l0cCorrection,
            bool separateCorrection);
        __aicore__ inline void CopyRawFromL0C(
            uint16_t mTurns, uint16_t nGroups,
            LocalTensor<int32_t> l0c, bool releaseL0c);
        __aicore__ inline void AccumulateCombinedInt32(
            uint32_t curTokenAligned, uint32_t curColCount,
            bool isFirstChannel);
        __aicore__ inline void ScaleNzFp32(
            uint16_t mTurns, uint16_t nGroups,
            LocalTensor<float> data);
        __aicore__ inline void CompactScaleFp32To(
            uint32_t curColCount,
            LocalTensor<uint64_t> packedScale,
            LocalTensor<float> compactScale);
        __aicore__ inline void CompactScalePairFp32(
            uint32_t curColCount,
            LocalTensor<uint64_t> firstPackedScale,
            LocalTensor<uint64_t> secondPackedScale);
        __aicore__ inline void CompactScalePairReduceFp32To(
            uint32_t curColCount,
            LocalTensor<uint64_t> packedScale,
            LocalTensor<float> compactScale);
        __aicore__ inline void SignalScaleCompactVs();
        __aicore__ inline void WaitScaleCompactVs();
        __aicore__ inline void FixpipeToVector();
        __aicore__ inline void ReleaseRawFromVector();
        __aicore__ inline void LoadWeightDirectK64ToL0B(
            uint32_t curChannel, uint32_t nStart,
            uint32_t groupIdx, uint32_t k64Pass,
            uint32_t curColCount,
            LocalTensor<int4b_t> l0bDst);

    private:
        // GM tensors
        GlobalTensor<DT_X_QBM_A8W4> xGm;           // X [M, K] int8
        GlobalTensor<DT_WEIGHT_QBM_A8W4> weightGm; // W [E, K, N/2] int4 packed (I4ZN)
        GlobalTensor<DT_SCALE_QBM_A8W4> scaleGm;   // scale [E, Q, N] int64 (fp32 in low 32 bits)
        GlobalTensor<float> scaleGmFp32;           // public scale [Q,N] fp32
        GlobalTensor<half> scaleGmFp16;            // direct public scale [K/256,N] fp16
        GlobalTensor<half> perTokenScaleGm;       // [M] float
        GlobalTensor<int64_t> groupTokensGm;      // [E] per-expert token counts
        GlobalTensor<DTYPE_OUT> yGm;              // Y [M, N] fp16

        // L0 buffers
        TBuf<TPosition::A2> l0aBuf_;    // L0A: x_high, x_low, ones (3 regions)
        TBuf<TPosition::B2> l0bBuf_;    // L0B: weight (single region)
        TBuf<QuePosition::CO1> l0cBuf_; // L0C: C_high, C_low, wColSum (3 regions)

        // L1 buffers
        TBuf<TPosition::A1> xHighL1_; // x_high int4b_t ZZ [Q channels × M_a × K_ch/2]
        TBuf<TPosition::A1> xLowL1_;  // x_low int4b_t ZZ [Q channels × M_a × K_ch/2]
        TBuf<TPosition::A1> onesL1_;  // all-1 int4b_t ZZ [M_a × K_ch/2] for ΣW Mmad
        TBuf<TPosition::B1> wL1Ping_; // W int4b_t [K_ch × Nb/2] — even channels
        TBuf<TPosition::B1> wL1Pong_; // W int4b_t [K_ch × Nb/2] — odd channels
        // UB arena (single VECCALC buffer, carved by offsets in InitUbBuffer)
        TBuf<TPosition::VECCALC> ubBuf_;

        // Phase X workspace (full-K X decomposition, aliased with Phase D)
        LocalTensor<int8_t> transLT_;  // X int8 source / half scratch (ping)
        LocalTensor<int8_t> xSrcPong_; // X int8 source (pong, double-buffer)
        LocalTensor<int8_t> trans2LT_; // x_high int4b_t output
        LocalTensor<int8_t> trans3LT_; // x_low int4b_t output / And scratch
        LocalTensor<int8_t> maskLT_;   // legacy helper alias; production uses a register mask

        // Phase D workspace (aliases Phase X region).
        // tmpInt32 is one complete raw NZ tile. tmpAccumInt32/tmpAccumFp32
        // hold the exact fused integer accumulation and its converted value.
        LocalTensor<int32_t> tmpInt32LT_;
        LocalTensor<int32_t> tmpAccumInt32LT_;
        LocalTensor<float> tmpAccumFp32LT_;
        LocalTensor<uint64_t> scaleInt64LT_; // packed fp32 scale from GM
        LocalTensor<uint64_t> scaleInt64PongLT_;
        LocalTensor<float> scaleFp32LT_;     // compact fp32 scales, one per N column
        LocalTensor<float> scaleFp32PongLT_; // compact scales for paired odd channel
        LocalTensor<float> activeScaleFp32LT_;
        LocalTensor<half> scaleFp16LT_;
        LocalTensor<half> scaleFp16PongLT_;
        LocalTensor<half> activeScaleFp16LT_;

        // Scratch alias. Production reads the at-most 16 values
        // directly from GM in the final scalar loop.
        LocalTensor<half> perTokenScaleLT_;
        // Historical name; the numerical consumer uses its FP16 view.
        LocalTensor<float> fp32OutputLT_;

        // Tiling parameters
        uint32_t coreIdx;
        uint32_t groupNum_;   // E: number of expert groups
        uint32_t weightK_;    // K_ch = K / Q
        uint32_t weightCol_;  // N: total output columns
        uint32_t channelNum_; // Q: quantization groups
        uint32_t xCol_;       // K = Q × K_ch
        uint32_t totalTokenNum_; // B*M; locates external low plane
        uint32_t xColK_;      // = K_ch (stride per channel in X)

        uint16_t maxWeightColOneTurn; // Nb: columns per colBatch
        uint16_t totalColBatch;       // ceil(N / Nb)
        int64_t maxOneTurnToken;      // M tile: max tokens per iteration
        uint32_t kPerPass_;           // = K_ch (full channel K per Mmad pass)
        uint32_t phaseXK_;            // K elements decomposed per Phase-X pass
        bool scaleIsScalar_;
        bool scaleIsFp32_;
        bool scaleIsFp16Direct_;
        uint32_t sourceScaleGroupNum_;
        uint32_t channelsPerSourceScaleGroup_;
        bool perTokenScaleIsScalar_;
        float scalarScaleExpanded_;
        uint32_t scalePanelChannels_;

        TPipe *pipe;
        event_t scaleCompactVsEvent_;
    };

    // ============================================================
    // Init
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR groupTokens,
        GM_ADDR scale, GM_ADDR perTokenScale, GM_ADDR y,
        const QBMA8W4CoreParams *tilingData, TPipe *tPipeIn)
    {
        pipe = tPipeIn;
        coreIdx = GetBlockIdx();
        groupNum_ = tilingData->groupNum;

        weightCol_ = static_cast<uint32_t>(tilingData->n);
        channelNum_ = static_cast<uint32_t>(tilingData->quantGroupNum);
        uint32_t totalK = static_cast<uint32_t>(tilingData->k);
        weightK_ = totalK / channelNum_;
        xCol_ = totalK;
        totalTokenNum_ = tilingData->totalTokenNum;
        xColK_ = weightK_;

        maxOneTurnToken = static_cast<int64_t>(tilingData->maxOneTurnToken);
        maxWeightColOneTurn = static_cast<uint16_t>(tilingData->maxWeightColOneTurn);
        totalColBatch = static_cast<uint16_t>(tilingData->totalColBatch);
        kPerPass_ = weightK_;
        phaseXK_ = kPerPass_ < PHASE_X_K_CAP_MSD
                         ? kPerPass_
                         : PHASE_X_K_CAP_MSD;
        scaleIsScalar_ = tilingData->scaleIsScalar != 0U;
        scaleIsFp32_ = tilingData->scaleType == 1U;
        scaleIsFp16Direct_ = tilingData->scaleType == 3U;
        sourceScaleGroupNum_ = tilingData->sourceScaleGroupNum;
        if (sourceScaleGroupNum_ == 0U)
            sourceScaleGroupNum_ = 1U;
        channelsPerSourceScaleGroup_ =
            channelNum_ / sourceScaleGroupNum_;
        perTokenScaleIsScalar_ =
            tilingData->perTokenScaleIsScalar != 0U;

        xGm.SetGlobalBuffer((__gm__ DT_X_QBM_A8W4 *)x);
        weightGm.SetGlobalBuffer((__gm__ DT_WEIGHT_QBM_A8W4 *)weight);
        scaleGm.SetGlobalBuffer((__gm__ DT_SCALE_QBM_A8W4 *)scale);
        scaleGmFp32.SetGlobalBuffer((__gm__ float *)scale);
        scaleGmFp16.SetGlobalBuffer((__gm__ half *)scale);
        perTokenScaleGm.SetGlobalBuffer((__gm__ half *)perTokenScale);
        yGm.SetGlobalBuffer((__gm__ DTYPE_OUT *)y);
        groupTokensGm.SetGlobalBuffer((__gm__ int64_t *)groupTokens);
        if (scaleIsScalar_)
        {
            union
            {
                uint32_t u;
                float f;
            } scalarBits;
            if (scaleIsFp32_)
            {
                scalarScaleExpanded_ =
                    scaleGmFp32.GetValue(0U) * 256.0f;
            }
            else if (scaleIsFp16Direct_)
            {
                scalarScaleExpanded_ = static_cast<float>(
                    scaleGmFp16.GetValue(0U)) * 256.0f;
            }
            else
            {
                scalarBits.u = static_cast<uint32_t>(
                    scaleGm.GetValue(0U));
                scalarScaleExpanded_ = scalarBits.f * 256.0f;
            }
        }

        uint32_t mAligned = AlignUp(
            static_cast<uint32_t>(maxOneTurnToken),
            static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));
        pipe->InitBuffer(l0aBuf_, MAX_L0A_SIZE_MSD);
        pipe->InitBuffer(l0bBuf_, MAX_L0B_SIZE_MSD);
        pipe->InitBuffer(l0cBuf_, MAX_L0C_SIZE_MSD);

        uint32_t xDecompL1Size = mAligned * xCol_ / 2;
        uint32_t onesL1Size = mAligned * kPerPass_ / 2;

        pipe->InitBuffer(xHighL1_, xDecompL1Size);
        pipe->InitBuffer(xLowL1_, xDecompL1Size);
        pipe->InitBuffer(onesL1_, onesL1Size);
        InitUbBuffer();
    }




    // ============================================================
    // InitUbBuffer — UB layout for MSD
    //
    // Exact-fit persistent layout:
    // FP16 output [M*Nb*2] and packed scale [Nb*8]. The mask is a vector
    // register and perToken is read directly from GM at final scaling.
    //
    // Workspace (alternates between phases):
    // Phase X default:
    //   xSrcPing | pad | xSrcPong | pad | trans2 | pad | trans3
    // Phase X full-row:
    //   complete X K | packed high Q | packed low Q
    // Phase D: raw int32/float NZ tile | pad |
    //          int32 accumulator
    // scaleFp32 is placed after the larger phase workspace.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::InitUbBuffer()
    {
        if (scaleIsFp16Direct_)
        {
            InitScalePanelUbBuffer();
            return;
        }
        uint32_t mAligned = AlignUp(static_cast<uint32_t>(maxOneTurnToken),
                                    static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));

        // The numerical path accumulates channels in FP16.  Size the
        // persistent destination by its real type and alias the dead second
        // int32 tile with the raw Fixpipe tile.  This is part of the exact
        // 122,880-byte production lifetime layout.
        uint64_t fp32OutputSize =
            static_cast<uint64_t>(maxOneTurnToken) *
            maxWeightColOneTurn * sizeof(half);
        uint64_t off_pt = fp32OutputSize;
        // Per-token scale is read directly from GM in the scalar epilogue,
        // so it has no persistent UB allocation.
        uint64_t perTokenPersistSize = 0U;

        uint64_t off_sc = off_pt + perTokenPersistSize;
        uint64_t scaleInt64Size = static_cast<uint64_t>(maxWeightColOneTurn) * sizeof(int64_t);

        uint64_t off_mask = off_sc + scaleInt64Size;
        // The active MicroAPI decomposition constructs 0x0f in a vector
        // register and never reads maskLT_.
        uint64_t maskSize = 0U;

        uint64_t off1 = off_mask + maskSize;

        uint64_t off2 = off1;

        // K4096 cannot keep raw X plus both packed planes in the 120-KiB UB.
        // Produce it as independent adjacent K256 pairs.  Smaller established
        // shapes retain the whole-row layout and its cross-tile prefetch.
        uint32_t phaseXWorkK = xCol_ > 2048U ? 512U : xCol_;
        uint64_t transWorkSize =
            static_cast<uint64_t>(mAligned) * phaseXWorkK;
        uint64_t packedQ8PlaneSize = transWorkSize / 2U;
        // Pong is unused by the whole-Q8 producer; leave it aliased with the
        // complete source image so the common tensor setup remains valid.
        uint64_t off_pong = off2;
        uint64_t off3 = off2 + transWorkSize;
        uint64_t off_t3 = off3 + packedQ8PlaneSize;
        uint64_t phaseXEnd = off_t3 + packedQ8PlaneSize;

        uint64_t off4 = off1;
        uint64_t tmpInt32Size = static_cast<uint64_t>(mAligned) * maxWeightColOneTurn * sizeof(int32_t);
        uint64_t offScaleInt64Pong = off4 + tmpInt32Size;
        // Packed-scale pong follows the raw int32 tile.  The old 4.25-KiB
        // bank pad and second int32 tile have no live production consumer.
        uint64_t off5 = off4;
        uint64_t phaseDEnd = offScaleInt64Pong + scaleInt64Size;
        uint64_t offScaleFp32 = AlignUp(
            phaseXEnd > phaseDEnd ? phaseXEnd : phaseDEnd,
            static_cast<uint64_t>(32));
        uint64_t scaleFp32Size =
            static_cast<uint64_t>(maxWeightColOneTurn) * sizeof(float);
        uint64_t ubNeeded = offScaleFp32 + scaleFp32Size;
        uint64_t offScaleFp32Pong = ubNeeded;
        ubNeeded += scaleFp32Size;
        pipe->InitBuffer(ubBuf_, static_cast<uint32_t>(ubNeeded));

        fp32OutputLT_ = ubBuf_.GetWithOffset<float>(
            static_cast<uint32_t>(fp32OutputSize / sizeof(float)), 0);
        // Legacy helpers still name this tensor. Alias it onto packed
        // scale pong; the numerical production path reads the value from GM.
        perTokenScaleLT_ = ubBuf_.GetWithOffset<half>(
            maxOneTurnToken, static_cast<int64_t>(offScaleInt64Pong));

        scaleInt64LT_ = ubBuf_.GetWithOffset<uint64_t>(
            static_cast<uint32_t>(scaleInt64Size / sizeof(uint64_t)), static_cast<int64_t>(off_sc));
        scaleInt64PongLT_ =
            ubBuf_.GetWithOffset<uint64_t>(
                static_cast<uint32_t>(
                    scaleInt64Size / sizeof(uint64_t)),
                static_cast<int64_t>(offScaleInt64Pong));
        scaleFp16LT_ = scaleInt64LT_.ReinterpretCast<half>();
        scaleFp16PongLT_ =
            scaleInt64PongLT_.ReinterpretCast<half>();

        // Legacy helpers may still name maskLT_, but the live MicroAPI
        // path uses a register mask.  Alias the dead tensor onto Phase-X.
        maskLT_ = ubBuf_.GetWithOffset<int8_t>(
            mAligned * phaseXK_, static_cast<int64_t>(off_mask));

        transLT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off2), static_cast<int64_t>(off2));
        xSrcPong_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(transWorkSize), static_cast<int64_t>(off_pong));
        trans2LT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off3), static_cast<int64_t>(off3));
        trans3LT_ = ubBuf_.GetWithOffset<int8_t>(
            static_cast<uint32_t>(ubNeeded - off_t3), static_cast<int64_t>(off_t3));

        tmpInt32LT_ = ubBuf_.GetWithOffset<int32_t>(
            static_cast<uint32_t>((ubNeeded - off4) / sizeof(int32_t)), static_cast<int64_t>(off4));
        tmpAccumInt32LT_ = ubBuf_.GetWithOffset<int32_t>(
            static_cast<uint32_t>((ubNeeded - off5) / sizeof(int32_t)),
            static_cast<int64_t>(off5));
        tmpAccumFp32LT_ = tmpAccumInt32LT_.ReinterpretCast<float>();
        scaleFp32LT_ = ubBuf_.GetWithOffset<float>(
            maxWeightColOneTurn, static_cast<int64_t>(offScaleFp32));
        scaleFp32PongLT_ = ubBuf_.GetWithOffset<float>(
            maxWeightColOneTurn,
            static_cast<int64_t>(offScaleFp32Pong));
        activeScaleFp32LT_ = scaleFp32LT_;
        activeScaleFp16LT_ = scaleFp16LT_;
    }

    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::InitScalePanelUbBuffer()
    {
        const uint32_t mAligned = AlignUp(
            static_cast<uint32_t>(maxOneTurnToken), ROWS_FOR_MMAD_MSD);
        const uint32_t nb = maxWeightColOneTurn;
        // At most 16 KiB of persistent scales. Q16/N1024 uses two Q8
        // panels; Q16/N512 and all smaller Q fit in a single panel.
        const uint32_t capacity = 8192U / nb;
        scalePanelChannels_ = channelNum_ < capacity ? channelNum_ : capacity;
        const uint32_t outputBytes = mAligned * nb * sizeof(half);
        const uint32_t panelBytes = scalePanelChannels_ * nb * sizeof(half);
        const uint32_t rawOffset = outputBytes + panelBytes;
        const uint32_t phaseK = xCol_ > 2048U ? 512U : xCol_;
        const uint32_t xBytes = mAligned * phaseK;
        const uint32_t phaseBytes = 2U * xBytes;
        const uint32_t rawBytes = mAligned * nb * sizeof(int32_t);
        const uint32_t workBytes = phaseBytes > rawBytes ? phaseBytes : rawBytes;
        const uint32_t ubBytes = rawOffset + workBytes;
        // Max is 114688 bytes (M16/N1024), below the existing 122880-byte
        // arena. In particular, the cached panel never aliases Phase X or
        // any high/low/correction Fixpipe destination, including N16/N32.
        pipe->InitBuffer(ubBuf_, ubBytes);
        fp32OutputLT_ = ubBuf_.GetWithOffset<float>(outputBytes / sizeof(float), 0);
        scaleFp16LT_ = ubBuf_.GetWithOffset<half>(
            panelBytes / sizeof(half), outputBytes);
        activeScaleFp16LT_ = scaleFp16LT_;

        transLT_ = ubBuf_.GetWithOffset<int8_t>(workBytes, rawOffset);
        xSrcPong_ = ubBuf_.GetWithOffset<int8_t>(xBytes, rawOffset);
        trans2LT_ = ubBuf_.GetWithOffset<int8_t>(
            workBytes - xBytes, rawOffset + xBytes);
        trans3LT_ = ubBuf_.GetWithOffset<int8_t>(
            workBytes - xBytes - xBytes / 2U,
            rawOffset + xBytes + xBytes / 2U);
        maskLT_ = transLT_; // legacy alias; live Phase X uses a register mask
        tmpInt32LT_ = ubBuf_.GetWithOffset<int32_t>(
            workBytes / sizeof(int32_t), rawOffset);
        tmpAccumInt32LT_ = tmpInt32LT_;
        tmpAccumFp32LT_ = tmpInt32LT_.ReinterpretCast<float>();
        // The native panel path does not execute the legacy scale helpers.
        // Keep their tensor views inside the allocation for common setup.
        scaleInt64LT_ = scaleFp16LT_.ReinterpretCast<uint64_t>();
        scaleInt64PongLT_ = scaleInt64LT_;
        scaleFp16PongLT_ = scaleFp16LT_;
        scaleFp32LT_ = scaleFp16LT_.ReinterpretCast<float>();
        scaleFp32PongLT_ = scaleFp32LT_;
        activeScaleFp32LT_ = scaleFp32LT_;
        perTokenScaleLT_ = scaleFp16LT_;
    }

    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::LoadScalePanel(
        uint32_t firstChannel, uint32_t panelChannels,
        uint32_t nStart, uint32_t curColCount)
    {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        const uint64_t sourceOffset =
            static_cast<uint64_t>(firstChannel) * weightCol_ + nStart;
        const uint32_t sourceGapBlocks = (weightCol_ - curColCount) / 16U;
        uint32_t commands = 1U;
        if (sourceGapBlocks <= 65535U)
        {
            // GM pitch is logical N. UB is densely packed at curColCount,
            // including N512 residuals of an N1024 physical tile.
            DataCopyParams params = {
                static_cast<uint16_t>(panelChannels),
                static_cast<uint16_t>(curColCount / 16U),
                static_cast<uint16_t>(sourceGapBlocks), 0};
            DataCopy(scaleFp16LT_, scaleGmFp16[sourceOffset], params);
        }
        else
        {
            // Do not truncate a large GM stride into DataCopy's uint16.
            commands = panelChannels;
            for (uint32_t row = 0U; row < panelChannels; ++row)
                DataCopy<half>(scaleFp16LT_[row * curColCount],
                    scaleGmFp16[sourceOffset + static_cast<uint64_t>(row) * weightCol_],
                    curColCount);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    }

    // ============================================================
    // Process — main loop: group -> iter -> { Phase X } -> colBatch -> channel
    //
    // Per iteration:
    // 1. Phase X: decompose int8 X -> x_high/x_low int4b_t in L1
    // 2. Per colBatch: MTE2 prefetch weight -> channel loop -> CopyOut
    // 3. Per channel: MTE1 load L0 -> 3×Mmad -> scalar FP16 epilogue
    // 4. Adaptive only: read per-token scale directly from GM at the final
    //    channel; the established path loads it into UB before Phase X.
    //
    // Event map:
    // MTE1_M / M_MTE1 (ID0) — L0A/L0B ownership
    // MTE2_MTE1 (ID1) — weight L1 ready for MTE1
    // MTE1_MTE2 (ID0) — L1 read done, MTE2 can write next
    // V_MTE2 (ID2) — V done with scale buffer
    // M_FIX (ID3) / FIX_M (ID0) — L0C ownership
    // MTE2_V (ID4) — packed scale loaded for vector compaction
    // Raw-UB proxy:
    //   V_M (ID1) / M_FIX (ID4) — vector -> Fixpipe
    //   FIX_M (ID1) / M_V (ID0) — Fixpipe -> vector
    // MTE2_V (ID5) — Phase X: X slice loaded
    // MTE3_V (ID6) — CopyOut done
    // MTE3_V (ID7) — Phase X: L1 write done
    // Direct-B2 ping/pong (K128/N512 residual or K64/N1024):
    //   M_MTE2 / MTE2_M (ID2,ID3) — B2 ping/pong ownership
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::Process()
    {
        // Zero is the tiler's no-safe-tile sentinel.
        if (maxOneTurnToken <= 0)
            return;

        // Ascend310B4 exposes one mixed AIC/AIV core.  Keeping the execution
        // explicitly single-core avoids the old incomplete work-partition path
        // (which computed Start_iter but never used it).
        if (coreIdx != 0)
            return;
        // The packed-byte mapping is validated for K256 quantization
        // channels.  K64*N1024/2 occupies the same 32-KiB B2 bank as the
        // residual K128*N512/2 transfer.
        bool supportedNBatch =
            (maxWeightColOneTurn >= 16U &&
             maxWeightColOneTurn <= 512U &&
             (maxWeightColOneTurn & 15U) == 0U) ||
            (maxWeightColOneTurn == 1024U &&
             (weightCol_ & 511U) == 0U);
        if (kPerPass_ != 256U || !supportedNBatch ||
            (weightCol_ & 15U) != 0U)
            return;
        // Every channel remains K256. K4096/Q16 uses bounded Phase-X slices
        // and channel-local L0A loads because full H/L residency would exceed
        // L0A; the established smaller shapes retain full residency.
        bool supportedChannelGeometry =
            channelNum_ == 2U || channelNum_ == 3U ||
            channelNum_ == 8U || channelNum_ == 16U;
        if (!supportedChannelGeometry ||
            xCol_ != channelNum_ * kPerPass_ ||
            maxOneTurnToken > ROWS_FOR_MMAD_MSD)
            return;



        // ND_PARA is a stateful dav-l300 SPR. No other path in this kernel
        // changes it, so one write covers every full-tile NZ2ND transfer.
        SetFixpipeNz2ndFlag(1, 0, 0);

        // The live MicroAPI decomposition creates its nibble mask in a
        // register, so no persistent UB mask or initialization is needed.
        uint32_t mAligned = AlignUp(static_cast<uint32_t>(maxOneTurnToken),
                                    static_cast<uint32_t>(ROWS_FOR_MMAD_MSD));

        // The radix-7 identity needs one fixed signed-int4 -7 correction
        // plane per K pass.
        // Fill the full-K image in L1 a slice at a time. This keeps its
        // UB source bounded when K_ch is larger than the Phase-X cap.
        uint32_t onesSliceBytes = mAligned * phaseXK_ / 2;
        LocalTensor<int16_t> onesTmp16 = transLT_.ReinterpretCast<int16_t>();
        Duplicate<int16_t>(
            onesTmp16,
            PHASE_X_PACKED_CORRECTION_MSD,
            onesSliceBytes / 2);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<int8_t> onesL1 = onesL1_.Get<int8_t>();
        for (uint32_t kOffset = 0; kOffset < kPerPass_;
             kOffset += phaseXK_)
        {
            uint32_t effectiveK =
                kPerPass_ - kOffset < phaseXK_
                    ? kPerPass_ - kOffset
                    : phaseXK_;
            CopyXToL1ZZ(
                transLT_, onesL1,
                static_cast<int64_t>(mAligned),
                static_cast<int64_t>(mAligned),
                kOffset, effectiveK);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        // === PRIME: seed pipelined event counters (consumed by first iteration) ===
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // L0 initially free
        SetFlag<HardEvent::FIX_M>(EVENT_ID0); // L0C initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2); // scale UB initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5); // second packed-scale UB slot
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6); // CopyOut buffer initially free
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); // aliased UB arena initially free
        SetFlag<HardEvent::V_M>(EVENT_ID1); // raw dequant tile initially free
        // Both B2 banks begin producer-owned. MTE2 fills one bank while M
        // consumes the other.
        ReleaseWeightBank(true);
        ReleaseWeightBank(false);


        int64_t passedTokenNum = 0;
        bool crossTileXPrefetched = false;
        bool crossTileScalePairPreloaded = false;
        // Public [Q,N] scales are shared across QBM batches. When all N
        // and Q fit, the persistent panel survives every M tile and batch.
        bool scalePanelCached = false;
        for (uint32_t groupIdx = 0; groupIdx < groupNum_; groupIdx++)
        {
            int64_t expertTokenNum = static_cast<int64_t>(groupTokensGm.GetValue(groupIdx));
            if (expertTokenNum <= 0)
                continue;


            int64_t iterTimes =
                (expertTokenNum + maxOneTurnToken - 1) / maxOneTurnToken;
            int64_t tailTokenNum =
                expertTokenNum - maxOneTurnToken * (iterTimes - 1);
            for (int64_t iter = 0; iter < iterTimes; iter++)
            {
                int64_t curTokenNum = (iter < iterTimes - 1) ? maxOneTurnToken : tailTokenNum;
                int64_t curTokenAligned = ((curTokenNum + ROWS_FOR_MMAD_MSD - 1) /
                                           ROWS_FOR_MMAD_MSD) *
                                          ROWS_FOR_MMAD_MSD;


                int64_t tokenGmOffset =
                    passedTokenNum + iter * maxOneTurnToken;
                uint64_t xBaseOffset = static_cast<uint64_t>(tokenGmOffset) * xCol_;

                // Consume the previous iteration's raw-tile release.  Phase X
                // itself is protected by V_MTE2(ID0).  Publish the selected
                // raw-UB ownership event after its last vector instruction.
                WaitFlag<HardEvent::V_M>(EVENT_ID1);

                // The UB arena must be producer-owned before Phase X. The
                // final scalar loop reads per-token scales directly from GM,
                // so there is no corresponding persistent UB DMA.
                if (!crossTileXPrefetched)
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

                uint32_t mAligned32 =
                    static_cast<uint32_t>(curTokenAligned);
                LocalTensor<int8_t> xHighL1 = xHighL1_.Get<int8_t>();
                LocalTensor<int8_t> xLowL1 = xLowL1_.Get<int8_t>();
                uint16_t m = static_cast<uint16_t>(curTokenAligned);
                uint16_t k4 = static_cast<uint16_t>(kPerPass_);

                // L0A holds resident H/L planes and one K256 all-4
                // correction image.
                LocalTensor<int4b_t> l0aBase = l0aBuf_.Get<int4b_t>();
                uint32_t l0aRegionElems = mAligned32 * kPerPass_;
                LocalTensor<int4b_t> l0aHigh = l0aBase;
                uint32_t residentL0APlaneElems =
                    mAligned32 * xCol_;
                uint32_t l0aPlaneStride = xCol_ <= 2048U
                    ? residentL0APlaneElems : l0aRegionElems;
                LocalTensor<int4b_t> l0aLow =
                    l0aBase[l0aPlaneStride];
                LocalTensor<int4b_t> l0aOnes =
                    l0aBase[l0aPlaneStride * 2U];

                // Direct B2 divides the 64-KiB allocation into two 32-KiB
                // ping/pong banks. A bank is either K128*N512/2 or
                // K64*N1024/2 packed bytes.
                LocalTensor<int4b_t> l0bWeight = l0bBuf_.Get<int4b_t>();
                constexpr uint32_t directB2BankElems =
                    128U * 512U;
                LocalTensor<int4b_t> l0bDirectPing = l0bWeight;
                LocalTensor<int4b_t> l0bDirectPong =
                    l0bWeight[directB2BankElems];

                // The carried pair belongs to cb0/q0-q1 only. It is cleared
                // after q0 consumes and compacts both packed slots.
                bool initialScalePairPreloaded =
                    crossTileScalePairPreloaded;
                crossTileScalePairPreloaded = false;


                // L0C component regions.
                uint32_t l0cRegionSize = mAligned32 * maxWeightColOneTurn;
                LocalTensor<int32_t> l0cLT = l0cBuf_.Get<int32_t>();
                LocalTensor<int32_t> l0cHigh = l0cLT;
                LocalTensor<int32_t> l0cLow = l0cLT[l0cRegionSize];
                // N1024 needs the exact two-plane allocation and folds the
                // correction into low.  A narrow head uses the otherwise
                // free third plane so consecutive Cube commands never
                // read-modify-write the same L0C address in one cycle.
                bool hasSeparateCorrectionPlane =
                    maxWeightColOneTurn <= 512U;
                LocalTensor<int32_t> l0cWColSum =
                    hasSeparateCorrectionPlane
                        ? l0cLT[l0cRegionSize * 2U]
                        : l0cLow;

                // === Phase X: decompose X into x_high/x_low int4b_t in L1 ===
                // K_ch<=512 uses one pass; larger channels use 512-wide
                // slices while retaining one full-K Mmad per channel.
                uint32_t l1ChSize = mAligned32 * (kPerPass_ / 2); // full K per ch in L1
                uint32_t kSlicesPerChannel =
                    (kPerPass_ + phaseXK_ - 1U) / phaseXK_;
                uint32_t totalPhases =
                    channelNum_ * kSlicesPerChannel;

                // Load the complete source image once for established K<=2048
                // shapes. K4096 is produced one adjacent channel pair at a
                // time so raw+H+L stays bounded to 16 KiB for physical M16.
                if (xCol_ > 2048U)
                {
                    uint32_t pairedChannels = channelNum_ & ~1U;
                    for (uint32_t firstChannel = 0U;
                         firstChannel < pairedChannels; firstChannel += 2U)
                    {
                        uint32_t sourceQOffset = firstChannel * kPerPass_;
                        DataCopy(
                            transLT_, xGm[xBaseOffset + sourceQOffset],
                            {static_cast<uint16_t>(curTokenNum),
                             static_cast<uint16_t>(512U /
                                 INT8_PER_BLOCK_MSD),
                             static_cast<uint16_t>((xCol_ - 512U) /
                                 INT8_PER_BLOCK_MSD), 0});
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                        DecomposeXInt8ThreePlanePairStack(
                            transLT_, static_cast<uint32_t>(curTokenNum),
                            trans2LT_, trans3LT_, 512U, 256U);
                        if (curTokenAligned > curTokenNum)
                        {
                            LocalTensor<int16_t> high16 =
                                trans2LT_.ReinterpretCast<int16_t>();
                            LocalTensor<int16_t> low16 =
                                trans3LT_.ReinterpretCast<int16_t>();
                            constexpr uint32_t packedI16PerSliceRow = 128U;
                            for (uint32_t row =
                                     static_cast<uint32_t>(curTokenNum);
                                 row < mAligned32; ++row)
                            {
                                Duplicate<int16_t>(
                                    high16[row * packedI16PerSliceRow],
                                    static_cast<int16_t>(0),
                                    packedI16PerSliceRow);
                                Duplicate<int16_t>(
                                    low16[row * packedI16PerSliceRow],
                                    PHASE_X_PACKED_PAD_MSD,
                                    packedI16PerSliceRow);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        CopyXToL1ZZ(
                            trans2LT_, xHighL1,
                            curTokenAligned, curTokenAligned,
                            sourceQOffset, 512U, xCol_);
                        CopyXToL1ZZ(
                            trans3LT_, xLowL1,
                            curTokenAligned, curTokenAligned,
                            sourceQOffset, 512U, xCol_);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                }
                else
                {
                // Paired producers read adjacent K256 groups and the Q3 tail
                // handles its final unpaired group without crossing a row.
                if (!crossTileXPrefetched)
                {
                    DataCopy(transLT_, xGm[xBaseOffset],
                             {static_cast<uint16_t>(curTokenNum),
                              static_cast<uint16_t>(
                                  xCol_ / INT8_PER_BLOCK_MSD),
                              0, 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                }
                crossTileXPrefetched = false;
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);


                uint32_t packedQ8RowStride = xCol_ / 2U;
                uint32_t pairedChannels = channelNum_ & ~1U;
                for (uint32_t firstChannel = 0U;
                     firstChannel < pairedChannels; firstChannel += 2U)
                {
                    uint32_t sourceQOffset =
                        firstChannel * kPerPass_;
                    uint32_t packedQOffset = sourceQOffset / 2U;
                    DecomposeXInt8ThreePlanePairStack(
                        transLT_[sourceQOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_[packedQOffset],
                        trans3LT_[packedQOffset],
                        xCol_, packedQ8RowStride);
                }
                if (pairedChannels != channelNum_)
                {
                    uint32_t tailSourceOffset =
                        pairedChannels * kPerPass_;
                    uint32_t tailPackedOffset =
                        tailSourceOffset / 2U;
                    DecomposeXInt8ThreePlaneSingleStack(
                        transLT_[tailSourceOffset],
                        static_cast<uint32_t>(curTokenNum),
                        trans2LT_[tailPackedOffset],
                        trans3LT_[tailPackedOffset],
                        xCol_, packedQ8RowStride);
                }

                // Materialize the complete physical M16 image.  A padded
                // x=0 row uses low=+7 in the radix-7 representation.
                if (curTokenAligned > curTokenNum)
                {
                    LocalTensor<int16_t> high16 =
                        trans2LT_.ReinterpretCast<int16_t>();
                    LocalTensor<int16_t> low16 =
                        trans3LT_.ReinterpretCast<int16_t>();
                    uint32_t packedI16PerFullRow = xCol_ / 4U;
                    for (uint32_t row =
                             static_cast<uint32_t>(curTokenNum);
                         row < mAligned32; row++)
                    {
                        uint32_t rowOffset =
                            row * packedI16PerFullRow;
                        Duplicate<int16_t>(
                            high16[rowOffset],
                            static_cast<int16_t>(0),
                            packedI16PerFullRow);
                        Duplicate<int16_t>(
                            low16[rowOffset],
                            PHASE_X_PACKED_PAD_MSD,
                            packedI16PerFullRow);
                    }
                    PipeBarrier<PIPE_V>();
                }

                // One contiguous source row now spans every Q channel. The
                // production uses independent 32-block H/L publications.
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyXToL1ZZ(
                    trans2LT_, xHighL1,
                    curTokenAligned, curTokenAligned,
                    0U, xCol_, xCol_);
                CopyXToL1ZZ(
                    trans3LT_, xLowL1,
                    curTokenAligned, curTokenAligned,
                    0U, xCol_, xCol_);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                }
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                // Consume the L0A ownership token left by initialization or
                // the previous M tile, then publish the complete resident
                // image before the first channel can address it.
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                if (xCol_ <= 2048U)
                {
                    LoadFullQ8PlaneToL0A(
                        xHighL1, mAligned32, l0aBase);
                    LoadFullQ8PlaneToL0A(
                        xLowL1, mAligned32,
                        l0aBase[residentL0APlaneElems]);
                    LoadXInt4ToL0A(
                        onesL1_.Get<int8_t>(), curTokenAligned,
                        l0aOnes);
                }
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::V_M>(EVENT_ID1); // Phase-X vector use of raw arena is done


                // === ColBatch loop (pipelined channel work + CopyOut) ===
                for (uint32_t colBatchIdx = 0; colBatchIdx < totalColBatch; colBatchIdx++)
                {
                    uint32_t curColCount =
                        (colBatchIdx + 1 < totalColBatch)
                            ? static_cast<uint32_t>(
                                  maxWeightColOneTurn)
                            : (weightCol_ -
                               colBatchIdx *
                                   static_cast<uint32_t>(
                                       maxWeightColOneTurn));
                    bool separateCorrectionL0c =
                        hasSeparateCorrectionPlane &&
                        curColCount < 64U;

                    // The normal direct-B2 path uses K64/N1024 or
                    // K128/N<=512 panels.  Narrow heads can select the
                    // conservative staged path below, in which case these
                    // direct-pass parameters are intentionally unused.
                    bool directWideK64 = curColCount == 1024U;
                    uint32_t directB2K =
                        directWideK64 ? 64U : 128U;
                    uint32_t directB2Passes =
                        directWideK64 ? 4U : 2U;
                    uint32_t directNStart =
                        colBatchIdx *
                        static_cast<uint32_t>(maxWeightColOneTurn);
                    bool scalePanelPending = false;
                    bool scalePanelOwned = false;
                    uint32_t scalePanelFirst = 0U;
                    uint32_t scalePanelRows = 0U;
                    const bool reuseScalePanel = scaleIsFp16Direct_ &&
                        totalColBatch == 1U && scalePanelCached;
                    // Double-buffer CopyOut: wait previous MTE3 to finish
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    if (scaleIsScalar_)
                    {
                        // One scalar applies to every channel and column.
                        // Broadcast directly into the compact FP32 consumer
                        // buffer instead of materializing Q*N packed GM
                        // entries in the adapter.
                        Duplicate<float>(
                            scaleFp32LT_, scalarScaleExpanded_,
                            curColCount);
                        PipeBarrier<PIPE_V>();
                        activeScaleFp32LT_ = scaleFp32LT_;
                    }
                    // Prime channel 0. Subsequent channels are loaded from
                    // inside the preceding channel while its Cube/V work runs.
                    if (!scaleIsScalar_ && !scaleIsFp32_ &&
                        !scaleIsFp16Direct_ &&
                        !(colBatchIdx == 0U &&
                          initialScalePairPreloaded))
                    {
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    uint64_t firstScaleOff =
                        static_cast<uint64_t>(groupIdx) *
                            channelNum_ * weightCol_ +
                        colBatchIdx * maxWeightColOneTurn;
                    DataCopy<uint64_t>(
                        scaleInt64LT_,
                        scaleGm[firstScaleOff],
                        curColCount);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                    }

                    // wL1 ping/pong at L1 level for channel overlap:
                    // Even channels use wL1Ping_, odd channels use wL1Pong_
                    // MTE2 prefetches into the OTHER buffer while Cube+V process current

                    for (uint32_t curChannel = 0; curChannel < channelNum_; curChannel++)
                    {
                        uint32_t residentChannelOffset =
                            curChannel * l0aRegionElems;
                        if (xCol_ <= 2048U)
                        {
                            l0aHigh = l0aBase[residentChannelOffset];
                            l0aLow = l0aBase[
                                residentL0APlaneElems +
                                residentChannelOffset];
                        }
                        else
                        {
                            l0aHigh = l0aBase;
                            l0aLow = l0aBase[l0aRegionElems];
                            l0aOnes = l0aBase[l0aRegionElems * 2U];
                        }
                        // === Matrix-side loads ===
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);    // L0 free from prev Mmad
                        if (xCol_ > 2048U)
                        {
                            LoadXInt4ToL0A(
                                xHighL1[residentChannelOffset / 2U],
                                curTokenAligned, l0aHigh);
                            LoadXInt4ToL0A(
                                xLowL1[residentChannelOffset / 2U],
                                curTokenAligned, l0aLow);
                            LoadXInt4ToL0A(
                                onesL1_.Get<int8_t>(),
                                curTokenAligned, l0aOnes);
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        // Start pass zero as soon as the ping B2 bank becomes
                        // producer-owned.  This MTE2 transfer overlaps the
                        // A-side MTE1 work queued immediately above.
                        WaitWeightBankFree(true);
                        if (directWideK64)
                        {
                            LoadWeightDirectK64ToL0B(
                                curChannel, directNStart,
                                static_cast<uint32_t>(groupIdx), 0U,
                                curColCount, l0bDirectPing);
                        }
                        else
                        {
                            LoadWeightDirectToL0B(
                                curChannel, colBatchIdx,
                                static_cast<uint32_t>(groupIdx), 0U,
                                curColCount, l0bDirectPing);
                        }
                        PublishWeightBank(true);

                        // === MTE2: scale load ‖ prefetch next-ch weight ===
                        if (scaleIsFp16Direct_)
                        {
                            if (curChannel % scalePanelChannels_ == 0U)
                            {
                                scalePanelFirst = curChannel;
                                const uint32_t remaining = channelNum_ - curChannel;
                                scalePanelRows = remaining < scalePanelChannels_
                                    ? remaining : scalePanelChannels_;
                                if (!reuseScalePanel)
                                {
                                    LoadScalePanel(curChannel, scalePanelRows,
                                        directNStart, curColCount);
                                    scalePanelPending = true;
                                    scalePanelOwned = true;
                                }
                            }
                            activeScaleFp16LT_ = scaleFp16LT_[
                                (curChannel - scalePanelFirst) * curColCount];
                            // Ready wait is deferred until Cube has been
                            // queued. Other channels only select a UB row;
                            // they introduce no V->MTE2 dependency.
                        }
                        else
                        if (!scaleIsScalar_ &&
                            (scaleIsFp32_ || scaleIsFp16Direct_))
                        {
                            // Native scale paths load the public [K/256,N]
                            // tile directly into its consumer buffer. This
                            // avoids the O(Q*N) scalar adapter and the 4x
                            // uint64 carrier footprint of FP16 input.
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            uint32_t sourceScaleGroup =
                                curChannel /
                                channelsPerSourceScaleGroup_;
                            uint64_t sourceScaleOff =
                                static_cast<uint64_t>(
                                    sourceScaleGroup) * weightCol_ +
                                colBatchIdx * maxWeightColOneTurn;
                            if (scaleIsFp16Direct_)
                            {
                                DataCopy<half>(
                                    scaleFp16LT_,
                                    scaleGmFp16[sourceScaleOff],
                                    curColCount);
                            }
                            else
                            {
                                DataCopy<float>(
                                    scaleFp32LT_,
                                    scaleGmFp32[sourceScaleOff],
                                    curColCount);
                            }
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                            if (scaleIsFp16Direct_)
                            {
                                Muls<half>(
                                    scaleFp16LT_, scaleFp16LT_,
                                    static_cast<half>(256.0f), curColCount);
                                activeScaleFp16LT_ = scaleFp16LT_;
                            }
                            else
                            {
                                Muls<float>(
                                    scaleFp32LT_, scaleFp32LT_,
                                    256.0f, curColCount);
                                activeScaleFp32LT_ = scaleFp32LT_;
                            }
                            PipeBarrier<PIPE_V>();
                        }
                        else if (!scaleIsScalar_)
                        {
                        bool scalePairLeader =
                            (curChannel & 1U) == 0U;
                        if (scalePairLeader)
                        {
                            // Even q is always resident in the packed ping
                            // slot. If q+1 exists, load it into packed pong and
                            // compact both destinations. The default publishes
                            // one V_S edge; the FP16 no-V_S schedule keeps the
                            // producer and consumer on the legacy V pipe.
                            WaitFlag<HardEvent::MTE2_V>(
                                EVENT_ID4);
                            bool hasScalePair =
                                curChannel + 1U < channelNum_;
                            if (hasScalePair)
                            {
                                if (!(colBatchIdx == 0U &&
                                      curChannel == 0U &&
                                      initialScalePairPreloaded))
                                {
                                WaitFlag<HardEvent::V_MTE2>(
                                    EVENT_ID5);
                                uint64_t oddScaleOff =
                                    (static_cast<uint64_t>(
                                         groupIdx) *
                                         channelNum_ +
                                     curChannel + 1U) *
                                        weightCol_ +
                                    colBatchIdx *
                                        maxWeightColOneTurn;
                                DataCopy<uint64_t>(
                                    scaleInt64PongLT_,
                                    scaleGm[oddScaleOff],
                                    curColCount);
                                SetFlag<HardEvent::MTE2_V>(
                                    EVENT_ID6);
                                }
                                // The entire producer and its later FP16
                                // Cast consumer use legacy V instructions.
                                // Queue the odd packed-scale dependency
                                // between the two compactions so V program
                                // order replaces the old V-to-scalar drain.
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64LT_,
                                    scaleFp32LT_);
                                WaitFlag<HardEvent::MTE2_V>(
                                    EVENT_ID6);
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64PongLT_,
                                    scaleFp32PongLT_);
                                // The consumer uses a separate compact
                                // FP32 slot, so packed pong is dead here.
                                SetFlag<HardEvent::V_MTE2>(
                                    EVENT_ID5);
                                if (colBatchIdx == 0U &&
                                    curChannel == 0U)
                                    initialScalePairPreloaded = false;
                            }
                            else
                            {
                                CompactScalePairReduceFp32To(
                                    curColCount,
                                    scaleInt64LT_,
                                    scaleFp32LT_);
                            }
                            // The consumer uses a separate compact FP32
                            // slot.  The early-FP16 path aliases its live
                            // scale into packed ping and releases it only
                            // after DequantAndAccumulateScalarFp16 finishes.
                            SetFlag<HardEvent::V_MTE2>(
                                EVENT_ID2);
                            activeScaleFp32LT_ =
                                scaleFp32LT_;
                        }
                        else
                        {
                            // The preceding even channel already compacted
                            // and published this odd channel's scales. Use its
                            // second compact slot and prepare q+1 in packed
                            // ping for the next pair.
                            activeScaleFp32LT_ =
                                scaleFp32PongLT_;
                            if (curChannel + 1U < channelNum_)
                            {
                                WaitFlag<HardEvent::V_MTE2>(
                                    EVENT_ID2);
                                uint64_t nextEvenScaleOff =
                                    (static_cast<uint64_t>(
                                         groupIdx) *
                                         channelNum_ +
                                     curChannel + 1U) *
                                        weightCol_ +
                                    colBatchIdx *
                                        maxWeightColOneTurn;
                                DataCopy<uint64_t>(
                                    scaleInt64LT_,
                                    scaleGm[nextEvenScaleOff],
                                    curColCount);
                                SetFlag<HardEvent::MTE2_V>(
                                    EVENT_ID4);
                            }
                        }
                        }




                        // === Cube: C_high=x_high*W, C_low=x_low*W,
                        // plus the wColSum correction plane. ===
                        // Full K_ch per pass, curColCount for partial last CB
                        uint16_t nCur = static_cast<uint16_t>(curColCount);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0); // L0A/L0B loaded
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0); // previous Fixpipe released L0C

                        // Reconstruct the same K256 dot products in direct
                        // K64 or K128 passes. While M consumes bank p, MTE2
                        // fills bank p+1. Each pass also accumulates its
                        // radix-7 correction product into low.
                        for (uint32_t directPass = 0U;
                             directPass < directB2Passes; directPass++)
                        {
                            bool directPing =
                                (directPass & 1U) == 0U;
                            LocalTensor<int4b_t> directWeight =
                                directPing
                                    ? l0bDirectPing
                                    : l0bDirectPong;
                            WaitWeightBankReady(directPing);

                            if (directPass + 1U < directB2Passes
                               )
                            {
                                bool nextDirectPing =
                                    ((directPass + 1U) & 1U) == 0U;
                                LocalTensor<int4b_t> nextDirectWeight =
                                    nextDirectPing
                                        ? l0bDirectPing
                                        : l0bDirectPong;
                                WaitWeightBankFree(nextDirectPing);
                                if (directWideK64)
                                {
                                    LoadWeightDirectK64ToL0B(
                                        curChannel, directNStart,
                                        static_cast<uint32_t>(groupIdx),
                                        directPass + 1U, curColCount,
                                        nextDirectWeight);
                                }
                                else
                                {
                                    LoadWeightDirectToL0B(
                                        curChannel, colBatchIdx,
                                        static_cast<uint32_t>(groupIdx),
                                        directPass + 1U, curColCount,
                                        nextDirectWeight);
                                }
                                PublishWeightBank(nextDirectPing);
                            }


                            uint32_t directAOffset =
                                directPass * mAligned32 * directB2K;
                            LocalTensor<int4b_t> directHigh =
                                l0aHigh[directAOffset];
                            LocalTensor<int4b_t> directLow =
                                l0aLow[directAOffset];
                            LocalTensor<int4b_t> directOnes =
                                l0aOnes[directAOffset];
                            bool firstDirectPass = directPass == 0U;
                            mad_s4(
                                (__cc__ int *)l0cHigh.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directHigh.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false,
                                firstDirectPass, firstDirectPass);
                            mad_s4(
                                (__cc__ int *)l0cLow.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directLow.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false,
                                firstDirectPass, firstDirectPass);
                            LocalTensor<int32_t> correctionDst =
                                separateCorrectionL0c
                                    ? l0cWColSum : l0cLow;
                            mad_s4(
                                (__cc__ int *)correctionDst.GetPhyAddr(),
                                reinterpret_cast<__ca__ void *>(
                                    directOnes.GetPhyAddr()),
                                reinterpret_cast<__cb__ void *>(
                                    directWeight.GetPhyAddr()),
                                m, static_cast<uint16_t>(directB2K),
                                nCur, 0, false,
                                separateCorrectionL0c && firstDirectPass,
                                separateCorrectionL0c && firstDirectPass);

                            ReleaseWeightBank(directPing);
                        }
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // L0 free for next ch load
                        SetFlag<HardEvent::M_FIX>(EVENT_ID3); // completed L0C tile

                        if (scalePanelPending)
                        {
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                            Muls<half>(scaleFp16LT_, scaleFp16LT_,
                                static_cast<half>(256.0f),
                                scalePanelRows * curColCount);
                            PipeBarrier<PIPE_V>();
                            scalePanelPending = false;
                            if (totalColBatch == 1U &&
                                scalePanelRows == channelNum_)
                                scalePanelCached = true;
                        }

                        // === Dequant: radix-7 subtracts the corrected low
                        // image because (low-7)*W == -r*W. ===
                        // Overlaps with MTE2 next-channel weight prefetch
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID3); // Mmad done

                        DequantAndAccumulateScalarFp16(
                            static_cast<uint32_t>(curTokenNum),
                            static_cast<uint32_t>(curTokenAligned),
                            curColCount, curChannel == 0U,
                            curChannel + 1U == channelNum_,
                            tokenGmOffset,
                            l0cHigh, l0cLow, l0cWColSum,
                            separateCorrectionL0c);
                        if (scaleIsFp16Direct_)
                        {
                            if (scalePanelOwned &&
                                curChannel + 1U == scalePanelFirst + scalePanelRows)
                            {
                                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                scalePanelOwned = false;
                            }
                        }
                        else
                        if (!scaleIsScalar_ &&
                            (scaleIsFp32_ || scaleIsFp16Direct_))
                        {
                            // Dequant has consumed the direct scale tile; the
                            // next channel may now overwrite its UB slot.
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        }
                    } // channel



                    // The final channel already applied per-token scaling
                    // and copied the FP16 accumulator into this raw arena.
                    LocalTensor<half> copyOutBuf =
                        fp32OutputLT_.ReinterpretCast<half>();

                    // Only the final column batch ends the M tile. Find its
                    // immediate successor in logical token order, return the
                    // aliased arena to MTE2, and queue that X read before the
                    // current MTE3 output.  Zero-token experts do not change
                    // the token offset and are skipped.
                    if (colBatchIdx + 1U == totalColBatch)
                    {
                        bool hasNextTile = false;
                        int64_t nextTokenOffset = 0;
                        uint32_t nextTokenRows = 0U;
                        uint32_t nextGroupIndex = groupIdx;
                        if (iter + 1 < iterTimes)
                        {
                            hasNextTile = true;
                            nextTokenOffset =
                                tokenGmOffset + maxOneTurnToken;
                            nextTokenRows = static_cast<uint32_t>(
                                iter + 2 < iterTimes
                                    ? maxOneTurnToken : tailTokenNum);
                        }
                        else
                        {
                            nextTokenOffset =
                                passedTokenNum + expertTokenNum;
                            for (uint32_t nextGroup = groupIdx + 1U;
                                 nextGroup < groupNum_; nextGroup++)
                            {
                                int64_t nextExpertTokens =
                                    static_cast<int64_t>(
                                        groupTokensGm.GetValue(nextGroup));
                                if (nextExpertTokens > 0)
                                {
                                    hasNextTile = true;
                                    nextGroupIndex = nextGroup;
                                    nextTokenRows = static_cast<uint32_t>(
                                        nextExpertTokens < maxOneTurnToken
                                            ? nextExpertTokens
                                            : maxOneTurnToken);
                                    break;
                                }
                            }
                        }
                        // Cross-tile X carry was qualified on N512 and wider
                        // projections.  On narrow heads the output tail is
                        // too short to provide useful overlap, and carrying
                        // MTE2_V state across the boundary makes the N32 path
                        // needlessly fragile.  Use the ordinary serialized
                        // Phase-X prologue for all sub-N512 tiles.
                        if (hasNextTile && xCol_ <= 2048U &&
                            weightCol_ >= 512U)
                        {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            DataCopy(
                                transLT_,
                                xGm[static_cast<uint64_t>(
                                    nextTokenOffset) * xCol_],
                                {static_cast<uint16_t>(nextTokenRows),
                                 static_cast<uint16_t>(
                                     xCol_ / INT8_PER_BLOCK_MSD),
                                 0, 0});
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                            crossTileXPrefetched = true;


                            // Both packed-scale slots are producer-owned after
                            // the outgoing tile's final channel. Carry their
                            // normal ready edges into successor cb0/q0.
                            if (!scaleIsScalar_ && !scaleIsFp32_ &&
                                !scaleIsFp16Direct_ &&
                                channelNum_ >= 2U)
                            {
                                uint32_t nextScaleColCount =
                                    totalColBatch > 1U
                                        ? static_cast<uint32_t>(
                                              maxWeightColOneTurn)
                                        : weightCol_;
                                uint64_t nextScaleBase =
                                    static_cast<uint64_t>(nextGroupIndex) *
                                    channelNum_ * weightCol_;
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                                DataCopy<uint64_t>(
                                    scaleInt64LT_, scaleGm[nextScaleBase],
                                    nextScaleColCount);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                                DataCopy<uint64_t>(
                                    scaleInt64PongLT_,
                                    scaleGm[
                                        nextScaleBase + weightCol_],
                                    nextScaleColCount);
                                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                                crossTileScalePairPreloaded = true;
                            }
                        }
                    }

                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                    // CopyOut: standard DataCopy UB->GM (ND format)
                    uint16_t blockCount =
                        static_cast<uint16_t>(curTokenNum);
                    uint16_t blockLen =
                        static_cast<uint16_t>(curColCount / 16);
                    uint16_t srcStride = 0;
                    uint16_t dstStride = static_cast<uint16_t>(
                        (weightCol_ - curColCount) / 16);
                    DataCopyParams copyOutParams = {blockCount, blockLen,
                                                    srcStride, dstStride};
                    DataCopy(yGm[tokenGmOffset * weightCol_ +
                                 colBatchIdx * maxWeightColOneTurn],
                             copyOutBuf, copyOutParams);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    // Drain before the shared output/accumulation storage is
                    // reused by the next column batch.
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                } // colBatch
                if (!crossTileXPrefetched)
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            } // iter

            passedTokenNum += expertTokenNum;
        } // group

        // === DRAIN: consume outstanding events ===
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        // A full channel pass returns both ping/pong banks to MTE2 ownership.
        // Consume both tokens before returning so repeated QuantBatchMatmul
        // invocations cannot inherit stale direct-B2 event state.
        WaitWeightBankFree(true);
        WaitWeightBankFree(false);

    }

    // Weight B2 ping/pong ownership. Event 0 remains reserved for activation
    // L0A ownership.
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::WaitWeightBankFree(bool ping)
    {
        auto id = ping ? EVENT_ID2 : EVENT_ID3;
        WaitFlag<HardEvent::M_MTE2>(id);
    }
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::ReleaseWeightBank(bool ping)
    {
        auto id = ping ? EVENT_ID2 : EVENT_ID3;
        SetFlag<HardEvent::M_MTE2>(id);
    }
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::PublishWeightBank(bool ping)
    {
        auto id = ping ? EVENT_ID2 : EVENT_ID3;
        SetFlag<HardEvent::MTE2_M>(id);
    }
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::WaitWeightBankReady(bool ping)
    {
        auto id = ping ? EVENT_ID2 : EVENT_ID3;
        WaitFlag<HardEvent::MTE2_M>(id);
    }

    // ============================================================
    // DecomposeX — 8-op V-pipe: int8 X -> x_high, x_low int4b_t
    //
    // Phase A: And(xSrc, 0x0F) -> xLowDst (extract low nibble BEFORE xSrc is overwritten)
    // Phase B: Cast(int8->half) -> Muls(1/16) -> Adds(-15/32) -> Cast(half->int4b_t, NONE) -> xHighDst
    // Phase C: Cast(And_result->half) -> Adds(-8) -> Cast(half->int4b_t, NONE) -> xLowDst
    //
    // CRITICAL: xSrc (transLT_) is overwritten by Phase B step 2 (Muls).
    // Phase A must extract low nibbles first. Phase C uses transLT_ as
    // half scratch so xHighDst (trans2LT_) is preserved.
    //
    // Input: xSrc [count] int8 in UB (= transLT_, will be overwritten)
    // Output: xHighDst [count/2] bytes (int4b_t packed pairs, in trans2LT_)
    // xLowDst [count/2] bytes (int4b_t packed pairs, centered [-8,7], in trans3LT_)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::DecomposeX(
        LocalTensor<int8_t> xSrc, uint32_t count,
        LocalTensor<int8_t> xHighDst, LocalTensor<int8_t> xLowDst)
    {
        // --- Phase A: extract low nibble while xSrc is still valid ---
        LocalTensor<int16_t> dst16 = xLowDst.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> src16 = xSrc.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> mask16 = maskLT_.ReinterpretCast<int16_t>();
        And(dst16, src16, mask16, count / 2);
        PipeBarrier<PIPE_V>();
        // --- Phase B: x_high (3 ops) ---
        LocalTensor<half> halfTmp = xHighDst.ReinterpretCast<half>();
        LocalTensor<half> halfDiv = xSrc.ReinterpretCast<half>();
        Cast(halfTmp, xSrc, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Muls(halfDiv, halfTmp, static_cast<half>(0.0625), count);
        PipeBarrier<PIPE_V>();
        Adds(halfDiv, halfDiv, static_cast<half>(-0.46875), count);
        PipeBarrier<PIPE_V>();
        LocalTensor<int4b_t> highOut = xHighDst.ReinterpretCast<int4b_t>();
        Cast(highOut, halfDiv, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        // --- Phase C: x_low (3 ops) ---
        Cast(halfDiv, xLowDst, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Adds(halfDiv, halfDiv, static_cast<half>(-8.0), count);
        PipeBarrier<PIPE_V>();
        LocalTensor<int4b_t> lowOut = xLowDst.ReinterpretCast<int4b_t>();
        Cast(lowOut, halfDiv, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    // Exact K256 integer producer for x = 16*high + low + 8:
    //
    //   high = arithmetic_shift_right(x, 4)
    //   low  = (x & 15) - 8
    //
    // Process two rows per scope iteration. vdintlv places the even lanes of
    // both source registers in one register and the odd lanes in the other;
    // merging those nibbles therefore writes two adjacent 128-byte packed-I4
    // rows with one store. The odd-row tail masks the second packed row.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::DecomposeXInt8ThreePlanePack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        constexpr uint32_t PACKED_ROW_BYTES = CHANNEL_K / 2U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg0;
            MicroAPI::RegTensor<int8_t> srcReg1;
            MicroAPI::RegTensor<int8_t> highReg0;
            MicroAPI::RegTensor<int8_t> highReg1;
            MicroAPI::RegTensor<int8_t> lowReg0;
            MicroAPI::RegTensor<int8_t> lowReg1;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg packedStoreMask;

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row += 2U)
            {
                uint32_t rowOffset =
                    static_cast<uint32_t>(row) * CHANNEL_K;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg0, srcAddr + rowOffset);
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg1, srcAddr + rowOffset + CHANNEL_K);

                MicroAPI::ShiftRights(
                    highReg0, srcReg0,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::ShiftRights(
                    highReg1, srcReg1,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    lowReg0, srcReg0, nibbleMaskReg, allB8);
                MicroAPI::And(
                    lowReg1, srcReg1, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg0, lowOffsetReg, lowReg0, allB8);
                MicroAPI::Sub(
                    lowReg1, lowOffsetReg, lowReg1, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg0, highReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                uint32_t packedStoreBytes =
                    row + 1U < rowCount
                        ? PACKED_ROW_BYTES * 2U
                        : PACKED_ROW_BYTES;
                packedStoreMask =
                    MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr +
                        static_cast<uint32_t>(row) *
                            PACKED_ROW_BYTES,
                    packedReg, packedStoreMask);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg0, lowReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                packedStoreBytes =
                    row + 1U < rowCount
                        ? PACKED_ROW_BYTES * 2U
                        : PACKED_ROW_BYTES;
                packedStoreMask =
                    MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr +
                        static_cast<uint32_t>(row) *
                            PACKED_ROW_BYTES,
                    packedReg, packedStoreMask);
            }
        }
    }

    // Full-Q8 row-major producer. Two adjacent K256 groups from the same
    // source row form one contiguous 256-byte packed-I4 segment. This is the
    // validated Q-pair DeInterleave contract and avoids any compact-to-
    // strided UB publication boundary.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::DecomposeXInt8ThreePlanePairStack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst,
        uint32_t sourceRowStride,
        uint32_t packedRowStride)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg0;
            MicroAPI::RegTensor<int8_t> srcReg1;
            MicroAPI::RegTensor<int8_t> highReg0;
            MicroAPI::RegTensor<int8_t> highReg1;
            MicroAPI::RegTensor<int8_t> lowReg0;
            MicroAPI::RegTensor<int8_t> lowReg1;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row++)
            {
                uint32_t rowOffset =
                    static_cast<uint32_t>(row) * sourceRowStride;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg0, srcAddr + rowOffset);
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg1, srcAddr + rowOffset + CHANNEL_K);

                MicroAPI::ShiftRights(
                    highReg0, srcReg0,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::ShiftRights(
                    highReg1, srcReg1,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    lowReg0, srcReg0, nibbleMaskReg, allB8);
                MicroAPI::And(
                    lowReg1, srcReg1, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg0, lowOffsetReg, lowReg0, allB8);
                MicroAPI::Sub(
                    lowReg1, lowOffsetReg, lowReg1, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg0, highReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr +
                        static_cast<uint32_t>(row) *
                            packedRowStride,
                    packedReg, allB8);

                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg0, lowReg1);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr +
                        static_cast<uint32_t>(row) *
                            packedRowStride,
                    packedReg, allB8);
            }
        }
    }

    // Odd-Q tail for the full-row Phase-X layout. Pack one K256 channel per
    // source row into 128 bytes while preserving the complete-X source stride
    // and complete-plane destination stride. A zero second register lets the
    // same vdintlv packing contract as the paired path produce the first
    // packed half without reading a nonexistent neighboring channel.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::DecomposeXInt8ThreePlaneSingleStack(
        LocalTensor<int8_t> xSrc, uint32_t rowCount,
        LocalTensor<int8_t> xHighDst,
        LocalTensor<int8_t> xLowDst,
        uint32_t sourceRowStride,
        uint32_t packedRowStride)
    {
        constexpr uint32_t CHANNEL_K = 256U;
        constexpr uint32_t PACKED_ROW_BYTES = CHANNEL_K / 2U;
        __ubuf__ int8_t *srcAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xSrc.GetPhyAddr());
        __ubuf__ int8_t *highAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xHighDst.GetPhyAddr());
        __ubuf__ int8_t *lowAddr =
            reinterpret_cast<__ubuf__ int8_t *>(
                xLowDst.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int8_t> srcReg;
            MicroAPI::RegTensor<int8_t> zeroReg;
            MicroAPI::RegTensor<int8_t> highReg;
            MicroAPI::RegTensor<int8_t> lowReg;
            MicroAPI::RegTensor<int8_t> evenReg;
            MicroAPI::RegTensor<int8_t> oddReg;
            MicroAPI::RegTensor<int8_t> packedReg;
            MicroAPI::RegTensor<int8_t> nibbleMaskReg;
            MicroAPI::RegTensor<int8_t> lowOffsetReg;
            MicroAPI::MaskReg allB8 =
                MicroAPI::CreateMask<
                    uint8_t, MicroAPI::MaskPattern::ALL>();
            uint32_t packedStoreBytes = PACKED_ROW_BYTES;
            MicroAPI::MaskReg packedStoreMask =
                MicroAPI::UpdateMask<uint8_t>(packedStoreBytes);

            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                zeroReg, static_cast<int8_t>(0), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                nibbleMaskReg, static_cast<int8_t>(15), allB8);
            MicroAPI::Duplicate<
                int8_t, MicroAPI::MaskMergeMode::ZEROING>(
                lowOffsetReg, PHASE_X_LOW_OFFSET_MSD, allB8);

            for (uint16_t row = 0U;
                 row < static_cast<uint16_t>(rowCount); row++)
            {
                uint32_t sourceOffset =
                    static_cast<uint32_t>(row) * sourceRowStride;
                uint32_t packedOffset =
                    static_cast<uint32_t>(row) * packedRowStride;
                MicroAPI::DataCopy<
                    int8_t, MicroAPI::LoadDist::DIST_NORM>(
                    srcReg, srcAddr + sourceOffset);

                MicroAPI::ShiftRights(
                    highReg, srcReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::And(
                    highReg, highReg, nibbleMaskReg, allB8);
                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, highReg, zeroReg);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    highAddr + packedOffset,
                    packedReg, packedStoreMask);

                MicroAPI::And(
                    lowReg, srcReg, nibbleMaskReg, allB8);
                MicroAPI::Sub(
                    lowReg, lowOffsetReg, lowReg, allB8);
                MicroAPI::DeInterleave<int8_t>(
                    evenReg, oddReg, lowReg, zeroReg);
                MicroAPI::And(
                    evenReg, evenReg, nibbleMaskReg, allB8);
                MicroAPI::And(
                    oddReg, oddReg, nibbleMaskReg, allB8);
                MicroAPI::ShiftLefts(
                    oddReg, oddReg,
                    static_cast<int16_t>(4), allB8);
                MicroAPI::Or(
                    packedReg, evenReg, oddReg, allB8);
                MicroAPI::DataCopy<
                    int8_t,
                    MicroAPI::StoreDist::DIST_NORM_B8>(
                    lowAddr + packedOffset,
                    packedReg, packedStoreMask);
            }
        }
    }



    // ============================================================
    // CopyXToL1ZZ — UB(linear int4b_t) -> L1(ZZ fractal) per-row scatter (MTE3)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::CopyXToL1ZZ(
        LocalTensor<int8_t> ubSrc, LocalTensor<int8_t> l1Dst,
        int64_t curTokenNum, int64_t curTokenAligned,
        uint32_t kOffset, uint32_t effectiveK,
        uint32_t l1FullK)
    {
        uint32_t kThis = effectiveK > 0 ? effectiveK : kPerPass_;
        uint32_t kFull = l1FullK > 0 ? l1FullK : kPerPass_;
        uint32_t i4BytesPerRow = kThis / 2;
        uint32_t i4FullBytesPerRow = kFull / 2;
        uint16_t zzBlkCount = static_cast<uint16_t>(
            i4BytesPerRow / INT8_PER_BLOCK_MSD);
        DataCopyParams zzScatterP = {zzBlkCount, 1, 0,
                                     static_cast<uint16_t>(ROWS_FOR_MMAD_MSD - 1)};
        uint32_t kFractalOffset =
            (kOffset / 64U) * INT8_PER_FRAC_MSD;

        int32_t zzTurns = static_cast<int32_t>(
            (curTokenAligned + ROWS_FOR_MMAD_MSD - 1) / ROWS_FOR_MMAD_MSD);

        for (int32_t t = 0; t < zzTurns; t++)
        {
            int32_t curRowNum = (t < zzTurns - 1)
                                    ? static_cast<int32_t>(ROWS_FOR_MMAD_MSD)
                                    : static_cast<int32_t>(curTokenNum - ROWS_FOR_MMAD_MSD * t);
            if (curRowNum <= 0)
                curRowNum = 0;
            for (int32_t r = 0; r < curRowNum; r++)
            {
                uint32_t ubOff = (t * ROWS_FOR_MMAD_MSD + r) * i4BytesPerRow;
                uint32_t l1Off =
                    t * ROWS_FOR_MMAD_MSD * i4FullBytesPerRow +
                    r * INT8_PER_BLOCK_MSD + kFractalOffset;
                DataCopy(l1Dst[l1Off], ubSrc[ubOff], zzScatterP);
            }
        }
    }

    // Produce the complete radix-7 H/L image after the caller has acquired
    // MTE2_V(ID5).  Publication stops at L1: the consumer deliberately keeps
    // the L1->L0A transfer at the next tile boundary so the current tile can
    // finish using its resident L0A image.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::ProducePhaseXToL1AfterXReady(
        uint32_t curTokenNum, uint32_t curTokenAligned)
    {
        uint32_t packedQ8RowStride = xCol_ / 2U;
        uint32_t pairedChannels = channelNum_ & ~1U;
        for (uint32_t firstChannel = 0U;
             firstChannel < pairedChannels; firstChannel += 2U)
        {
            uint32_t sourceQOffset = firstChannel * kPerPass_;
            uint32_t packedQOffset = sourceQOffset / 2U;
            DecomposeXInt8ThreePlanePairStack(
                transLT_[sourceQOffset], curTokenNum,
                trans2LT_[packedQOffset],
                trans3LT_[packedQOffset],
                xCol_, packedQ8RowStride);
        }
        if (pairedChannels != channelNum_)
        {
            uint32_t tailSourceOffset =
                pairedChannels * kPerPass_;
            uint32_t tailPackedOffset = tailSourceOffset / 2U;
            DecomposeXInt8ThreePlaneSingleStack(
                transLT_[tailSourceOffset], curTokenNum,
                trans2LT_[tailPackedOffset],
                trans3LT_[tailPackedOffset],
                xCol_, packedQ8RowStride);
        }

        // A padded x=0 row is H=0,L=+7 for x=16H-L+7.
        if (curTokenAligned > curTokenNum)
        {
            LocalTensor<int16_t> high16 =
                trans2LT_.ReinterpretCast<int16_t>();
            LocalTensor<int16_t> low16 =
                trans3LT_.ReinterpretCast<int16_t>();
            uint32_t packedI16PerFullRow = xCol_ / 4U;
            for (uint32_t row = curTokenNum;
                 row < curTokenAligned; row++)
            {
                uint32_t rowOffset = row * packedI16PerFullRow;
                Duplicate<int16_t>(
                    high16[rowOffset],
                    static_cast<int16_t>(0),
                    packedI16PerFullRow);
                Duplicate<int16_t>(
                    low16[rowOffset],
                    PHASE_X_PACKED_PAD_MSD,
                    packedI16PerFullRow);
            }
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        LocalTensor<int8_t> xHighL1 = xHighL1_.Get<int8_t>();
        LocalTensor<int8_t> xLowL1 = xLowL1_.Get<int8_t>();
        CopyXToL1ZZ(
            trans2LT_, xHighL1,
            curTokenAligned, curTokenAligned,
            0U, xCol_, xCol_);
        CopyXToL1ZZ(
            trans3LT_, xLowL1,
            curTokenAligned, curTokenAligned,
            0U, xCol_, xCol_);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
    }

    // ============================================================
    // LoadXInt4ToL0A — L1[ZZ](int4b_t) -> L0A via LoadData (MTE1)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::LoadXInt4ToL0A(
        LocalTensor<int8_t> xL1, int64_t curTokenAligned,
        LocalTensor<int4b_t> l0aDst)
    {
        LocalTensor<int4b_t> srcI4 = xL1.ReinterpretCast<int4b_t>();

        int32_t turns = static_cast<int32_t>(
            (curTokenAligned + ROWS_FOR_MMAD_MSD - 1) / ROWS_FOR_MMAD_MSD);
        uint32_t kBytes = kPerPass_ / 2;
        uint8_t kFracs = static_cast<uint8_t>(
            kBytes * ROWS_FOR_MMAD_MSD / INT8_PER_FRAC_MSD);
        for (int32_t i = 0; i < turns; i++)
        {
            uint32_t srcOff = i * ROWS_FOR_MMAD_MSD * kBytes;
            uint32_t dstOff = i * ROWS_FOR_MMAD_MSD * kBytes;

            LoadData(l0aDst[dstOff * 2], srcI4[srcOff * 2],
                     {0, kFracs, 1, 0, 0, false, 0});
        }
    }

    // Load one complete Q8 high or low plane. Phase X stores the eight
    // channel images consecutively in L1, so one 32-fractal transfer
    // preserves their per-channel K256 offsets in resident L0A.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::LoadFullQ8PlaneToL0A(
        LocalTensor<int8_t> xL1, uint32_t alignedRows,
        LocalTensor<int4b_t> l0aDst)
    {
        LocalTensor<int4b_t> srcI4 =
            xL1.ReinterpretCast<int4b_t>();
        uint32_t packedBytes =
            alignedRows * xCol_ / 2U;
        uint8_t fractals = static_cast<uint8_t>(
            packedBytes / INT8_PER_FRAC_MSD);
        LoadData(l0aDst, srcI4,
                 {0, fractals, 1, 0, 0, false, 0});
    }


    // ============================================================
    // PrefetchWeightToL1 — GM -> L1 directly (MTE2, no UB staging)
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::PrefetchWeightToL1(
        uint32_t curChannel, uint32_t colBatch, uint32_t groupIdx,
        LocalTensor<int8_t> wL1)
    {
        uint32_t totalNG = weightCol_ / 16;
        uint32_t ngStart = colBatch * maxWeightColOneTurn / 16;
        uint32_t ngCount = maxWeightColOneTurn / 16;
        // Clamp ngCount for partial last colBatch
        if (ngStart + ngCount > totalNG)
        {
            ngCount = totalNG - ngStart;
        }
        uint32_t kfStart = curChannel * (weightK_ / 64);
        uint32_t kfCount = kPerPass_ / 64;

        uint16_t blockCount = static_cast<uint16_t>(kfCount);
        uint16_t blockLen = static_cast<uint16_t>(ngCount * 16);
        uint16_t srcStride = static_cast<uint16_t>(totalNG * 16 - blockLen);

        uint64_t wGmOffset = static_cast<uint64_t>(groupIdx) * xCol_ * weightCol_ / 2 +
                             static_cast<uint64_t>(kfStart * totalNG + ngStart) * 512;

        DataCopyParams params = {blockCount, blockLen, srcStride, 0};
        DataCopy<int8_t>(wL1, weightGm[wGmOffset], params);
    }

    // ============================================================
    // LoadWeightToL0B — L1 -> L0B via LoadData (MTE1), int4b_t
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::LoadWeightToL0B(
        LocalTensor<int8_t> wL1, LocalTensor<int4b_t> l0bDst,
        uint32_t curColCount)
    {
        LocalTensor<int4b_t> srcI4 = wL1.ReinterpretCast<int4b_t>();
        uint32_t totalBytes = kPerPass_ * curColCount / 2;
        uint8_t totalFracs = static_cast<uint8_t>(totalBytes / INT8_PER_FRAC_MSD);
        if (totalFracs == 0)
            totalFracs = 1;
        LoadData(l0bDst, srcI4,
                 {0, totalFracs, 1, 0, 0, false, 0});
    }

    // Load one compact K128 half of a staged K256 I4ZN image from L1 into
    // one 32-KiB B2 bank. PrefetchWeightToL1 stores the four K64 source rows
    // contiguously in L1, so each adjacent K64 pair is a contiguous K128
    // payload even when the selected N batch is smaller than physical N.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::LoadWeightK128FromL1ToL0B(
        LocalTensor<int8_t> wL1, uint32_t directPass,
        uint32_t curColCount, LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K128 = 128U;
        LocalTensor<int4b_t> srcI4 =
            wL1.ReinterpretCast<int4b_t>();
        uint32_t passElems = K128 * curColCount;
        uint32_t passBytes = passElems / 2U;
        uint8_t totalFracs = static_cast<uint8_t>(
            passBytes / INT8_PER_FRAC_MSD);
        if (totalFracs == 0U)
            totalFracs = 1U;
        LoadData(l0bDst, srcI4[directPass * passElems],
                 {0, totalFracs, 1, 0, 0, false, 0});
    }

    // Load one K128 packed-I4ZN pass directly from GM into B2. Partial-N
    // batches occupy two K64 source spans separated by the unselected N
    // groups, so their exact compact B2 image requires two loads. A full-N
    // pass has contiguous K64 spans and can use one repeat sequence.
    template <bool isZN>
    __aicore__ inline uint32_t
    QBMA8W4Core<isZN>::DirectB2K128LoadCommandCount(
        uint32_t curColCount)
    {
        (void)curColCount;
        return 2U;
    }

    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::LoadWeightDirectToL0B(
        uint32_t curChannel, uint32_t colBatch,
        uint32_t groupIdx, uint32_t directPass,
        uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        constexpr uint32_t K64_PER_PASS = 2U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart =
            colBatch * maxWeightColOneTurn / 16U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t firstK64 = directPass * K64_PER_PASS;

        LoadData2DParams directParams;
        directParams.startIndex = 0U;
        directParams.repeatTimes =
            static_cast<uint8_t>(ngCount);
        directParams.srcStride = 1U;
        directParams.dstGap = 0U;
        directParams.ifTranspose = false;

        LocalTensor<int8_t> l0bBytes =
            l0bDst.ReinterpretCast<int8_t>();
        for (uint32_t localK64 = 0U;
             localK64 < K64_PER_PASS; localK64++)
        {
            uint32_t kfStart =
                curChannel * (weightK_ / K64) +
                firstK64 + localK64;
            uint64_t gmOffset =
                static_cast<uint64_t>(groupIdx) *
                    xCol_ * weightCol_ / 2U +
                static_cast<uint64_t>(
                    kfStart * totalNG + ngStart) *
                    INT8_PER_FRAC_MSD;
            uint32_t b2ByteOffset =
                localK64 * ngCount * INT8_PER_FRAC_MSD;
            {
                LoadData<int8_t>(l0bBytes[b2ByteOffset], weightGm[gmOffset], directParams);
            }
        }
    }


    // Load one real I4ZN K64 span at an arbitrary N start.  At N1024 the
    // 64 adjacent N fractals occupy exactly one 32-KiB B2 bank, so the
    // complete pass is published by one LoadData2D command without changing
    // the model's packed-weight representation.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::LoadWeightDirectK64ToL0B(
        uint32_t curChannel, uint32_t nStart,
        uint32_t groupIdx, uint32_t k64Pass,
        uint32_t curColCount,
        LocalTensor<int4b_t> l0bDst)
    {
        constexpr uint32_t K64 = 64U;
        uint32_t totalNG = weightCol_ / 16U;
        uint32_t ngStart = nStart / 16U;
        uint32_t ngCount = curColCount / 16U;
        uint32_t kfStart =
            curChannel * (weightK_ / K64) + k64Pass;
        uint64_t gmOffset =
            static_cast<uint64_t>(groupIdx) *
                xCol_ * weightCol_ / 2U +
            static_cast<uint64_t>(kfStart * totalNG + ngStart) *
                INT8_PER_FRAC_MSD;

        LoadData2DParams params;
        params.startIndex = 0U;
        params.repeatTimes = static_cast<uint8_t>(ngCount);
        params.srcStride = 1U;
        params.dstGap = 0U;
        params.ifTranspose = false;
        {
            LoadData<int8_t>(l0bDst.ReinterpretCast<int8_t>(), weightGm[gmOffset], params);
        }
    }


    // ============================================================
    // FixpipeToVector — Ascend310B has no direct FIX_V event, so order the
    // vector consumer through M.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::FixpipeToVector()
    {
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        SetFlag<HardEvent::M_V>(EVENT_ID0);
        WaitFlag<HardEvent::M_V>(EVENT_ID0);
    }

    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::ReleaseRawFromVector()
    {
        SetFlag<HardEvent::V_M>(EVENT_ID1);
    }

    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::SignalScaleCompactVs()
    {
    }

    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::WaitScaleCompactVs()
    {
    }

    // CompactScaleFp32To — extract fp32 low halves from packed uint64 scales.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::CompactScaleFp32To(
        uint32_t curColCount,
        LocalTensor<uint64_t> packedScale,
        LocalTensor<float> compactScale)
    {
        LocalTensor<float> scalePacked =
            packedScale.ReinterpretCast<float>();
        // Each int64 scale is two B32 lanes:
        //   [scale.low32, sign-extension/unused high32].
        // A B32 deinterleave loads two vector registers and returns the even
        // and odd halves.  Storing only the even register therefore performs
        // the complete compaction without a Gather predicate or offset table.
        __ubuf__ uint32_t *dstAddr =
            reinterpret_cast<__ubuf__ uint32_t *>(
                compactScale.GetPhyAddr());
        __ubuf__ uint32_t *srcAddr =
            reinterpret_cast<__ubuf__ uint32_t *>(
                scalePacked.GetPhyAddr());
        constexpr uint32_t B32_PER_VREG =
            AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);
        uint32_t remaining = curColCount;
        uint16_t repeatTimes = static_cast<uint16_t>(
            (curColCount + B32_PER_VREG - 1U) /
            B32_PER_VREG);
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> evenReg;
            MicroAPI::RegTensor<uint32_t> oddReg;
            // The dav-l300 implementation of the dual DINTLV helper lowers
            // to vdintlv(dst0, dst1, dst0, dst1).  Keep its sources and
            // destinations distinct to remove that four-operand alias.
            MicroAPI::RegTensor<uint32_t> firstSrcReg;
            MicroAPI::RegTensor<uint32_t> secondSrcReg;
            MicroAPI::MaskReg validMask;
            for (uint16_t repeat = 0; repeat < repeatTimes;
                 repeat++)
            {
                validMask =
                    MicroAPI::UpdateMask<uint32_t>(remaining);
                uint32_t srcOffset =
                    static_cast<uint32_t>(repeat) *
                    2U * B32_PER_VREG;
                MicroAPI::DataCopy<
                    uint32_t,
                    MicroAPI::LoadDist::DIST_NORM>(
                    firstSrcReg, srcAddr + srcOffset);
                MicroAPI::DataCopy<
                    uint32_t,
                    MicroAPI::LoadDist::DIST_NORM>(
                    secondSrcReg,
                    srcAddr + srcOffset + B32_PER_VREG);
                MicroAPI::DeInterleave<uint32_t>(
                    evenReg, oddReg,
                    firstSrcReg, secondSrcReg);
                MicroAPI::DataCopy(
                    dstAddr +
                        static_cast<uint32_t>(repeat) *
                            B32_PER_VREG,
                    evenReg, validMask);
            }
        }

        PipeBarrier<PIPE_V>();
    }

    // Compact packed [scale, unused] B32 pairs without crossing vector
    // producer families.  Each 64-lane source repeat produces 32 adjacent
    // FP32 scales in a separate destination buffer.  The packed scale ABI
    // supplies a zero unused lane, so scale + 0.0f preserves the FP32 value.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::CompactScalePairReduceFp32To(
        uint32_t curColCount,
        LocalTensor<uint64_t> packedScale,
        LocalTensor<float> compactScale)
    {
        constexpr uint32_t PAIR_REDUCE_MASK = 64U;
        constexpr uint32_t COMPACT_PER_REPEAT =
            PAIR_REDUCE_MASK / 2U;
        constexpr uint8_t DST_BLOCK_STRIDE = 1U;
        constexpr uint8_t SRC_BLOCK_STRIDE = 1U;
        constexpr uint8_t SRC_REPEAT_STRIDE = 8U;

        LocalTensor<float> packedFloat =
            packedScale.ReinterpretCast<float>();
        uint32_t packedFloatCount = curColCount * 2U;
        uint32_t fullRepeats =
            packedFloatCount / PAIR_REDUCE_MASK;
        uint32_t tailCount =
            packedFloatCount % PAIR_REDUCE_MASK;

        if (fullRepeats > 0U)
        {
            PairReduceSum<float>(
                compactScale, packedFloat,
                static_cast<int32_t>(fullRepeats),
                static_cast<int32_t>(PAIR_REDUCE_MASK),
                DST_BLOCK_STRIDE, SRC_BLOCK_STRIDE,
                SRC_REPEAT_STRIDE);
        }
        if (tailCount > 0U)
        {
            uint32_t srcOffset =
                fullRepeats * PAIR_REDUCE_MASK;
            uint32_t dstOffset =
                fullRepeats * COMPACT_PER_REPEAT;
            PairReduceSum<float>(
                compactScale[dstOffset], packedFloat[srcOffset],
                1, static_cast<int32_t>(tailCount),
                DST_BLOCK_STRIDE, SRC_BLOCK_STRIDE,
                SRC_REPEAT_STRIDE);
        }
        PipeBarrier<PIPE_V>();
        // Scalar Fixpipe emits Ch/16 and corrected Cl/256.  Restore the
        // channel scale by the inverse power of two so that
        //   (Ch/16 + Cl/256) * (scale*256)
        // is exactly the intended 16*Ch + Cl reconstruction before FP16
        // rounding.  Keep this work behind the pair's existing V_S publish.
        Muls<float>(
            compactScale, compactScale,
            256.0f, curColCount);
        PipeBarrier<PIPE_V>();
    }

    // Compact two adjacent quantization-channel scale tiles. The active
    // production schedule invokes CompactScalePairReduceFp32To directly and
    // relies on legacy V-pipe program order.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::CompactScalePairFp32(
        uint32_t curColCount,
        LocalTensor<uint64_t> firstPackedScale,
        LocalTensor<uint64_t> secondPackedScale)
    {
        // The caller has already launched secondPackedScale on MTE2. Compact
        // the first tile while that transfer runs, then consume its ready
        // event before the second tile's vector loads.
        CompactScalePairReduceFp32To(
            curColCount, firstPackedScale,
            scaleFp32LT_);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        CompactScalePairReduceFp32To(
            curColCount, secondPackedScale,
            scaleFp32PongLT_);
        SignalScaleCompactVs();
    }

    // ============================================================
    // ScaleNzFp32 — multiply a row-major fp32 tile by its N-column scales.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::ScaleNzFp32(
        uint16_t mTurns, uint16_t nGroups, LocalTensor<float> data)
    {
        uint32_t rows = static_cast<uint32_t>(mTurns) * 16U;
        uint32_t cols = static_cast<uint32_t>(nGroups) * 16U;
        for (uint32_t row = 0; row < rows; row++)
        {
            uint32_t rowOffset = row * cols;
            Mul(data[rowOffset], data[rowOffset],
                activeScaleFp32LT_, cols);
        }
    }

    // ============================================================
    // CopyRawFromL0C — batch one complete NZ component into the raw
    // int32 UB tile. The caller owns the following vector operation and
    // publishes the selected raw-UB release after its last read.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::CopyRawFromL0C(
        uint16_t mTurns, uint16_t nGroups,
        LocalTensor<int32_t> l0c, bool releaseL0c)
    {
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);

        FixpipeParams<int32_t> fixpipeParams;
        fixpipeParams.nSize =
            static_cast<uint16_t>(nGroups * 16U);
        fixpipeParams.mSize =
            static_cast<uint16_t>(mTurns * 16U);
        // Source Z-tile stride is in C0 units. With NZ2ND enabled,
        // dstStride is the number of int32 elements in an ND row.
        fixpipeParams.srcStride = fixpipeParams.mSize;
        fixpipeParams.dstStride = fixpipeParams.nSize;
        fixpipeParams.nz2ndEnable = true;

        Fixpipe<int32_t, int32_t>(
            tmpInt32LT_, l0c, fixpipeParams);

        if (releaseL0c)
        {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }

        FixpipeToVector();
    }

    template <bool isZN>
    __aicore__ inline uint64_t
    QBMA8W4Core<isZN>::DeqScalarBits(float scale)
    {
        union
        {
            float f;
            uint32_t u;
        } value;
        value.f = scale;
        return static_cast<uint64_t>(value.u);
    }


    // Scalar-DEQ epilogue. The sign-free identity uses
    //   (Ch/16 + (Cl + 8*sum(W))/256) * (weightScale*256).
    // The compact scale is restored before its default V_S publication. The
    // FP16 no-V_S variant instead relies on legacy V-pipe program order.
    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::DequantAndAccumulateScalarFp16(
        uint32_t curTokenNum, uint32_t curTokenAligned,
        uint32_t curColCount,
        bool isFirstChannel, bool isFinalChannel,
        int64_t tokenGmOffset,
        LocalTensor<int32_t> l0cHigh,
        LocalTensor<int32_t> l0cLow,
        LocalTensor<int32_t> l0cCorrection,
        bool separateCorrection)
    {
        constexpr float HIGH_DEQ_SCALE = 0.0625f;
        constexpr float LOW_DEQ_SCALE = 0.00390625f;
        uint32_t alignedElems =
            curTokenAligned * curColCount;
        uint32_t validElems =
            curTokenNum * curColCount;

        // One int32 raw tile has exactly enough bytes for two FP16 tiles.
        LocalTensor<half> highHalf =
            tmpInt32LT_.ReinterpretCast<half>();
        LocalTensor<half> lowHalf =
            highHalf[alignedElems];
        LocalTensor<half> correctionHalf =
            lowHalf[alignedElems];

        FixpipeParams<int32_t> deqParams;
        deqParams.nSize =
            static_cast<uint16_t>(curColCount);
        // Cube leaves L0C M16-pitched. Request just the useful rows here,
        // while retaining the physical source pitch.
        deqParams.mSize =
            static_cast<uint16_t>(curTokenNum);
        deqParams.srcStride =
            static_cast<uint16_t>(curTokenAligned);
        deqParams.dstStride = deqParams.nSize;
        deqParams.nz2ndEnable = true;

        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
        uint64_t highDeqBits =
            DeqScalarBits(HIGH_DEQ_SCALE);
        deqParams.quantParams = {
            QuantMode_t::DEQF16, highDeqBits};
        SetFixpipePreQuantFlag(highDeqBits);
        PipeBarrier<PIPE_FIX>();
        Fixpipe<half, int32_t>(highHalf, l0cHigh, deqParams);
        FixpipeToVector();

        // The destinations are disjoint, so the raw-arena token can return
        // immediately before launching the low-component Fixpipe.
        SetFlag<HardEvent::V_M>(EVENT_ID1);
        WaitFlag<HardEvent::V_M>(EVENT_ID1);
        SetFlag<HardEvent::M_FIX>(EVENT_ID4);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
        uint64_t lowDeqBits =
            DeqScalarBits(LOW_DEQ_SCALE);
        deqParams.quantParams = {
            QuantMode_t::DEQF16, lowDeqBits};
        SetFixpipePreQuantFlag(lowDeqBits);
        PipeBarrier<PIPE_FIX>();
        Fixpipe<half, int32_t>(lowHalf, l0cLow, deqParams);
        if (!separateCorrection)
        {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        FixpipeToVector();

        if (separateCorrection)
        {
            // The narrow Cube path writes L*W and -7*W into disjoint L0C
            // planes.  Transfer the correction only after the low result is
            // complete, then combine the two FP16 images in UB.  Releasing
            // L0C here (rather than after low) keeps all three planes live
            // until their sole consumers have finished.
            SetFlag<HardEvent::V_M>(EVENT_ID1);
            WaitFlag<HardEvent::V_M>(EVENT_ID1);
            SetFlag<HardEvent::M_FIX>(EVENT_ID4);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
            // Match the full-width high/low transfers above.
            Fixpipe<half, int32_t>(
                correctionHalf, l0cCorrection, deqParams);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            FixpipeToVector();
            Add<half>(
                lowHalf, lowHalf, correctionHalf, validElems);
            PipeBarrier<PIPE_V>();
        }

        // Radix-7 stores -r*W in the corrected low component, so reconstruct
        // the original dot product with subtraction.
        Sub<half>(
            highHalf, highHalf, lowHalf,
            validElems);
        PipeBarrier<PIPE_V>();

        // Direct FP16 K256 scale is already in the numerical consumer form.
        // Other scale ABIs retain the established compact FP32 -> FP16 cast.
        LocalTensor<half> channelScaleHalf;
        if (scaleIsFp16Direct_)
        {
            channelScaleHalf = activeScaleFp16LT_;
        }
        else
        {
            channelScaleHalf = lowHalf;
            Cast(channelScaleHalf, activeScaleFp32LT_,
                 RoundMode::CAST_NONE, curColCount);
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<half> channelAccumHalf =
            fp32OutputLT_.ReinterpretCast<half>();
        for (uint32_t row = 0U; row < curTokenNum; row++)
        {
            uint32_t rowOffset = row * curColCount;
            if (isFirstChannel)
            {
                Mul<half>(
                    channelAccumHalf[rowOffset],
                    highHalf[rowOffset],
                    channelScaleHalf, curColCount);
            }
            else
            {
                MulAddDst(
                    channelAccumHalf[rowOffset],
                    highHalf[rowOffset],
                    channelScaleHalf, curColCount);
            }
        }
        PipeBarrier<PIPE_V>();

        if (isFinalChannel)
        {
            for (uint32_t row = 0U; row < curTokenNum; row++)
            {
                uint32_t rowOffset = row * curColCount;
                half tokenScale = perTokenScaleIsScalar_
                    ? perTokenScaleGm.GetValue(0U)
                    : perTokenScaleGm.GetValue(tokenGmOffset + row);
                Muls<half>(
                    channelAccumHalf[rowOffset],
                    channelAccumHalf[rowOffset],
                    tokenScale, curColCount);
            }
            PipeBarrier<PIPE_V>();

            // Copyout reads the persistent accumulator directly.  This frees
            // the aliased raw/Phase-X arena for successor X before MTE3
            // drains the current output.
        }

        ReleaseRawFromVector();
    }

    template <bool isZN>
    __aicore__ inline void
    QBMA8W4Core<isZN>::AccumulateCombinedInt32(
        uint32_t curTokenAligned, uint32_t curColCount,
        bool isFirstChannel)
    {
        uint16_t mTurns = static_cast<uint16_t>(
            curTokenAligned / ROWS_FOR_MMAD_MSD);
        uint16_t nGroups =
            static_cast<uint16_t>(curColCount / 16U);
        uint32_t tileElems = curTokenAligned * curColCount;

        Cast(tmpAccumFp32LT_, tmpAccumInt32LT_,
             RoundMode::CAST_NONE, tileElems);
        PipeBarrier<PIPE_V>();
        ScaleNzFp32(mTurns, nGroups, tmpAccumFp32LT_);
        PipeBarrier<PIPE_V>();

        if (isFirstChannel)
        {
            Adds<float>(fp32OutputLT_, tmpAccumFp32LT_,
                        0.0f, tileElems);
        }
        else
        {
            Add<float>(fp32OutputLT_, fp32OutputLT_,
                       tmpAccumFp32LT_, tileElems);
        }
        PipeBarrier<PIPE_V>();
    }

    // ============================================================
    // DequantAndAccumulateMSD
    //
    // combined = 16*C_high + C_low + 8*C_weight_sum.
    // ============================================================
    template <bool isZN>
    __aicore__ inline void QBMA8W4Core<isZN>::DequantAndAccumulateMSD(
        uint32_t curTokenAligned, uint32_t curColCount,
        bool isFirstChannel,
        LocalTensor<int32_t> l0cHigh, LocalTensor<int32_t> l0cLow,
        LocalTensor<int32_t> l0cWColSum)
    {
        uint16_t mTurns = static_cast<uint16_t>(
            curTokenAligned / ROWS_FOR_MMAD_MSD);
        uint16_t nGroups =
            static_cast<uint16_t>(curColCount / 16U);
        uint32_t tileElems = curTokenAligned * curColCount;

        CopyRawFromL0C(
            mTurns, nGroups, l0cHigh, false);
        Muls<int32_t>(
            tmpAccumInt32LT_, tmpInt32LT_,
            static_cast<int32_t>(16), tileElems);
        ReleaseRawFromVector();

        CopyRawFromL0C(
            mTurns, nGroups, l0cLow,
            true);
        Add<int32_t>(
            tmpAccumInt32LT_, tmpAccumInt32LT_,
            tmpInt32LT_, tileElems);
        ReleaseRawFromVector();

        (void)l0cWColSum;

        AccumulateCombinedInt32(
            curTokenAligned, curColCount,
            isFirstChannel);
    }

} // namespace QBM_A8W4_CORE
