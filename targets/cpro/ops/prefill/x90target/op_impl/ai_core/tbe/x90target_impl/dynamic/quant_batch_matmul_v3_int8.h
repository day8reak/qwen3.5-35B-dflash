/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#pragma once

#include "quant_batch_matmul_v3_utils.h"
#include "quant_batch_matmul_v3_tiling_data.h"

/*!
 * \file quant_batch_matmul_v3_int8.h
 * \brief Production INT8 x INT8 quantized matmul for Ascend310B4.
 *
 * Computes Y = (X1 @ X2) * scale [* perTokenScale].
 * X1 is ND int8, X2 is ZN int8, and Y is ND fp16.
 *
 * The production path is fixed to the best fully verified configuration:
 * - double-buffered Phase-X GM -> UB -> L1 conversion to turn-major ZZ;
 * - ping/pong full-K weight tiles with early GM -> L1 prefetch;
 * - split-K Mmad into int32 L0C;
 * - batched 16 x 16 Fixpipe transfers followed by full-tile fp32 dequant;
 * - fused one-group NZ -> ND and per-token fp16 multiplication;
 * - precise hard-event dependencies; the measured Q=1 path has no PIPE_ALL
 *   barriers.
 *
 * Active event map:
 * - M_MTE1 / MTE1_M (ID0): L0A/L0B ownership.
 * - FIX_M (ID0) / M_FIX (ID3): L0C ownership.
 * - FIX_M (ID1) + M_V (ID0): Fixpipe -> vector proxy.
 * - V_M (ID0) + M_FIX (ID4): delayed vector -> Fixpipe UB hand-off.
 * - MTE2_MTE1 (ID1): weight L1 readiness.
 * - MTE1_MTE2 (ID0): alternate weight tile can be overwritten.
 * - MTE2_V / V_MTE2 (ID3): per-token and aliased workspace ownership.
 * - MTE2_V (ID5), MTE3_V (ID7), V_MTE3 (ID0),
 *   MTE3_MTE1 (ID0): Phase-X pipeline.
 * - MTE3_V (ID6): output copy completion.
 */

namespace QBM
{
    constexpr uint32_t K0_N0 = CUBE_K0_INT8 * CUBE_N0; // 512 = ZN fractal tile bytes
    class QBMInt8Compute
    {
    public:
        // ============================================================
        // Init
        // ============================================================
        __aicore__ inline void Init(
            GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR y,
            const QBMTilingData *tilingData, TPipe *tPipe)
        {
            pipe_ = tPipe;
            const QBMParams *p = &tilingData->params;
            coreIdx_ = GetBlockIdx();
            batch_ = p->batch;
            M_ = p->M;
            K_ = p->K;
            N_ = p->N;
            baseM_ = p->maxOneTurnToken;
            baseN_ = p->maxWeightColOneTurn;
            hasPertoken_ = p->hasPertoken;
            Q_ = p->quantGroupNum;
            if (Q_ == 0)
                Q_ = 1;
            Kq_ = K_ / Q_;
            baseK_ = p->baseK;
            if (baseK_ == 0 || baseK_ > Kq_)
                baseK_ = Kq_;
            kPasses_ = (Kq_ + baseK_ - 1) / baseK_;
            isPerTensor_ = p->isPerTensor;
            kHalf_ = (K_ % 64 == 0) ? K_ / 2 : K_;
            // Precomputed strides (avoid repeated multiply/divide in hot loops)
            N1_ = N_ / CUBE_N0;
            // Blocked ZN: compute from N1_ (avoids tiling struct layout dependency)
            constexpr uint32_t BLOCKED_ZN_NG = 4080;
            weightBlockN1_ = (N1_ > BLOCKED_ZN_NG) ? BLOCKED_ZN_NG : 0;
            K1q_ = Kq_ / CUBE_K0_INT8;
            baseNG_ = baseN_ / CUBE_N0;
            baseKFracs_ = baseK_ / CUBE_K0_INT8;
            kSize0_ = Min(baseK_, Kq_);
            kf0_ = kSize0_ / CUBE_K0_INT8;
            MK_ = static_cast<uint64_t>(M_) * K_;
            MN_ = static_cast<uint64_t>(M_) * N_;
            // One physical X2 batch contains all Q K-groups, not just one Kq slice.
            x2FracTotal_ = static_cast<uint64_t>(N1_) *
                           (K_ / CUBE_K0_INT8) * K0_N0;
            wGmChStride_ = static_cast<uint64_t>(K1q_) * N1_ * K0_N0;
            l0aKpStride_ = baseKFracs_ * CUBE_K0_INT8 * CUBE_M0;
            xBlkLen_ = kHalf_ / UB_BLOCK_SIZE;
            xSrcStr_ = (K_ - kHalf_) / UB_BLOCK_SIZE;
            zzKHBlocks_ = xBlkLen_;
            l1TurnStride_ = CUBE_M0 * K_;
            zzM0KHalf_ = CUBE_M0 * kHalf_;
            x1Gm_.SetGlobalBuffer((__gm__ int8_t *)x1);
            x2Gm_.SetGlobalBuffer((__gm__ int8_t *)x2);
            yGm_.SetGlobalBuffer((__gm__ half *)y);
            scaleGmFp16_.SetGlobalBuffer((__gm__ half *)scale);
            pertokenGm_.SetGlobalBuffer((__gm__ half *)pertokenScale);
            // Hoist the scalar scale out of the hot loop.
            scaleScalar_ = isPerTensor_
                               ? static_cast<float>(scaleGmFp16_.GetValue(0))
                               : 1.0f;
            singleWeightBuffer_ =
                (Q_ == 1U) && (p->singleWeightBuffer != 0U);

            // L0 buffers
            pipe_->InitBuffer(l0aBuf_, 65536);
            pipe_->InitBuffer(l0bBuf_, 65536);
            pipe_->InitBuffer(l0cBuf_, 131072);
            // L1 buffers: xL1 (ZZ fractal), wL1 ping/pong (ZN fractal)
            uint32_t mAligned = AlignUp(baseM_, CUBE_M0);
            uint32_t xL1Size = mAligned * K_;
            uint32_t wL1Size = Kq_ * baseN_;
            pipe_->InitBuffer(xL1Buf_, xL1Size);
            pipe_->InitBuffer(wL1Ping_, wL1Size);
            if (!singleWeightBuffer_)
                pipe_->InitBuffer(wL1Pong_, wL1Size);
            // ── UB layout (with bank padding to avoid UB bank conflicts) ──
            //
            // Persistent (live across all colBatches):
            // foPing/foPong [M_a*Nb*2] fp16 output double-buffer
            // pertokenLT [M_a] fp16 per-token scale
            //
            // Workspace (Phase X and Phase D aliased at same UB offset):
            // Phase X: xPingLT [M_a*K/2], xPongLT [M_a*K/2]
            // Phase D: dequantScratchLT [M_a*Nb*2] (channel accumulation +
            //          per-token broadcast)
            //          res_i32Tile [M_a*Nb*4]
            constexpr uint64_t UB_BANK_PAD = 256;
            uint64_t singleFoSize = static_cast<uint64_t>(mAligned) * baseN_ * sizeof(half);
            uint64_t offFoPong = singleFoSize + UB_BANK_PAD;
            uint64_t offPt = offFoPong + singleFoSize + UB_BANK_PAD;
            uint32_t ptSize =
                AlignUp(mAligned * static_cast<uint32_t>(sizeof(half)), 32U);
            uint64_t offWs = offPt + ptSize + UB_BANK_PAD;
            // Match the xPingLT_/xPongLT_ views exactly, including their bank
            // pad.
            uint32_t halfXSize = AlignUp(
                static_cast<uint32_t>(mAligned * kHalf_), 32U);
            uint64_t phaseXSize =
                (kHalf_ < K_)
                    ? (2ULL * halfXSize + UB_BANK_PAD)
                    : static_cast<uint64_t>(halfXSize);
            uint64_t offResI32InWs = singleFoSize + UB_BANK_PAD;
            // Keep one raw int32 slot per output element so every batched
            // 16 x 16 Fixpipe transfer has a distinct destination.
            uint64_t resTileElems =
                static_cast<uint64_t>(mAligned) * baseN_;
            uint64_t resTileSize = resTileElems * sizeof(int32_t);
            uint64_t phaseDSize = offResI32InWs + resTileSize;
            uint64_t wsSize = (phaseXSize > phaseDSize) ? phaseXSize : phaseDSize;
            pipe_->InitBuffer(ubBuf_, static_cast<uint32_t>(offWs + wsSize));
            // Persistent UB tensors
            foPing_ = ubBuf_.GetWithOffset<half>(
                mAligned * baseN_, 0);
            foPong_ = ubBuf_.GetWithOffset<half>(
                mAligned * baseN_, static_cast<int64_t>(offFoPong));
            pertokenLT_ = ubBuf_.GetWithOffset<half>(
                ptSize / sizeof(half), static_cast<int64_t>(offPt));
            // Phase X workspace tensors (freed after Phase X completes)
            xPingLT_ = ubBuf_.GetWithOffset<int8_t>(
                halfXSize, static_cast<int64_t>(offWs));
            if (kHalf_ < K_)
            {
                xPongLT_ = ubBuf_.GetWithOffset<int8_t>(
                    halfXSize, static_cast<int64_t>(offWs + halfXSize + UB_BANK_PAD));
            }
            // Phase D workspace tensors (aliased with Phase X workspace)
            // dequantScratchLT_: channel accumulation + per-token pre-broadcast
            // (dual use, no conflict)
            dequantScratchLT_ = ubBuf_.GetWithOffset<half>(
                mAligned * baseN_, static_cast<int64_t>(offWs));
            res_i32Tile_ = ubBuf_.GetWithOffset<int32_t>(
                static_cast<uint32_t>(resTileElems),
                static_cast<int64_t>(offWs + offResI32InWs));
        }
        // ============================================================
        // Process
        // ============================================================
        __aicore__ inline void Process()
        {
            if (coreIdx_ != 0)
                return;
            uint32_t totalMTiles = (M_ + baseM_ - 1) / baseM_;
            uint32_t totalColBatch = (N_ + baseN_ - 1) / baseN_;
            uint32_t totalWork = batch_ * totalMTiles * totalColBatch;
            uint32_t myStart = 0;
            uint32_t myEnd = totalWork;
            // === PRIME: seed pipelined event counters ===
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0); // L0 initially free
            SetFlag<HardEvent::FIX_M>(EVENT_ID0); // L0C initially free
            SetFlag<HardEvent::MTE3_V>(EVENT_ID6); // CopyOut buffer initially free
            // V -> FIX has no hardware event. The vector epilogue publishes
            // "my UB reads are complete" here; the next Mmad waits on it, and
            // the next Fixpipe is ordered behind that Mmad through M_FIX.
            SetFlag<HardEvent::V_M>(EVENT_ID0);

            // Phase X and the dequant epilogue alias the same UB arena. This
            // token owns that arena and also covers pertokenLT_ when present.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            // Invariant across all mTile and colBatch iterations
            LocalTensor<int8_t> xL1 = xL1Buf_.Get<int8_t>();
            LocalTensor<int8_t> l0a = l0aBuf_.Get<int8_t>();
            LocalTensor<int8_t> l0b = l0bBuf_.Get<int8_t>();
            LocalTensor<int32_t> l0c = l0cBuf_.Get<int32_t>();
            half scatterOne = static_cast<half>(1.0f);
            uint32_t scatterDstRS = baseNG_;
            uint32_t workIdx = myStart;
            while (workIdx < myEnd)
            {
                // The previous mTile's final V instruction has released every
                // Phase-D view aliased by xPingLT_/xPongLT_. MTE2 may now
                // overwrite that arena for Phase X without draining M/FIX/MTE3.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                uint32_t bmIdx = workIdx / totalColBatch;
                uint32_t cbStart = workIdx % totalColBatch;
                uint32_t batchIdx = bmIdx / totalMTiles;
                uint32_t mTileIdx = bmIdx % totalMTiles;
                uint32_t bmGroupEnd = (bmIdx + 1) * totalColBatch;
                uint32_t cbEnd = Min(myEnd, bmGroupEnd) - bmIdx * totalColBatch;
                uint32_t mStart = mTileIdx * baseM_;
                uint32_t mSize = Min(baseM_, M_ - mStart);
                uint32_t mAligned = AlignUp(mSize, CUBE_M0);
                // GM base offsets: X1[b,0,0], X2[b,0,0,0,0], Y[b,0,0]
                uint64_t x1BatchOff = batchIdx * MK_;
                uint64_t x2BatchOff = batchIdx * x2FracTotal_;
                uint64_t yBatchOff = batchIdx * MN_;
                // MTE2: pertoken[b*M+mStart..+mSize] GM→UB (once per mTile, before Phase X)
                uint32_t ptOff = batchIdx * M_ + mStart;
                if (hasPertoken_ == 1U)
                {
                    DataCopyParams pertokenCopyParams = {
                        1,
                        static_cast<uint16_t>(mSize * sizeof(half)),
                        0,
                        0};
                    DataCopyPadParams pertokenPadParams = {false, 0, 0, 0};
                    DataCopyPad(
                        pertokenLT_, pertokenGm_[ptOff],
                        pertokenCopyParams, pertokenPadParams);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                // === Phase X: X1[b, mStart..mEnd, 0..K] GM→UB→L1(ZZ fractal) ===
                // Unrolled 2 K-halves: ping=X1[..,0..K/2], pong=X1[..,K/2..K]
                uint64_t xGmBase = x1BatchOff +
                                   static_cast<uint64_t>(mStart) * K_;
                // MTE2: X1[b, mStart..mEnd, 0..K/2] GM→UB ping
                DataCopy(xPingLT_, x1Gm_[xGmBase],
                         {static_cast<uint16_t>(mSize), static_cast<uint16_t>(xBlkLen_), static_cast<uint16_t>(xSrcStr_), 0});
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                // --- kHalf=0: V zero-pad + MTE3 scatter ping → L1 ‖ MTE2 load pong ---
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                if (mSize < mAligned)
                {
                    // V-pipe: zero-pad trailing rows [mSize..mAligned) with 0
                    uint32_t padStart = mSize * kHalf_;
                    uint32_t padCount = (mAligned - mSize) * kHalf_;
                    Duplicate<int16_t>(xPingLT_.ReinterpretCast<int16_t>()[padStart / 2],
                                       static_cast<int16_t>(0), padCount / 2);
                    PipeBarrier<PIPE_V>();
                }
                if (kHalf_ < K_)
                {
                    // MTE2: X1[b, mStart..mEnd, K/2..K] GM→UB pong
                    DataCopy(xPongLT_, x1Gm_[xGmBase + kHalf_],
                             {static_cast<uint16_t>(mSize), static_cast<uint16_t>(xBlkLen_), static_cast<uint16_t>(xSrcStr_), 0});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                ScatterZZToL1(mAligned, 0, xPingLT_);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                // --- kHalf=1: V zero-pad + MTE3 scatter pong → L1 ‖ MTE2 load pertoken ---
                if (kHalf_ < K_)
                {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                    if (mSize < mAligned)
                    {
                        // V-pipe: zero-pad trailing rows in pong buffer
                        uint32_t padStart = mSize * kHalf_;
                        uint32_t padCount = (mAligned - mSize) * kHalf_;
                        Duplicate<int16_t>(xPongLT_.ReinterpretCast<int16_t>()[padStart / 2],
                                           static_cast<int16_t>(0), padCount / 2);
                        PipeBarrier<PIPE_V>();
                    }
                    // MTE3: scatter pong UB(ND) → L1(ZZ fractal), kHalf=1
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    ScatterZZToL1(mAligned, 1, xPongLT_);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                }
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                // MTE3_V only makes the completed UB->L1 scatter visible to
                // the vector pipe. L1 is consumed by MTE1, so it needs its
                // own cross-pipe dependency. Without this fence dav-l300 can
                // issue the following L1->L0 loads before xL1 is populated.
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                // V-pipe: pre-broadcast pertoken[m] → dequantScratchLT_[m, 0..baseN] once per mTile
                // dequantScratchLT_[m, n] = fp16(pertoken[m]) for all n ∈ [0, baseN)
                // Eliminates per-row S-pipe GetValue inside the colBatch loop
                if (hasPertoken_ && Q_ == 1)
                {
                    if (hasPertoken_ == 1U)
                    {
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); // pertoken UB ready
                    }
                    for (uint32_t m = 0; m < mSize; m++)
                    {
                        half pts = hasPertoken_ == 2U
                            ? pertokenGm_.GetValue(0U)
                            : pertokenLT_.GetValue(m);
                        Duplicate<half>(
                            dequantScratchLT_[m * baseN_], pts, baseN_);
                    }
                    PipeBarrier<PIPE_V>();
                }
                // mTile-dependent colBatch-loop invariants
                uint32_t mTurns = mAligned / CUBE_M0;
                // A-side L1 walk. Phase X builds ZZ ([turn][K1][16][32]), so
                // consecutive K fractals of one turn are adjacent (srcStride 1).
                uint32_t aTurnStride = CUBE_M0 * K_;
                uint32_t aChStride = CUBE_M0 * Kq_;
                uint32_t aKpStride = l0aKpStride_;
                uint16_t aSrcStride = 1;
                uint32_t scatterMRows = mSize;
                uint32_t srcNZStride = mAligned * CUBE_N0;
                // MTE2: W[0, cbStart*baseN.., 0..Kq] GM→L1 (prime first weight)
                uint32_t cbFirstNSize = Min(baseN_, N_ - cbStart * baseN_);
                PrefetchWeightToL1(0, cbStart, x2BatchOff, cbFirstNSize, true);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                // === ColBatch loop: Y_tile = sum_ch{ fp16(X1_ch @ X2_ch * scale[ch]) } * pertoken ===
                for (uint32_t cb = cbStart; cb < cbEnd; cb++)
                {
                    uint32_t nStart = cb * baseN_;
                    uint32_t nSize = Min(baseN_, N_ - nStart);
                    uint32_t ngCount = nSize / CUBE_N0;
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6); // prev CopyOut done
                    finalOutputLT_ = (cb & 1) ? foPong_ : foPing_;
                    for (uint32_t ch = 0; ch < Q_; ch++)
                    {
                        bool usePing = (((cb - cbStart) + ch) & 1) == 0;
                        LocalTensor<int8_t> curWL1 =
                            wL1Ping_.Get<int8_t>();
                        if (!singleWeightBuffer_ && !usePing)
                            curWL1 = wL1Pong_.Get<int8_t>();
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1); // weight L1 ready
                        // --- MTE1: X1[ch*Kq.., 0..kSize0] L1→L0A, W[0..kSize0, 0..nSize] L1→L0B ---
                        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        for (uint32_t t = 0; t < mTurns; t++)
                        {
                            // Select the quant group inside each 16-row turn.
                            uint32_t xChTurnBase =
                                t * aTurnStride + ch * aChStride;
                            LoadData(l0a[t * CUBE_M0 * kSize0_],
                                     xL1[xChTurnBase],
                                     {0, static_cast<uint8_t>(kf0_), aSrcStride, 0, 0, false, 0});
                        }
                        uint32_t totalFracs0 = kf0_ * ngCount;
                        if (totalFracs0 == 0)
                            totalFracs0 = 1;
                        LoadData(l0b, curWL1, {0, static_cast<uint8_t>(totalFracs0), 1, 0, 0, false, 0});
                        // Follow the dav-l300 grouped-matmul ownership
                        // pattern: once MTE1 has completed this load, every
                        // older read of the alternate B1 tile is also done.
                        // MTE2 may then overwrite that alternate tile while
                        // cube and the remaining K passes consume curWL1.
                        if (!singleWeightBuffer_ &&
                            (ch + 1 < Q_ || cb + 1 < cbEnd))
                        {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            if (ch + 1 < Q_)
                            {
                                bool nextPing =
                                    (((cb - cbStart) + ch + 1) & 1) == 0;
                                PrefetchWeightToL1(
                                    ch + 1, cb, x2BatchOff, nSize, nextPing);
                            }
                            else
                            {
                                uint32_t nextNSize =
                                    Min(baseN_, N_ - (cb + 1) * baseN_);
                                bool nextPing =
                                    (((cb + 1 - cbStart)) & 1) == 0;
                                PrefetchWeightToL1(
                                    0, cb + 1, x2BatchOff, nextNSize,
                                    nextPing);
                            }
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        // --- Cube: L0C = X1[0..kSize0] @ X2[0..kSize0] (int32, init=true) ---
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                        MmadParams firstMmadParams;
                        firstMmadParams.m =
                            static_cast<uint16_t>(mAligned);
                        firstMmadParams.n =
                            static_cast<uint16_t>(nSize);
                        firstMmadParams.k =
                            static_cast<uint16_t>(kSize0_);
                        firstMmadParams.unitFlag = 0;
                        firstMmadParams.cmatrixInitVal = true;
                        firstMmadParams.cmatrixSource = false;
                        Mmad(l0c, l0a, l0b, firstMmadParams);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                        // --- K-pass 1..kPasses-1: L0C += X1[kp*baseK..] @ X2[kp*baseK..] (accumulate) ---
                        if (kPasses_ > 1)
                        {
                            uint32_t kpFracOff = aKpStride;
                            uint32_t wOffStep = baseKFracs_ * ngCount * K0_N0;
                            uint32_t wOff = wOffStep;
                            uint32_t kpBaseK = baseK_;
                            for (uint32_t kp = 1; kp < kPasses_; kp++)
                            {
                                uint32_t kSize = Min(baseK_, Kq_ - kpBaseK);
                                uint32_t kf = kSize / CUBE_K0_INT8;
                                uint32_t totalFracs = kf * ngCount;
                                if (totalFracs == 0)
                                    totalFracs = 1;
                                // MTE1: L1→L0A/L0B for K-chunk kp
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                                for (uint32_t t = 0; t < mTurns; t++)
                                {
                                    uint32_t xChTurnBase =
                                        t * aTurnStride + ch * aChStride;
                                    LoadData(l0a[t * CUBE_M0 * kSize],
                                             xL1[xChTurnBase + kpFracOff],
                                             {0, static_cast<uint8_t>(kf), aSrcStride, 0, 0, false, 0});
                                }
                                LoadData(l0b, curWL1[wOff],
                                         {0, static_cast<uint8_t>(totalFracs), 1, 0, 0, false, 0});
                                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                                // Cube: L0C += L0A @ L0B (accumulate, init=false)
                                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                                MmadParams accumulateMmadParams;
                                accumulateMmadParams.m =
                                    static_cast<uint16_t>(mAligned);
                                accumulateMmadParams.n =
                                    static_cast<uint16_t>(nSize);
                                accumulateMmadParams.k =
                                    static_cast<uint16_t>(kSize);
                                accumulateMmadParams.unitFlag = 0;
                                accumulateMmadParams.cmatrixInitVal = false;
                                accumulateMmadParams.cmatrixSource = false;
                                Mmad(
                                    l0c, l0a, l0b,
                                    accumulateMmadParams);
                                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                                kpFracOff += aKpStride;
                                wOff += wOffStep;
                                kpBaseK += baseK_;
                            }
                        }
                        if (singleWeightBuffer_ && cb + 1U < cbEnd)
                        {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            uint32_t nextNSize =
                                Min(baseN_, N_ - (cb + 1U) * baseN_);
                            PrefetchWeightToL1(
                                0, cb + 1U, x2BatchOff,
                                nextNSize, true);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        }
                        // Publish the completed L0C tile to FIX only after the
                        // final accumulating K pass.
                        SetFlag<HardEvent::M_FIX>(EVENT_ID3);

                        // Vector epilogue. PIPE_ALL must not drain the early
                        // weight GM -> L1 transfer that is still in flight.
                        // Deliberately no PipeBarrier<PIPE_ALL> anywhere in this
                        // block: PIPE_ALL drains MTE2, and the weight GM->L1
                        // transfer issued a few lines above must stay in flight
                        // across the whole epilogue.
                        LocalTensor<half> vdeqDst =
                            (ch == 0) ? finalOutputLT_ : dequantScratchLT_;
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID3);
                        if (ch == 0)
                        {
                            // The current Mmad has already been issued and
                            // published M_FIX(ID3). Only the following Fixpipe
                            // writes the raw UB tile, so delay the previous
                            // vector batch's ownership dependency until here:
                            // V(previous) -> M -> FIX(current).
                            WaitFlag<HardEvent::V_M>(EVENT_ID0);
                            SetFlag<HardEvent::M_FIX>(EVENT_ID4);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
                        }
                        {
                            FixpipeParams<int32_t> rawParams;
                            rawParams.srcStride = 0;
                            rawParams.dstStride = 0;
                            rawParams.SetNz2ndEnable(false);
                            rawParams.nSize = CUBE_N0;
                            rawParams.mSize = CUBE_M0;
                            for (uint32_t i = 0; i < ngCount; i++)
                            {
                                for (uint32_t j = 0; j < mTurns; j++)
                                {
                                    uint32_t blockOffset =
                                        i * 256U * mTurns + j * 256U;
                                    Fixpipe<int32_t, int32_t>(
                                        res_i32Tile_[blockOffset],
                                        l0c[blockOffset], rawParams);
                                }
                            }
                            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                            FixpipeToVector();
                            uint32_t tileElems = mAligned * nSize;
                            LocalTensor<float> rawFloat =
                                res_i32Tile_.ReinterpretCast<float>();
                            Cast(rawFloat, res_i32Tile_, RoundMode::CAST_NONE,
                                 tileElems);
                            PipeBarrier<PIPE_V>();
                            if (isPerTensor_)
                            {
                                Muls(rawFloat, rawFloat, scaleScalar_,
                                     tileElems);
                                PipeBarrier<PIPE_V>();
                            }
                            Cast(vdeqDst, rawFloat, RoundMode::CAST_NONE,
                                 tileElems);
                            PipeBarrier<PIPE_V>();
                            // V-pipe: finalOutput += D_ch (ch > 0 only)
                            if (ch > 0)
                            {
                                LocalTensor<half> accumDst =
                                    (cb & 1) ? foPing_ : foPong_;
                                Add(accumDst, finalOutputLT_,
                                    dequantScratchLT_, mAligned * nSize);
                                finalOutputLT_ = accumDst;
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        // Grouped quantization reuses the raw tile between
                        // channels of one column batch. The V_M token is
                        // released once per batch, so this hand-off still
                        // requires a drain for Q > 1.
                        if (Q_ > 1 && ch + 1 < Q_)
                        {
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                    // --- NZ→ND scatter: UB(NZ [N/16, mAligned, 16]) → UB(ND [M, N]) ---
                    // Q=1 has no channel-accumulation dependency after the
                    // epilogue, and the per-token scale is already laid out
                    // as ND [m, baseN].  Fuse the permutation and per-token
                    // multiply in one binary vector instruction per 16-column
                    // group.  For a fixed NZ group, source0 advances by one
                    // 32-byte block per row; source1 and the destination
                    // advance by the ND row stride (baseNG_ blocks).  The
                    // opposite ping/pong buffer is used for Q=1 so source0
                    // remains intact while the binary operation writes ND.
                    LocalTensor<half> copyOutBuf = (cb & 1) ? foPing_ : foPong_;
                    if (hasPertoken_ && Q_ == 1)
                    {
                        BinaryRepeatParams nz2ndMulParams = {
                            1,
                            1,
                            1,
                            static_cast<uint8_t>(baseNG_),
                            1,
                            static_cast<uint8_t>(baseNG_)};
                        for (uint32_t ng = 0; ng < ngCount; ng++)
                        {
                            Mul(copyOutBuf[ng * CUBE_N0],
                                finalOutputLT_[ng * srcNZStride],
                                dequantScratchLT_[ng * CUBE_N0],
                                CUBE_N0,
                                static_cast<uint8_t>(scatterMRows),
                                nz2ndMulParams);
                        }
                    }
                    else
                    {
                        // Q>1 accumulates in-place in copyOutBuf.  There is
                        // no per-token scale in that mode, so retain the
                        // verified scalar-one permutation.
                        for (uint32_t ng = 0; ng < ngCount; ng++)
                            Muls(copyOutBuf[ng * CUBE_N0],
                                 finalOutputLT_[ng * srcNZStride],
                                 scatterOne,
                                 CUBE_N0,
                                 static_cast<uint8_t>(scatterMRows),
                                 {1, 1, static_cast<uint8_t>(scatterDstRS), 1});
                    }
                    PipeBarrier<PIPE_V>();
                    // Last vector operation of this column batch has been
                    // issued. Release the back edge that lets the next Mmad --
                    // and, behind M_FIX, the next Fixpipe -- reuse this UB.
                    SetFlag<HardEvent::V_M>(EVENT_ID0);
                    // --- MTE3: Y[b, mStart..mEnd, nStart..nEnd] UB(ND)→GM ---
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); // V-pipe done writing UB
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); // MTE3 safe to read UB
                    uint64_t gmOff = yBatchOff +
                                     static_cast<uint64_t>(mStart) * N_ + nStart;
                    DataCopyParams outP = {
                        static_cast<uint16_t>(mSize),
                        static_cast<uint16_t>(ngCount),
                        static_cast<uint16_t>(baseNG_ - ngCount),
                        static_cast<uint16_t>(N1_ - ngCount)};
                    LocalTensor<half> coSrc = copyOutBuf;
                    DataCopy(yGm_[gmOff], coSrc, outP);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
                }
                // V has finished every consumer of the aliased Phase-D arena.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                workIdx += (cbEnd - cbStart);
            }
            // === DRAIN: consume outstanding events ===
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
            WaitFlag<HardEvent::V_M>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3); // aliased workspace
        }
    private:
        // FixpipeToVector — order the vector pipe behind the Fixpipe that just
        // wrote UB. Ascend310B4 has no FIX_V event, so route FIX -> M -> V.
        __aicore__ inline void FixpipeToVector()
        {
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            SetFlag<HardEvent::M_V>(EVENT_ID0);
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
        }
        // ============================================================
        // ScatterZZToL1 — MTE3: UB(ND) → L1(ZZ fractal)
        // Scatters one K-half at a time; kHalfIdx selects the fractal region.
        // ZZ layout: [mAligned/16 turns][16 rows][K/32 fractals][32 bytes]
        // ============================================================
        __aicore__ inline void ScatterZZToL1(uint32_t mAligned,
                                             uint32_t kHalfIdx,
                                             LocalTensor<int8_t> ubSrc)
        {
            LocalTensor<int8_t> xL1 = xL1Buf_.Get<int8_t>();
            constexpr uint32_t zzDstStride = CUBE_M0 - 1;
            DataCopyParams zzP = {
                static_cast<uint16_t>(zzKHBlocks_), 1, 0, static_cast<uint16_t>(zzDstStride)};
            uint32_t kHFracOff = kHalfIdx * zzM0KHalf_;
            uint32_t zzTurns = mAligned / CUBE_M0;
            uint32_t l1Base = kHFracOff;
            uint32_t ubBase = 0;
            for (uint32_t t = 0; t < zzTurns; t++)
            {
                uint32_t l1r = l1Base;
                uint32_t ubr = ubBase;
                for (uint32_t r = 0; r < CUBE_M0; r++)
                {
                    DataCopy(xL1[l1r], ubSrc[ubr], zzP);
                    l1r += UB_BLOCK_SIZE;
                    ubr += kHalf_;
                }
                l1Base += l1TurnStride_;
                ubBase += zzM0KHalf_;
            }
        }
        // ============================================================
        // PrefetchWeightToL1 — MTE2: W[ch, colBatch*baseN.., 0..Kq] GM→L1
        // Standard ZN: [K1, N1, N0=16, K0=32], srcStride = (N1-ng)*16
        // Blocked ZN: [num_blocks, K1, blockN1, N0, K0], srcStride = (blockN1-ng)*16
        // ============================================================
        __aicore__ inline void PrefetchWeightToL1(uint32_t ch, uint32_t colBatch,
                                                  uint64_t x2BatchOff,
                                                  uint32_t nSize,
                                                  bool usePing)
        {
            LocalTensor<int8_t> wL1 = wL1Ping_.Get<int8_t>();
            if (!singleWeightBuffer_ && !usePing)
                wL1 = wL1Pong_.Get<int8_t>();
            constexpr uint32_t FRAC_BLOCKS = K0_N0 / UB_BLOCK_SIZE; // 16
            uint32_t ngCount = nSize / CUBE_N0;
            uint32_t blockLen = ngCount * FRAC_BLOCKS;
            uint64_t wGmOff;
            uint32_t effN1; // effective N1 for srcStride computation
            if (weightBlockN1_ == 0)
            {
                // Standard ZN: [K1, N1, N0, K0]
                uint32_t ngStart = colBatch * baseNG_;
                wGmOff = x2BatchOff +
                         static_cast<uint64_t>(ch) * wGmChStride_ +
                         static_cast<uint64_t>(ngStart) * K0_N0;
                effN1 = N1_;
            }
            else
            {
                // Blocked ZN: [num_blocks, K1_total, blockN1, N0, K0]
                // K1_total = K/32 (all channels), blockN1 = weightBlockN1_ (last block may have fewer).
                // blockNG must be multiple of all possible baseNG to avoid colBatch spanning blocks.
                uint32_t ngStart = colBatch * baseNG_;
                uint32_t blockNG = weightBlockN1_;
                uint32_t blockIdx = ngStart / blockNG;
                uint32_t ngInBlock = ngStart - blockIdx * blockNG;
                uint32_t actualBlockNG = Min(blockNG, N1_ - blockIdx * blockNG);
                // Block size uses total K1 (all Q channels), not K1q
                uint32_t K1Total = K_ / CUBE_K0_INT8;
                uint64_t totalBlockSize = static_cast<uint64_t>(K1Total) * blockNG * K0_N0;
                // Channel offset within block: ch * K1q rows * blockNG N-groups * tile size
                uint64_t chOffInBlock = static_cast<uint64_t>(ch) * K1q_ * blockNG * K0_N0;
                wGmOff = x2BatchOff +
                         static_cast<uint64_t>(blockIdx) * totalBlockSize +
                         chOffInBlock +
                         static_cast<uint64_t>(ngInBlock) * K0_N0;
                effN1 = actualBlockNG;
            }
            uint32_t srcStride = (effN1 - ngCount) * FRAC_BLOCKS;
            DataCopyParams wP = {
                static_cast<uint16_t>(K1q_), static_cast<uint16_t>(blockLen),
                static_cast<uint16_t>(srcStride), 0};
            DataCopy(wL1, x2Gm_[wGmOff], wP);
        }
        TPipe *pipe_ = nullptr;
        // Tiling params
        uint32_t coreIdx_;
        uint32_t batch_, M_, K_, N_;
        uint32_t baseM_, baseN_;
        uint32_t hasPertoken_;
        uint32_t Q_, Kq_;
        uint32_t baseK_, kPasses_, kHalf_;
        uint32_t isPerTensor_; // 1=scalar scale (broadcast once), 0=per-channel
        float scaleScalar_; // per-tensor scale, hoisted out of the hot loop
        bool singleWeightBuffer_; // one full-K B1 tile; Q=1 only
        uint32_t weightBlockN1_; // blocked ZN: N-groups per block (0=standard ZN)
        // Precomputed strides (set in Init, avoid repeated multiply in hot loops)
        uint32_t N1_, K1q_; // ZN tile counts: N/16, Kq/32
        uint32_t baseNG_; // baseN / CUBE_N0
        uint32_t baseKFracs_; // baseK / CUBE_K0_INT8
        uint32_t kSize0_; // Min(baseK, Kq) — first K-chunk size
        uint32_t kf0_; // kSize0 / CUBE_K0_INT8 — first K-chunk fracs
        uint64_t MK_, MN_; // M*K, M*N — batch offset strides
        uint64_t x2FracTotal_; // N1*(K/32)*K0_N0 — complete X2 batch stride
        uint64_t wGmChStride_; // K1q*N1*K0_N0 — PrefetchWeight channel stride
        uint32_t l0aKpStride_; // baseKFracs * K0_INT8 * M0 — K-pass L0A increment
        uint32_t xBlkLen_, xSrcStr_; // Phase X DataCopy block params
        uint32_t zzKHBlocks_; // kHalf / UB_BLOCK_SIZE — ScatterZZ param
        uint32_t l1TurnStride_; // CUBE_M0 * K — ScatterZZ L1 stride
        uint32_t zzM0KHalf_; // CUBE_M0 * kHalf — ScatterZZ kHFracOff stride
        // GM tensors
        GlobalTensor<int8_t> x1Gm_; // X1 [B, M, K] int8
        GlobalTensor<int8_t> x2Gm_; // X2 [B, K, N] int8 ZN fractal
        GlobalTensor<half> yGm_; // Y [B, M, N] fp16
        GlobalTensor<half> scaleGmFp16_; // scale [Q, N] fp16
        GlobalTensor<half> pertokenGm_; // pertoken [B*M] fp16
        // L0 buffers
        TBuf<TPosition::A2> l0aBuf_; // L0A: M_a × Kq int8
        TBuf<TPosition::B2> l0bBuf_; // L0B: Kq × Nb int8 ZN
        TBuf<QuePosition::CO1> l0cBuf_; // L0C: M_a × Nb int32
        // L1 buffers
        TBuf<TPosition::A1> xL1Buf_; // X1 ZZ fractal [M_a × K]
        TBuf<TPosition::B1> wL1Ping_; // weight ping [Kq × Nb]
        TBuf<TPosition::B1> wL1Pong_; // weight pong [Kq × Nb]
        // UB — persistent tensors
        TBuf<TPosition::VECCALC> ubBuf_;
        LocalTensor<half> foPing_; // output ping [M_a × Nb] fp16
        LocalTensor<half> foPong_; // output pong [M_a × Nb] fp16
        LocalTensor<half> finalOutputLT_; // alias to foPing_ or foPong_
        LocalTensor<half> pertokenLT_; // per-token scale [M_a] fp16
        // UB — Phase X workspace (aliased with Phase D at offWs)
        LocalTensor<int8_t> xPingLT_; // X1 ping [M_a × kHalf] int8
        LocalTensor<int8_t> xPongLT_; // X1 pong [M_a × kHalf] int8
        // UB — Phase D workspace (aliased with Phase X at offWs)
        LocalTensor<half> dequantScratchLT_; // channel scratch + per-token broadcast [M_a × Nb] fp16
        LocalTensor<int32_t> res_i32Tile_; // batched raw NZ tile [M_a × Nb] int32
    };
} // namespace QBM
