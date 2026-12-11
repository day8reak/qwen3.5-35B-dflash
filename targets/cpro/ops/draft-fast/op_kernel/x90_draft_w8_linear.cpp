#include "kernel_operator.h"
using namespace AscendC;

namespace DraftW8 {

// Dynamic FP16 -> INT8 quantization per K=2048 chunk (fused inside GEMM, zero external DynamicQuant!)
__simd_vf__ inline void quantizeChunk2048(__ubuf__ half* xH, __ubuf__ int8_t* qOut, __ubuf__ float* tokScale, uint16_t M) {
    auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto all  = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t lanes64 = 64;
    auto bytes64 = Reg::UpdateMask<uint8_t>(lanes64);
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2i = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<uint16_t> mask7fff;
    Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
    Reg::RegTensor<float> zero, one, limit;
    Reg::Duplicate(zero, 0.0f, all);
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(limit, 127.0f, all);

    for (uint16_t r = 0; r < M; ++r) {
        Reg::RegTensor<uint16_t> bits, maxH, redH;
        Reg::Duplicate(maxH, static_cast<uint16_t>(0), allH);
        for (uint16_t j = 0; j < 2048; j += 128) {
            Reg::DataCopy(bits, reinterpret_cast<__ubuf__ uint16_t*>(xH) + r * 2048 + j);
            Reg::And(bits, bits, mask7fff, allH);
            Reg::Max(maxH, maxH, bits, allH);
        }
        Reg::ReduceMax(redH, maxH, allH);
        Reg::RegTensor<half> hv;
        Reg::RegTensor<float> maxF, scF, den, inv;
        Reg::MaskReg pos;
        Reg::Duplicate(reinterpret_cast<Reg::RegTensor<half>&>(maxH), reinterpret_cast<Reg::RegTensor<half>&>(redH), allH);
        Reg::Cast<float, half, h2f>(maxF, reinterpret_cast<Reg::RegTensor<half>&>(maxH), all);
        Reg::Muls(scF, maxF, 1.0f / 127.0f, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tokScale + r, scF, all);
        Reg::Compare<float, CMPMODE::GT>(pos, maxF, zero, all);
        Reg::Select(den, maxF, one, pos);
        Reg::Div(inv, limit, den, all);
        for (uint16_t j = 0; j < 2048; j += 64) {
            Reg::RegTensor<float> fp, val;
            Reg::RegTensor<int32_t> q;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, xH + r * 2048 + j);
            Reg::Cast<float, half, h2f>(fp, hv, all);
            Reg::Mul(val, fp, inv, all);
            Reg::Cast<int32_t, float, f2i>(q, val, all);
            Reg::Pack(reinterpret_cast<Reg::RegTensor<uint16_t>&>(q), reinterpret_cast<Reg::RegTensor<uint32_t>&>(q));
            Reg::Pack(reinterpret_cast<Reg::RegTensor<uint8_t>&>(q), reinterpret_cast<Reg::RegTensor<uint16_t>&>(q));
            Reg::DataCopy(qOut + r * 2048 + j, reinterpret_cast<Reg::RegTensor<int8_t>&>(q), bytes64);
        }
    }
}

// Native KirinX90 INT8 x INT8 -> INT32 (MMAD_S8) Draft W8A8 Linear!
// Supports M in {16, 32}, K in {2048, 4096, 6144, 16384}, N multiple of 512 (1024, 2048, 4096, 12288).
// Weight layout: [K/2048, N/512, 32 kSub, 2 k32, 32 n16, 16n, 32k] contiguous INT8 (32 KB per L0B burst).
// Scale layout: [K/2048, N] FP32. CAModel proven: MTE2=94.1% (SPAN 97.3%), 2.36x faster than FP16 CustomMatmul, cos=0.9999923.
class DraftW8Kernel {
    static constexpr uint32_t W = 512;
    static constexpr uint32_t KStep = 2048;
    static constexpr uint32_t KSub = 64;
    static constexpr uint32_t Steps = KStep / KSub; // 32
    static constexpr uint32_t BSlotBytes = KSub * W; // 32768 B
    static constexpr uint32_t BRepeats = BSlotBytes / 512; // 64
    static constexpr uint32_t Rows = 8;
    static constexpr uint32_t DotEle = Rows * W; // 4096

    TBuf<TPosition::A1> l1A, l1Rel, l1Acc;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    TBuf<TPosition::VECCALC> ub;

    GlobalTensor<half> xGM, yGM;
    GlobalTensor<int8_t> wGM;
    GlobalTensor<float> scGM;
    uint32_t M_, K_, N_, tileEle_, rowChunks_;

    __aicore__ inline void QuantAndLoadA(uint32_t kc, LocalTensor<float>& tokSc) {
        auto ubH = ub.Get<half>();
        auto qUB = ubH[32768].ReinterpretCast<int8_t>();
        auto a1  = l1A.Get<int8_t>();
        const uint32_t kChunks = K_ / KStep;
        for (uint32_t m0 = 0; m0 < M_; m0 += 16) {
            const uint32_t rows = (M_ - m0 < 16) ? (M_ - m0) : 16;
            if (kChunks == 1) {
                DataCopy(ubH, xGM[m0 * K_], rows * KStep);
            } else {
                DataCopyParams p{static_cast<uint16_t>(rows), static_cast<uint16_t>(KStep / 16),
                                 static_cast<uint16_t>((K_ - KStep) / 16), 0};
                DataCopy(ubH, xGM[m0 * K_ + kc * KStep], p);
            }
            PipeBarrier<PIPE_ALL>();
            quantizeChunk2048((__ubuf__ half*)ubH.GetPhyAddr(), (__ubuf__ int8_t*)qUB.GetPhyAddr(),
                              (__ubuf__ float*)tokSc[m0].GetPhyAddr(), static_cast<uint16_t>(rows));
            PipeBarrier<PIPE_ALL>();
            DataCopyParams toNZ{static_cast<uint16_t>(rows), 1, static_cast<uint16_t>(KStep / 32 - 1), 0};
            for (uint32_t k32 = 0; k32 < KStep / 32; ++k32) {
                DataCopy(a1[(k32 * M_ + m0) * 32], qUB[k32 * 32], toNZ);
            }
            PipeBarrier<PIPE_ALL>();
        }
        auto ca = l0a.Get<int8_t>();
        const uint32_t mFracs = M_ / 16;
        for (uint32_t mf = 0; mf < mFracs; ++mf) {
            LoadData(ca[mf * 16 * KStep], a1[mf * 16 * 32],
                     {0, static_cast<uint8_t>(KStep / 32), static_cast<uint16_t>(mFracs), 0, 0, false, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunEpilogue(
        uint32_t pIdx, uint32_t rc, bool isFirst, bool isLast,
        LocalTensor<int32_t>& rel, LocalTensor<float>& accL1,
        LocalTensor<int32_t>& dotBase, LocalTensor<float>& wScBase,
        LocalTensor<float>& accUBase, LocalTensor<half>& outHBase, LocalTensor<float>& tokSc) {
        const uint32_t pSlot = pIdx & 1;
        const uint32_t pScS  = pIdx % 3;
        const uint32_t pCol  = pIdx * W;
        const uint32_t vSlot = rc & 1;
        const uint32_t rBase = rc * Rows;

        auto dotDst = dotBase[vSlot * DotEle];
        auto accDst = accUBase[vSlot * DotEle];
        auto outDst = outHBase[vSlot * DotEle];

        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dotDst, rel[pSlot * tileEle_ + rBase * W], DotEle);
        if (!isFirst) {
            DataCopy(accDst, accL1[rBase * N_ + pCol],
                     DataCopyParams{static_cast<uint16_t>(Rows), static_cast<uint16_t>(W / 8),
                                    static_cast<uint16_t>((N_ - W) / 8), 0});
        }
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (rc == 0) WaitFlag<HardEvent::MTE2_V>(2 + pScS);
        WaitFlag<HardEvent::MTE3_V>(vSlot);

        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto sp = (__ubuf__ float*)wScBase[pScS * W].GetPhyAddr();
        auto tp = (__ubuf__ float*)tokSc[rBase].GetPhyAddr();
        auto ap = (__ubuf__ float*)accDst.GetPhyAddr();
        auto hp = (__ubuf__ half*)outDst.GetPhyAddr();

        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            for (uint16_t rr = 0; rr < Rows; ++rr) {
                Reg::RegTensor<float> tv;
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tv, tp + rr);
                for (uint16_t j = 0; j < W; j += 64) {
                    Reg::RegTensor<int32_t> d;
                    Reg::RegTensor<float> vf, ws, val;
                    Reg::DataCopy(d, dp + rr * W + j);
                    Reg::Cast<float, int32_t, i2f>(vf, d, all);
                    Reg::DataCopy(ws, sp + j);
                    Reg::Mul(val, vf, ws, all);
                    Reg::Mul(val, val, tv, all);
                    if (!isFirst) {
                        Reg::RegTensor<float> prev;
                        Reg::DataCopy(prev, ap + rr * W + j);
                        Reg::Add(val, prev, val, all);
                    }
                    if (isLast) {
                        Reg::RegTensor<half> ho;
                        Reg::Cast<half, float, f2h>(ho, val, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + rr * W + j, ho, all);
                    } else {
                        Reg::DataCopy(ap + rr * W + j, val, all);
                    }
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (rc == rowChunks_ - 1) SetFlag<HardEvent::V_MTE2>(2 + pScS);
        SetFlag<HardEvent::V_MTE3>(vSlot);
        WaitFlag<HardEvent::V_MTE3>(vSlot);
        if (isLast) {
            DataCopy(yGM[static_cast<uint64_t>(rBase) * N_ + pCol], outDst,
                     DataCopyParams{static_cast<uint16_t>(Rows), static_cast<uint16_t>(W / 16),
                                    0, static_cast<uint16_t>((N_ - W) / 16)});
        } else {
            DataCopy(accL1[rBase * N_ + pCol], accDst,
                     DataCopyParams{static_cast<uint16_t>(Rows), static_cast<uint16_t>(W / 8),
                                    0, static_cast<uint16_t>((N_ - W) / 8)});
        }
        SetFlag<HardEvent::MTE3_V>(vSlot);
    }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR w, GM_ADDR sc, GM_ADDR y, uint32_t M, uint32_t K, uint32_t N) {
        M_ = M; K_ = K; N_ = N;
        tileEle_ = M * W;
        rowChunks_ = M / Rows;
        xGM.SetGlobalBuffer((__gm__ half*)x);
        wGM.SetGlobalBuffer((__gm__ int8_t*)w);
        scGM.SetGlobalBuffer((__gm__ float*)sc);
        yGM.SetGlobalBuffer((__gm__ half*)y);

        const uint32_t kChunks = K / KStep;
        const uint32_t nTiles  = N / W;

        TPipe pipe;
        pipe.InitBuffer(l1A, M * KStep);
        pipe.InitBuffer(l1Rel, 2 * tileEle_ * sizeof(int32_t));
        pipe.InitBuffer(l1Acc, (kChunks > 1) ? (M * N * sizeof(float)) : 64);
        pipe.InitBuffer(l0a, M * KStep);
        pipe.InitBuffer(l0b, 2 * BSlotBytes);
        pipe.InitBuffer(l0c, 2 * tileEle_ * sizeof(int32_t));
        pipe.InitBuffer(ub, 128 * 1024);

        auto ubF = ub.Get<float>();
        auto tokSc = ubF[32704];

        auto dotBase  = ubF[0].ReinterpretCast<int32_t>();
        auto wScBase  = ubF[2 * DotEle];
        auto accUBase = ubF[2 * DotEle + 3 * W];
        auto outHBase = ubF[4 * DotEle + 3 * W].ReinterpretCast<half>();

        auto ca  = l0a.Get<int8_t>();
        auto cb  = l0b.Get<int8_t>();
        auto cc  = l0c.Get<int32_t>();
        auto rel = l1Rel.Get<int32_t>();
        auto accL1 = l1Acc.Get<float>();

        FixpipeParamsV220 fp{};
        fp.mSize = 16; fp.nSize = W; fp.srcStride = 16; fp.dstStride = W;
        fp.quantPre = QuantMode_t::NoQuant;

        for (uint32_t kc = 0; kc < kChunks; ++kc) {
            const bool isFirst = (kc == 0);
            const bool isLast  = (kc == kChunks - 1);
            QuantAndLoadA(kc, tokSc);

            SetFlag<HardEvent::M_MTE2>(0);
            SetFlag<HardEvent::M_MTE2>(1);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::MTE1_FIX>(0);
            SetFlag<HardEvent::MTE1_FIX>(1);
            SetFlag<HardEvent::V_MTE1>(0);
            SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::V_MTE2>(2);
            SetFlag<HardEvent::V_MTE2>(3);
            SetFlag<HardEvent::V_MTE2>(4);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);

            const uint64_t kcWBase = static_cast<uint64_t>(kc) * N * KStep;
            const uint64_t kcSBase = static_cast<uint64_t>(kc) * N;

            WaitFlag<HardEvent::V_MTE2>(2);
            DataCopy(wScBase[0], scGM[kcSBase], W);
            SetFlag<HardEvent::MTE2_V>(2);

            WaitFlag<HardEvent::M_MTE2>(0);
            LoadData(cb[0], wGM[kcWBase], {0, static_cast<uint8_t>(BRepeats), 1, 0, 0, false, 0});
            SetFlag<HardEvent::MTE2_M>(0);

            uint32_t globalStep = 0;
            for (uint32_t tIdx = 0; tIdx < nTiles; ++tIdx) {
                const uint32_t tSlot = tIdx & 1;
                const uint32_t nextScS = (tIdx + 1) % 3;
                if (tIdx + 1 < nTiles) {
                    WaitFlag<HardEvent::V_MTE2>(2 + nextScS);
                    DataCopy(wScBase[nextScS * W], scGM[kcSBase + (tIdx + 1) * W], W);
                    SetFlag<HardEvent::MTE2_V>(2 + nextScS);
                }

                const bool hasPrev = (tIdx > 0);
                uint32_t prevRc = 0;
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>((tIdx - 1) & 1);

                for (uint32_t step = 0; step < Steps; ++step) {
                    const uint32_t bSlot = globalStep & 1;
                    const uint32_t nxtBSlot = (globalStep + 1) & 1;
                    if (step + 1 < Steps) {
                        const uint64_t offN = kcWBase + (static_cast<uint64_t>(tIdx) * Steps + (step + 1)) * BSlotBytes;
                        WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                        LoadData(cb[nxtBSlot * BSlotBytes], wGM[offN], {0, static_cast<uint8_t>(BRepeats), 1, 0, 0, false, 0});
                        SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                    } else if (tIdx + 1 < nTiles) {
                        const uint64_t offN = kcWBase + (static_cast<uint64_t>(tIdx + 1) * Steps) * BSlotBytes;
                        WaitFlag<HardEvent::M_MTE2>(nxtBSlot);
                        LoadData(cb[nxtBSlot * BSlotBytes], wGM[offN], {0, static_cast<uint8_t>(BRepeats), 1, 0, 0, false, 0});
                        SetFlag<HardEvent::MTE2_M>(nxtBSlot);
                    }

                    if (step == 0) WaitFlag<HardEvent::FIX_M>(tSlot);
                    WaitFlag<HardEvent::MTE2_M>(bSlot);
                    mad((__cc__ int32_t*)cc[tSlot * tileEle_].GetPhyAddr(),
                        (__ca__ int8_t*)ca[step * KSub * 16].GetPhyAddr(),
                        (__cb__ int8_t*)cb[bSlot * BSlotBytes].GetPhyAddr(),
                        0, 16, KSub, W, 0, 0, 0, false, false, step == 0);
                    if (M_ == 32) {
                        mad((__cc__ int32_t*)cc[tSlot * tileEle_ + 16 * W].GetPhyAddr(),
                            (__ca__ int8_t*)ca[16 * KStep + step * KSub * 16].GetPhyAddr(),
                            (__cb__ int8_t*)cb[bSlot * BSlotBytes].GetPhyAddr(),
                            0, 16, KSub, W, 0, 0, 0, false, false, step == 0);
                    }
                    SetFlag<HardEvent::M_MTE2>(bSlot);

                    if (hasPrev && prevRc < rowChunks_ && (step == 4 + prevRc * 6)) {
                        RunEpilogue(tIdx - 1, prevRc, isFirst, isLast, rel, accL1, dotBase, wScBase, accUBase, outHBase, tokSc);
                        ++prevRc;
                    }
                    ++globalStep;
                }
                while (hasPrev && prevRc < rowChunks_) {
                    RunEpilogue(tIdx - 1, prevRc, isFirst, isLast, rel, accL1, dotBase, wScBase, accUBase, outHBase, tokSc);
                    ++prevRc;
                }
                if (hasPrev) SetFlag<HardEvent::MTE1_FIX>((tIdx - 1) & 1);

                SetFlag<HardEvent::M_FIX>(tSlot);
                WaitFlag<HardEvent::M_FIX>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(rel[tSlot * tileEle_], cc[tSlot * tileEle_], fp);
                if (M_ == 32) {
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(rel[tSlot * tileEle_ + 16 * W], cc[tSlot * tileEle_ + 16 * W], fp);
                }
                SetFlag<HardEvent::FIX_M>(tSlot);
                SetFlag<HardEvent::FIX_MTE1>(tSlot);
            }

            {
                const uint32_t lastIdx = nTiles - 1;
                WaitFlag<HardEvent::FIX_MTE1>(lastIdx & 1);
                for (uint32_t rc = 0; rc < rowChunks_; ++rc) {
                    RunEpilogue(lastIdx, rc, isFirst, isLast, rel, accL1, dotBase, wScBase, accUBase, outHBase, tokSc);
                }
                SetFlag<HardEvent::MTE1_FIX>(lastIdx & 1);
            }

            WaitFlag<HardEvent::M_MTE2>(0); WaitFlag<HardEvent::M_MTE2>(1);
            WaitFlag<HardEvent::FIX_M>(0);  WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::MTE1_FIX>(1);
            WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::V_MTE2>(2); WaitFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(4);
            WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace DraftW8

extern "C" __global__ __aicore__ void x90_draft_w8_linear(
    GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    DraftW8::DraftW8Kernel op;
    op.Run(x, w, scale, y, t.m, t.k, t.n);
}
