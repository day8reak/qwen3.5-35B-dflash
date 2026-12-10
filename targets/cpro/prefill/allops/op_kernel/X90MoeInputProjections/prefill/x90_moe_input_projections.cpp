#include "kernel_operator.h"
using namespace AscendC;

// Pipelined T64 MoE input projections:
// Stages x[64, 2048] once into L1, pipelines all 10 W=128 tiles (interleaved gate[0..3], up[0..3],
// then router[0..1]), fuses Silu(gate) * up in UB with zero DDR roundtrip, and applies exact
// DynamicQuant to produce shared_codes[64, 512] + shared_scales[64] alongside router[64, 256].
class MoeInputProjectionsFused {
    static constexpr uint32_t M = 64;
    static constexpr uint32_t K = 2048;
    static constexpr uint32_t G = K / 256; // 8
    static constexpr uint32_t W = 128;
    static constexpr uint32_t Rows = 4;
    static constexpr uint32_t Chunks = M / Rows; // 16
    static constexpr uint32_t NumTiles = 10;     // 4*(gate, up) + 2*router
    static constexpr uint32_t dotElems = G * Rows * W; // 4096 int32 = 16 KiB
    static constexpr uint32_t shElems = G * W;         // 1024 half  = 2 KiB
    static constexpr uint32_t outElems = Rows * W;     // 512 half   = 1 KiB
    static constexpr uint32_t gateStripElems = M * W;  // 8192 half  = 16 KiB
    static constexpr uint32_t actFullElems = M * 512;  // 32768 half = 64 KiB
    // UB: 2*16K dot + 3*2K sh + 2*1K out + 0.25K tok + 16K gateStrip + 64K actFull + 1.25K quant = 121.75 KiB
    static constexpr uint32_t ubBytes = 2 * dotElems * sizeof(int32_t)
                                      + 3 * shElems * sizeof(half)
                                      + 2 * outElems * sizeof(half)
                                      + M * sizeof(float)
                                      + gateStripElems * sizeof(half)
                                      + actFullElems * sizeof(half)
                                      + 5 * M * sizeof(float);
    static_assert(ubBytes <= 128 * 1024, "KirinX90 UB capacity 128 KiB");

    TBuf<TPosition::A1> lhs, relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c0;
    TBuf<TPosition::VECCALC> work;

    GlobalTensor<int8_t> x, sharedCodesGM;
    GlobalTensor<float> ts, sharedScalesGM;
    GlobalTensor<uint8_t> wtGate, wtUp, wtRouter;
    GlobalTensor<half> sgGate, sgUp, sgRouter, yRouter;

    __aicore__ inline void StageA(uint32_t rowBase) {
        auto a = lhs.template Get<int8_t>();
        Nd2NzParams p{};
        p.ndNum = 1; p.nValue = 16; p.dValue = 256; p.srcDValue = K;
        p.dstNzC0Stride = 16; p.dstNzNStride = 1;
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t m = 0; m < 4; ++m) {
                DataCopy(a[g * 16384 + m * 4096], x[(rowBase + m * 16) * K + g * 256], p);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void FetchTile(uint32_t tIdx, LocalTensor<uint8_t>& w1Base, LocalTensor<half>& shBase) {
        const uint32_t tSlot = tIdx & 1;
        const uint32_t shSlot = tIdx % 3;
        const uint32_t kind = (tIdx < 8) ? (tIdx & 1) : 2;
        const uint32_t col = (tIdx < 8) ? ((tIdx >> 1) * W) : ((tIdx - 8) * W);
        const uint32_t N = (tIdx < 8) ? 512 : 256;
        const DataCopyParams wParams{static_cast<uint16_t>(K / 64), static_cast<uint16_t>(W),
                                     static_cast<uint16_t>(N - W), 0};
        const DataCopyParams sParams{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 16),
                                     static_cast<uint16_t>((N - W) / 16), 0};
        WaitFlag<HardEvent::MTE1_MTE2>(tSlot);
        if (kind == 0) {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtGate[col * 32], wParams);
        } else if (kind == 1) {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtUp[col * 32], wParams);
        } else {
            DataCopy(w1Base[tSlot * (K * W / 2)], wtRouter[col * 32], wParams);
        }
        SetFlag<HardEvent::MTE2_MTE1>(tSlot);

        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        if (kind == 0) {
            DataCopy(shBase[shSlot * shElems], sgGate[col], sParams);
        } else if (kind == 1) {
            DataCopy(shBase[shSlot * shElems], sgUp[col], sParams);
        } else {
            DataCopy(shBase[shSlot * shElems], sgRouter[col], sParams);
        }
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

    template<uint32_t Kind>
    __aicore__ inline void ReduceChunkImpl(uint32_t rowBase, uint32_t prevCol, uint32_t prevSlot, uint32_t prevShSlot,
                                           uint32_t chunkIdx, LocalTensor<int32_t>& relBase,
                                           LocalTensor<int32_t>& dotBase, LocalTensor<half>& shBase,
                                           LocalTensor<half>& outBase, LocalTensor<float>& tok,
                                           LocalTensor<half>& gateStrip, LocalTensor<half>& actFull) {
        const uint32_t vSlot = chunkIdx & 1;
        const uint32_t row = chunkIdx * Rows;
        auto dotDst = dotBase[vSlot * dotElems];
        auto outDst = outBase[vSlot * outElems];

        WaitFlag<HardEvent::V_MTE1>(vSlot);
        DataCopy(dotDst, relBase[(prevSlot * G * M + row) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(Rows * W / 8),
                                static_cast<uint16_t>((M - Rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(vSlot);
        WaitFlag<HardEvent::MTE1_V>(vSlot);
        if (chunkIdx == 0) WaitFlag<HardEvent::MTE2_V>(2 + prevShSlot);
        if constexpr (Kind == 1) {
            if (chunkIdx == 0) PipeBarrier<PIPE_V>();
        }
        if constexpr (Kind == 2) {
            WaitFlag<HardEvent::MTE3_V>(vSlot);
        }

        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto sp = (__ubuf__ half*)shBase[prevShSlot * shElems].GetPhyAddr();
        auto tp = (__ubuf__ float*)tok[row].GetPhyAddr();
        auto gp = (__ubuf__ half*)gateStrip[row * W].GetPhyAddr();
        auto ap = (__ubuf__ half*)actFull[row * 512 + prevCol].GetPhyAddr();
        auto hp = (__ubuf__ half*)outDst.GetPhyAddr();

        __VEC_SCOPE__ {
            auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            auto maskH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr uint16_t W16 = static_cast<uint16_t>(W);
            static constexpr uint16_t Rows16 = static_cast<uint16_t>(Rows);
            static constexpr uint16_t G16 = static_cast<uint16_t>(G);
            for (uint16_t j = 0; j < W16; j += 64) {
                for (uint16_t rr = 0; rr < Rows16; ++rr) {
                    Reg::RegTensor<int32_t> d;
                    Reg::RegTensor<half> hs, packed;
                    Reg::RegTensor<float> s, term, sum, token;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + j);
                    Reg::Cast<float, half, h2f>(s, hs, mask);
                    Reg::DataCopy(d, dp + rr * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, d, mask);
                    Reg::Mul(sum, term, s, mask);
                    for (uint16_t g = 1; g < G16; ++g) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + g * W16 + j);
                        Reg::Cast<float, half, h2f>(s, hs, mask);
                        Reg::DataCopy(d, dp + (g * Rows16 + rr) * W16 + j);
                        Reg::Cast<float, int32_t, i2f>(term, d, mask);
                        Reg::Mul(term, term, s, mask);
                        Reg::Add(sum, sum, term, mask);
                    }
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + rr);
                    Reg::Mul(sum, sum, token, mask);
                    Reg::Cast<half, float, f2h>(packed, sum, mask);
                    if constexpr (Kind == 0) {
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(gp + rr * W16 + j, packed, mask);
                    } else if constexpr (Kind == 1) {
                        Reg::RegTensor<half> gh, sgh, actH;
                        Reg::RegTensor<float> gf, denom, res;
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gh, gp + rr * W16 + j);
                        Reg::Cast<float, half, h2f>(gf, gh, mask);
                        Reg::Muls(denom, gf, -1.0f, mask);
                        Reg::Exp(denom, denom, mask);
                        Reg::Adds(denom, denom, 1.0f, mask);
                        Reg::Div(res, gf, denom, mask);
                        Reg::Cast<half, float, f2h>(sgh, res, mask);
                        // Both sgh and packed hold 64 values in even lanes (RegLayout::ZERO).
                        Reg::Mul(actH, sgh, packed, maskH);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(ap + rr * 512 + j, actH, mask);
                    } else {
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + rr * W16 + j, packed, mask);
                    }
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(vSlot);
        if (chunkIdx == Chunks - 1) SetFlag<HardEvent::V_MTE2>(2 + prevShSlot);
        if constexpr (Kind == 2) {
            SetFlag<HardEvent::V_MTE3>(vSlot);
            WaitFlag<HardEvent::V_MTE3>(vSlot);
            DataCopy(yRouter[static_cast<uint64_t>(rowBase + row) * 256 + prevCol], outDst,
                     DataCopyParams{static_cast<uint16_t>(Rows), static_cast<uint16_t>(W / 16), 0,
                                    static_cast<uint16_t>((256 - W) / 16)});
            SetFlag<HardEvent::MTE3_V>(vSlot);
        }
    }

    __aicore__ inline void ReduceChunk(uint32_t rowBase, uint32_t prevIdx, uint32_t prevSlot, uint32_t prevShSlot,
                                       uint32_t chunkIdx, LocalTensor<int32_t>& relBase,
                                       LocalTensor<int32_t>& dotBase, LocalTensor<half>& shBase,
                                       LocalTensor<half>& outBase, LocalTensor<float>& tok,
                                       LocalTensor<half>& gateStrip, LocalTensor<half>& actFull) {
        const uint32_t prevCol = (prevIdx < 8) ? ((prevIdx >> 1) * W) : ((prevIdx - 8) * W);
        if (prevIdx < 8) {
            if ((prevIdx & 1) == 0) {
                ReduceChunkImpl<0>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                                   relBase, dotBase, shBase, outBase, tok, gateStrip, actFull);
            } else {
                ReduceChunkImpl<1>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                                   relBase, dotBase, shBase, outBase, tok, gateStrip, actFull);
            }
        } else {
            ReduceChunkImpl<2>(rowBase, prevCol, prevSlot, prevShSlot, chunkIdx,
                               relBase, dotBase, shBase, outBase, tok, gateStrip, actFull);
        }
    }

    // Exact DynamicQuant of actFull[64, 512] FP16 in UB -> codesOut[64, 512] INT8 + scalesOut[64] FP32.
    __aicore__ inline void QuantizeActFull(uint32_t rowBase, LocalTensor<half>& actFull, LocalTensor<int8_t>& codesOut,
                                           LocalTensor<float>& maxima, LocalTensor<float>& scalesOut,
                                           LocalTensor<float>& half63, LocalTensor<float>& invbuf,
                                           LocalTensor<uint32_t>& selector) {
        constexpr uint16_t width = 512;
        auto xp = (__ubuf__ half*)actFull.GetPhyAddr();
        auto op = (__ubuf__ int8_t*)codesOut.GetPhyAddr();
        auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
        auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
        auto scaleP = (__ubuf__ uint32_t*)scalesOut.GetPhyAddr();
        auto cut = (__ubuf__ float*)half63.GetPhyAddr();
        auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
        auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();

        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            auto allH = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
            Reg::RegTensor<uint16_t> mask7fff, raw, largest;
            Reg::Duplicate(mask7fff, static_cast<uint16_t>(0x7fff), allH);
            for (uint16_t r = 0; r < static_cast<uint16_t>(M); ++r) {
                Reg::Duplicate(largest, static_cast<uint16_t>(0), allH);
                for (uint16_t j = 0; j < width; j += 128) {
                    Reg::DataCopy(raw, (__ubuf__ uint16_t*)xp + r * width + j);
                    Reg::And(raw, raw, mask7fff, allH);
                    Reg::Max(largest, largest, raw, allH);
                }
                Reg::ReduceMax(raw, largest, allH);
                Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp + r, raw, allH);
            }
        }
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            auto active = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<half> h;
            Reg::RegTensor<float> maxFp, halfFp, sentinel;
            Reg::RegTensor<uint32_t> bits, m, E, signif, num, s6, s7, f6, f7, v, tmp, a, b, c, d, one, zero, hidden,
                q, rem, adj, scaleBits, expR, invBits, extra, flags, seed, minus, selected, sh;
            Reg::MaskReg positive, lowerShift, larger, eq, hasHalf63;
            Reg::Duplicate(hidden, 8388608u, active);
            Reg::Duplicate(one, 1u, active);
            Reg::Duplicate(zero, 0u, active);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, hmp);
            Reg::Cast<float, half, up>(maxFp, h, active);
            Reg::DataCopy(mp, maxFp, active);
            bits = (Reg::RegTensor<uint32_t>&)maxFp;
            Reg::Compare<uint32_t, CMPMODE::NE>(positive, bits, zero, active);
            Reg::ShiftRights(E, bits, static_cast<int16_t>(23), active);
            Reg::Duplicate(tmp, 0x7fffffu, active);
            Reg::And(m, bits, tmp, active);
            Reg::Or(m, m, hidden, active);
            Reg::ShiftRights(signif, m, static_cast<int16_t>(13), active);
            Reg::Duplicate(tmp, 2032u, active);
            Reg::Compare<uint32_t, CMPMODE::GE>(lowerShift, signif, tmp, active);
            Reg::ShiftLefts(s6, m, static_cast<int16_t>(6), active);
            Reg::ShiftLefts(s7, m, static_cast<int16_t>(7), active);
            Reg::Select(num, s6, s7, lowerShift);
            Reg::Adds(v, num, 63u, active);
            Reg::ShiftRights(a, v, static_cast<int16_t>(7), active);
            Reg::ShiftRights(b, v, static_cast<int16_t>(14), active);
            Reg::ShiftRights(c, v, static_cast<int16_t>(21), active);
            Reg::ShiftRights(d, v, static_cast<int16_t>(28), active);
            Reg::Add(q, a, b, active);
            Reg::Add(q, q, c, active);
            Reg::Add(q, q, d, active);
            Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), active);
            Reg::Sub(tmp, tmp, q, active);
            Reg::Sub(rem, v, tmp, active);
            Reg::ShiftRights(adj, rem, static_cast<int16_t>(7), active);
            Reg::Add(adj, adj, rem, active);
            Reg::Adds(adj, adj, 1u, active);
            Reg::ShiftRights(adj, adj, static_cast<int16_t>(7), active);
            Reg::Add(q, q, adj, active);
            Reg::Duplicate(f6, 6u, active);
            Reg::Duplicate(f7, 7u, active);
            Reg::Select(sh, f6, f7, lowerShift);
            Reg::Sub(expR, E, sh, active);
            Reg::ShiftLefts(expR, expR, static_cast<int16_t>(23), active);
            Reg::Sub(tmp, q, hidden, active);
            Reg::Add(scaleBits, expR, tmp, active);
            Reg::Select(scaleBits, scaleBits, zero, positive);
            Reg::DataCopy(scaleP, scaleBits, active);
            Reg::ShiftLefts(tmp, q, static_cast<int16_t>(7), active);
            Reg::Sub(tmp, tmp, q, active);
            Reg::Sub(tmp, tmp, num, active);
            Reg::ShiftRights(extra, q, static_cast<int16_t>(18), active);
            Reg::Compare<int32_t, CMPMODE::GT>(hasHalf63, (Reg::RegTensor<int32_t>&)tmp, (Reg::RegTensor<int32_t>&)extra, active);
            Reg::Muls(halfFp, maxFp, 0.5f, active);
            Reg::Duplicate(sentinel, -1.f, active);
            Reg::Select(halfFp, halfFp, sentinel, hasHalf63);
            Reg::DataCopy(cut, halfFp, active);
            Reg::Duplicate(tmp, 127u, active);
            Reg::And(a, signif, tmp, active);
            Reg::ShiftRights(b, signif, static_cast<int16_t>(7), active);
            Reg::Add(a, a, b, active);
            Reg::Compare<uint32_t, CMPMODE::EQ>(eq, a, tmp, active);
            Reg::Select(flags, one, zero, eq);
            Reg::Select(flags, flags, one, positive);
            Reg::DataCopy(sflags, flags, active);
            Reg::Duplicate(a, 2032u, active);
            Reg::Duplicate(b, 4064u, active);
            Reg::Compare<uint32_t, CMPMODE::LE>(lowerShift, signif, a, active);
            Reg::Select(seed, a, b, lowerShift);
            Reg::Sub(rem, seed, signif, active);
            Reg::Duplicate(q, 1u, active);
            for (uint16_t bit = 0; bit < 23; ++bit) {
                Reg::ShiftLefts(rem, rem, static_cast<int16_t>(1), active);
                Reg::Compare<uint32_t, CMPMODE::GE>(larger, rem, signif, active);
                Reg::Sub(minus, rem, signif, active);
                Reg::Select(rem, minus, rem, larger);
                Reg::Select(selected, one, zero, larger);
                Reg::ShiftLefts(q, q, static_cast<int16_t>(1), active);
                Reg::Or(q, q, selected, active);
            }
            Reg::ShiftLefts(rem, rem, static_cast<int16_t>(1), active);
            Reg::Compare<uint32_t, CMPMODE::GT>(larger, rem, signif, active);
            Reg::Select(adj, one, zero, larger);
            Reg::Add(q, q, adj, active);
            Reg::Duplicate(a, 260u, active);
            Reg::Duplicate(b, 259u, active);
            Reg::Select(expR, a, b, lowerShift);
            Reg::Sub(expR, expR, E, active);
            Reg::ShiftLefts(expR, expR, static_cast<int16_t>(23), active);
            Reg::Sub(tmp, q, hidden, active);
            Reg::Add(invBits, expR, tmp, active);
            Reg::Select(invBits, invBits, zero, positive);
            Reg::DataCopy((__ubuf__ uint32_t*)ip, invBits, active);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait floorInt = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
            static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            uint32_t lanes = 64;
            auto bytes = Reg::UpdateMask<uint8_t>(lanes);
            Reg::RegTensor<float> a, inv, one, limit, only63, m63, fp, mag, ratio, lo, hi, mid, lhs, rhs, value, negative, zero;
            Reg::RegTensor<int32_t> q;
            Reg::RegTensor<half> h;
            Reg::RegTensor<float> hp, hm, cv, negcv;
            Reg::MaskReg gt, eq, except, sign;
            Reg::Duplicate(one, 1.f, all);
            Reg::Duplicate(limit, 127.f, all);
            Reg::Duplicate(m63, 63.f, all);
            Reg::Duplicate(zero, 0.f, all);
            for (uint16_t r = 0; r < static_cast<uint16_t>(M); ++r) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(a, mp + r);
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(only63, cut + r);
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip + r);
                Reg::Muls(hp, a, 0.5f, all);
                Reg::Neg(hm, hp, all);
                Reg::Compare<float, CMPMODE::EQ>(eq, hp, only63, all);
                Reg::Duplicate(cv, 64.f, all);
                Reg::Select(cv, m63, cv, eq);
                Reg::Neg(negcv, cv, all);
                if (!sflags[r]) {
                    for (uint16_t j = 0; j < width; j += 64) {
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, xp + r * width + j);
                        Reg::Cast<float, half, up>(fp, h, all);
                        Reg::Mul(value, fp, inv, all);
                        Reg::Compare<float, CMPMODE::EQ>(eq, fp, hp, all);
                        Reg::Select(value, cv, value, eq);
                        Reg::Compare<float, CMPMODE::EQ>(eq, fp, hm, all);
                        Reg::Select(value, negcv, value, eq);
                        Reg::Cast<int32_t, float, nearest>(q, value, all);
                        Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                        Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                        Reg::DataCopy(op + r * width + j, (Reg::RegTensor<int8_t>&)q, bytes);
                    }
                    continue;
                }
                for (uint16_t j = 0; j < width; j += 64) {
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, xp + r * width + j);
                    Reg::Cast<float, half, up>(fp, h, all);
                    Reg::Abs(mag, fp, all);
                    Reg::Mul(ratio, mag, inv, all);
                    Reg::Cast<int32_t, float, floorInt>(q, ratio, all);
                    Reg::Cast<float, int32_t, toFloat>(lo, q, all);
                    Reg::Adds(hi, lo, 1.f, all);
                    Reg::Adds(mid, lo, 0.5f, all);
                    Reg::Muls(lhs, mag, 127.f, all);
                    Reg::Mul(rhs, mid, a, all);
                    Reg::Compare<float, CMPMODE::GT>(gt, lhs, rhs, all);
                    Reg::Compare<float, CMPMODE::EQ>(eq, lhs, rhs, all);
                    Reg::Select(value, hi, lo, gt);
                    Reg::Select(value, mid, value, eq);
                    Reg::Compare<float, CMPMODE::EQ>(except, mag, only63, all);
                    Reg::Select(value, m63, value, except);
                    Reg::Neg(negative, value, all);
                    Reg::Compare<float, CMPMODE::LT>(sign, fp, zero, all);
                    Reg::Select(value, negative, value, sign);
                    Reg::Cast<int32_t, float, nearest>(q, value, all);
                    Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                    Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                    Reg::DataCopy(op + r * width + j, (Reg::RegTensor<int8_t>&)q, bytes);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(sharedCodesGM[static_cast<uint64_t>(rowBase) * width], codesOut, M * width);
        DataCopy(sharedScalesGM[rowBase], scalesOut, M);
    }

public:
    __aicore__ inline void Run(uint32_t totalRows, GM_ADDR x0, GM_ADDR t,
                               GM_ADDR gateWeight, GM_ADDR gateScale,
                               GM_ADDR upWeight, GM_ADDR upScale,
                               GM_ADDR routerWeight, GM_ADDR routerScale,
                               GM_ADDR sharedCodes, GM_ADDR sharedScales, GM_ADDR router) {
        if (totalRows == 0 || (totalRows % M) != 0) return;
        x.SetGlobalBuffer((__gm__ int8_t*)x0);
        ts.SetGlobalBuffer((__gm__ float*)t);
        wtGate.SetGlobalBuffer((__gm__ uint8_t*)gateWeight);
        sgGate.SetGlobalBuffer((__gm__ half*)gateScale);
        wtUp.SetGlobalBuffer((__gm__ uint8_t*)upWeight);
        sgUp.SetGlobalBuffer((__gm__ half*)upScale);
        wtRouter.SetGlobalBuffer((__gm__ uint8_t*)routerWeight);
        sgRouter.SetGlobalBuffer((__gm__ half*)routerScale);
        sharedCodesGM.SetGlobalBuffer((__gm__ int8_t*)sharedCodes);
        sharedScalesGM.SetGlobalBuffer((__gm__ float*)sharedScales);
        yRouter.SetGlobalBuffer((__gm__ half*)router);

        TPipe p;
        p.InitBuffer(lhs, M * K);
        p.InitBuffer(rhs, 2 * (K * W / 2));
        p.InitBuffer(relay, 2 * G * M * W * sizeof(int32_t));
        p.InitBuffer(a0, 2 * 16384);
        p.InitBuffer(b0, 2 * 128 * W);
        p.InitBuffer(c0, 2 * M * W * sizeof(int32_t));
        p.InitBuffer(work, ubBytes);

        auto dotBase = work.template Get<int32_t>();
        auto shBase = dotBase[2 * dotElems].template ReinterpretCast<half>();
        auto outBase = shBase[3 * shElems];
        auto tok = outBase[2 * outElems].template ReinterpretCast<float>();
        auto gateStrip = tok[M].template ReinterpretCast<half>();
        auto actFull = gateStrip[gateStripElems];
        auto maxima = actFull[actFullElems].template ReinterpretCast<float>();
        auto scalesOut = maxima[M];
        auto half63 = scalesOut[M];
        auto invbuf = half63[M];
        auto selector = invbuf[M].template ReinterpretCast<uint32_t>();

        auto a1 = lhs.template Get<int8_t>();
        auto w1Base = rhs.template Get<uint8_t>();
        auto relBase = relay.template Get<int32_t>();
        auto caBase = a0.template Get<int8_t>();
        auto cbBase = b0.template Get<uint8_t>();
        auto ccBase = c0.template Get<int32_t>();

        FixpipeParamsV220 fp{};
        fp.mSize = M; fp.nSize = W; fp.srcStride = M; fp.dstStride = W; fp.quantPre = QuantMode_t::NoQuant;

        for (uint32_t rowBase = 0; rowBase < totalRows; rowBase += M) {
            DataCopy(tok, ts[rowBase], M);
            StageA(rowBase);

            // Never use HardEvent::M_MTE1(0,1,2) (reserved by TPipe::Init()) or ID 7 (auto-sync).
            SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::V_MTE2>(2);    SetFlag<HardEvent::V_MTE2>(3); SetFlag<HardEvent::V_MTE2>(4);
            SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
            SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
            SetFlag<HardEvent::FIX_M>(4);     SetFlag<HardEvent::FIX_M>(5);
            SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);

            FetchTile(0, w1Base, shBase);
            for (uint32_t tIdx = 0; tIdx < NumTiles; ++tIdx) {
                const uint32_t tSlot = tIdx & 1;
                if (tIdx + 1 < NumTiles) FetchTile(tIdx + 1, w1Base, shBase);
                const bool hasPrev = tIdx > 0;
                const uint32_t prevIdx = tIdx - 1;
                const uint32_t prevSlot = prevIdx & 1;
                const uint32_t prevShSlot = prevIdx % 3;

                WaitFlag<HardEvent::MTE2_MTE1>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t nextChunk = 0;
                for (uint32_t g = 0; g < G; ++g) {
                    const uint32_t gSlot = g & 1;
                    WaitFlag<HardEvent::M_MTE1>(4 + gSlot);
                    LoadData(caBase[gSlot * 16384], a1[g * 16384], {0, 32, 1, 0, 0, false, 0});
                    LoadData(cbBase[gSlot * 128 * W], w1Base[tSlot * (K * W / 2) + g * 128 * W],
                             {0, static_cast<uint8_t>(4 * (W / 16)), 1, 0, 0, false, 0});
                    SetFlag<HardEvent::MTE1_M>(4 + gSlot);
                    if (g == G - 1) SetFlag<HardEvent::MTE1_MTE2>(tSlot);

                    WaitFlag<HardEvent::FIX_M>(4 + gSlot);
                    WaitFlag<HardEvent::MTE1_M>(4 + gSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[gSlot * M * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[gSlot * 16384].GetPhyAddr(),
                             (__cb__ void*)cbBase[gSlot * 128 * W].GetPhyAddr(),
                             0, M, 256, W, 0, false, false, true);
                    SetFlag<HardEvent::M_MTE1>(4 + gSlot);
                    SetFlag<HardEvent::M_FIX>(4 + gSlot);

                    WaitFlag<HardEvent::M_FIX>(4 + gSlot);
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(relBase[(tSlot * G + g) * M * W], ccBase[gSlot * M * W], fp);
                    SetFlag<HardEvent::FIX_M>(4 + gSlot);

                    if (hasPrev) {
                        const uint32_t target = ((g + 1) * Chunks) / G;
                        while (nextChunk < target) {
                            ReduceChunk(rowBase, prevIdx, prevSlot, prevShSlot, nextChunk,
                                        relBase, dotBase, shBase, outBase, tok, gateStrip, actFull);
                            ++nextChunk;
                        }
                    }
                }
                SetFlag<HardEvent::FIX_MTE1>(tSlot);
                if (hasPrev) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
            }
            // Drain final tile (router col 128).
            {
                const uint32_t lastIdx = NumTiles - 1;
                const uint32_t lastSlot = lastIdx & 1;
                const uint32_t lastShSlot = lastIdx % 3;
                WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
                for (uint32_t c = 0; c < Chunks; ++c) {
                    ReduceChunk(rowBase, lastIdx, lastSlot, lastShSlot, c,
                                relBase, dotBase, shBase, outBase, tok, gateStrip, actFull);
                }
                SetFlag<HardEvent::MTE1_FIX>(lastSlot);
            }

            WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(2);    WaitFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(4);
            WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
            WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
            WaitFlag<HardEvent::FIX_M>(4);     WaitFlag<HardEvent::FIX_M>(5);
            WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);

            // Now dotBase (32 KiB) is free; reuse it for codesOut[64, 512] INT8!
            auto codesOut = dotBase.template ReinterpretCast<int8_t>();
            QuantizeActFull(rowBase, actFull, codesOut, maxima, scalesOut, half63, invbuf, selector);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

extern "C" __global__ __aicore__ void x90_moe_input_projections(
    GM_ADDR x, GM_ADDR token_scale,
    GM_ADDR gate_weight, GM_ADDR gate_scale,
    GM_ADDR up_weight, GM_ADDR up_scale,
    GM_ADDR router_weight, GM_ADDR router_scale,
    GM_ADDR shared_codes, GM_ADDR shared_scales, GM_ADDR router,
    GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    MoeInputProjectionsFused projections;
    projections.Run(cfg.rows, x, token_scale, gate_weight, gate_scale, up_weight, up_scale,
                    router_weight, router_scale, shared_codes, shared_scales, router);
}
