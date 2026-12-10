#include "kernel_operator.h"
using namespace AscendC;

union GdrFloatBits {
    float f;
    uint32_t i;
};
__aicore__ inline void RowKeys(LocalTensor<half> raw, LocalTensor<uint32_t> info) {
    auto x=(__ubuf__ uint16_t*)raw.GetPhyAddr();
    auto output=(__ubuf__ uint32_t*)info.GetPhyAddr();
    __VEC_SCOPE__ {
        auto all=Reg::CreateMask<uint32_t,Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> magnitude, absMask, signbit, positive, negative,sign,zero,ids,index,bias,maxRaw,best,winner,t;
        Reg::RegTensor<uint32_t> key0,key1,key2,key3;
        Reg::RegTensor<uint16_t> narrow;
        static constexpr Reg::CastTrait ext={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
        Reg::Duplicate(absMask,32767u,all);Reg::Duplicate(signbit,32768u,all);Reg::Duplicate(zero,0u,all);Reg::Duplicate(maxRaw,0u,all);
        Reg::Arange((Reg::RegTensor<int32_t>&)index,0);Reg::Duplicate(bias,255u,all);
        {

            Reg::DataCopy<uint16_t,Reg::LoadDist::DIST_UNPACK_B16>(narrow,x+0);
            Reg::Cast<uint32_t,uint16_t,ext>(positive,narrow,all);
            Reg::And(magnitude,positive,absMask,all);Reg::Max(maxRaw,maxRaw,magnitude,all);
            Reg::And(sign,positive,signbit,all);Reg::MaskReg isNeg;
            Reg::Compare<uint32_t,CMPMODE::NE>(isNeg,sign,zero,all);
            Reg::Sub(negative,signbit,magnitude,all);Reg::Add(positive,signbit,magnitude,all);
            Reg::Select(t,negative,positive,isNeg);
            Reg::ShiftLefts(t,t,static_cast<int16_t>(8),all);Reg::Sub(ids,bias,index,all);Reg::Or(key0,t,ids,all);
            Reg::Adds(index,index,64u,all);
                }
        {

            Reg::DataCopy<uint16_t,Reg::LoadDist::DIST_UNPACK_B16>(narrow,x+64);
            Reg::Cast<uint32_t,uint16_t,ext>(positive,narrow,all);
            Reg::And(magnitude,positive,absMask,all);Reg::Max(maxRaw,maxRaw,magnitude,all);
            Reg::And(sign,positive,signbit,all);Reg::MaskReg isNeg;
            Reg::Compare<uint32_t,CMPMODE::NE>(isNeg,sign,zero,all);
            Reg::Sub(negative,signbit,magnitude,all);Reg::Add(positive,signbit,magnitude,all);
            Reg::Select(t,negative,positive,isNeg);
            Reg::ShiftLefts(t,t,static_cast<int16_t>(8),all);Reg::Sub(ids,bias,index,all);Reg::Or(key1,t,ids,all);
            Reg::Adds(index,index,64u,all);
                }
        {

            Reg::DataCopy<uint16_t,Reg::LoadDist::DIST_UNPACK_B16>(narrow,x+128);
            Reg::Cast<uint32_t,uint16_t,ext>(positive,narrow,all);
            Reg::And(magnitude,positive,absMask,all);Reg::Max(maxRaw,maxRaw,magnitude,all);
            Reg::And(sign,positive,signbit,all);Reg::MaskReg isNeg;
            Reg::Compare<uint32_t,CMPMODE::NE>(isNeg,sign,zero,all);
            Reg::Sub(negative,signbit,magnitude,all);Reg::Add(positive,signbit,magnitude,all);
            Reg::Select(t,negative,positive,isNeg);
            Reg::ShiftLefts(t,t,static_cast<int16_t>(8),all);Reg::Sub(ids,bias,index,all);Reg::Or(key2,t,ids,all);
            Reg::Adds(index,index,64u,all);
                }
        {

            Reg::DataCopy<uint16_t,Reg::LoadDist::DIST_UNPACK_B16>(narrow,x+192);
            Reg::Cast<uint32_t,uint16_t,ext>(positive,narrow,all);
            Reg::And(magnitude,positive,absMask,all);Reg::Max(maxRaw,maxRaw,magnitude,all);
            Reg::And(sign,positive,signbit,all);Reg::MaskReg isNeg;
            Reg::Compare<uint32_t,CMPMODE::NE>(isNeg,sign,zero,all);
            Reg::Sub(negative,signbit,magnitude,all);Reg::Add(positive,signbit,magnitude,all);
            Reg::Select(t,negative,positive,isNeg);
            Reg::ShiftLefts(t,t,static_cast<int16_t>(8),all);Reg::Sub(ids,bias,index,all);Reg::Or(key3,t,ids,all);
            Reg::Adds(index,index,64u,all);
                }
        Reg::ReduceMax(t,maxRaw,all);Reg::DataCopy<uint32_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(output+9,t,all);
        for(uint16_t j=0;j<9;++j) {
            Reg::Max(best,key0,key1,all);Reg::Max(t,key2,key3,all);Reg::Max(best,best,t,all);
            Reg::ReduceMax(winner,best,all);Reg::DataCopy<uint32_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(output+j,winner,all);
            Reg::Duplicate(winner,winner,all);
            {

                Reg::MaskReg isWinner;Reg::Compare<uint32_t,CMPMODE::EQ>(isWinner,key0,winner,all);
                Reg::Select(key0,zero,key0,isWinner);
                        }
            {

                Reg::MaskReg isWinner;Reg::Compare<uint32_t,CMPMODE::EQ>(isWinner,key1,winner,all);
                Reg::Select(key1,zero,key1,isWinner);
                        }
            {

                Reg::MaskReg isWinner;Reg::Compare<uint32_t,CMPMODE::EQ>(isWinner,key2,winner,all);
                Reg::Select(key2,zero,key2,isWinner);
                        }
            {

                Reg::MaskReg isWinner;Reg::Compare<uint32_t,CMPMODE::EQ>(isWinner,key3,winner,all);
                Reg::Select(key3,zero,key3,isWinner);
                        }
        }
    }
}
__aicore__ inline void Transpose64x256Half(LocalTensor<half> dst, LocalTensor<half> src) {
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    params.repeatTimes = 16;
    params.srcRepStride = 1;
    params.dstRepStride = 64;
    uint64_t srcList[16];
    uint64_t dstList[16];
    for (uint32_t rTile = 0; rTile < 4; ++rTile) {
        for (uint32_t r = 0; r < 16; ++r) {
            srcList[r] = static_cast<uint64_t>(src[(rTile * 16 + r) * 256].GetPhyAddr());
        }
        for (uint32_t c = 0; c < 16; ++c) {
            dstList[c] = static_cast<uint64_t>(dst[c * 64 + rTile * 16].GetPhyAddr());
        }
        TransDataTo5HD<half>(dstList, srcList, params);
    }
}

__aicore__ inline void BuildRouterGatherTables(LocalTensor<uint32_t> idxGather,
                                               LocalTensor<uint32_t> scoreGather) {
    auto ip = reinterpret_cast<__ubuf__ uint32_t *>(idxGather.GetPhyAddr());
    auto sp = reinterpret_cast<__ubuf__ uint32_t *>(scoreGather.GetPhyAddr());
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> base, idx, row, rank, off, off4, off2, mask7;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(base), 0);
        Reg::Duplicate(mask7, 7u, all);
        for (uint16_t b = 0; b < 8; ++b) {
            Reg::Adds(idx, base, static_cast<uint32_t>(b) * 64u, all);
            Reg::ShiftRights(row, idx, static_cast<int16_t>(3), all);
            Reg::And(rank, idx, mask7, all);
            Reg::ShiftLefts(rank, rank, static_cast<int16_t>(6), all);
            Reg::Add(off, rank, row, all);
            Reg::ShiftLefts(off4, off, static_cast<int16_t>(2), all);
            Reg::ShiftLefts(off2, off, static_cast<int16_t>(1), all);
            Reg::DataCopy(ip + b * 64, off4, all);
            Reg::DataCopy(sp + b * 64, off2, all);
        }
    }
}

__aicore__ inline void RowKeysBatchTransposed(LocalTensor<half> transRows, LocalTensor<uint32_t> keysT) {
    auto xBase = reinterpret_cast<__ubuf__ uint16_t *>(transRows.GetPhyAddr());
    auto outBase = reinterpret_cast<__ubuf__ uint32_t *>(keysT.GetPhyAddr());
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> absMask, signbit, zero, maxRaw;
        Reg::RegTensor<uint32_t> r0, r1, r2, r3, r4, r5, r6, r7, r8;
        Reg::RegTensor<uint32_t> raw, mag, sign, neg, pos, t, cand, lo0, hi0, lo1, hi1;
        Reg::RegTensor<uint16_t> narrow;
        Reg::MaskReg isNeg;
        static constexpr Reg::CastTrait ext = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        Reg::Duplicate(absMask, 32767u, all);
        Reg::Duplicate(signbit, 32768u, all);
        Reg::Duplicate(zero, 0u, all);
        Reg::Duplicate(maxRaw, 0u, all);
        Reg::Duplicate(r0, 0u, all);
        Reg::Duplicate(r1, 0u, all);
        Reg::Duplicate(r2, 0u, all);
        Reg::Duplicate(r3, 0u, all);
        Reg::Duplicate(r4, 0u, all);
        Reg::Duplicate(r5, 0u, all);
        Reg::Duplicate(r6, 0u, all);
        Reg::Duplicate(r7, 0u, all);
        Reg::Duplicate(r8, 0u, all);
        for (uint16_t e = 0; e < 256; ++e) {
            Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(narrow, xBase + e * 64);
            Reg::Cast<uint32_t, uint16_t, ext>(raw, narrow, all);
            Reg::And(mag, raw, absMask, all);
            Reg::Max(maxRaw, maxRaw, mag, all);
            Reg::And(sign, raw, signbit, all);
            Reg::Compare<uint32_t, CMPMODE::NE>(isNeg, sign, zero, all);
            Reg::Sub(neg, signbit, mag, all);
            Reg::Add(pos, signbit, mag, all);
            Reg::Select(t, neg, pos, isNeg);
            Reg::ShiftLefts(t, t, static_cast<int16_t>(8), all);
            Reg::Adds(cand, t, static_cast<uint32_t>(255u - e), all);
            Reg::Max(hi0, r0, cand, all); Reg::Min(lo0, r0, cand, all); r0 = hi0;
            Reg::Max(hi1, r1, lo0, all);  Reg::Min(lo1, r1, lo0, all);  r1 = hi1;
            Reg::Max(hi0, r2, lo1, all);  Reg::Min(lo0, r2, lo1, all);  r2 = hi0;
            Reg::Max(hi1, r3, lo0, all);  Reg::Min(lo1, r3, lo0, all);  r3 = hi1;
            Reg::Max(hi0, r4, lo1, all);  Reg::Min(lo0, r4, lo1, all);  r4 = hi0;
            Reg::Max(hi1, r5, lo0, all);  Reg::Min(lo1, r5, lo0, all);  r5 = hi1;
            Reg::Max(hi0, r6, lo1, all);  Reg::Min(lo0, r6, lo1, all);  r6 = hi0;
            Reg::Max(hi1, r7, lo0, all);  Reg::Min(lo1, r7, lo0, all);  r7 = hi1;
            Reg::Max(r8, r8, lo1, all);
        }
        Reg::DataCopy(outBase + 0 * 64, r0, all);
        Reg::DataCopy(outBase + 1 * 64, r1, all);
        Reg::DataCopy(outBase + 2 * 64, r2, all);
        Reg::DataCopy(outBase + 3 * 64, r3, all);
        Reg::DataCopy(outBase + 4 * 64, r4, all);
        Reg::DataCopy(outBase + 5 * 64, r5, all);
        Reg::DataCopy(outBase + 6 * 64, r6, all);
        Reg::DataCopy(outBase + 7 * 64, r7, all);
        Reg::DataCopy(outBase + 8 * 64, r8, all);
        Reg::DataCopy(outBase + 9 * 64, maxRaw, all);
    }
}

__aicore__ inline void ProcessTop8Batch(LocalTensor<uint32_t> keysT,
                                        LocalTensor<half> top8HalfT,
                                        LocalTensor<float> expT,
                                        LocalTensor<int32_t> idxT,
                                        LocalTensor<half> scoreHalfT,
                                        LocalTensor<uint32_t> rowBad,
                                        LocalTensor<uint32_t> anyBadBuf) {
    auto kp = reinterpret_cast<__ubuf__ uint32_t *>(keysT.GetPhyAddr());
    auto topH = reinterpret_cast<__ubuf__ uint16_t *>(top8HalfT.GetPhyAddr());
    auto topHf = reinterpret_cast<__ubuf__ half *>(top8HalfT.GetPhyAddr());
    auto ep = reinterpret_cast<__ubuf__ float *>(expT.GetPhyAddr());
    auto idxOut = reinterpret_cast<__ubuf__ uint32_t *>(idxT.GetPhyAddr());
    auto scOutH = reinterpret_cast<__ubuf__ half *>(scoreHalfT.GetPhyAddr());
    auto rbOut = reinterpret_cast<__ubuf__ uint32_t *>(rowBad.GetPhyAddr());
    auto abOut = reinterpret_cast<__ubuf__ uint32_t *>(anyBadBuf.GetPhyAddr());

    // Pass 1: Decode top-9 indices and reconstruct FP16 bit patterns contiguously (no Reg::Scatter).
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> mask255, bias255, signbit, w, low8, idx, t, negMag, negRaw, posRaw, rawU16;
        Reg::MaskReg isNeg;
        Reg::Duplicate(mask255, 255u, all);
        Reg::Duplicate(bias255, 255u, all);
        Reg::Duplicate(signbit, 32768u, all);
        for (uint16_t rank = 0; rank < 9; ++rank) {
            Reg::DataCopy(w, kp + rank * 64);
            if (rank < 8) {
                Reg::And(low8, w, mask255, all);
                Reg::Sub(idx, bias255, low8, all);
                Reg::DataCopy(idxOut + rank * 64, idx, all);
            }
            Reg::ShiftRights(t, w, static_cast<int16_t>(8), all);
            Reg::Compare<uint32_t, CMPMODE::LT>(isNeg, t, signbit, all);
            Reg::Sub(negMag, signbit, t, all);
            Reg::Or(negRaw, negMag, signbit, all);
            Reg::Sub(posRaw, t, signbit, all);
            Reg::Select(rawU16, negRaw, posRaw, isNeg);
            Reg::DataCopy<uint16_t, Reg::StoreDist::DIST_PACK_B32>(
                topH + rank * 64, reinterpret_cast<Reg::RegTensor<uint16_t> &>(rawU16), all);
        }
    }
    PipeBarrier<PIPE_V>();

    // Pass 2: Vectorized top-8 normalized softmax over 64 rows; guard non-finite, near-ties, underflow, and FP16 rounding margin.
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        auto allU = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        Reg::RegTensor<uint32_t> maxRaw, infBound, zeroU, oneU, badU, reduced;
        Reg::RegTensor<uint32_t> loBound, hiBound, mask8191, midLo, midHi, lowBits;
        Reg::RegTensor<float> zeroF, oneF, tieEps, underEps, v0, prevV, vr, diff, sh, er, sumExp, invSum, qv;
        Reg::RegTensor<half> hv, hq;
        Reg::MaskReg mBad, mOk, mTie, mUnder, mLo, mHi, mMidA, mMidB;

        Reg::Duplicate(infBound, 0x7c00u, allU);
        Reg::Duplicate(zeroU, 0u, allU);
        Reg::Duplicate(oneU, 1u, allU);
        Reg::Duplicate(loBound, 0x38800000u, allU);
        Reg::Duplicate(hiBound, 0x3f800000u, allU);
        Reg::Duplicate(mask8191, 8191u, allU);
        Reg::Duplicate(midLo, 4096u - 32u, allU);
        Reg::Duplicate(midHi, 4096u + 32u, allU);
        Reg::Duplicate(zeroF, 0.0f, all);
        Reg::Duplicate(oneF, 1.0f, all);
        Reg::Duplicate(tieEps, 0.00001f, all);
        Reg::Duplicate(underEps, 70.0f, all);

        Reg::DataCopy(maxRaw, kp + 9 * 64);
        Reg::Compare<uint32_t, CMPMODE::GE>(mBad, maxRaw, infBound, allU);
        Reg::Select(badU, oneU, zeroU, mBad);
        Reg::Compare<uint32_t, CMPMODE::EQ>(mOk, badU, zeroU, allU);

        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, topHf);
        Reg::Cast<float, half, h2f>(v0, hv, all);
        prevV = v0;
        sumExp = oneF;
        Reg::DataCopy(ep, oneF, all);

        for (uint16_t rank = 1; rank < 9; ++rank) {
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, topHf + rank * 64);
            Reg::Cast<float, half, h2f>(vr, hv, all);
            if (rank == 8) {
                Reg::Sub(diff, prevV, vr, all);
                Reg::Compare<float, CMPMODE::LE>(mTie, diff, tieEps, all);
                Reg::Select(badU, oneU, badU, mTie);
            }
            prevV = vr;
            if (rank < 8) {
                Reg::Sub(diff, v0, vr, all);
                Reg::Compare<float, CMPMODE::GE>(mUnder, diff, underEps, all);
                Reg::Select(badU, oneU, badU, mUnder);
                Reg::Sub(sh, vr, v0, all);
                Reg::Select(sh, sh, zeroF, mOk);
                Reg::Exp(er, sh, all);
                Reg::DataCopy(ep + rank * 64, er, all);
                Reg::Add(sumExp, sumExp, er, all);
            }
        }

        Reg::Div(invSum, oneF, sumExp, all);
        for (uint16_t rank = 0; rank < 8; ++rank) {
            Reg::DataCopy(er, ep + rank * 64);
            Reg::Mul(qv, er, invSum, all);
            Reg::Cast<half, float, f2h>(hq, qv, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(scOutH + rank * 64, hq, all);
        }

        Reg::DataCopy(rbOut, badU, allU);
        Reg::ReduceMax(reduced, badU, allU);
        Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(abOut, reduced, allU);
    }
}

__aicore__ inline void RowsMatch(LocalTensor<half> row, LocalTensor<uint32_t> info) {
    auto x=(__ubuf__ uint32_t*)row.GetPhyAddr();auto out=(__ubuf__ uint32_t*)info.GetPhyAddr();
    __VEC_SCOPE__ {
        auto all=Reg::CreateMask<uint32_t,Reg::MaskPattern::ALL>();Reg::RegTensor<uint32_t>a,b,c,d;
        Reg::DataCopy(a,x);Reg::DataCopy(b,x-128);Reg::Xor(a,a,b,all);
        Reg::DataCopy(b,x+64);Reg::DataCopy(c,x-64);Reg::Xor(b,b,c,all);Reg::Or(c,a,b,all);
        Reg::ReduceMax(d,c,all);Reg::DataCopy<uint32_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(out,d,all);
    }
}

__aicore__ inline void LaneSum(LocalTensor<float> exps,LocalTensor<float> result) {
    auto x=(__ubuf__ float*)exps.GetPhyAddr();auto d=(__ubuf__ float*)result.GetPhyAddr();
    __VEC_SCOPE__ {
        auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();Reg::RegTensor<float> sum,v;
        Reg::Duplicate(sum,0.f,all);
        for(uint16_t i=0;i<32;++i){
            Reg::DataCopy(v,x+i*8);Reg::Add(sum,sum,v,all);
        }
        Reg::DataCopy(d,sum,all);
    }
}

struct SelectEight {
    LocalTensor<float> logits;
    LocalTensor<int32_t> ids;
    float lv[256];
    int32_t d[256];
    __aicore__ inline bool before(int i, int j) { return lv[d[i]] > lv[d[j]]; }
    __aicore__ inline void swap(int i, int j) { const int save = d[i]; d[i] = d[j]; d[j] = save; }
    __aicore__ inline void insertion(int first, int last) {
        for (int i = first + 1; i < last; ++i) {
            int j = i;
            while (j > first && before(j, j - 1)) { swap(j, j - 1); --j; }
        }
    }
    __aicore__ inline void adjust(int first, int hole, int len, int value) {
        const int top = hole; int child = hole;
        while (child < (len - 1) / 2) {
            child = 2 * (child + 1);
            if (before(first + child, first + child - 1)) --child;
            d[first + hole] = d[first + child]; hole = child;
        }
        if ((len & 1) == 0 && child == (len - 2) / 2) {
            child = 2 * (child + 1) - 1;
            d[first + hole] = d[first + child]; hole = child;
        }
        while (hole > top) {
            int parent = (hole - 1) / 2;
            if (!(lv[d[first + parent]] > lv[value])) break;
            d[first + hole] = d[first + parent]; hole = parent;
        }
        d[first + hole] = value;
    }
    __aicore__ inline void rareHeap(int first, int last) {
        int len = 8 - first;
        for (int parent = len / 2 - 1; parent >= 0; --parent) adjust(first, parent, len, d[first + parent]);
        for (int i = 8; i < last; ++i) {
            if (before(i, first)) { int v = d[i]; d[i] = d[first]; adjust(first, 0, len, v); }
        }
        swap(first, 7);
    }
    __aicore__ inline void run() {
        for (int i = 0; i < 256; ++i) { lv[i] = logits.GetValue(i); d[i] = i; }
        int first = 0, last = 256; int depth = 16;
        while (last - first > 3) {
            if (depth-- == 0) { rareHeap(first, last); first = last; break; }
            int a = first + 1, b = first + (last - first) / 2, c = last - 1;
            int median = before(a, b) ? (before(b, c) ? b : (before(a, c) ? c : a))
                                      : (before(a, c) ? a : (before(b, c) ? c : b));
            swap(first, median); int l = first + 1, r = last;
            while (true) {
                while (before(l, first)) ++l;
                --r;
                while (before(first, r)) --r;
                if (l >= r) break;
                swap(l, r); ++l;
            }
            if (l <= 7) first = l; else last = l;
        }
        insertion(first, last); insertion(0, 7);
        for (int i = 0; i < 8; ++i) ids.SetValue(i, d[i]);
    }
};
__aicore__ inline void NormalizeSelected(LocalTensor<float> weights, LocalTensor<float> denominator) {
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += weights.GetValue(i);
    Duplicate(denominator, total, 8);
    PipeBarrier<PIPE_V>();
    Div(weights, weights, denominator, 8);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline bool HasHalfRoundingMargin(LocalTensor<float> weights) {
    auto bits = weights.ReinterpretCast<uint32_t>();
    for (int i = 0; i < 8; ++i) {
        uint32_t word = bits.GetValue(i);
        // Keep positive, normal FP16 weights far from their rounding midpoint.
        // For these weights an FP16 step spans 8192 FP32 bit patterns.
        uint32_t low = word & 8191u;
        if (word < 0x38800000u || word > 0x3f800000u ||
            (low >= 4096u - 32u && low <= 4096u + 32u)) return false;
    }
    return true;
}

extern "C" __global__ __aicore__ void x90_main_router(GM_ADDR input, GM_ADDR scores, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling){
    GET_TILING_DATA(config,tiling);
    GlobalTensor<half> x;GlobalTensor<uint32_t> y;GlobalTensor<int32_t> indexes;
    x.SetGlobalBuffer((__gm__ half*)input);y.SetGlobalBuffer((__gm__ uint32_t*)scores);indexes.SetGlobalBuffer((__gm__ int32_t*)indices);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf, 96 * 1024);
    auto fp=buf.Get<float>();auto hx=fp[256].ReinterpretCast<half>();auto singleRowIds=fp[512].ReinterpretCast<int32_t>();auto norm=fp[768];auto quot=fp[800];auto halfOut=fp[832].ReinterpretCast<half>();auto packed=halfOut.ReinterpretCast<uint32_t>();
    auto allRows=fp[2048].ReinterpretCast<half>();auto info=fp[1600].ReinterpretCast<uint32_t>();
    auto shifted = fp[10240];
    auto scoreRows = fp[10496].ReinterpretCast<uint32_t>();
    // SelectEight uses 256 scratch IDs. Rows own eight final IDs each. The scratch
    // beyond the current row contains only future results and 248 extra tail slots.
    auto indexRows = fp[10752].ReinterpretCast<int32_t>();
    const bool batchScores = (config.rows >= 64) && ((config.rows % 64) == 0);
    if (batchScores) {
        // Fully vectorized 64-row chunked path supporting T=64, 128, 256 (exact fallback for ties/margins/non-finite).
        auto keysT = fp[11776].ReinterpretCast<uint32_t>();      // 10 * 64 = 640 words
        auto top8HalfT = fp[12416].ReinterpretCast<half>();      // 9 * 64 halfs (288 words, padded to 384)
        auto expT = fp[12800];                                   // 8 * 64 = 512 floats
        auto idxT = fp[13312].ReinterpretCast<int32_t>();        // 8 * 64 = 512 words
        auto scoreHalfT = fp[13824].ReinterpretCast<half>();     // 8 * 64 halfs (256 words)
        auto scoreRowsU16 = scoreRows.ReinterpretCast<uint16_t>();
        auto scoreHalfU16 = scoreHalfT.ReinterpretCast<uint16_t>();
        auto rowBad = fp[14080].ReinterpretCast<uint32_t>();     // 64 words
        auto anyBadBuf = fp[14144].ReinterpretCast<uint32_t>();  // 64 words
        auto transBuf = fp[14336].ReinterpretCast<half>();       // 256 * 64 halfs = 32 KiB
        auto idxGather = fp[22528].ReinterpretCast<uint32_t>();  // 512 words = 2 KiB
        auto scoreGather = fp[23040].ReinterpretCast<uint32_t>(); // 512 words = 2 KiB
        BuildRouterGatherTables(idxGather, scoreGather);
        PipeBarrier<PIPE_V>();

        for (uint32_t rowBase = 0; rowBase < config.rows; rowBase += 64) {
            if (rowBase > 0) {
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
            DataCopy(allRows, x[rowBase * 256], 64 * 256);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Transpose64x256Half(transBuf, allRows);
            PipeBarrier<PIPE_V>();
            RowKeysBatchTransposed(transBuf, keysT);
            PipeBarrier<PIPE_V>();
            ProcessTop8Batch(keysT, top8HalfT, expT, idxT, scoreHalfT, rowBad, anyBadBuf);
            PipeBarrier<PIPE_V>();
            Gather(indexRows, idxT, idxGather, 0, 512);
            Gather(scoreRowsU16, scoreHalfU16, scoreGather, 0, 512);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            if (anyBadBuf.GetValue(0) != 0) {
                auto row_exp = fp[1024];
                auto lane_sum = fp[1344];
                auto one = fp[1376];
                auto denominator = fp[1408];
                auto inverse = fp[1440];
                for (uint32_t row = 0; row < 64; ++row) {
                    if (rowBad.GetValue(row) == 0) continue;
                    auto raw = allRows[row * 256];
                    auto ids = indexRows[row * 8];
                    Cast(fp, raw, RoundMode::CAST_NONE, 256);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    const float max = fp.GetValue(255 - (keysT.GetValue(row) & 255u));
                    Adds(shifted, fp, -max, 256);
                    PipeBarrier<PIPE_V>();
                    Exp(row_exp, shifted, 256);
                    PipeBarrier<PIPE_V>();
                    LaneSum(row_exp, lane_sum);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    float pair0 = lane_sum.GetValue(0) + lane_sum.GetValue(4);
                    float pair1 = lane_sum.GetValue(1) + lane_sum.GetValue(5);
                    float pair2 = lane_sum.GetValue(2) + lane_sum.GetValue(6);
                    float pair3 = lane_sum.GetValue(3) + lane_sum.GetValue(7);
                    float mass = (pair0 + pair2) + (pair1 + pair3);
                    Duplicate(one, 1.0f, 8);
                    Duplicate(denominator, mass, 8);
                    PipeBarrier<PIPE_V>();
                    Div(inverse, one, denominator, 8);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    float inv = inverse.GetValue(0);
                    Muls(shifted, row_exp, inv, 256);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    bool unique = keysT.GetValue(9 * 64 + row) < 0x7c00u;
                    for (uint32_t i = 0; i < 8; ++i) {
                        int j = 255 - static_cast<int32_t>(keysT.GetValue(i * 64 + row) & 255u);
                        int k = 255 - static_cast<int32_t>(keysT.GetValue((i + 1) * 64 + row) & 255u);
                        if (!(shifted.GetValue(j) > shifted.GetValue(k))) unique = false;
                        ids.SetValue(i, j);
                    }
                    if (!unique) {
                        SelectEight pick{shifted, singleRowIds};
                        pick.run();
                        for (int i = 0; i < 8; ++i) ids.SetValue(i, singleRowIds.GetValue(i));
                    }
                    for (int i = 0; i < 8; ++i) quot.SetValue(i, shifted.GetValue(ids.GetValue(i)));
                    SetFlag<HardEvent::S_V>(0);
                    WaitFlag<HardEvent::S_V>(0);
                    float total = 0.0f;
                    for (int i = 0; i < 8; ++i) total += quot.GetValue(i);
                    Duplicate(denominator, total, 8);
                    PipeBarrier<PIPE_V>();
                    Div(quot, quot, denominator, 8);
                    PipeBarrier<PIPE_V>();
                    Cast(halfOut, quot, RoundMode::CAST_RINT, 8);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    for (int i = 0; i < 4; ++i) scoreRows.SetValue(row * 4 + i, packed.GetValue(i));
                }
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            DataCopy(indexes[rowBase * 8], indexRows, 64 * 8);
            DataCopy(y[rowBase * 4], scoreRows, 64 * 4);
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
    DataCopy(allRows, x, config.rows * 256);
    PipeBarrier<PIPE_ALL>();
    for(uint32_t row=0;row<config.rows;++row){
        auto raw=allRows[row*256];
        auto ids = batchScores ? indexRows[row * 8] : singleRowIds;
        if(row) {
            RowsMatch(raw,info);PipeBarrier<PIPE_ALL>();
            if(info.GetValue(0)==0){
                if (batchScores) {
                    auto previousIds = indexRows[(row - 1) * 8];
                    for (int i = 0; i < 8; ++i) ids.SetValue(i, previousIds.GetValue(i));
                } else {
                    DataCopy(indexes[row*8],ids,8);
                }
                for(int j=0;j<4;++j) {
                    if(batchScores) scoreRows.SetValue(row*4+j,packed.GetValue(j));
                    else y.SetValue(row*4+j,packed.GetValue(j));
                }
                PipeBarrier<PIPE_ALL>();continue;
            }
        }
        Cast(fp,raw,RoundMode::CAST_NONE,256);RowKeys(raw,info);PipeBarrier<PIPE_ALL>();
        float max=fp.GetValue(255-(info.GetValue(0)&255));
        // Compute all 256 FP32 probabilities before resolving ties in the selected experts.
        auto row_exp = fp[1024];
        auto lane_sum = fp[1344];
        auto one = fp[1376];
        auto denominator = fp[1408];
        auto inverse = fp[1440];
        // With separated finite logits the full-softmax denominator cancels
        // in the final normalization. Keep the full path near ties or underflow.
        bool selectedOnly = info.GetValue(9) < 0x7c00u;
        float previous = max;
        for (int i = 0; i < 9; ++i) {
            int index = 255 - static_cast<int32_t>(info.GetValue(i) & 255);
            float value = fp.GetValue(index);
            if (i > 0 && previous - value <= 0.00001f) selectedOnly = false;
            if (max - value >= 70.0f) selectedOnly = false;
            if (i < 8) {
                ids.SetValue(i, index);
                norm.SetValue(i, value - max);
            }
            previous = value;
        }
        if (selectedOnly) {
            PipeBarrier<PIPE_ALL>();
            Exp(quot, norm, 8);
            PipeBarrier<PIPE_ALL>();
            NormalizeSelected(quot, denominator);
            selectedOnly = HasHalfRoundingMargin(quot);
        }
        if (selectedOnly) {
            if (!batchScores) DataCopy(indexes[row * 8], ids, 8);
        } else {
            Adds(shifted,fp,-max,256);PipeBarrier<PIPE_ALL>();
            Exp(row_exp, shifted, 256);
            PipeBarrier<PIPE_ALL>();
            LaneSum(row_exp,lane_sum);PipeBarrier<PIPE_ALL>();
            float pair0 = lane_sum.GetValue(0) + lane_sum.GetValue(4);
            float pair1 = lane_sum.GetValue(1) + lane_sum.GetValue(5);
            float pair2 = lane_sum.GetValue(2) + lane_sum.GetValue(6);
            float pair3 = lane_sum.GetValue(3) + lane_sum.GetValue(7);
            float mass = (pair0 + pair2) + (pair1 + pair3);
            Duplicate(one, 1.0f, 8);
            Duplicate(denominator, mass, 8);
            PipeBarrier<PIPE_V>();
            Div(inverse, one, denominator, 8);
            PipeBarrier<PIPE_ALL>();
            // Main selects after the FP32 softmax. Rounding can create ties between distinct FP16 logits.
            float inv=inverse.GetValue(0);
            Muls(shifted,row_exp,inv,256);
            PipeBarrier<PIPE_ALL>();
            bool unique=info.GetValue(9)<0x7c00u;
            for(uint32_t i=0;i<8;++i){
                int j=255-static_cast<int32_t>(info.GetValue(i)&255);
                int k=255-static_cast<int32_t>(info.GetValue(i+1)&255);
                if(!(shifted.GetValue(j)>shifted.GetValue(k))) unique=false;
                ids.SetValue(i,j);
            }
            if(!unique){SelectEight pick{shifted,ids};pick.run();}
            PipeBarrier<PIPE_ALL>();
            if (!batchScores) DataCopy(indexes[row * 8], ids, 8);
            for(int i=0;i<8;++i)quot.SetValue(i,shifted.GetValue(ids.GetValue(i)));
            PipeBarrier<PIPE_ALL>();
            NormalizeSelected(quot, denominator);
        }
        Cast(halfOut, quot, RoundMode::CAST_RINT, 8);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<4;++i) {
            if(batchScores) scoreRows.SetValue(row*4+i,packed.GetValue(i));
            else y.SetValue(row*4+i,packed.GetValue(i));
        }
        PipeBarrier<PIPE_ALL>();
    }
    if(batchScores) {
        PipeBarrier<PIPE_ALL>();
        DataCopy(indexes,indexRows,64*8);
        DataCopy(y,scoreRows,64*4);
        PipeBarrier<PIPE_ALL>();
    }
}
