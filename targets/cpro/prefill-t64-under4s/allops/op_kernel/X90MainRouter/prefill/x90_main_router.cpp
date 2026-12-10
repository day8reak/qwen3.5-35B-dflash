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
__aicore__ inline void RowKeysBatch(LocalTensor<half> allRows, LocalTensor<uint32_t> allInfo) {
    auto xBase = (__ubuf__ uint16_t*)allRows.GetPhyAddr();
    auto outBase = (__ubuf__ uint32_t*)allInfo.GetPhyAddr();
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> magnitude, absMask, signbit, positive, negative, sign, zero, ids, index, baseIdx, bias, maxRaw, best, winner, t;
        Reg::RegTensor<uint32_t> key0, key1, key2, key3;
        Reg::RegTensor<uint16_t> narrow;
        static constexpr Reg::CastTrait ext = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        Reg::Duplicate(absMask, 32767u, all);
        Reg::Duplicate(signbit, 32768u, all);
        Reg::Duplicate(zero, 0u, all);
        Reg::Arange((Reg::RegTensor<int32_t>&)baseIdx, 0);
        Reg::Duplicate(bias, 255u, all);
        for (uint16_t row = 0; row < 64; ++row) {
            auto x = xBase + row * 256;
            auto output = outBase + row * 16;
            Reg::Duplicate(maxRaw, 0u, all);
            index = baseIdx;
            {
                Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(narrow, x + 0);
                Reg::Cast<uint32_t, uint16_t, ext>(positive, narrow, all);
                Reg::And(magnitude, positive, absMask, all); Reg::Max(maxRaw, maxRaw, magnitude, all);
                Reg::And(sign, positive, signbit, all); Reg::MaskReg isNeg;
                Reg::Compare<uint32_t, CMPMODE::NE>(isNeg, sign, zero, all);
                Reg::Sub(negative, signbit, magnitude, all); Reg::Add(positive, signbit, magnitude, all);
                Reg::Select(t, negative, positive, isNeg);
                Reg::ShiftLefts(t, t, static_cast<int16_t>(8), all); Reg::Sub(ids, bias, index, all); Reg::Or(key0, t, ids, all);
                Reg::Adds(index, index, 64u, all);
            }
            {
                Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(narrow, x + 64);
                Reg::Cast<uint32_t, uint16_t, ext>(positive, narrow, all);
                Reg::And(magnitude, positive, absMask, all); Reg::Max(maxRaw, maxRaw, magnitude, all);
                Reg::And(sign, positive, signbit, all); Reg::MaskReg isNeg;
                Reg::Compare<uint32_t, CMPMODE::NE>(isNeg, sign, zero, all);
                Reg::Sub(negative, signbit, magnitude, all); Reg::Add(positive, signbit, magnitude, all);
                Reg::Select(t, negative, positive, isNeg);
                Reg::ShiftLefts(t, t, static_cast<int16_t>(8), all); Reg::Sub(ids, bias, index, all); Reg::Or(key1, t, ids, all);
                Reg::Adds(index, index, 64u, all);
            }
            {
                Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(narrow, x + 128);
                Reg::Cast<uint32_t, uint16_t, ext>(positive, narrow, all);
                Reg::And(magnitude, positive, absMask, all); Reg::Max(maxRaw, maxRaw, magnitude, all);
                Reg::And(sign, positive, signbit, all); Reg::MaskReg isNeg;
                Reg::Compare<uint32_t, CMPMODE::NE>(isNeg, sign, zero, all);
                Reg::Sub(negative, signbit, magnitude, all); Reg::Add(positive, signbit, magnitude, all);
                Reg::Select(t, negative, positive, isNeg);
                Reg::ShiftLefts(t, t, static_cast<int16_t>(8), all); Reg::Sub(ids, bias, index, all); Reg::Or(key2, t, ids, all);
                Reg::Adds(index, index, 64u, all);
            }
            {
                Reg::DataCopy<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(narrow, x + 192);
                Reg::Cast<uint32_t, uint16_t, ext>(positive, narrow, all);
                Reg::And(magnitude, positive, absMask, all); Reg::Max(maxRaw, maxRaw, magnitude, all);
                Reg::And(sign, positive, signbit, all); Reg::MaskReg isNeg;
                Reg::Compare<uint32_t, CMPMODE::NE>(isNeg, sign, zero, all);
                Reg::Sub(negative, signbit, magnitude, all); Reg::Add(positive, signbit, magnitude, all);
                Reg::Select(t, negative, positive, isNeg);
                Reg::ShiftLefts(t, t, static_cast<int16_t>(8), all); Reg::Sub(ids, bias, index, all); Reg::Or(key3, t, ids, all);
            }
            Reg::ReduceMax(t, maxRaw, all);
            Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outBase + 9 * 64 + row, t, all);
            for (uint16_t j = 0; j < 9; ++j) {
                Reg::Max(best, key0, key1, all); Reg::Max(t, key2, key3, all); Reg::Max(best, best, t, all);
                Reg::ReduceMax(winner, best, all);
                Reg::DataCopy<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outBase + j * 64 + row, winner, all);
                Reg::Duplicate(winner, winner, all);
                { Reg::MaskReg isWinner; Reg::Compare<uint32_t, CMPMODE::EQ>(isWinner, key0, winner, all); Reg::Select(key0, zero, key0, isWinner); }
                { Reg::MaskReg isWinner; Reg::Compare<uint32_t, CMPMODE::EQ>(isWinner, key1, winner, all); Reg::Select(key1, zero, key1, isWinner); }
                { Reg::MaskReg isWinner; Reg::Compare<uint32_t, CMPMODE::EQ>(isWinner, key2, winner, all); Reg::Select(key2, zero, key2, isWinner); }
                { Reg::MaskReg isWinner; Reg::Compare<uint32_t, CMPMODE::EQ>(isWinner, key3, winner, all); Reg::Select(key3, zero, key3, isWinner); }
            }
        }
    }
}

__aicore__ inline void ProcessTop9Batch(LocalTensor<uint32_t> keysT,
                                        LocalTensor<half> top9HalfT,
                                        LocalTensor<float> expT,
                                        LocalTensor<int32_t> indexRows,
                                        LocalTensor<uint32_t> scoreRows,
                                        LocalTensor<uint32_t> rowBad,
                                        LocalTensor<uint32_t> anyBadBuf) {
    auto kp = reinterpret_cast<__ubuf__ uint32_t *>(keysT.GetPhyAddr());
    auto topH = reinterpret_cast<__ubuf__ uint16_t *>(top9HalfT.GetPhyAddr());
    auto topHf = reinterpret_cast<__ubuf__ half *>(top9HalfT.GetPhyAddr());
    auto ep = reinterpret_cast<__ubuf__ float *>(expT.GetPhyAddr());
    auto idxOut = reinterpret_cast<__ubuf__ uint32_t *>(indexRows.GetPhyAddr());
    auto scOut = reinterpret_cast<__ubuf__ uint32_t *>(scoreRows.GetPhyAddr());
    auto rbOut = reinterpret_cast<__ubuf__ uint32_t *>(rowBad.GetPhyAddr());
    auto abOut = reinterpret_cast<__ubuf__ uint32_t *>(anyBadBuf.GetPhyAddr());

    // Pass 1: Decode indices (scatter directly to [64, 8]) and reconstruct exact FP16 bit patterns from keysT.
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint32_t> mask255, bias255, signbit, rowOff8, w, low8, idx, t, negMag, negRaw, posRaw, rawU16, off;
        Reg::MaskReg isNeg;
        Reg::Duplicate(mask255, 255u, all);
        Reg::Duplicate(bias255, 255u, all);
        Reg::Duplicate(signbit, 32768u, all);
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(rowOff8), 0);
        Reg::ShiftLefts(rowOff8, rowOff8, static_cast<int16_t>(3), all);
        for (uint16_t rank = 0; rank < 9; ++rank) {
            Reg::DataCopy(w, kp + rank * 64);
            if (rank < 8) {
                Reg::And(low8, w, mask255, all);
                Reg::Sub(idx, bias255, low8, all);
                Reg::Adds(off, rowOff8, static_cast<uint32_t>(rank), all);
                Reg::Scatter(idxOut, idx, off, all);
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

    // Pass 2: All 64 rows in parallel: check finite/separation/spread, Exp, 8-way sum, Div, rounding margin, pack & scatter.
    __VEC_SCOPE__ {
        auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        auto allU = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        Reg::RegTensor<uint32_t> maxRaw, infBound, zeroU, oneU, badU, curBad, loBound, hiBound, mask13, midLo, midHi;
        Reg::RegTensor<uint32_t> mask16, rowOff4, packed, lo16, hi16, off, reduced, lowBits;
        Reg::RegTensor<float> zeroF, epsF, spreadLim, v0, prev, vr, diffPrev, spread, sh, er, sumExp, q0, q1;
        Reg::RegTensor<half> hv, h0, h1;
        Reg::MaskReg mBad, mOk, mLt, mGt, mGeMid, mLeMid, mMid;

        Reg::Duplicate(infBound, 0x7c00u, allU);
        Reg::Duplicate(zeroU, 0u, allU);
        Reg::Duplicate(oneU, 1u, allU);
        Reg::Duplicate(loBound, 0x38800000u, allU);
        Reg::Duplicate(hiBound, 0x3f800000u, allU);
        Reg::Duplicate(mask13, 8191u, allU);
        Reg::Duplicate(midLo, 4064u, allU);
        Reg::Duplicate(midHi, 4128u, allU);
        Reg::Duplicate(mask16, 0xffffu, allU);
        Reg::Duplicate(zeroF, 0.0f, all);
        Reg::Duplicate(epsF, 0.00001f, all);
        Reg::Duplicate(spreadLim, 70.0f, all);

        Reg::DataCopy(maxRaw, kp + 9 * 64);
        Reg::Compare<uint32_t, CMPMODE::GE>(mBad, maxRaw, infBound, allU);
        Reg::Select(badU, oneU, zeroU, mBad);

        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, topHf);
        Reg::Cast<float, half, h2f>(v0, hv, all);
        prev = v0;
        Reg::Exp(sumExp, zeroF, all);
        Reg::DataCopy(ep, sumExp, all);

        for (uint16_t rank = 1; rank < 9; ++rank) {
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, topHf + rank * 64);
            Reg::Cast<float, half, h2f>(vr, hv, all);
            Reg::Sub(diffPrev, prev, vr, all);
            Reg::Compare<float, CMPMODE::LE>(mBad, diffPrev, epsF, all);
            Reg::Select(curBad, oneU, zeroU, mBad);
            Reg::Or(badU, badU, curBad, allU);

            Reg::Sub(spread, v0, vr, all);
            Reg::Compare<float, CMPMODE::GE>(mBad, spread, spreadLim, all);
            Reg::Select(curBad, oneU, zeroU, mBad);
            Reg::Or(badU, badU, curBad, allU);

            if (rank < 8) {
                Reg::Compare<uint32_t, CMPMODE::EQ>(mOk, badU, zeroU, allU);
                Reg::Sub(sh, vr, v0, all);
                Reg::Select(sh, sh, zeroF, mOk);
                Reg::Exp(er, sh, all);
                Reg::DataCopy(ep + rank * 64, er, all);
                Reg::Add(sumExp, sumExp, er, all);
            }
            prev = vr;
        }

        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t> &>(rowOff4), 0);
        Reg::ShiftLefts(rowOff4, rowOff4, static_cast<int16_t>(2), allU);
        for (uint16_t k = 0; k < 4; ++k) {
            Reg::DataCopy(er, ep + (2 * k) * 64);
            Reg::Div(q0, er, sumExp, all);
            {
                auto &w = reinterpret_cast<Reg::RegTensor<uint32_t> &>(q0);
                Reg::And(lowBits, w, mask13, allU);
                Reg::Compare<uint32_t, CMPMODE::LT>(mLt, w, loBound, allU);
                Reg::Compare<uint32_t, CMPMODE::GT>(mGt, w, hiBound, allU);
                Reg::Compare<uint32_t, CMPMODE::GE>(mGeMid, lowBits, midLo, allU);
                Reg::Compare<uint32_t, CMPMODE::LE>(mLeMid, lowBits, midHi, allU);
                Reg::And(mMid, mGeMid, mLeMid, allU);
                Reg::Or(mBad, mLt, mGt, allU);
                Reg::Or(mBad, mBad, mMid, allU);
                Reg::Select(curBad, oneU, zeroU, mBad);
                Reg::Or(badU, badU, curBad, allU);
            }
            Reg::Cast<half, float, f2h>(h0, q0, all);

            Reg::DataCopy(er, ep + (2 * k + 1) * 64);
            Reg::Div(q1, er, sumExp, all);
            {
                auto &w = reinterpret_cast<Reg::RegTensor<uint32_t> &>(q1);
                Reg::And(lowBits, w, mask13, allU);
                Reg::Compare<uint32_t, CMPMODE::LT>(mLt, w, loBound, allU);
                Reg::Compare<uint32_t, CMPMODE::GT>(mGt, w, hiBound, allU);
                Reg::Compare<uint32_t, CMPMODE::GE>(mGeMid, lowBits, midLo, allU);
                Reg::Compare<uint32_t, CMPMODE::LE>(mLeMid, lowBits, midHi, allU);
                Reg::And(mMid, mGeMid, mLeMid, allU);
                Reg::Or(mBad, mLt, mGt, allU);
                Reg::Or(mBad, mBad, mMid, allU);
                Reg::Select(curBad, oneU, zeroU, mBad);
                Reg::Or(badU, badU, curBad, allU);
            }
            Reg::Cast<half, float, f2h>(h1, q1, all);

            Reg::And(lo16, reinterpret_cast<Reg::RegTensor<uint32_t> &>(h0), mask16, allU);
            Reg::ShiftLefts(hi16, reinterpret_cast<Reg::RegTensor<uint32_t> &>(h1), static_cast<int16_t>(16), allU);
            Reg::Or(packed, lo16, hi16, allU);
            Reg::Adds(off, rowOff4, static_cast<uint32_t>(k), allU);
            Reg::Scatter(scOut, packed, off, allU);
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
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf, 80 * 1024);
    auto fp=buf.Get<float>();auto hx=fp[256].ReinterpretCast<half>();auto singleRowIds=fp[512].ReinterpretCast<int32_t>();auto norm=fp[768];auto quot=fp[800];auto halfOut=fp[832].ReinterpretCast<half>();auto packed=halfOut.ReinterpretCast<uint32_t>();
    auto allRows=fp[2048].ReinterpretCast<half>();auto info=fp[1600].ReinterpretCast<uint32_t>();
    auto shifted = fp[10240];
    auto scoreRows = fp[10496].ReinterpretCast<uint32_t>();
    // SelectEight uses 256 scratch IDs. Rows own eight final IDs each. The scratch
    // beyond the current row contains only future results and 248 extra tail slots.
    auto indexRows = fp[10752].ReinterpretCast<int32_t>();
    const bool batchScores = config.rows == 64;
    DataCopy(allRows,x,config.rows*256);
    if (batchScores) {
        // Fully vectorized 64-row path: zero scalar UB GetValue() loops on the fast path.
        // Transposed keysT [10, 64] lets 64 SIMD lanes process all 64 rows in parallel.
        auto keysT = fp[11776].ReinterpretCast<uint32_t>();      // 10 * 64 = 640 words
        auto top9HalfT = fp[12416].ReinterpretCast<half>();      // 9 * 64 halfs (288 words)
        auto expT = fp[12800];                                   // 8 * 64 = 512 floats
        auto rowBad = fp[13312].ReinterpretCast<uint32_t>();     // 64 words
        auto anyBadBuf = fp[13376].ReinterpretCast<uint32_t>();  // 64 words

        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        RowKeysBatch(allRows, keysT);
        PipeBarrier<PIPE_V>();
        ProcessTop9Batch(keysT, top9HalfT, expT, indexRows, scoreRows, rowBad, anyBadBuf);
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
                if (row > 0) {
                    RowsMatch(raw, info);
                    SetFlag<HardEvent::V_S>(0);
                    WaitFlag<HardEvent::V_S>(0);
                    if (info.GetValue(0) == 0) {
                        auto prevIds = indexRows[(row - 1) * 8];
                        for (int i = 0; i < 8; ++i) ids.SetValue(i, prevIds.GetValue(i));
                        for (int i = 0; i < 4; ++i) scoreRows.SetValue(row * 4 + i, scoreRows.GetValue((row - 1) * 4 + i));
                        continue;
                    }
                }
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
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(indexes, indexRows, 64 * 8);
        DataCopy(y, scoreRows, 64 * 4);
        PipeBarrier<PIPE_ALL>();
        return;
    }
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
