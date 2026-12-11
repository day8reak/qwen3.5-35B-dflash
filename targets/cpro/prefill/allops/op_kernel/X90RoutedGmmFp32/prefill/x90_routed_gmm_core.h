#pragma once
#include "kernel_operator.h"
using namespace AscendC;
namespace {
__simd_vf__ inline void ExpertSwiGlu(__ubuf__ half* interleaved, __ubuf__ half* output,
                                    uint16_t rows) {
    auto live = Reg::CreateMask<float>();
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                         Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t col = 0; col < 512; col += 64) {
            Reg::RegTensor<half> gateHalf, upHalf, rounded;
            Reg::RegTensor<float> gate, up, denominator, activated;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gateHalf, interleaved + row * 1024 + col);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(upHalf, interleaved + row * 1024 + 512 + col);
            Reg::Cast<float, half, promote>(gate, gateHalf, live);
            Reg::Cast<float, half, promote>(up, upHalf, live);
            Reg::Muls(denominator, gate, -1.f, live);
            Reg::Exp(denominator, denominator, live);
            Reg::Adds(denominator, denominator, 1.f, live);
            Reg::Div(activated, gate, denominator, live);
            Reg::Mul(activated, activated, up, live);
            Reg::Cast<half, float, nearest>(rounded, activated, live);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(output + row * 512 + col, rounded, live);
        }
    }
}

__simd_vf__ inline void Normalize(__ubuf__ half* act,__ubuf__ int8_t* codes,__ubuf__ float* scales,uint16_t rows) {
    auto allH=Reg::CreateMask<uint16_t>();auto all=Reg::CreateMask<float>();
    uint32_t lanes=64;auto bytes=Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait promote={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest={Reg::RegLayout::UNKNOWN,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    Reg::RegTensor<uint16_t> clean;Reg::Duplicate(clean,uint16_t(0x7fff),allH);
    for(uint16_t r=0;r<rows;r++){
        Reg::RegTensor<uint16_t> bits,maximum,reduced;
        Reg::Duplicate(maximum,uint16_t(0),allH);
        for(uint16_t j=0;j<512;j+=128){
            Reg::DataCopy(bits,(__ubuf__ uint16_t*)act+r*512+j);Reg::And(bits,bits,clean,allH);Reg::Max(maximum,maximum,bits,allH);
        }
        Reg::ReduceMax(reduced,maximum,allH);
        Reg::RegTensor<half> v;Reg::RegTensor<float> a,scale,inv,one,limit,zero,den,fp,val;Reg::MaskReg positive;
        Reg::Duplicate((Reg::RegTensor<half>&)maximum,(Reg::RegTensor<half>&)reduced,allH);
        Reg::Cast<float,half,promote>(a,(Reg::RegTensor<half>&)maximum,all);
        Reg::Duplicate(one,1.f,all);Reg::Duplicate(zero,0.f,all);Reg::Duplicate(limit,127.f,all);
        Reg::Muls(scale,a,1.f/127.f,all);Reg::DataCopy<float,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scales+r,scale,all);
        Reg::Compare<float,CMPMODE::GT>(positive,a,zero,all);Reg::Select(den,a,one,positive);Reg::Div(inv,limit,den,all);
        for(uint16_t j=0;j<512;j+=64){
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(v,act+r*512+j);
            Reg::Cast<float,half,promote>(fp,v,all);Reg::Mul(val,fp,inv,all);
            Reg::RegTensor<int32_t> q;Reg::Cast<int32_t,float,nearest>(q,val,all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q,(Reg::RegTensor<uint32_t>&)q);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q,(Reg::RegTensor<uint16_t>&)q);
            Reg::DataCopy(codes+r*512+j,(Reg::RegTensor<int8_t>&)q,bytes);
        }
    }
}

// Separate __simd_vf__ for 2-row quarter post-processing (<= 10 params -> zero param spill, zero DSB).
// Stores FP16-rounded activations as FP32 in rp0[0..511] / rp0[512..1023] so Pass 2 avoids 16x DIST_UNPACK_B16 + VCAST(h->f)!
template<bool DoFinish>
__simd_vf__ inline void UpPairQuarterVF(__ubuf__ int32_t* dp, __ubuf__ float* spQ,
                                        __ubuf__ float* tp0, __ubuf__ float* tp1,
                                        __ubuf__ float* rp0, __ubuf__ float* mp0,
                                        __ubuf__ int8_t* cp0, __ubuf__ int8_t* cp1,
                                        __ubuf__ float* outSp0, __ubuf__ float* outSp1,
                                        uint16_t qCol) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    __ubuf__ float* rp1 = rp0 + 512;
    __ubuf__ float* mp1 = mp0 + 64;
    Reg::RegTensor<float> tok0, tok1, max0, max1;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tok0, tp0);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(tok1, tp1);
    if constexpr (!DoFinish) {
        if (qCol == 0) {
            Reg::Duplicate(max0, 0.0f, all);
            Reg::Duplicate(max1, 0.0f, all);
        } else {
            Reg::DataCopy(max0, mp0);
            Reg::DataCopy(max1, mp1);
        }
    } else {
        Reg::DataCopy(max0, mp0);
        Reg::DataCopy(max1, mp1);
    }
    __ubuf__ float* rp0Dst = rp0 + (DoFinish ? static_cast<uint16_t>(384) : qCol);
    __ubuf__ float* rp1Dst = rp1 + (DoFinish ? static_cast<uint16_t>(384) : qCol);
    #pragma clang loop unroll(disable)
    for (uint16_t j = 0; j < 128; j += 64) {
        Reg::RegTensor<float> sG, sU, t0, t1, t2, t3, g0, g1, u0, u1;
        Reg::RegTensor<int32_t> d0, d1, d2, d3;
        __ubuf__ float* spCur = spQ + j;
        __ubuf__ int32_t* dpCur = dp + j;
        Reg::DataCopy(sG, spCur);
        Reg::DataCopy(d0, dpCur);
        Reg::DataCopy(d1, dpCur + 1024);
        Reg::DataCopy(sU, spCur + 512);
        Reg::DataCopy(d2, dpCur + 2048);
        Reg::DataCopy(d3, dpCur + 3072);
        Reg::Cast<float, int32_t, i2f>(t0, d0, all);
        Reg::Cast<float, int32_t, i2f>(t1, d1, all);
        Reg::Cast<float, int32_t, i2f>(t2, d2, all);
        Reg::Cast<float, int32_t, i2f>(t3, d3, all);
        Reg::Mul(g0, t0, sG, all);
        Reg::Mul(g1, t1, sG, all);
        Reg::Mul(u0, t2, sU, all);
        Reg::Mul(u1, t3, sU, all);
        #pragma clang loop unroll(disable)
        for (uint16_t g = 1; g < 8; ++g) {
            spCur += 1024;
            dpCur += 128;
            Reg::DataCopy(sG, spCur);
            Reg::DataCopy(d0, dpCur);
            Reg::DataCopy(d1, dpCur + 1024);
            Reg::DataCopy(sU, spCur + 512);
            Reg::DataCopy(d2, dpCur + 2048);
            Reg::DataCopy(d3, dpCur + 3072);
            Reg::Cast<float, int32_t, i2f>(t0, d0, all);
            Reg::Cast<float, int32_t, i2f>(t1, d1, all);
            Reg::Cast<float, int32_t, i2f>(t2, d2, all);
            Reg::Cast<float, int32_t, i2f>(t3, d3, all);
            Reg::MulAddDst(g0, t0, sG, all);
            Reg::MulAddDst(g1, t1, sG, all);
            Reg::MulAddDst(u0, t2, sU, all);
            Reg::MulAddDst(u1, t3, sU, all);
        }
        Reg::RegTensor<half> hG0, hG1, hU0, hU1;
        Reg::Mul(g0, g0, tok0, all); Reg::Mul(g1, g1, tok1, all);
        Reg::Mul(u0, u0, tok0, all); Reg::Mul(u1, u1, tok1, all);
        Reg::Cast<half, float, f2h>(hG0, g0, all); Reg::Cast<half, float, f2h>(hG1, g1, all);
        Reg::Cast<half, float, f2h>(hU0, u0, all); Reg::Cast<half, float, f2h>(hU1, u1, all);
        Reg::Cast<float, half, promote>(g0, hG0, all); Reg::Cast<float, half, promote>(g1, hG1, all);
        Reg::Cast<float, half, promote>(u0, hU0, all); Reg::Cast<float, half, promote>(u1, hU1, all);
        Reg::Muls(sG, g0, -1.0f, all); Reg::Muls(sU, g1, -1.0f, all);
        Reg::Exp(sG, sG, all);         Reg::Exp(sU, sU, all);
        Reg::Adds(sG, sG, 1.0f, all);  Reg::Adds(sU, sU, 1.0f, all);
        Reg::Div(t0, g0, sG, all);     Reg::Div(t1, g1, sU, all);
        Reg::Mul(t0, t0, u0, all);     Reg::Mul(t1, t1, u1, all);
        Reg::Cast<half, float, f2h>(hG0, t0, all); Reg::Cast<half, float, f2h>(hG1, t1, all);
        Reg::Cast<float, half, promote>(t0, hG0, all); Reg::Cast<float, half, promote>(t1, hG1, all);
        Reg::DataCopy(rp0Dst + j, t0, all);
        Reg::DataCopy(rp1Dst + j, t1, all);
        Reg::Abs(t0, t0, all);         Reg::Abs(t1, t1, all);
        Reg::Max(max0, max0, t0, all); Reg::Max(max1, max1, t1, all);
    }
    if constexpr (!DoFinish) {
        Reg::DataCopy(mp0, max0, all);
        Reg::DataCopy(mp1, max1, all);
        (void)cp0; (void)cp1; (void)outSp0; (void)outSp1;
    } else {
        uint32_t lanes = 64;
        auto bytes = Reg::UpdateMask<uint8_t>(lanes);
        static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        Reg::RegTensor<float> red0, red1, a0, a1, sc0, sc1, zero, one, limit, den0, den1, inv0, inv1;
        Reg::MaskReg pos0, pos1;
        Reg::Duplicate(zero, 0.0f, all);
        Reg::Duplicate(one, 1.0f, all);
        Reg::Duplicate(limit, 127.0f, all);
        Reg::ReduceMax(red0, max0, all);
        Reg::ReduceMax(red1, max1, all);
        Reg::Duplicate(a0, red0, all);
        Reg::Duplicate(a1, red1, all);
        Reg::Muls(sc0, a0, 1.0f / 127.0f, all);
        Reg::Muls(sc1, a1, 1.0f / 127.0f, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSp0, sc0, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSp1, sc1, all);
        Reg::Compare<float, CMPMODE::GT>(pos0, a0, zero, all);
        Reg::Compare<float, CMPMODE::GT>(pos1, a1, zero, all);
        Reg::Select(den0, a0, one, pos0);
        Reg::Select(den1, a1, one, pos1);
        Reg::Div(inv0, limit, den0, all);
        Reg::Div(inv1, limit, den1, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        #pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < 512; j += 128) {
            Reg::RegTensor<float> fp0, fp1, fp2, fp3, val0, val1, val2, val3;
            Reg::RegTensor<int32_t> q0, q1, q2, q3;
            Reg::DataCopy(fp0, rp0 + j);      Reg::DataCopy(fp1, rp0 + j + 64);
            Reg::DataCopy(fp2, rp1 + j);      Reg::DataCopy(fp3, rp1 + j + 64);
            Reg::Mul(val0, fp0, inv0, all);   Reg::Mul(val1, fp1, inv0, all);
            Reg::Mul(val2, fp2, inv1, all);   Reg::Mul(val3, fp3, inv1, all);
            Reg::Cast<int32_t, float, nearest>(q0, val0, all);
            Reg::Cast<int32_t, float, nearest>(q1, val1, all);
            Reg::Cast<int32_t, float, nearest>(q2, val2, all);
            Reg::Cast<int32_t, float, nearest>(q3, val3, all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q0, (Reg::RegTensor<uint32_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q1, (Reg::RegTensor<uint32_t>&)q1);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q2, (Reg::RegTensor<uint32_t>&)q2);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q3, (Reg::RegTensor<uint32_t>&)q3);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q0, (Reg::RegTensor<uint16_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q1, (Reg::RegTensor<uint16_t>&)q1);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q2, (Reg::RegTensor<uint16_t>&)q2);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q3, (Reg::RegTensor<uint16_t>&)q3);
            Reg::DataCopy(cp0 + j,      (Reg::RegTensor<int8_t>&)q0, bytes);
            Reg::DataCopy(cp0 + j + 64, (Reg::RegTensor<int8_t>&)q1, bytes);
            Reg::DataCopy(cp1 + j,      (Reg::RegTensor<int8_t>&)q2, bytes);
            Reg::DataCopy(cp1 + j + 64, (Reg::RegTensor<int8_t>&)q3, bytes);
        }
    }
}

template<bool DoFinish>
__simd_vf__ inline void UpSingleHalfVF(__ubuf__ int32_t* dp, __ubuf__ float* spH,
                                       __ubuf__ float* tp, __ubuf__ float* rp,
                                       __ubuf__ float* mp, __ubuf__ int8_t* cp,
                                       __ubuf__ float* outSp) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> token, maxFp;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp);
    if constexpr (!DoFinish) {
        Reg::Duplicate(maxFp, 0.0f, all);
    } else {
        Reg::DataCopy(maxFp, mp);
    }
    __ubuf__ float* rpDst = DoFinish ? (rp + 256) : rp;
    #pragma clang loop unroll(disable)
    for (uint16_t j = 0; j < 256; j += 128) {
        Reg::RegTensor<float> s0, s1, t0, t1, gSum0, gSum1, uSum0, uSum1;
        Reg::RegTensor<int32_t> d0, d1;
        __ubuf__ float* spCur = spH + j;
        __ubuf__ int32_t* dpCur = dp + j;
        Reg::DataCopy(s0, spCur);         Reg::DataCopy(d0, dpCur);
        Reg::DataCopy(s1, spCur + 64);    Reg::DataCopy(d1, dpCur + 64);
        Reg::Cast<float, int32_t, i2f>(t0, d0, all);
        Reg::Cast<float, int32_t, i2f>(t1, d1, all);
        Reg::Mul(gSum0, t0, s0, all);
        Reg::Mul(gSum1, t1, s1, all);
        Reg::DataCopy(s0, spCur + 512);   Reg::DataCopy(d0, dpCur + 2048);
        Reg::DataCopy(s1, spCur + 576);   Reg::DataCopy(d1, dpCur + 2112);
        Reg::Cast<float, int32_t, i2f>(t0, d0, all);
        Reg::Cast<float, int32_t, i2f>(t1, d1, all);
        Reg::Mul(uSum0, t0, s0, all);
        Reg::Mul(uSum1, t1, s1, all);
        #pragma clang loop unroll(disable)
        for (uint16_t g = 1; g < 8; ++g) {
            spCur += 1024;
            dpCur += 256;
            Reg::DataCopy(s0, spCur);         Reg::DataCopy(d0, dpCur);
            Reg::DataCopy(s1, spCur + 64);    Reg::DataCopy(d1, dpCur + 64);
            Reg::Cast<float, int32_t, i2f>(t0, d0, all);
            Reg::Cast<float, int32_t, i2f>(t1, d1, all);
            Reg::MulAddDst(gSum0, t0, s0, all);
            Reg::MulAddDst(gSum1, t1, s1, all);
            Reg::DataCopy(s0, spCur + 512);   Reg::DataCopy(d0, dpCur + 2048);
            Reg::DataCopy(s1, spCur + 576);   Reg::DataCopy(d1, dpCur + 2112);
            Reg::Cast<float, int32_t, i2f>(t0, d0, all);
            Reg::Cast<float, int32_t, i2f>(t1, d1, all);
            Reg::MulAddDst(uSum0, t0, s0, all);
            Reg::MulAddDst(uSum1, t1, s1, all);
        }
        Reg::RegTensor<half> hG0, hG1, hU0, hU1;
        Reg::Mul(gSum0, gSum0, token, all); Reg::Mul(gSum1, gSum1, token, all);
        Reg::Mul(uSum0, uSum0, token, all); Reg::Mul(uSum1, uSum1, token, all);
        Reg::Cast<half, float, f2h>(hG0, gSum0, all); Reg::Cast<half, float, f2h>(hG1, gSum1, all);
        Reg::Cast<half, float, f2h>(hU0, uSum0, all); Reg::Cast<half, float, f2h>(hU1, uSum1, all);
        Reg::Cast<float, half, promote>(gSum0, hG0, all); Reg::Cast<float, half, promote>(gSum1, hG1, all);
        Reg::Cast<float, half, promote>(uSum0, hU0, all); Reg::Cast<float, half, promote>(uSum1, hU1, all);
        Reg::Muls(s0, gSum0, -1.0f, all); Reg::Muls(s1, gSum1, -1.0f, all);
        Reg::Exp(s0, s0, all);            Reg::Exp(s1, s1, all);
        Reg::Adds(s0, s0, 1.0f, all);     Reg::Adds(s1, s1, 1.0f, all);
        Reg::Div(t0, gSum0, s0, all);     Reg::Div(t1, gSum1, s1, all);
        Reg::Mul(t0, t0, uSum0, all);     Reg::Mul(t1, t1, uSum1, all);
        Reg::Cast<half, float, f2h>(hG0, t0, all); Reg::Cast<half, float, f2h>(hG1, t1, all);
        Reg::Cast<float, half, promote>(t0, hG0, all); Reg::Cast<float, half, promote>(t1, hG1, all);
        Reg::DataCopy(rpDst + j,      t0, all);
        Reg::DataCopy(rpDst + j + 64, t1, all);
        Reg::Abs(t0, t0, all);            Reg::Abs(t1, t1, all);
        Reg::Max(maxFp, maxFp, t0, all);  Reg::Max(maxFp, maxFp, t1, all);
    }
    if constexpr (!DoFinish) {
        Reg::DataCopy(mp, maxFp, all);
        (void)cp; (void)outSp;
    } else {
        uint32_t lanes = 64;
        auto bytes = Reg::UpdateMask<uint8_t>(lanes);
        static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        Reg::RegTensor<float> redMax, a, scOut, zero, one, limit, den, inv;
        Reg::MaskReg positive;
        Reg::Duplicate(zero, 0.0f, all);
        Reg::Duplicate(one, 1.0f, all);
        Reg::Duplicate(limit, 127.0f, all);
        Reg::ReduceMax(redMax, maxFp, all);
        Reg::Duplicate(a, redMax, all);
        Reg::Muls(scOut, a, 1.0f / 127.0f, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSp, scOut, all);
        Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
        Reg::Select(den, a, one, positive);
        Reg::Div(inv, limit, den, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        #pragma clang loop unroll(disable)
        for (uint16_t j = 0; j < 512; j += 128) {
            Reg::RegTensor<float> fp0, fp1, val0, val1;
            Reg::RegTensor<int32_t> q0, q1;
            Reg::DataCopy(fp0, rp + j);      Reg::DataCopy(fp1, rp + j + 64);
            Reg::Mul(val0, fp0, inv, all);   Reg::Mul(val1, fp1, inv, all);
            Reg::Cast<int32_t, float, nearest>(q0, val0, all);
            Reg::Cast<int32_t, float, nearest>(q1, val1, all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q0, (Reg::RegTensor<uint32_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q1, (Reg::RegTensor<uint32_t>&)q1);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q0, (Reg::RegTensor<uint16_t>&)q0);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q1, (Reg::RegTensor<uint16_t>&)q1);
            Reg::DataCopy(cp + j,      (Reg::RegTensor<int8_t>&)q0, bytes);
            Reg::DataCopy(cp + j + 64, (Reg::RegTensor<int8_t>&)q1, bytes);
        }
    }
}

template<uint32_t K, uint32_t N, uint32_t W, bool FusedActivation = false>
class ExpertTile {
    static constexpr uint32_t G=K/256;
    static constexpr uint32_t subRows=8;
    static constexpr uint32_t sliceK=W==1024?128:256;
    TBuf<TPosition::VECCALC> work;
    TBuf<TPosition::A1> lhs,relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    LocalTensor<float> acc, packedScale, tokens;
    LocalTensor<int32_t> dots,counts;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> w;
    // ATC specializes this kernel for the scale dtype in the PyTorch graph.
    using ScaleStorage = DTYPE_SCALE;
    static constexpr bool compact = sizeof(ScaleStorage) == sizeof(float);
    GlobalTensor<ScaleStorage> scales;
    GlobalTensor<float> tokenGM;
    GlobalTensor<int32_t> countGM;
    GlobalTensor<half> y;
    TBuf<TPosition::VECCALC> activationWork;
    GlobalTensor<int8_t> outputCodes;
    GlobalTensor<float> outputScales;

    // The dequantization epilogue supplies one or two rows at a time. Keep their
    // INT8 codes and scales until all valid rows of this expert tile are ready.
    static constexpr uint32_t activationWidth = 512;
    static constexpr uint32_t tensorRows = 16;

    __aicore__ inline LocalTensor<int8_t> tileCodes() {
        auto scratch = activationWork.Get<half>();
        return scratch[2 * activationWidth].template ReinterpretCast<int8_t>();
    }

    __aicore__ inline void stageActivation(uint32_t offset, uint16_t rows, LocalTensor<half> interleaved) {
        auto rounded = activationWork.Get<half>();
        auto codes = tileCodes();
        auto scales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
        ExpertSwiGlu((__ubuf__ half*)interleaved.GetPhyAddr(), (__ubuf__ half*)rounded.GetPhyAddr(), rows);
        PipeBarrier<PIPE_V>();
        Normalize((__ubuf__ half*)rounded.GetPhyAddr(), (__ubuf__ int8_t*)codes[offset * activationWidth].GetPhyAddr(),
                  (__ubuf__ float*)scales[offset].GetPhyAddr(), rows);
        PipeBarrier<PIPE_V>();
    }

    static constexpr uint32_t relayRows =
        ((K == 2048 && N == W && compact) || (K == 512 && N == 2 * W && compact)) ? 28 : 16;

    __aicore__ inline void writeActivationTile(uint32_t row, uint32_t valid) {
        auto codes = tileCodes();
        auto scales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outputCodes[row * activationWidth], codes, valid * activationWidth);
        DataCopyExtParams copy{1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0};
        DataCopyPad(outputScales[row], scales, copy);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    struct Tile {
        uint32_t expert;
        uint32_t row;
        uint32_t valid;
    };

    __aicore__ inline void activation(uint32_t row, uint32_t valid) {
        auto buf=lhs.Get<int8_t>();
        Nd2NzParams change{};
        change.ndNum=1;change.nValue=valid;change.dValue=K;
        change.srcDValue=K;change.dstNzC0Stride=16;change.dstNzNStride=1;
        DataCopy(buf,x[row*K],change);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(a.Get<int8_t>(),buf,{0,static_cast<uint8_t>(K/32),1,0,0,false,0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
    }
    template<bool overlap = false>
    __aicore__ inline void product(uint32_t expert, uint32_t col, uint32_t valid,
                                   uint32_t relayRow = 0, Tile previous = {}, uint32_t previousRelayRow = 0) {
        constexpr uint32_t steps=K/64;
        constexpr uint32_t slotBytes=64*W/2;
        auto ca=a.Get<int8_t>();auto cb=b.Get<uint8_t>();auto cc=c.Get<int32_t>();
        FixpipeParamsV220 fp{};fp.mSize=valid;fp.nSize=W;fp.srcStride=16;fp.dstStride=W;fp.quantPre=QuantMode_t::NoQuant;
        for(uint32_t t=0;t<=steps;++t) {
            if(t<steps) {
                uint32_t slot=t%2;
                if(t>=2)WaitFlag<HardEvent::M_MTE2>(slot+4);
                uint64_t pos=(uint64_t)expert*K*N/2+(uint64_t)t*64*N/2+col*32;
                LoadData(cb[slot*slotBytes],w[pos],{0,static_cast<uint8_t>(W/16),1,0,0,false,0});
                SetFlag<HardEvent::MTE2_M>(slot+4);
            }
            if(t) {
                uint32_t step=t-1,slot=step%2,g=step/4,bank=g%2;
                if(step%4==0 && g>=2)WaitFlag<HardEvent::FIX_M>(bank+2);
                WaitFlag<HardEvent::MTE2_M>(slot+4);
                mad_s8s4((__cc__ int32_t*)cc[bank*16*W].GetPhyAddr(),(__ca__ int8_t*)ca[step*64*16].GetPhyAddr(),
                    (__cb__ void*)cb[slot*slotBytes].GetPhyAddr(),0,16,64,W,0,false,false,step%4==0);
                SetFlag<HardEvent::M_MTE2>(slot+4);
                if(step%4==3) {
                    SetFlag<HardEvent::M_FIX>(bank+2);WaitFlag<HardEvent::M_FIX>(bank+2);
                    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay.Get<int32_t>()[(g*relayRows+relayRow)*W],cc[bank*16*W],fp);
                    SetFlag<HardEvent::FIX_M>(bank+2);
                    if constexpr (overlap) {
                        // Two K256 groups have been issued. The previous expert's
                        // completed L1 rows and its UB scales are private to VECTOR.
                        if (step == 7) post<true>(previous.expert, previous.row, previous.valid, 0, previousRelayRow);
                    }
                }
            }
        }
        WaitFlag<HardEvent::M_MTE2>(4);WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);WaitFlag<HardEvent::FIX_M>(3);
        PipeBarrier<PIPE_ALL>();
    }
    // Down weights store the two column panels of each K64 fragment adjacently.
    // Alternate L0B slots and L0C banks by output panel. Each bank still receives
    // its original four K64 terms in order before completing a K256 group.
    template<bool overlap = false>
    __aicore__ inline void downProduct(uint32_t expert, uint32_t valid,
                                       uint32_t relayRow = 0, Tile previous = {}, uint32_t previousRelayRow = 0) {
        constexpr uint32_t panels = 2;
        constexpr uint32_t fragmentBytes = 64 * W / 2;
        constexpr uint32_t fragments = (K / 64) * panels;
        auto matrixA = a.Get<int8_t>();
        auto matrixB = b.Get<uint8_t>();
        auto partial = c.Get<int32_t>();
        auto groups = relay.Get<int32_t>();
        const uint64_t origin = static_cast<uint64_t>(expert) * K * N / 2;
        FixpipeParamsV220 fix{};
        fix.mSize = valid;
        fix.nSize = W;
        fix.srcStride = 16;
        fix.dstStride = W;
        fix.quantPre = QuantMode_t::NoQuant;
        for (uint32_t issue = 0; issue <= fragments; ++issue) {
            if (issue < fragments) {
                const uint32_t slot = issue % panels;
                if (issue >= panels) WaitFlag<HardEvent::M_MTE2>(4 + slot);
                LoadData(matrixB[slot * fragmentBytes], w[origin + issue * fragmentBytes],
                         {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(4 + slot);
            }
            if (issue == 0) continue;
            const uint32_t fragment = issue - 1;
            const uint32_t panel = fragment % panels;
            const uint32_t kStep = fragment / panels;
            const uint32_t group = kStep / 4;
            const bool first = kStep % 4 == 0;
            if (first && group != 0) WaitFlag<HardEvent::FIX_M>(2 + panel);
            WaitFlag<HardEvent::MTE2_M>(4 + panel);
            mad_s8s4((__cc__ int32_t*)partial[panel * 16 * W].GetPhyAddr(),
                     (__ca__ int8_t*)matrixA[kStep * 64 * 16].GetPhyAddr(),
                     (__cb__ void*)matrixB[panel * fragmentBytes].GetPhyAddr(),
                     0, 16, 64, W, 0, false, false, first);
            SetFlag<HardEvent::M_MTE2>(4 + panel);
            if (kStep % 4 == 3) {
                SetFlag<HardEvent::M_FIX>(2 + panel);
                WaitFlag<HardEvent::M_FIX>(2 + panel);
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(groups[((panel * G + group) * relayRows + relayRow) * W],
                                                         partial[panel * 16 * W], fix);
                SetFlag<HardEvent::FIX_M>(2 + panel);
            }
            if constexpr (overlap) {
                // Each prior panel has two completed K256 groups in separate
                // L1 rows. Issue its VECTOR work while this expert consumes L0B.
                if (fragment == 3 || fragment == 11) {
                    const uint32_t previousCol = fragment == 3 ? 0 : W;
                    post<true>(previous.expert, previous.row, previous.valid, previousCol, previousRelayRow);
                }
            }
        }
        for (uint32_t panel = 0; panel < panels; ++panel) {
            WaitFlag<HardEvent::M_MTE2>(4 + panel);
            WaitFlag<HardEvent::FIX_M>(2 + panel);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // Group dots retain their original INT32 precision in L1. The epilogue
    // visits each K256 group in order and casts only after the token scale.
    template<bool overlap = false>
    __aicore__ inline void post(uint32_t expert, uint32_t row, uint32_t valid,
                                uint32_t col, uint32_t relayRow = 0) {
        constexpr bool bothPanels = overlap && N == 2 * W;
        constexpr uint32_t scaleStride = bothPanels ? N : W;
        // The prior down expert has 32 KiB of full-column scales in UB. Seven
        // rows of two INT32 groups and seven FP16 output rows fit before tokens.
        constexpr uint32_t height = G == 8 ? (compact ? 2 : 1) : ((bothPanels && !compact) ? 7 : 8);
        constexpr uint32_t scaleWords = sizeof(ScaleStorage) / sizeof(float);
        constexpr uint32_t scalesPerLine = 32 / sizeof(ScaleStorage);
        auto scalesUB=work.Get<ScaleStorage>();
        auto dotUB=work.Get<int32_t>()[scaleWords*G*scaleStride];
        auto outUB=work.Get<float>()[G*(scaleWords*scaleStride+height*W)].template ReinterpretCast<half>();
        if constexpr (!overlap) {
            DataCopy(scalesUB,scales[(uint64_t)expert*G*N+col],
                     {static_cast<uint16_t>(G),static_cast<uint16_t>(W/scalesPerLine),static_cast<uint16_t>((N-W)/scalesPerLine),0});
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (FusedActivation && compact && K == 2048 && N == W && W == 1024) {
            auto codes = tileCodes();
            auto outScales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
            auto rounded = activationWork.Get<half>();
            auto invBuf = rounded[activationWidth].template ReinterpretCast<float>();
            auto sp = (__ubuf__ float*)scalesUB.GetPhyAddr();
            auto dp = (__ubuf__ int32_t*)dotUB.GetPhyAddr();
            auto rp = (__ubuf__ half*)rounded.GetPhyAddr();
            auto ip = (__ubuf__ float*)invBuf.GetPhyAddr();
            for (uint32_t r = 0; r < valid; ++r) {
                DataCopy(dotUB, relay.Get<int32_t>()[(relayRow + r) * W],
                         {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                          static_cast<uint16_t>((relayRows - 1) * W / 8), 0});
                if constexpr (overlap) {
                    SetFlag<HardEvent::MTE1_V>(1);
                    WaitFlag<HardEvent::MTE1_V>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
                auto tp = (__ubuf__ float*)tokens[row + r].GetPhyAddr();
                auto cp = (__ubuf__ int8_t*)codes[r * activationWidth].GetPhyAddr();
                auto osp = (__ubuf__ float*)outScales[r].GetPhyAddr();
                __VEC_SCOPE__ {
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    Reg::RegTensor<float> token, maxFp, zero;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp);
                    Reg::Duplicate(maxFp, 0.0f, all);
                    Reg::Duplicate(zero, 0.0f, all);
                    for (uint16_t j = 0; j < 512; j += 64) {
                        Reg::RegTensor<float> scale, term, gateSum, upSum, gate, up, denom, act, actF, absAct;
                        Reg::RegTensor<int32_t> dot;
                        Reg::RegTensor<half> hGate, hUp, hAct;
                        Reg::DataCopy(scale, sp + j);
                        Reg::DataCopy(dot, dp + j);
                        Reg::Cast<float, int32_t, i2f>(term, dot, all);
                        Reg::Mul(gateSum, term, scale, all);
                        for (uint16_t g = 1; g < 8; ++g) {
                            Reg::DataCopy(scale, sp + g * 1024 + j);
                            Reg::DataCopy(dot, dp + g * 1024 + j);
                            Reg::Cast<float, int32_t, i2f>(term, dot, all);
                            Reg::Mul(term, term, scale, all);
                            Reg::Add(gateSum, gateSum, term, all);
                        }
                        Reg::Mul(gateSum, gateSum, token, all);
                        Reg::Cast<half, float, f2h>(hGate, gateSum, all);
                        Reg::Cast<float, half, promote>(gate, hGate, all);

                        Reg::DataCopy(scale, sp + 512 + j);
                        Reg::DataCopy(dot, dp + 512 + j);
                        Reg::Cast<float, int32_t, i2f>(term, dot, all);
                        Reg::Mul(upSum, term, scale, all);
                        for (uint16_t g = 1; g < 8; ++g) {
                            Reg::DataCopy(scale, sp + g * 1024 + 512 + j);
                            Reg::DataCopy(dot, dp + g * 1024 + 512 + j);
                            Reg::Cast<float, int32_t, i2f>(term, dot, all);
                            Reg::Mul(term, term, scale, all);
                            Reg::Add(upSum, upSum, term, all);
                        }
                        Reg::Mul(upSum, upSum, token, all);
                        Reg::Cast<half, float, f2h>(hUp, upSum, all);
                        Reg::Cast<float, half, promote>(up, hUp, all);

                        Reg::Muls(denom, gate, -1.0f, all);
                        Reg::Exp(denom, denom, all);
                        Reg::Adds(denom, denom, 1.0f, all);
                        Reg::Div(act, gate, denom, all);
                        Reg::Mul(act, act, up, all);
                        Reg::Cast<half, float, f2h>(hAct, act, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(rp + j, hAct, all);
                        Reg::Cast<float, half, promote>(actF, hAct, all);
                        Reg::Abs(absAct, actF, all);
                        Reg::Max(maxFp, maxFp, absAct, all);
                    }
                    Reg::RegTensor<float> redMax, a, scOut, one, limit, den, inv;
                    Reg::MaskReg positive;
                    Reg::ReduceMax(redMax, maxFp, all);
                    Reg::Duplicate(a, redMax, all);
                    Reg::Duplicate(one, 1.0f, all);
                    Reg::Duplicate(limit, 127.0f, all);
                    Reg::Muls(scOut, a, 1.0f / 127.0f, all);
                    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(osp, scOut, all);
                    Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
                    Reg::Select(den, a, one, positive);
                    Reg::Div(inv, limit, den, all);
                    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ip, inv, all);
                }
                SetFlag<HardEvent::V_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                PipeBarrier<PIPE_V>();
                __VEC_SCOPE__ {
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    uint32_t lanes = 64;
                    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
                    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    Reg::RegTensor<float> inv;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip);
                    for (uint16_t j = 0; j < 512; j += 64) {
                        Reg::RegTensor<half> v;
                        Reg::RegTensor<float> fp, val;
                        Reg::RegTensor<int32_t> q;
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(v, rp + j);
                        Reg::Cast<float, half, promote>(fp, v, all);
                        Reg::Mul(val, fp, inv, all);
                        Reg::Cast<int32_t, float, nearest>(q, val, all);
                        Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                        Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                        Reg::DataCopy(cp + j, (Reg::RegTensor<int8_t>&)q, bytes);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            writeActivationTile(row, valid);
            return;
        }
        for(uint32_t start=0;start<valid;start+=height) {
            uint16_t rows=valid-start<height?valid-start:height;
            DataCopy(dotUB,relay.Get<int32_t>()[((N == 2 * W ? col / W : 0) * G * relayRows + relayRow+start) * W],{
                     static_cast<uint16_t>(G),static_cast<uint16_t>(rows*W/8),
                     static_cast<uint16_t>((relayRows-rows)*W/8),0});
            if constexpr (overlap) {
                SetFlag<HardEvent::MTE1_V>(1);
                WaitFlag<HardEvent::MTE1_V>(1);
            } else {
                PipeBarrier<PIPE_ALL>();
            }
            auto sp=(__ubuf__ float*)scalesUB.GetPhyAddr();
            if constexpr (bothPanels) sp += col * scaleWords;
            auto dp=(__ubuf__ int32_t*)dotUB.GetPhyAddr();
            auto tp=(__ubuf__ float*)tokens[row+start].GetPhyAddr();
            auto hp=(__ubuf__ half*)outUB.GetPhyAddr();
            __VEC_SCOPE__ {
                auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
                static constexpr Reg::CastTrait i2f={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
                static constexpr Reg::CastTrait f2h={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
                Reg::RegTensor<float> scale,unused,term,sum,token;
                Reg::RegTensor<int32_t> dot;
                Reg::RegTensor<half> out;
                for(uint16_t r=0;r<rows;++r) {
                    Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(token,tp+r);
                    for(uint16_t j=0;j<static_cast<uint16_t>(W);j+=64) {
                        if constexpr (compact) Reg::DataCopy(scale,sp+j);
                        else Reg::DataCopy<float,Reg::LoadDist::DIST_DINTLV_B32>(scale,unused,sp+2*j);
                        Reg::DataCopy(dot,dp+r*W+j);
                        Reg::Cast<float,int32_t,i2f>(term,dot,all);
                        Reg::Mul(sum,term,scale,all);
                        for(uint16_t g=1;g<static_cast<uint16_t>(G);++g) {
                            if constexpr (compact) Reg::DataCopy(scale,sp+(g*scaleStride+j));
                            else Reg::DataCopy<float,Reg::LoadDist::DIST_DINTLV_B32>(scale,unused,sp+2*(g*scaleStride+j));
                            Reg::DataCopy(dot,dp+(g*rows+r)*W+j);
                            Reg::Cast<float,int32_t,i2f>(term,dot,all);
                            Reg::Mul(term,term,scale,all);
                            Reg::Add(sum,sum,term,all);
                        }
                        Reg::Mul(sum,sum,token,all);
                        Reg::Cast<half,float,f2h>(out,sum,all);
                        Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(hp+r*W+j,out,all);
                    }
                }
            }
            if constexpr (FusedActivation) {
                static_assert(K == 2048 && N == W && W == 1024 && height == 2,
                              "The fused activation stages two complete gate/up rows");
                // The next L1-to-UB transfer may reuse dotUB in either path.
                SetFlag<HardEvent::V_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                PipeBarrier<PIPE_V>();
                stageActivation(start, rows, outUB);
            } else {
                if constexpr (overlap) {
                    SetFlag<HardEvent::V_MTE1>(1);
                    WaitFlag<HardEvent::V_MTE1>(1);
                    SetFlag<HardEvent::V_MTE3>(1);
                    WaitFlag<HardEvent::V_MTE3>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(y[(uint64_t)(row+start)*N+col],outUB,{rows,static_cast<uint16_t>(W/16),0,static_cast<uint16_t>((N-W)/16)});
                if constexpr (overlap) {
                    SetFlag<HardEvent::MTE3_V>(1);
                    WaitFlag<HardEvent::MTE3_V>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        if constexpr (FusedActivation) writeActivationTile(row, valid);
    }

    __aicore__ inline void upperTile(Tile current, Tile &previous, uint32_t &previousRelayRow) {
        const bool overlap = previous.valid && previous.valid + current.valid <= relayRows;
        uint32_t relayRow = 0;
        if (overlap) {
            relayRow = previousRelayRow == 0 ? relayRows - current.valid : 0;
            DataCopy(work.Get<ScaleStorage>(), scales[(uint64_t)previous.expert * G * N], G * W);
            SetFlag<HardEvent::MTE2_V>(0);
        } else if (previous.valid) {
            post(previous.expert, previous.row, previous.valid, 0, previousRelayRow);
        }
        activation(current.row, current.valid);
        if (overlap) {
            WaitFlag<HardEvent::MTE2_V>(0);
            product<true>(current.expert, 0, current.valid, relayRow, previous, previousRelayRow);
        } else {
            product(current.expert, 0, current.valid);
        }
        previous = current;
        previousRelayRow = relayRow;
    }

    __aicore__ inline void finishDown(Tile tile, uint32_t relayRow) {
        for (uint32_t col = 0; col < N; col += W) {
            post(tile.expert, tile.row, tile.valid, col, relayRow);
        }
    }

    __aicore__ inline void lowerTile(Tile current, Tile &previous, uint32_t &previousRelayRow) {
        const bool overlap = previous.valid && previous.valid + current.valid <= relayRows;
        uint32_t relayRow = 0;
        if (overlap) {
            relayRow = previousRelayRow == 0 ? relayRows - current.valid : 0;
            DataCopy(work.Get<ScaleStorage>(), scales[(uint64_t)previous.expert * G * N], G * N);
            SetFlag<HardEvent::MTE2_V>(0);
        } else if (previous.valid) {
            finishDown(previous, previousRelayRow);
        }
        activation(current.row, current.valid);
        if (overlap) {
            WaitFlag<HardEvent::MTE2_V>(0);
            downProduct<true>(current.expert, current.valid, relayRow, previous, previousRelayRow);
        } else {
            downProduct(current.expert, current.valid);
        }
        previous = current;
        previousRelayRow = relayRow;
    }
    __aicore__ static inline uint32_t packTile(uint32_t expert, uint32_t row, uint32_t valid) {
        return (expert << 16) | (row << 5) | (valid - 1U);
    }

    __aicore__ static inline Tile unpackTile(uint32_t packed) {
        return {packed >> 16, (packed >> 5) & 0x7ffU, (packed & 0x1fU) + 1U};
    }

    __aicore__ inline void upStartLhsCopy(uint32_t row, uint32_t valid, LocalTensor<int8_t>& lhsBase) {
        Nd2NzParams change{};
        change.ndNum = 1; change.nValue = valid; change.dValue = K;
        change.srcDValue = K; change.dstNzC0Stride = 16; change.dstNzNStride = 1;
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        DataCopy(lhsBase, x[row * K], change);
        SetFlag<HardEvent::MTE2_MTE1>(0);
    }

    __aicore__ inline void upFinishLhsToCa(uint32_t caSlot, LocalTensor<int8_t>& lhsBase,
                                           LocalTensor<int8_t>& caBase) {
        constexpr uint32_t actBytes = K * 16;
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        // TPipe::Init() reserves HardEvent::M_MTE1 IDs 0,1,2 on KirinX90 silicon.
        WaitFlag<HardEvent::M_MTE1>(4 + caSlot);
        LoadData(caBase[caSlot * actBytes], lhsBase,
                 {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_M>(caSlot);
    }

    __aicore__ inline void upFetchActivationSlice(uint32_t row, uint32_t valid, uint32_t caSlot,
                                                  LocalTensor<int8_t>& lhsBase,
                                                  LocalTensor<int8_t>& caBase) {
        upStartLhsCopy(row, valid, lhsBase);
        upFinishLhsToCa(caSlot, lhsBase, caBase);
    }

    __aicore__ inline void upLoadWeightStep(uint32_t expert, uint32_t step, uint32_t bSlot,
                                            LocalTensor<uint8_t>& cbBase) {
        constexpr uint32_t slotBytes = 64 * W / 2;
        const uint64_t pos = static_cast<uint64_t>(expert) * K * N / 2 +
                             static_cast<uint64_t>(step) * slotBytes;
        WaitFlag<HardEvent::M_MTE2>(4 + bSlot);
        LoadData(cbBase[bSlot * slotBytes], w[pos],
                 {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(4 + bSlot);
    }

    __aicore__ inline void upLoadScales(uint32_t expert, uint32_t scSlot, LocalTensor<float>& scalesBase) {
        constexpr uint32_t scaleElems = G * W;
        WaitFlag<HardEvent::V_MTE2>(scSlot);
        DataCopy(scalesBase[scSlot * scaleElems], scales[static_cast<uint64_t>(expert) * G * N], scaleElems);
        SetFlag<HardEvent::MTE2_V>(scSlot);
    }

        // Quarter-paced UpPostUnit scheduler:
        // Splits each 2-row pair into 4 quarters (q=0..3) and each odd single row into 2 halves (q=0..1),
        // executing at most 1 quarter per weight step on <=16-row tiles so Scalar NEVER starves MTE2,
        // and prefetching dotUB[u+2] ACROSS pair boundaries to eliminate inter-pair cold MTE1 stalls!
        struct UpPostPlan {
            uint32_t units[64];
            uint32_t numUnits;
            uint32_t drainUnits;
            uint32_t unitDone;
            bool finished;
        };

        __aicore__ inline static uint32_t packUpUnit(uint32_t isPair, uint32_t q, uint32_t r0, uint32_t r1,
                                                     uint32_t isChunkStart, uint32_t isChunkEnd) {
            return (isPair << 31) | (q << 29) | (isChunkEnd << 11) | (isChunkStart << 10) | (r1 << 5) | r0;
        }

        __aicore__ inline void upBuildPostPlan(const Tile& pt, bool reverse, uint32_t drainCount, UpPostPlan& plan) {
            plan.numUnits = 0;
            plan.drainUnits = 0;
            plan.unitDone = 0;
            plan.finished = false;
            for (uint32_t stepIdx = 0; stepIdx < pt.valid; ) {
                if (stepIdx + 2U <= pt.valid) {
                    const uint32_t r0 = reverse ? (pt.valid - 1U - stepIdx) : stepIdx;
                    const uint32_t r1 = reverse ? (r0 - 1U) : (r0 + 1U);
                    if ((r0 >> 4) == (r1 >> 4)) {
                        const uint32_t lr0 = r0 & 15U;
                        const uint32_t lr1 = r1 & 15U;
                        const uint32_t cStart = (reverse ? (r0 == pt.valid - 1U || lr0 == 15U) : (lr0 == 0U)) ? 1U : 0U;
                        const uint32_t cEnd = (reverse ? (lr1 == 0U) : (lr1 == 15U || r1 == pt.valid - 1U)) ? 1U : 0U;
                        plan.units[plan.numUnits++] = packUpUnit(1U, 0U, r0, r1, 0U, 0U);
                        plan.units[plan.numUnits++] = packUpUnit(1U, 1U, r0, r1, 0U, 0U);
                        plan.units[plan.numUnits++] = packUpUnit(1U, 2U, r0, r1, 0U, 0U);
                        plan.units[plan.numUnits++] = packUpUnit(1U, 3U, r0, r1, cStart, cEnd);
                        stepIdx += 2U;
                        if (drainCount > 0U && plan.drainUnits == 0U && stepIdx >= drainCount) {
                            plan.drainUnits = plan.numUnits;
                        }
                        continue;
                    }
                }
                const uint32_t r = reverse ? (pt.valid - 1U - stepIdx) : stepIdx;
                const uint32_t lr = r & 15U;
                const uint32_t cStart = (reverse ? (r == pt.valid - 1U || lr == 15U) : (lr == 0U)) ? 1U : 0U;
                const uint32_t cEnd = (reverse ? (lr == 0U) : (lr == 15U || r == pt.valid - 1U)) ? 1U : 0U;
                plan.units[plan.numUnits++] = packUpUnit(0U, 0U, r, 0U, 0U, 0U);
                plan.units[plan.numUnits++] = packUpUnit(0U, 1U, r, 0U, cStart, cEnd);
                stepIdx += 1U;
                if (drainCount > 0U && plan.drainUnits == 0U && stepIdx >= drainCount) {
                    plan.drainUnits = plan.numUnits;
                }
            }
        }

        __aicore__ inline void upLoadUnit(uint32_t uDesc, uint32_t pRelayRow, uint32_t dSlot,
                                          LocalTensor<int32_t>& relBase, LocalTensor<int32_t>& dotUB) {
            constexpr uint32_t upRelayRows = 31;
            constexpr uint32_t halfDotElems = G * 512;  // 4096 int32s = 16 KiB
            auto dst = dotUB[dSlot * halfDotElems];
            const uint32_t isPair = uDesc >> 31;
            const uint32_t q = (uDesc >> 29) & 3U;
            const uint32_t r0 = uDesc & 31U;
            WaitFlag<HardEvent::V_MTE1>(dSlot);
            if (isPair) {
                const uint32_t r1 = (uDesc >> 5) & 31U;
                const uint32_t col = q * 128U;
                const DataCopyParams qCopy{static_cast<uint16_t>(G), static_cast<uint16_t>(128 / 8),
                                           static_cast<uint16_t>((upRelayRows * W - 128) / 8), 0};
                DataCopy(dst[0],    relBase[(pRelayRow + r0) * W + col],       qCopy);
                DataCopy(dst[1024], relBase[(pRelayRow + r1) * W + col],       qCopy);
                DataCopy(dst[2048], relBase[(pRelayRow + r0) * W + 512 + col], qCopy);
                DataCopy(dst[3072], relBase[(pRelayRow + r1) * W + 512 + col], qCopy);
            } else {
                const uint32_t col = q * 256U;
                const DataCopyParams hCopy{static_cast<uint16_t>(G), static_cast<uint16_t>(256 / 8),
                                           static_cast<uint16_t>((upRelayRows * W - 256) / 8), 0};
                DataCopy(dst[0],    relBase[(pRelayRow + r0) * W + col],       hCopy);
                DataCopy(dst[2048], relBase[(pRelayRow + r0) * W + 512 + col], hCopy);
            }
            SetFlag<HardEvent::MTE1_V>(dSlot);
        }

        __aicore__ inline void upExecOneUnit(UpPostPlan& plan, const Tile& pt, uint32_t pRelayRow, uint32_t pSlot,
                                             LocalTensor<int32_t>& relBase, LocalTensor<int32_t>& dotUB,
                                             LocalTensor<float>& scalesBase, LocalTensor<float>& tokensLocal,
                                             LocalTensor<float>& roundedTmp, LocalTensor<float>& invTmp,
                                             LocalTensor<int8_t>& codesBase) {
            constexpr uint32_t scaleElems = G * W;
            constexpr uint32_t halfDotElems = G * 512;
            constexpr uint32_t codeSlotBytes = tensorRows * activationWidth + tensorRows * sizeof(float);
            const uint32_t uIdx = plan.unitDone;
            const uint32_t dSlot = uIdx & 1U;
            const uint32_t uDesc = plan.units[uIdx];
            const uint32_t isPair = uDesc >> 31;
            const uint32_t q = (uDesc >> 29) & 3U;
            const uint32_t r0 = uDesc & 31U;
            const uint32_t r1 = (uDesc >> 5) & 31U;
            const bool isChunkStart = ((uDesc >> 10) & 1U) != 0U;
            const bool isChunkEnd = ((uDesc >> 11) & 1U) != 0U;

            auto codesDst = codesBase[pSlot * codeSlotBytes];
            auto scalesDst = codesDst[tensorRows * activationWidth].template ReinterpretCast<float>();
            auto dp = (__ubuf__ int32_t*)dotUB[dSlot * halfDotElems].GetPhyAddr();
            auto spBase = (__ubuf__ float*)scalesBase[pSlot * scaleElems].GetPhyAddr();
            auto rp0 = (__ubuf__ float*)roundedTmp[0].GetPhyAddr();
            auto mp0 = (__ubuf__ float*)invTmp[0].GetPhyAddr();

            WaitFlag<HardEvent::MTE1_V>(dSlot);
            if (uIdx == 0U) WaitFlag<HardEvent::MTE2_V>(pSlot);
            if (q > 0U) PipeBarrier<PIPE_V>();
            if (isChunkStart) WaitFlag<HardEvent::MTE3_V>(pSlot);

            if (isPair) {
                auto tp0 = (__ubuf__ float*)tokensLocal[pt.row + r0].GetPhyAddr();
                auto tp1 = (__ubuf__ float*)tokensLocal[pt.row + r1].GetPhyAddr();
                const uint16_t col = static_cast<uint16_t>(q * 128U);
                if (q < 3U) {
                    UpPairQuarterVF<false>(dp, spBase + col, tp0, tp1, rp0, mp0,
                                           (__ubuf__ int8_t*)codesDst.GetPhyAddr(),
                                           (__ubuf__ int8_t*)codesDst.GetPhyAddr(),
                                           (__ubuf__ float*)scalesDst.GetPhyAddr(),
                                           (__ubuf__ float*)scalesDst.GetPhyAddr(), col);
                } else {
                    const uint32_t lr0 = r0 & 15U;
                    const uint32_t lr1 = r1 & 15U;
                    auto cp0 = (__ubuf__ int8_t*)codesDst[lr0 * activationWidth].GetPhyAddr();
                    auto cp1 = (__ubuf__ int8_t*)codesDst[lr1 * activationWidth].GetPhyAddr();
                    auto outSp0 = (__ubuf__ float*)scalesDst[lr0].GetPhyAddr();
                    auto outSp1 = (__ubuf__ float*)scalesDst[lr1].GetPhyAddr();
                    UpPairQuarterVF<true>(dp, spBase + 384, tp0, tp1, rp0, mp0,
                                          cp0, cp1, outSp0, outSp1, 384);
                }
            } else {
                auto tp0 = (__ubuf__ float*)tokensLocal[pt.row + r0].GetPhyAddr();
                if (q == 0U) {
                    UpSingleHalfVF<false>(dp, spBase, tp0, rp0, mp0,
                                          (__ubuf__ int8_t*)codesDst.GetPhyAddr(),
                                          (__ubuf__ float*)scalesDst.GetPhyAddr());
                } else {
                    const uint32_t lr0 = r0 & 15U;
                    auto cp0 = (__ubuf__ int8_t*)codesDst[lr0 * activationWidth].GetPhyAddr();
                    auto outSp0 = (__ubuf__ float*)scalesDst[lr0].GetPhyAddr();
                    UpSingleHalfVF<true>(dp, spBase + 256, tp0, rp0, mp0, cp0, outSp0);
                }
            }
            SetFlag<HardEvent::V_MTE1>(dSlot);
            if (uIdx + 2U < plan.numUnits) {
                upLoadUnit(plan.units[uIdx + 2U], pRelayRow, dSlot, relBase, dotUB);
            }
            ++plan.unitDone;
            if (plan.unitDone == plan.numUnits) {
                SetFlag<HardEvent::V_MTE2>(pSlot);
            }
            if (isChunkEnd) {
                const uint32_t rEnd = isPair ? r1 : r0;
                const uint32_t chunkBase = rEnd & ~15U;
                const uint32_t chunkRows = (pt.valid - chunkBase < 16U) ? (pt.valid - chunkBase) : 16U;
                SetFlag<HardEvent::V_MTE3>(pSlot);
                WaitFlag<HardEvent::V_MTE3>(pSlot);
                DataCopy(outputCodes[(pt.row + chunkBase) * activationWidth], codesDst, chunkRows * activationWidth);
                DataCopyExtParams copy{1, static_cast<uint32_t>(chunkRows * sizeof(float)), 0, 0, 0};
                DataCopyPad(outputScales[pt.row + chunkBase], scalesDst, copy);
                SetFlag<HardEvent::MTE3_V>(pSlot);
            }
        }

    __aicore__ inline void downFetchActivationSlice(uint32_t row, uint32_t valid, uint32_t slot,
                                                    LocalTensor<int8_t>& lhsBase,
                                                    LocalTensor<int8_t>& caBase) {
        constexpr uint32_t actBytes = K * 16;
        Nd2NzParams change{};
        change.ndNum = 1; change.nValue = valid; change.dValue = K;
        change.srcDValue = K; change.dstNzC0Stride = 16; change.dstNzNStride = 1;
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        DataCopy(lhsBase[slot * actBytes], x[row * K], change);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // TPipe::Init() reserves HardEvent::M_MTE1 IDs 0,1,2 on KirinX90 silicon.
        WaitFlag<HardEvent::M_MTE1>(4 + slot);
        LoadData(caBase[slot * actBytes], lhsBase[slot * actBytes],
                 {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        SetFlag<HardEvent::MTE1_M>(slot);
    }

    __aicore__ inline void downFetchScales(uint32_t expert, uint32_t shSlot,
                                           LocalTensor<float>& scalesBase) {
        constexpr uint32_t scaleElems = G * N;
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(scalesBase[shSlot * scaleElems], scales[static_cast<uint64_t>(expert) * G * N], scaleElems);
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

    __aicore__ inline void downLoadFrag(uint32_t expert, uint32_t frag, uint32_t bSlot,
                                        LocalTensor<uint8_t>& cbBase) {
        constexpr uint32_t fragmentBytes = 64 * W / 2;
        const uint64_t origin = static_cast<uint64_t>(expert) * K * N / 2;
        WaitFlag<HardEvent::M_MTE2>(4 + bSlot);
        LoadData(cbBase[bSlot * fragmentBytes], w[origin + static_cast<uint64_t>(frag) * fragmentBytes],
                 {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(4 + bSlot);
    }

    __aicore__ inline void downRunChunk(const Tile& pt, uint32_t relSlot, uint32_t shSlot,
                                        uint32_t panel, uint32_t start, uint32_t chunkId,
                                        bool isFirst, bool isLast,
                                        LocalTensor<int32_t>& relBase, LocalTensor<int32_t>& dotBase,
                                        LocalTensor<float>& scalesBase, LocalTensor<float>& tokensLocal,
                                        LocalTensor<half>& outBase) {
        constexpr uint32_t panels = 2;
        constexpr uint32_t downRelayRows = 31;
        constexpr uint32_t height = 3;
        constexpr uint32_t scaleElems = G * N;
        constexpr uint32_t dotElems = G * height * W;
        constexpr uint32_t outElems = height * W;
        constexpr uint16_t W16 = static_cast<uint16_t>(W);
        constexpr uint16_t N16 = static_cast<uint16_t>(N);
        const uint32_t rows = (pt.valid - start < height) ? (pt.valid - start) : height;
        const uint32_t cSlot = chunkId & 1;
        auto dotDst = dotBase[cSlot * dotElems];
        auto outDst = outBase[cSlot * outElems];
        WaitFlag<HardEvent::V_MTE1>(cSlot);
        DataCopy(dotDst, relBase[(((relSlot * panels + panel) * G * downRelayRows) + start) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(rows * W / 8),
                                static_cast<uint16_t>((downRelayRows - rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(cSlot);
        WaitFlag<HardEvent::MTE1_V>(cSlot);
        if (isFirst) WaitFlag<HardEvent::MTE2_V>(2 + shSlot);
        WaitFlag<HardEvent::MTE3_V>(cSlot);

        auto sp = (__ubuf__ float*)scalesBase[shSlot * scaleElems].GetPhyAddr() + panel * W;
        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto tp = (__ubuf__ float*)tokensLocal[pt.row + start].GetPhyAddr();
        auto hp = (__ubuf__ half*)outDst.GetPhyAddr();
        const uint16_t rows16 = static_cast<uint16_t>(rows);
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> scale0, scale1, term, sum, token;
            Reg::RegTensor<int32_t> dot;
            Reg::RegTensor<half> out;
            #pragma clang loop unroll(disable)
            for (uint16_t j = 0; j < W16; j += 64) {
                Reg::DataCopy(scale0, sp + j);
                Reg::DataCopy(scale1, sp + N16 + j);
                #pragma clang loop unroll(disable)
                for (uint16_t r = 0; r < rows16; ++r) {
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + r);
                    Reg::DataCopy(dot, dp + r * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::Mul(sum, term, scale0, all);
                    Reg::DataCopy(dot, dp + (rows16 + r) * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::MulAddDst(sum, term, scale1, all);
                    Reg::Mul(sum, sum, token, all);
                    Reg::Cast<half, float, f2h>(out, sum, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + r * W16 + j, out, all);
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(cSlot);
        if (isLast) SetFlag<HardEvent::V_MTE2>(2 + shSlot);
        SetFlag<HardEvent::V_MTE3>(cSlot);
        WaitFlag<HardEvent::V_MTE3>(cSlot);
        DataCopy(y[(uint64_t)(pt.row + start) * N + panel * W], outDst,
                 DataCopyParams{rows16, static_cast<uint16_t>(W / 16), 0, static_cast<uint16_t>((N - W) / 16)});
        SetFlag<HardEvent::MTE3_V>(cSlot);
    }

    __aicore__ inline void runPipelinedUp(uint32_t maxRows) {
        static_assert(FusedActivation && compact && K == 2048 && N == W && W == 1024);
        constexpr uint32_t upRelayRows = 31;
        constexpr uint32_t steps = K / 64; // 32
        constexpr uint32_t slotBytes = 64 * W / 2; // 32 KiB
        constexpr uint32_t actBytes = K * 16; // 32 KiB
        constexpr uint32_t codeSlotBytes = tensorRows * activationWidth + tensorRows * sizeof(float); // 8256 B
        constexpr uint32_t scaleElems = G * W; // 8192 floats = 32 KiB
        constexpr uint32_t dotElems = G * W;   // 8192 int32s = 32 KiB

        TPipe pipe;
        // UB layout (125.625 KiB <= 128 KiB, supporting M up to 2048 for T64/T128/T256):
        // scalesBase[2*scaleElems]: 64 KiB | dotUB: 32 KiB | roundedTmp(2 rows fp32): 4 KiB | invTmp(2 rows): 512 B
        // codesBase[2*codeSlotBytes]: 16.125 KiB | tokensLocal(2048 f32): 8 KiB | countsLocal: 1 KiB
        // L1 layout: lhs(32 KiB) + relay(8*31*1024*4 = 992 KiB) = 1024 KiB exact.
        pipe.InitBuffer(work, 126 * 1024);
        pipe.InitBuffer(lhs, actBytes);
        pipe.InitBuffer(relay, G * upRelayRows * W * sizeof(int32_t));
        pipe.InitBuffer(a, 2 * actBytes);
        pipe.InitBuffer(b, 2 * slotBytes);
        pipe.InitBuffer(c, 2 * 16 * W * sizeof(int32_t));

        auto ubF = work.Get<float>();
        auto dotUB = ubF[2 * scaleElems].template ReinterpretCast<int32_t>(); // 64..96 KiB
        auto roundedTmp = ubF[2 * scaleElems + dotElems];                     // 96..100 KiB (1024 floats)
        auto invTmp = roundedTmp[2 * activationWidth];                        // 100..100.5 KiB (128 floats)
        auto codesBase = invTmp[128].template ReinterpretCast<int8_t>();      // 100.5..116.625 KiB
        auto tokensLocal = codesBase[2 * codeSlotBytes].template ReinterpretCast<float>(); // +8 KiB
        auto countsLocal = tokensLocal[2048].template ReinterpretCast<int32_t>();           // +1 KiB

        DataCopy(countsLocal, countGM, 256);
        DataCopy(tokensLocal, tokenGM, maxRows);
        PipeBarrier<PIPE_ALL>();

        uint32_t list[400];
        uint32_t numTiles = 0;
        uint32_t baseRow = 0;
        auto countsU64 = countsLocal.template ReinterpretCast<uint64_t>();
        for (uint32_t pair = 0; pair < 128; ++pair) {
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                if (total > maxRows) return;
                uint32_t offset = 0;
                while (offset < total && numTiles < 400) {
                    const uint32_t rem = total - offset;
                    const uint32_t batch = (rem <= upRelayRows) ? rem : ((rem <= 32U) ? 16U : upRelayRows);
                    list[numTiles++] = packTile(expert, baseRow + offset, batch);
                    offset += batch;
                }
                baseRow += total;
            }
        }
        if (numTiles == 0) return;

        auto lhsBase = lhs.Get<int8_t>();
        auto relBase = relay.Get<int32_t>();
        auto caBase = a.Get<int8_t>();
        auto cbBase = b.Get<uint8_t>();
        auto ccBase = c.Get<int32_t>();

        // Event allocation (never touching auto-sync #7 or TPipe's M_MTE1 0,1,2):
        // lhs[0]: MTE1_MTE2 / MTE2_MTE1 (0)
        // a[0,1]: M_MTE1 (4,5) / MTE1_M (0,1)
        // b[0,1]: M_MTE2 / MTE2_M (4,5)
        // c[0,1]: FIX_M / M_FIX (2,3)
        // relay halves[0,1]: FIX_MTE1 / MTE1_FIX (0,1), plus MTE1_FIX(2) for partial overlap barrier
        // dotUB: V_MTE1 / MTE1_V (0)
        // scalesUB[0,1]: V_MTE2 / MTE2_V (0,1)
        // tileCodesBuf[0,1]: MTE3_V / V_MTE3 (0,1)
        SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::M_MTE2>(4);    SetFlag<HardEvent::M_MTE2>(5);
        SetFlag<HardEvent::FIX_M>(2);     SetFlag<HardEvent::FIX_M>(3);
        SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE2>(0);    SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);

        const Tile firstTile = unpackTile(list[0]);
        // actState: 0=none, 1=curr(<=16) in ca[tSlot], 2=slice0 in lhsBase, 3=slice0 in ca[tSlot] & slice1 in lhsBase
        uint32_t actState = 0;
        if (firstTile.valid <= 16U) {
            upFetchActivationSlice(firstTile.row, firstTile.valid, 0, lhsBase, caBase);
            actState = 1;
        } else {
            upFetchActivationSlice(firstTile.row, 16U, 0, lhsBase, caBase);
            upStartLhsCopy(firstTile.row + 16U, firstTile.valid - 16U, lhsBase);
            actState = 3;
        }
        upLoadScales(firstTile.expert, 0, ubF);
        upLoadWeightStep(firstTile.expert, 0, 0, cbBase);

        uint32_t globalStep = 0;
        uint32_t prevRelayRow = 0;
        bool hasPrev = false;
        uint32_t prevIdx = 0;

        for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile curr = unpackTile(list[tIdx]);
            const Tile nextTile = (tIdx + 1 < numTiles) ? unpackTile(list[tIdx + 1]) : Tile{};
            const uint32_t tSlot = tIdx & 1;
            const uint32_t nextSlot = (tIdx + 1) & 1;
            const uint32_t prevSlot = prevIdx & 1;

            const Tile prev = hasPrev ? unpackTile(list[prevIdx]) : Tile{};
            // Place curr at the opposite end of the 31-row L1 relay from prev!
            // If prev.valid + curr.valid > 31, ONLY the overlapping rows (drainCount = prev+curr-31)
            // must finish MTE1 before step==3 Fixpipe — hidden behind curr's activation + steps 0..3 MTE2+Cube!
            uint32_t currRelayRow = 0;
            uint32_t drainCount = 0;
            bool prevReverse = false;
            if (hasPrev) {
                currRelayRow = (prevRelayRow == 0) ? (upRelayRows - curr.valid) : 0;
                if (prev.valid + curr.valid > upRelayRows) {
                    drainCount = prev.valid + curr.valid - upRelayRows;
                    // When prev sits at bottom [0..prev.valid-1] and curr at top [31-curr..30],
                    // processing prev in reverse frees the overlapping high rows FIRST!
                    prevReverse = (prevRelayRow == 0);
                }
            } else if (tIdx + 1 < numTiles) {
                upLoadScales(nextTile.expert, nextSlot, ubF);
            }

            if (curr.valid <= 16U) {
                if (actState == 2U) {
                    upFinishLhsToCa(tSlot, lhsBase, caBase);
                } else if (actState == 0U) {
                    upFetchActivationSlice(curr.row, curr.valid, tSlot, lhsBase, caBase);
                }
                if (tIdx + 1 < numTiles) {
                    if (nextTile.valid <= 16U) {
                        upFetchActivationSlice(nextTile.row, nextTile.valid, nextSlot, lhsBase, caBase);
                        actState = 1U;
                    } else {
                        upFetchActivationSlice(nextTile.row, 16U, nextSlot, lhsBase, caBase);
                        upStartLhsCopy(nextTile.row + 16U, nextTile.valid - 16U, lhsBase);
                        actState = 3U;
                    }
                } else {
                    actState = 0U;
                }

                FixpipeParamsV220 fp{};
                fp.mSize = curr.valid; fp.nSize = W; fp.srcStride = 16; fp.dstStride = W;
                fp.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                UpPostPlan postPlan{};
                if (hasPrev) {
                    WaitFlag<HardEvent::FIX_MTE1>(prevSlot);
                    upBuildPostPlan(prev, prevReverse, drainCount, postPlan);
                    if (postPlan.numUnits > 0U) upLoadUnit(postPlan.units[0], prevRelayRow, 0U, relBase, dotUB);
                    if (postPlan.numUnits > 1U) upLoadUnit(postPlan.units[1], prevRelayRow, 1U, relBase, dotUB);
                } else {
                    postPlan.finished = true;
                }

                for (uint32_t step = 0; step < steps; ++step) {
                    const uint32_t bSlot = globalStep & 1;
                    const uint32_t nextBSlot = (globalStep + 1) & 1;
                    if (step + 1 < steps) {
                        upLoadWeightStep(curr.expert, step + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        upLoadWeightStep(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t g = step >> 2;
                    const uint32_t bank = g & 1;
                    const bool first = (step & 3) == 0;
                    const bool last = (step & 3) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2 + bank);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[bank * 16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[tSlot * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (step == steps - 1) SetFlag<HardEvent::M_MTE1>(4 + tSlot);

                    // Before the very first Fixpipe (step == 3), finish any remaining overlapping units
                    // of prev so relay rows [currRelayRow .. currRelayRow + curr.valid - 1] are free!
                    if (step == 3 && postPlan.drainUnits > 0U) {
                        while (postPlan.unitDone < postPlan.drainUnits) {
                            upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                          relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                        }
                        if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                            postPlan.finished = true;
                            SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                            if (tIdx + 1 < numTiles) upLoadScales(nextTile.expert, nextSlot, ubF);
                        }
                        SetFlag<HardEvent::MTE1_FIX>(2);
                        WaitFlag<HardEvent::MTE1_FIX>(2);
                    }

                    if (last) {
                        SetFlag<HardEvent::M_FIX>(2 + bank);
                        WaitFlag<HardEvent::M_FIX>(2 + bank);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow) * W], ccBase[bank * 16 * W], fp);
                        SetFlag<HardEvent::FIX_M>(2 + bank);
                    }

                    if (hasPrev && postPlan.unitDone < postPlan.numUnits) {
                        // Spread overlap drain evenly across steps 0..2; pace remaining quarters smoothly across 32 steps!
                        const uint32_t target = (step < 3 && postPlan.drainUnits > 0U)
                            ? ((postPlan.drainUnits * (step + 1U) + 2U) / 3U)
                            : (((step + 1U) * postPlan.numUnits + steps - 1U) / steps);
                        while (postPlan.unitDone < target && postPlan.unitDone < postPlan.numUnits) {
                            upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                          relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                            if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                                postPlan.finished = true;
                                SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                                if (tIdx + 1 < numTiles) {
                                    upLoadScales(nextTile.expert, nextSlot, ubF);
                                }
                            }
                        }
                    }
                    ++globalStep;
                }
                while (hasPrev && postPlan.unitDone < postPlan.numUnits) {
                    upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                  relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                    if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                        postPlan.finished = true;
                        SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                        if (tIdx + 1 < numTiles) upLoadScales(nextTile.expert, nextSlot, ubF);
                    }
                }
            } else {
                // Multi-tile L0B weight reuse (17..31 rows): load each 32 KiB weight slice ONCE
                // and compute both 16-row (ca[s0Slot]->cc[0]) and tail-row (ca[s1Slot]->cc[1]) sub-tiles.
                const uint32_t m1 = curr.valid - 16U;
                const uint32_t s0Slot = tSlot;
                const uint32_t s1Slot = tSlot ^ 1U;
                if (actState == 3U) {
                    upFinishLhsToCa(s1Slot, lhsBase, caBase);
                } else if (actState == 2U) {
                    upFinishLhsToCa(s0Slot, lhsBase, caBase);
                    upFetchActivationSlice(curr.row + 16U, m1, s1Slot, lhsBase, caBase);
                } else {
                    upFetchActivationSlice(curr.row, 16U, s0Slot, lhsBase, caBase);
                    upFetchActivationSlice(curr.row + 16U, m1, s1Slot, lhsBase, caBase);
                }
                if (tIdx + 1 < numTiles) {
                    const uint32_t nRows0 = (nextTile.valid <= 16U) ? nextTile.valid : 16U;
                    upStartLhsCopy(nextTile.row, nRows0, lhsBase);
                    actState = 2U;
                } else {
                    actState = 0U;
                }

                FixpipeParamsV220 fp0{};
                fp0.mSize = 16U; fp0.nSize = W; fp0.srcStride = 16; fp0.dstStride = W;
                fp0.quantPre = QuantMode_t::NoQuant;
                FixpipeParamsV220 fp1{};
                fp1.mSize = m1; fp1.nSize = W; fp1.srcStride = 16; fp1.dstStride = W;
                fp1.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(s0Slot);
                WaitFlag<HardEvent::MTE1_M>(s1Slot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                UpPostPlan postPlan{};
                if (hasPrev) {
                    WaitFlag<HardEvent::FIX_MTE1>(prevSlot);
                    upBuildPostPlan(prev, prevReverse, drainCount, postPlan);
                    if (postPlan.numUnits > 0U) upLoadUnit(postPlan.units[0], prevRelayRow, 0U, relBase, dotUB);
                    if (postPlan.numUnits > 1U) upLoadUnit(postPlan.units[1], prevRelayRow, 1U, relBase, dotUB);
                } else {
                    postPlan.finished = true;
                }

                for (uint32_t step = 0; step < steps; ++step) {
                    const uint32_t bSlot = globalStep & 1;
                    const uint32_t nextBSlot = (globalStep + 1) & 1;
                    if (step + 1 < steps) {
                        upLoadWeightStep(curr.expert, step + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        upLoadWeightStep(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t g = step >> 2;
                    const bool first = (step & 3) == 0;
                    const bool last = (step & 3) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[0].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[s0Slot * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    if (last) SetFlag<HardEvent::M_FIX>(2);

                    if (first) WaitFlag<HardEvent::FIX_M>(3);
                    mad_s8s4((__cc__ int32_t*)ccBase[16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[s1Slot * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (step == steps - 1) {
                        SetFlag<HardEvent::M_MTE1>(4);
                        SetFlag<HardEvent::M_MTE1>(5);
                    }

                    if (step == 3 && postPlan.drainUnits > 0U) {
                        while (postPlan.unitDone < postPlan.drainUnits) {
                            upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                          relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                        }
                        if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                            postPlan.finished = true;
                            SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                            if (tIdx + 1 < numTiles) upLoadScales(nextTile.expert, nextSlot, ubF);
                        }
                        SetFlag<HardEvent::MTE1_FIX>(2);
                        WaitFlag<HardEvent::MTE1_FIX>(2);
                    }

                    if (last) {
                        WaitFlag<HardEvent::M_FIX>(2);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow) * W], ccBase[0], fp0);
                        SetFlag<HardEvent::FIX_M>(2);
                        SetFlag<HardEvent::M_FIX>(3);
                        WaitFlag<HardEvent::M_FIX>(3);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow + 16U) * W], ccBase[16 * W], fp1);
                        SetFlag<HardEvent::FIX_M>(3);
                    }

                    if (hasPrev && postPlan.unitDone < postPlan.numUnits) {
                        const uint32_t target = (step < 3 && postPlan.drainUnits > 0U)
                            ? ((postPlan.drainUnits * (step + 1U) + 2U) / 3U)
                            : (((step + 1U) * postPlan.numUnits + steps - 1U) / steps);
                        while (postPlan.unitDone < target && postPlan.unitDone < postPlan.numUnits) {
                            upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                          relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                            if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                                postPlan.finished = true;
                                SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                                if (tIdx + 1 < numTiles) {
                                    upLoadScales(nextTile.expert, nextSlot, ubF);
                                }
                            }
                        }
                    }
                    ++globalStep;
                }
                while (hasPrev && postPlan.unitDone < postPlan.numUnits) {
                    upExecOneUnit(postPlan, prev, prevRelayRow, prevSlot,
                                  relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                    if (!postPlan.finished && postPlan.unitDone == postPlan.numUnits) {
                        postPlan.finished = true;
                        SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                        if (tIdx + 1 < numTiles) upLoadScales(nextTile.expert, nextSlot, ubF);
                    }
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(tSlot);
            hasPrev = true;
            prevIdx = tIdx;
            prevRelayRow = currRelayRow;
        }
        // Drain final tile's post.
        {
            const Tile lastTile = unpackTile(list[prevIdx]);
            const uint32_t lastSlot = prevIdx & 1;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            UpPostPlan lastPlan{};
            upBuildPostPlan(lastTile, false, 0U, lastPlan);
            if (lastPlan.numUnits > 0U) upLoadUnit(lastPlan.units[0], prevRelayRow, 0U, relBase, dotUB);
            if (lastPlan.numUnits > 1U) upLoadUnit(lastPlan.units[1], prevRelayRow, 1U, relBase, dotUB);
            while (lastPlan.unitDone < lastPlan.numUnits) {
                upExecOneUnit(lastPlan, lastTile, prevRelayRow, lastSlot,
                              relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0);
        WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::M_MTE2>(4);    WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);     WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::V_MTE2>(0);    WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void runPipelinedDown(uint32_t maxRows) {
        static_assert(!FusedActivation && compact && K == 512 && N == 2048 && W == 1024);
        constexpr uint32_t panels = 2;
        constexpr uint32_t downRelayRows = 31;
        constexpr uint32_t fragments = (K / 64) * panels; // 16
        constexpr uint32_t fragmentBytes = 64 * W / 2;    // 32 KiB
        constexpr uint32_t actBytes = K * 16;             // 8 KiB
        constexpr uint32_t height = 3;
        constexpr uint32_t scaleElems = G * N;            // 4096 floats = 16 KiB
        constexpr uint32_t dotElems = G * height * W;     // 6144 int32s = 24 KiB
        constexpr uint32_t outElems = height * W;         // 3072 halfs = 6 KiB

        TPipe pipe;
        // UB: 3*16 KiB scales + 2*24 KiB dot + 2*6 KiB out + 8 KiB tokens(2048) + 1 KiB counts = 117 KiB <= 128 KiB.
        // L1: lhs(16 KiB) + relay(2 * 2 * 2 * 31 * 1024 * 4 = 992 KiB) = 1008 KiB <= 1024 KiB!
        // Full 2x31 ping-pong L1 relay eliminates ALL pre-drain and post-drain stalls on multi-tile experts!
        pipe.InitBuffer(work, 118 * 1024);
        pipe.InitBuffer(lhs, 2 * actBytes);
        pipe.InitBuffer(relay, 2 * panels * G * downRelayRows * W * sizeof(int32_t));
        pipe.InitBuffer(a, 2 * actBytes);
        pipe.InitBuffer(b, 2 * fragmentBytes);
        pipe.InitBuffer(c, 2 * 16 * W * sizeof(int32_t));

        auto ubF = work.Get<float>();
        auto dotBase = ubF[3 * scaleElems].template ReinterpretCast<int32_t>();
        auto outBase = dotBase[2 * dotElems].template ReinterpretCast<half>();
        auto tokensLocal = outBase[2 * outElems].template ReinterpretCast<float>();
        auto countsLocal = tokensLocal[2048].template ReinterpretCast<int32_t>();

        DataCopy(countsLocal, countGM, 256);
        DataCopy(tokensLocal, tokenGM, maxRows);
        PipeBarrier<PIPE_ALL>();

        uint32_t list[400];
        uint32_t numTiles = 0;
        uint32_t baseRow = 0;
        auto countsU64 = countsLocal.template ReinterpretCast<uint64_t>();
        for (uint32_t pair = 0; pair < 128; ++pair) {
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                if (total > maxRows) return;
                uint32_t offset = 0;
                while (offset < total && numTiles < 400) {
                    const uint32_t rem = total - offset;
                    const uint32_t batch = rem < downRelayRows ? rem : downRelayRows;
                    list[numTiles++] = packTile(expert, baseRow + offset, batch);
                    offset += batch;
                }
                baseRow += total;
            }
        }
        if (numTiles == 0) return;

        auto lhsBase = lhs.Get<int8_t>();
        auto relBase = relay.Get<int32_t>();
        auto caBase = a.Get<int8_t>();
        auto cbBase = b.Get<uint8_t>();
        auto ccBase = c.Get<int32_t>();

        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::M_MTE2>(4);    SetFlag<HardEvent::M_MTE2>(5);
        SetFlag<HardEvent::FIX_M>(2);     SetFlag<HardEvent::FIX_M>(3);
        SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::V_MTE2>(2);    SetFlag<HardEvent::V_MTE2>(3); SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);

        const Tile firstTile = unpackTile(list[0]);
        bool actPrefetched = false;
        if (firstTile.valid <= 16U) {
            downFetchActivationSlice(firstTile.row, firstTile.valid, 0, lhsBase, caBase);
            actPrefetched = true;
        }
        downFetchScales(firstTile.expert, 0, ubF);
        downLoadFrag(firstTile.expert, 0, 0, cbBase);

        uint32_t globalFrag = 0;
        bool hasPrev = false;
        uint32_t prevIdx = 0;

        for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile curr = unpackTile(list[tIdx]);
            const Tile nextTile = (tIdx + 1 < numTiles) ? unpackTile(list[tIdx + 1]) : Tile{};
            const uint32_t tSlot = tIdx & 1;
            const uint32_t prevSlot = prevIdx & 1;
            const uint32_t prevShSlot = prevIdx % 3;
            const Tile prev = hasPrev ? unpackTile(list[prevIdx]) : Tile{};
            const uint32_t chunksPerPanel = hasPrev ? ((prev.valid + height - 1) / height) : 0;
            const uint32_t totalChunks = chunksPerPanel * panels;

            if (curr.valid <= 16U) {
                if (!actPrefetched) {
                    downFetchActivationSlice(curr.row, curr.valid, tSlot, lhsBase, caBase);
                }
                if (tIdx + 1 < numTiles) {
                    if (nextTile.valid <= 16U) {
                        downFetchActivationSlice(nextTile.row, nextTile.valid, (tIdx + 1) & 1, lhsBase, caBase);
                        actPrefetched = true;
                    } else {
                        actPrefetched = false;
                    }
                    downFetchScales(nextTile.expert, (tIdx + 1) % 3, ubF);
                } else {
                    actPrefetched = false;
                }

                FixpipeParamsV220 fix{};
                fix.mSize = curr.valid; fix.nSize = W; fix.srcStride = 16; fix.dstStride = W;
                fix.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t chunkDone = 0;
                for (uint32_t frag = 0; frag < fragments; ++frag) {
                    const uint32_t bSlot = globalFrag & 1;
                    const uint32_t nextBSlot = (globalFrag + 1) & 1;
                    if (frag + 1 < fragments) {
                        downLoadFrag(curr.expert, frag + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        downLoadFrag(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t panel = frag % panels;
                    const uint32_t kStep = frag / panels;
                    const uint32_t group = kStep / 4;
                    const bool first = (kStep % 4) == 0;
                    const bool last = (kStep % 4) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2 + panel);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[panel * 16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[tSlot * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (frag == fragments - 1) SetFlag<HardEvent::M_MTE1>(4 + tSlot);

                    if (last) {
                        SetFlag<HardEvent::M_FIX>(2 + panel);
                        WaitFlag<HardEvent::M_FIX>(2 + panel);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((tSlot * panels + panel) * G + group) * downRelayRows * W],
                            ccBase[panel * 16 * W], fix);
                        SetFlag<HardEvent::FIX_M>(2 + panel);
                    }

                    // Up to 2 chunks per frag (32 >= max 22 chunks for 31-row prev).
                    for (uint32_t rep = 0; rep < 2U && hasPrev && chunkDone < totalChunks; ++rep) {
                        const uint32_t p = chunkDone / chunksPerPanel;
                        const uint32_t s = (chunkDone % chunksPerPanel) * height;
                        downRunChunk(prev, prevSlot, prevShSlot, p, s, chunkDone,
                                     chunkDone == 0, chunkDone + 1 == totalChunks,
                                     relBase, dotBase, ubF, tokensLocal, outBase);
                        ++chunkDone;
                        if (chunkDone == totalChunks) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                    }
                    ++globalFrag;
                }
                while (hasPrev && chunkDone < totalChunks) {
                    const uint32_t p = chunkDone / chunksPerPanel;
                    const uint32_t s = (chunkDone % chunksPerPanel) * height;
                    downRunChunk(prev, prevSlot, prevShSlot, p, s, chunkDone,
                                 chunkDone == 0, chunkDone + 1 == totalChunks,
                                 relBase, dotBase, ubF, tokensLocal, outBase);
                    ++chunkDone;
                    if (chunkDone == totalChunks) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                }
            } else {
                // Multi-tile L0B weight reuse (17..31 rows) with FULL 2x31 ping-pong overlap:
                // ZERO pre-drain of prev and ZERO post-drain of curr!
                const uint32_t m1 = curr.valid - 16U;
                downFetchActivationSlice(curr.row, 16U, 0, lhsBase, caBase);
                downFetchActivationSlice(curr.row + 16U, m1, 1, lhsBase, caBase);
                actPrefetched = false;
                if (tIdx + 1 < numTiles) {
                    downFetchScales(nextTile.expert, (tIdx + 1) % 3, ubF);
                }

                FixpipeParamsV220 fix0{};
                fix0.mSize = 16U; fix0.nSize = W; fix0.srcStride = 16; fix0.dstStride = W;
                fix0.quantPre = QuantMode_t::NoQuant;
                FixpipeParamsV220 fix1{};
                fix1.mSize = m1; fix1.nSize = W; fix1.srcStride = 16; fix1.dstStride = W;
                fix1.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t chunkDone = 0;
                for (uint32_t frag = 0; frag < fragments; ++frag) {
                    const uint32_t bSlot = globalFrag & 1;
                    const uint32_t nextBSlot = (globalFrag + 1) & 1;
                    const uint32_t panel = (frag < 8U) ? 0U : 1U;
                    const uint32_t kStep = frag & 7U;
                    if (frag + 1 < fragments) {
                        const uint32_t nPanel = ((frag + 1) < 8U) ? 0U : 1U;
                        const uint32_t nKStep = (frag + 1) & 7U;
                        downLoadFrag(curr.expert, nKStep * panels + nPanel, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        downLoadFrag(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t group = kStep >> 2;
                    const bool first = (kStep & 3U) == 0;
                    const bool last = (kStep & 3U) == 3U;

                    if (first) WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[0].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[0 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    if (last) SetFlag<HardEvent::M_FIX>(2);

                    if (first) WaitFlag<HardEvent::FIX_M>(3);
                    mad_s8s4((__cc__ int32_t*)ccBase[16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[1 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (frag == fragments - 1) {
                        SetFlag<HardEvent::M_MTE1>(4);
                        SetFlag<HardEvent::M_MTE1>(5);
                    }

                    if (last) {
                        WaitFlag<HardEvent::M_FIX>(2);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(((tSlot * panels + panel) * G + group) * downRelayRows) * W],
                            ccBase[0], fix0);
                        SetFlag<HardEvent::FIX_M>(2);
                        SetFlag<HardEvent::M_FIX>(3);
                        WaitFlag<HardEvent::M_FIX>(3);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(((tSlot * panels + panel) * G + group) * downRelayRows + 16U) * W],
                            ccBase[16 * W], fix1);
                        SetFlag<HardEvent::FIX_M>(3);
                    }

                    for (uint32_t rep = 0; rep < 2U && hasPrev && chunkDone < totalChunks; ++rep) {
                        const uint32_t p = chunkDone / chunksPerPanel;
                        const uint32_t s = (chunkDone % chunksPerPanel) * height;
                        downRunChunk(prev, prevSlot, prevShSlot, p, s, chunkDone,
                                     chunkDone == 0, chunkDone + 1 == totalChunks,
                                     relBase, dotBase, ubF, tokensLocal, outBase);
                        ++chunkDone;
                        if (chunkDone == totalChunks) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                    }
                    ++globalFrag;
                }
                while (hasPrev && chunkDone < totalChunks) {
                    const uint32_t p = chunkDone / chunksPerPanel;
                    const uint32_t s = (chunkDone % chunksPerPanel) * height;
                    downRunChunk(prev, prevSlot, prevShSlot, p, s, chunkDone,
                                 chunkDone == 0, chunkDone + 1 == totalChunks,
                                 relBase, dotBase, ubF, tokensLocal, outBase);
                    ++chunkDone;
                    if (chunkDone == totalChunks) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(tSlot);
            hasPrev = true;
            prevIdx = tIdx;
        }
        // Drain final tile.
        if (hasPrev) {
            const Tile lastTile = unpackTile(list[prevIdx]);
            const uint32_t lastSlot = prevIdx & 1;
            const uint32_t lastShSlot = prevIdx % 3;
            const uint32_t chunksPerPanel = (lastTile.valid + height - 1) / height;
            const uint32_t totalChunks = chunksPerPanel * panels;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
                const uint32_t p = cIdx / chunksPerPanel;
                const uint32_t s = (cIdx % chunksPerPanel) * height;
                downRunChunk(lastTile, lastSlot, lastShSlot, p, s, cIdx,
                             cIdx == 0, cIdx + 1 == totalChunks,
                             relBase, dotBase, ubF, tokensLocal, outBase);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::M_MTE2>(4);    WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);     WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::V_MTE2>(2);    WaitFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void run(GM_ADDR xp,GM_ADDR wp,GM_ADDR scale,GM_ADDR list,GM_ADDR t,GM_ADDR out,GM_ADDR outScale=nullptr,uint32_t maxRows=512){
        x.SetGlobalBuffer((__gm__ int8_t*)xp);w.SetGlobalBuffer((__gm__ uint8_t*)wp);scales.SetGlobalBuffer((__gm__ ScaleStorage*)scale);
        countGM.SetGlobalBuffer((__gm__ int32_t*)list);tokenGM.SetGlobalBuffer((__gm__ float*)t);if constexpr (FusedActivation) {
            outputCodes.SetGlobalBuffer((__gm__ int8_t*)out);
            outputScales.SetGlobalBuffer((__gm__ float*)outScale);
        } else {
            y.SetGlobalBuffer((__gm__ half*)out);
        }
        const uint32_t cores=GetBlockNum(),block=GetBlockIdx();
        if constexpr (FusedActivation && compact && K == 2048 && N == W && W == 1024) {
            if (cores == 1) {
                runPipelinedUp(maxRows);
                return;
            }
        }
        if constexpr (!FusedActivation && compact && K == 512 && N == 2 * W && W == 1024) {
            if (cores == 1) {
                runPipelinedDown(maxRows);
                return;
            }
        }
        TPipe pipe;
        pipe.InitBuffer(work,(26*W+768)*4);
        pipe.InitBuffer(lhs,K*16);
        pipe.InitBuffer(relay,(N/W)*G*relayRows*W*4);
        if constexpr (relayRows == 16) {
            pipe.InitBuffer(rhs,sliceK*W/2);
        }
        pipe.InitBuffer(a,K*16);pipe.InitBuffer(b,sliceK*W/2);pipe.InitBuffer(c,2*16*W*4);
        if constexpr (FusedActivation) {
            // Rounded FP16 row + inv scratch + up to 16 rows of INT8 codes and FP32 scales.
            pipe.InitBuffer(activationWork, 2 * activationWidth * sizeof(half) + tensorRows * (activationWidth + sizeof(float)));
        }
        acc=work.Get<float>();dots=acc[16*W].template ReinterpretCast<int32_t>();packedScale=acc[24*W];
        tokens=acc[26*W];counts=acc[26*W+512].template ReinterpretCast<int32_t>();
        DataCopy(counts,countGM,256);DataCopy(tokens,tokenGM,512);PipeBarrier<PIPE_ALL>();
        Tile pending{};
        uint32_t pendingRelayRow = 0;
        uint32_t base=0,taskBase=0;
        auto countsU64 = counts.template ReinterpretCast<uint64_t>();
        for(uint32_t pair=0;pair<128;++pair){
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for(uint32_t sub=0;sub<2;++sub){
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                const uint32_t tiles = (total + 15) >> 4;
                const uint32_t first = (block + cores - taskBase % cores) % cores;
                for(uint32_t i=first;i<tiles;i+=cores){
                    const uint32_t row=base+i*16, valid=total-i*16<16?total-i*16:16;
                    if constexpr (K == 2048 && N == W && compact) {
                        upperTile({expert, row, valid}, pending, pendingRelayRow);
                        continue;
                    }
                    if constexpr (K == 512 && N == 2 * W) {
                        lowerTile({expert, row, valid}, pending, pendingRelayRow);
                        continue;
                    }
                    activation(row,valid);
                    if constexpr (N == 2 * W) downProduct(expert, valid);
                    for(uint32_t col=0;col<N;col+=W){
                        if constexpr (N == W) product(expert,col,valid);
                        post(expert,row,valid,col);
                    }
                }
                base+=total;taskBase+=tiles;
            }
        }
        if constexpr (K == 2048 && N == W && compact) {
            if (pending.valid) post(pending.expert, pending.row, pending.valid, 0, pendingRelayRow);
        }
        if constexpr (K == 512 && N == 2 * W) {
            if (pending.valid) finishDown(pending, pendingRelayRow);
        }
    }
};
}
