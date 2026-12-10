#pragma once
#include "kernel_operator.h"
using namespace AscendC;
// The stock ReduceSum(256) reduces each vector register first, then reduces the
// 4 or 8 partials. Keep both trees so the rounded scores match the original.
__simd_vf__ inline void contextDotTile(__ubuf__ float *out,__ubuf__ float *q,__ubuf__ float *k,__ubuf__ float *partial,uint32_t first,uint16_t span) {
    constexpr uint32_t lanes=GetVecLen()/sizeof(float);
    constexpr uint16_t parts=256/lanes;
    Reg::MaskReg all=Reg::CreateMask<float>();
    for (uint16_t a=0;a<8;++a)for (uint16_t j=0;j<span;++j) {
        __ubuf__ float *w=partial+(a*16+j)*16;
        Reg::UnalignReg u;
        for(uint16_t l=0;l<parts;++l) {
            Reg::RegTensor<float> x,y,z,sum;
            Reg::LoadAlign(x,q+a*256+l*lanes);Reg::LoadAlign(y,k+j*256+l*lanes);
            Reg::Mul(z,x,y,all);Reg::ReduceSum(sum,z,all);
            Reg::DataCopyUnAlign(w,sum,u,1);
        }
        Reg::DataCopyUnAlignPost(w,u,0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE,Reg::MemType::VEC_LOAD>();
    uint32_t count=parts;
    Reg::MaskReg active=Reg::UpdateMask<float>(count);
    for(uint16_t a=0;a<8;++a) {
        __ubuf__ float *dest=out+a*2048+first;
        Reg::UnalignReg store;
        for(uint16_t j=0;j<span;++j) {
            Reg::RegTensor<float> partials,sum;
            Reg::LoadAlign(partials,partial+(a*16+j)*16);
            Reg::ReduceSum(sum,partials,active);
            Reg::DataCopyUnAlign(dest,sum,store,1);
        }
        Reg::DataCopyUnAlignPost(dest,store,0);
    }
}
// Evaluate each output dimension in increasing token order. Four rows share
// one V register per token while their accumulators remain distinct.
__simd_vf__ inline void contextValueTile(__ubuf__ float *acc,__ubuf__ float *v,__ubuf__ float *weights,uint32_t first,uint16_t span) {
    constexpr uint32_t lanes=GetVecLen()/sizeof(float);Reg::MaskReg mask=Reg::CreateMask<float>();
    for(uint16_t l=0;l<256/lanes;++l) {
        Reg::RegTensor<float> a0,a1,a2,a3,x,w0,w1,w2,w3;
        Reg::LoadAlign(a0,acc+l*lanes);Reg::LoadAlign(a1,acc+256+l*lanes);
        Reg::LoadAlign(a2,acc+512+l*lanes);Reg::LoadAlign(a3,acc+768+l*lanes);
        for(uint16_t i=0;i<span;++i) {
            Reg::LoadAlign(x,v+i*256+l*lanes);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w0,weights+first+i);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w1,weights+2048+first+i);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w2,weights+4096+first+i);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w3,weights+6144+first+i);
            Reg::MulAddDst(a0,x,w0,mask);Reg::MulAddDst(a1,x,w1,mask);
            Reg::MulAddDst(a2,x,w2,mask);Reg::MulAddDst(a3,x,w3,mask);
        }
        Reg::StoreAlign(acc+l*lanes,a0,mask);Reg::StoreAlign(acc+256+l*lanes,a1,mask);
        Reg::StoreAlign(acc+512+l*lanes,a2,mask);Reg::StoreAlign(acc+768+l*lanes,a3,mask);
    }
}

__simd_vf__ inline void contextDivide(__ubuf__ float *row,float den,uint16_t n) {
    constexpr unsigned lanes=GetVecLen()/sizeof(float);
    static constexpr Reg::DivSpecificMode mode={Reg::MaskMergeMode::ZEROING,false,DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    Reg::RegTensor<float> x,y,res;auto all=Reg::CreateMask<float>();
    Reg::Duplicate(y,den,all);
    uint32_t rem=n;
    for(uint16_t i=0;i<(n+lanes-1)/lanes;++i) {
        auto mask=Reg::UpdateMask<float>(rem);Reg::LoadAlign(x,row+i*lanes);
        Reg::Div<float,&mode>(res,x,y,mask);Reg::StoreAlign(row+i*lanes,res,mask);
    }
}

// The NC1HWC0 source is [dimension_group,token,16]. For one 64-lane register
// only the four 16-lane offsets vary. Reuse the same index vector for every row.
__simd_vf__ inline void contextRows(__ubuf__ float *out,__ubuf__ float *in,__ubuf__ uint32_t *offset) {
    auto all=Reg::CreateMask<float>();Reg::RegTensor<uint32_t> idx;Reg::LoadAlign(idx,offset);
    for(uint16_t row=0;row<16;++row)for(uint16_t quarter=0;quarter<4;++quarter) {
        Reg::RegTensor<float> x;Reg::Gather(x,in+(quarter*64+row)*16,idx,all);
        Reg::StoreAlign(out+row*256+quarter*64,x,all);
    }
}

// One lane per independent query. The additions visit every key in exactly
// the same order as each scalar denominator; there is no horizontal reduction.
__simd_vf__ inline void contextSums(__ubuf__ float *w,__ubuf__ uint32_t *offset,__ubuf__ float *output,uint16_t n) {
    uint32_t eight=8;auto mask=Reg::UpdateMask<float>(eight);
    Reg::RegTensor<uint32_t> idx;Reg::RegTensor<float> sum,x;
    Reg::LoadAlign(idx,offset);Reg::Duplicate(sum,0.0f,mask);
    for(uint16_t i=0;i<n;++i) {
        Reg::Gather(x,w+i,idx,mask);Reg::Add(sum,sum,x,mask);
    }
    Reg::StoreAlign(output,sum,mask);
}
// Compare the approximate VDIV quotient to its two exact IEEE halfway boundaries.
// The residual is near zero. Subtracting the two 48-bit products modulo 2^32
// gives the exact signed residual for a trial within one ulp on normal inputs.
__simd_vf__ inline void contextExactDiv(__ubuf__ uint32_t *src,__ubuf__ uint32_t *dst,
        __ubuf__ uint32_t *exception,uint32_t denominator,uint16_t length) {
    constexpr unsigned lanes=GetVecLen()/sizeof(float);
    auto all=Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> one,zero,fraction,hidden,dm,db,offset,flag;
    Reg::Duplicate(one,1U,all);Reg::Duplicate(zero,0U,all);Reg::Duplicate(flag,0U,all);
    Reg::Duplicate(fraction,0x7fffffU,all);Reg::Duplicate(hidden,0x800000U,all);
    Reg::Duplicate(dm,(denominator&0x7fffffU)|0x800000U,all);Reg::Duplicate(db,denominator,all);
    const uint32_t dexp=denominator>>23;Reg::Duplicate(offset,150U-dexp,all);
    uint32_t cutoff=(dexp-125U)<<23,remaining=length;
    for(uint16_t j=0;j<(length+lanes-1)/lanes;++j) {
        Reg::RegTensor<uint32_t> bits,qbits,eq,ex,shift,mn,mq,mul,scaled,rem,mag,twice,cmpbase,next,inc,parity,delta,x;
        Reg::MaskReg small,positive,neg,power,gt,tie,empty,guard;
        auto active=Reg::UpdateMask<uint32_t>(remaining);
        Reg::LoadAlign(bits,src+j*lanes);
        Reg::Div((Reg::RegTensor<float>&)qbits,(Reg::RegTensor<float>&)bits,(Reg::RegTensor<float>&)db,active);
        Reg::CompareScalar<uint32_t,CMPMODE::LT>(small,bits,cutoff,active);
        Reg::CompareScalar<uint32_t,CMPMODE::GT>(positive,bits,0U,small);
        Reg::Select(x,one,zero,positive);Reg::Or(flag,flag,x,all);
        Reg::And(mn,bits,fraction,active);Reg::Or(mn,mn,hidden,active);
        Reg::And(mq,qbits,fraction,active);Reg::Or(mq,mq,hidden,active);
        Reg::ShiftRights(ex,bits,(int16_t)23,active);Reg::ShiftRights(eq,qbits,(int16_t)23,active);
        Reg::Sub(shift,ex,eq,active);Reg::Add(shift,shift,offset,active);
        Reg::ShiftLeft(scaled,mn,(Reg::RegTensor<int32_t>&)shift,active);
        Reg::Mul(mul,mq,dm,active);Reg::Sub(rem,scaled,mul,active);
        Reg::CompareScalar<uint32_t,CMPMODE::GT>(neg,rem,0x7fffffffU,active);
        Reg::Sub(x,zero,rem,active);Reg::Select(mag,x,rem,neg);
        Reg::Compare<uint32_t,CMPMODE::EQ>(power,mq,hidden,neg);
        Reg::Add(twice,mag,mag,active);Reg::Select(cmpbase,twice,mag,power);
        Reg::Compare<uint32_t,CMPMODE::GT>(guard,cmpbase,dm,active);
        Reg::CompareScalar<uint32_t,CMPMODE::GT>(positive,bits,0U,guard);
        Reg::Select(x,one,zero,positive);Reg::Or(flag,flag,x,all);
        Reg::Add(twice,cmpbase,cmpbase,active);Reg::Compare<uint32_t,CMPMODE::GT>(gt,twice,dm,active);
        Reg::Compare<uint32_t,CMPMODE::EQ>(tie,twice,dm,active);
        Reg::Select(inc,one,zero,gt);Reg::And(parity,qbits,one,active);Reg::Select(inc,parity,inc,tie);
        Reg::Sub(delta,zero,inc,active);Reg::Select(delta,delta,inc,neg);Reg::Add(next,qbits,delta,active);
        Reg::CompareScalar<uint32_t,CMPMODE::EQ>(empty,bits,0U,active);
        Reg::Select(next,zero,next,empty);Reg::StoreAlign(dst+j*lanes,next,active);
    }
    Reg::RegTensor<uint32_t> mx;Reg::ReduceMax(mx,flag,all);uint32_t first=1;
    auto oneLane=Reg::UpdateMask<uint32_t>(first);Reg::StoreAlign(exception,mx,oneLane);
}
