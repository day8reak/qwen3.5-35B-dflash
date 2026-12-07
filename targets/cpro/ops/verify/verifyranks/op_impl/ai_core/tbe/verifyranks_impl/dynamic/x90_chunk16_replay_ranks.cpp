#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint16_t T=16, D=128, HK=16, HV=32, panel=T*D;
using Fp=__ubuf__ float*;
template<typename TVal> __aicore__ inline GlobalTensor<TVal> tensor(GM_ADDR addr) {
    GlobalTensor<TVal> t; t.SetGlobalBuffer(reinterpret_cast<__gm__ TVal*>(addr)); return t;
}
__aicore__ inline Fp ptr(LocalTensor<float> x) { return (Fp)x.GetPhyAddr(); }

union GdrFloatBits { float f; uint32_t i; };
__aicore__ inline float GdrCorrectQuotient(float input, float den, float guess) {
    GdrFloatBits x, b, y;
    x.f=input; b.f=den; y.f=guess;
    uint32_t absolute=x.i & 0x7fffffffu;
    if (absolute==0) return input;
    uint32_t mantX=(absolute&0x7fffffu)|0x800000u;
    uint32_t mantB=(b.i&0x7fffffu)|0x800000u;
    const uint32_t smaller=static_cast<uint32_t>(mantX<mantB);
    int expOut=static_cast<int>(absolute>>23)-static_cast<int>(b.i>>23)+127-static_cast<int>(smaller);
    if(expOut<1 || expOut>254) return guess;
    uint32_t absY=y.i&0x7fffffffu;
    uint64_t cand=(absY&0x7fffffu)|0x800000u;
    int expGuess=static_cast<int>(absY>>23);
    if(expGuess>expOut) cand<<=1;
    else if(expGuess<expOut) cand>>=1;
    uint64_t target=static_cast<uint64_t>(mantX)<<(23u+smaller);
    const uint64_t product=cand*static_cast<uint64_t>(mantB);
    if(product>target) {
        const uint64_t twice=(product-target)*2u;
        if(twice>mantB || (twice==mantB && (cand&1u))) --cand;
    } else {
        const uint64_t twice=(target-product)*2u;
        if(twice>mantB || (twice==mantB && (cand&1u))) ++cand;
    }
    y.i=(x.i&0x80000000u) | (static_cast<uint32_t>(expOut-1)*0x800000u+static_cast<uint32_t>(cand));
    return y.f;
}
__aicore__ inline float GdrCorrectSqrt(float input) {
    GdrFloatBits x,y;x.f=input;y.f=__builtin_cce_sqrtf(input);
    uint32_t ex=x.i>>23, ey=y.i>>23;
    uint64_t mx=(x.i&0x7fffffu)|0x800000u,my=(y.i&0x7fffffu)|0x800000u;
    const int shift=static_cast<int>(ex)+152-2*static_cast<int>(ey);
    if(shift<0 || shift>34) return y.f;
    const uint64_t scaled=mx<<shift;
    const uint64_t above=2*my+1;
    const uint64_t below=2*my-1;
    if(scaled>above*above || (scaled==above*above && (my&1u))) ++y.i;
    else if(my==0x800000u) {
        const uint64_t midpoint=4*my-1;
        if(4*scaled<midpoint*midpoint) --y.i;
    } else if(scaled<below*below || (scaled==below*below && (my&1u))) --y.i;
    return y.f;
}
__aicore__ inline float GdrBinaryScale(float x,int n) {
    GdrFloatBits u;u.f=x;
    int ex=static_cast<int>(u.i>>23)+n;
    if(ex>254){u.i=0x7f800000;return u.f;}
    if(ex>0){u.i=(static_cast<uint32_t>(ex)<<23)|(u.i&0x7fffffu);return u.f;}
    uint32_t shift=static_cast<uint32_t>(1-ex);
    if(shift>=25)return 0.0f;
    uint32_t mant=(u.i&0x7fffffu)|0x800000u;
    uint32_t cut=(1u<<shift)-1u,rest=mant&cut,rounded=mant>>shift,mid=1u<<(shift-1);
    if(rest>mid||(rest==mid&&(rounded&1u))) ++rounded;
    u.i=rounded;return u.f;
}
// Coefficients and operation order from NumPy's AVX2 float32 exp, NumPy BSD license.
// Bits around FP16 downstream ties depend on this particular reference implementation.
// Finite binary32 FMA, using the exact 48-bit significand product and a single rounding.
// Range reduction and polynomial evaluation here have normal intermediates.
__aicore__ inline int GdrTopBit(uint64_t value) {
    int bit=0;
    if(value>>32){value>>=32;bit+=32;} if(value>>16){value>>=16;bit+=16;}
    if(value>>8){value>>=8;bit+=8;} if(value>>4){value>>=4;bit+=4;}
    if(value>>2){value>>=2;bit+=2;} return bit+static_cast<int>(value>>1);
}
__aicore__ inline uint64_t GdrAlignSignificand(uint64_t value,int offset) {
    if(offset>=0) return value<<offset;
    int shift=-offset;
    if(shift>=64) return static_cast<uint64_t>(value!=0);
    uint64_t rest=value&((uint64_t(1)<<shift)-1);
    return (value>>shift)|static_cast<uint64_t>(rest!=0);
}
__aicore__ inline uint64_t GdrRoundRight(uint64_t value,int shift) {
    if(shift<=0) return value<<(-shift);
    if(shift>=64) return 0;
    uint64_t mid=uint64_t(1)<<(shift-1),rest=value&((mid<<1)-1),main=value>>shift;
    return main+static_cast<uint64_t>(rest>mid||(rest==mid&&(main&1)));
}
__aicore__ inline float GdrFma(float a,float b,float c) {
    GdrFloatBits aa,bb,cc,res;aa.f=a;bb.f=b;cc.f=c;
    uint32_t ab=aa.i&0x7fffffffu,bc=bb.i&0x7fffffffu,cd=cc.i&0x7fffffffu;
    if(ab==0 || bc==0)return c;
    uint64_t ma=(ab&0x7fffffu) | ((ab>>23)?0x800000u:0u);
    uint64_t mb=(bc&0x7fffffu) | ((bc>>23)?0x800000u:0u);
    uint64_t mc=(cd&0x7fffffu) | ((cd>>23)?0x800000u:0u);
    int ea=static_cast<int>(ab>>23),eb=static_cast<int>(bc>>23),ec=static_cast<int>(cd>>23);
    int ep=(ea?ea:1)+(eb?eb:1)-300,ez=(ec?ec:1)-150;
    uint64_t mp=ma*mb;int tp=ep+GdrTopBit(mp),tc=mc?ez+GdrTopBit(mc):-512;
    int unit=(tp>tc?tp:tc)-60;
    uint64_t pp=GdrAlignSignificand(mp,ep-unit);
    uint64_t zz=mc?GdrAlignSignificand(mc,ez-unit):0;
    bool np=((aa.i^bb.i)>>31)!=0,nz=(cc.i>>31)!=0;
    uint64_t mag;bool sign;
    if(np==nz){mag=pp+zz;sign=np;}
    else if(pp>=zz){mag=pp-zz;sign=np;}else{mag=zz-pp;sign=nz;}
    if(!mag)return 0.0f;
    int top=GdrTopBit(mag),destExp=top+unit+127;
    uint64_t m=GdrRoundRight(mag,destExp>0?top-23:-149-unit);
    uint32_t bits=destExp<=0?static_cast<uint32_t>(m):static_cast<uint32_t>((destExp-1)*0x800000u)+static_cast<uint32_t>(m);
    res.i=(static_cast<uint32_t>(sign)<<31)|bits;return res.f;
}

__aicore__ inline float GdrReferenceDecay(LocalTensor<float> x,LocalTensor<float> scratch,uint32_t head) {
    constexpr uint32_t H=32;
    LocalTensor<float> quad=scratch[12*128],numerator=scratch[13*128],denominator=scratch[14*128],approx=scratch[15*128];
    float input=x.GetValue(head);
    if(input<=-103.97208404541015625f) return 0.0f;
    if(input>=88.72283935546875f){GdrFloatBits inf;inf.i=0x7f800000;return inf.f;}
    Muls(quad,x,1.4426950408889634074f,H);PipeBarrier<PIPE_V>();
    Adds(quad,quad,12582912.0f,H);PipeBarrier<PIPE_V>();
    Adds(quad,quad,-12582912.0f,H);PipeBarrier<PIPE_ALL>();
    float power=quad.GetValue(head);
    float r=GdrFma(power,-6.93145752e-1f,input);
    r=GdrFma(power,-1.42860677e-6f,r);
    float num=GdrFma(5.082762527590693718096e-04f,r,6.757896990527504603057e-03f);
    num=GdrFma(num,r,5.114512081637298353406e-02f);
    num=GdrFma(num,r,2.473615434895520810817e-01f);
    num=GdrFma(num,r,7.257664613233124478488e-01f);
    num=GdrFma(num,r,9.999999999980870924916e-01f);
    float den=GdrFma(2.159509375685829852307e-02f,r,-2.742335390411667452936e-01f);
    den=GdrFma(den,r,1.0f);
    Duplicate(numerator,num,H);Duplicate(denominator,den,H);PipeBarrier<PIPE_V>();
    Div(approx,numerator,denominator,H);PipeBarrier<PIPE_ALL>();
    float ratio=GdrCorrectQuotient(num,den,approx.GetValue(0));
    return GdrBinaryScale(ratio,static_cast<int>(power));
}

// All nonzero binary16 numerators have at least 13 trailing zero bits in their
// normalized FP32 significand. In units of the estimated quotient's ulp,
// the numerator term is divisible by 2^32. The signed low word of Mguess*Mden
// is therefore the exact residual for the neighbouring IEEE division estimate.
// On this X90, MulAddDst rounds the product before the addition. Sum the
// multiplication and addition residuals, rounding their sum to odd before
// adding it to the leading word. All polynomial intermediates are bounded.
using GateVector=Reg::RegTensor<float>;
using GateBits=Reg::RegTensor<int32_t>;

__simd_callee__ inline void splitGateWord(GateVector& x,GateVector& hi,GateVector& lo,Reg::MaskReg& m) {
    GateVector scaled,tmp;
    Reg::Muls(scaled,x,4097.f,m);
    Reg::Sub(tmp,scaled,x,m);
    Reg::Sub(hi,scaled,tmp,m);
    Reg::Sub(lo,x,hi,m);
}

__simd_callee__ inline void sumGateWords(GateVector& a,GateVector& b,GateVector& sum,GateVector& err,Reg::MaskReg& m) {
    GateVector rest,hi,lo;
    Reg::Add(sum,a,b,m);
    Reg::Sub(rest,sum,a,m);
    Reg::Sub(hi,sum,rest,m);
    Reg::Sub(hi,a,hi,m);
    Reg::Sub(lo,b,rest,m);
    Reg::Add(err,hi,lo,m);
}

__simd_callee__ inline void gateFma(GateVector& dst,GateVector& a,GateVector& b,Reg::MaskReg& m) {
    GateVector ah,al,bh,bl,product,residual,term;
    splitGateWord(a,ah,al,m);
    splitGateWord(b,bh,bl,m);
    Reg::Mul(product,a,b,m);
    Reg::Mul(residual,ah,bh,m);
    Reg::Sub(residual,residual,product,m);
    Reg::Mul(term,ah,bl,m);Reg::Add(residual,residual,term,m);
    Reg::Mul(term,al,bh,m);Reg::Add(residual,residual,term,m);
    Reg::Mul(term,al,bl,m);Reg::Add(residual,residual,term,m);
    GateVector sum,addError,error,tail;
    sumGateWords(product,dst,sum,addError,m);
    sumGateWords(addError,residual,error,tail,m);
    GateBits zeros,one,lsb,direction,step,more,less,odd;
    Reg::MaskReg noTail,decreasingMagnitude;
    Reg::Duplicate(zeros,0,m);Reg::Duplicate(one,1,m);
    Reg::And(lsb,(GateBits&)error,one,m);
    Reg::Sub(step,one,lsb,m);
    Reg::Compare<float,CMPMODE::EQ>(noTail,tail,(GateVector&)zeros,m);
    Reg::Select(step,zeros,step,noTail);
    Reg::Xor(direction,(GateBits&)error,(GateBits&)tail,m);
    Reg::Compare<int32_t,CMPMODE::LT>(decreasingMagnitude,direction,zeros,m);
    Reg::Sub(less,(GateBits&)error,step,m);
    Reg::Add(more,(GateBits&)error,step,m);
    Reg::Select(odd,less,more,decreasingMagnitude);
    Reg::Add(dst,sum,(GateVector&)odd,m);
}

// Evaluate the scalar reference polynomial in 16 independent time lanes.
// Use the same separate rounding for range reduction and a single FMA per Horner step.
__simd_callee__ inline void gateHorner(Reg::RegTensor<float>& term,Reg::RegTensor<float>& x,
                                       float add,Reg::MaskReg& mask) {
    Reg::RegTensor<float> acc;
    Reg::Duplicate(acc,add,mask);
    gateFma(acc,term,x,mask);
    term=acc;
}

__simd_vf__ inline void gatePolynomial(__ubuf__ float* input,__ubuf__ float* scratch) {
    uint32_t width=16;
    auto mask=Reg::UpdateMask<float>(width);
    Reg::RegTensor<float> x,power,reduced,coefficient,num,den;
    Reg::LoadAlign(x,input);
    Reg::Muls(power,x,1.4426950408889634074f,mask);
    Reg::Adds(power,power,12582912.f,mask);
    Reg::Adds(power,power,-12582912.f,mask);
    Reg::StoreAlign(scratch,power,mask);
    reduced=x;
    Reg::Duplicate(coefficient,-6.93145752e-1f,mask);
    gateFma(reduced,power,coefficient,mask);
    Reg::Duplicate(coefficient,-1.42860677e-6f,mask);
    gateFma(reduced,power,coefficient,mask);
    Reg::Duplicate(num,5.082762527590693718096e-04f,mask);
    gateHorner(num,reduced,6.757896990527504603057e-03f,mask);
    gateHorner(num,reduced,5.114512081637298353406e-02f,mask);
    gateHorner(num,reduced,2.473615434895520810817e-01f,mask);
    gateHorner(num,reduced,7.257664613233124478488e-01f,mask);
    gateHorner(num,reduced,9.999999999980870924916e-01f,mask);
    Reg::Duplicate(den,2.159509375685829852307e-02f,mask);
    gateHorner(den,reduced,-2.742335390411667452936e-01f,mask);
    gateHorner(den,reduced,1.f,mask);
    Reg::StoreAlign(scratch+64,num,mask);
    Reg::StoreAlign(scratch+128,den,mask);
}

__simd_vf__ inline void GdrPanelSum(__ubuf__ float* squares,__ubuf__ float* partials,__ubuf__ float* result,__ubuf__ uint32_t* offsets,uint16_t rows){
    uint32_t n8=8;auto eight=Reg::UpdateMask<float>(n8);
    for(uint16_t row=0;row<rows;++row){
        Reg::RegTensor<float> acc,x;
        Reg::LoadAlign(acc,squares+row*128);
        for(uint16_t i=1;i<16;++i) {
            Reg::LoadAlign(x,squares+row*128+8*i);Reg::Add(acc,acc,x,eight);
        }
        Reg::StoreAlign(partials+row*8,acc,eight);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE,Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<uint32_t> index;Reg::LoadAlign(index,offsets);
    uint32_t nrows=rows;auto live=Reg::UpdateMask<float>(nrows);
    Reg::RegTensor<float> a,b,c,d,e,f,g,h;
    Reg::Gather(a,partials,index,live);Reg::Gather(b,partials+1,index,live);
    Reg::Gather(c,partials+2,index,live);Reg::Gather(d,partials+3,index,live);
    Reg::Gather(e,partials+4,index,live);Reg::Gather(f,partials+5,index,live);
    Reg::Gather(g,partials+6,index,live);Reg::Gather(h,partials+7,index,live);
    Reg::Add(a,a,b,live);Reg::Add(c,c,d,live);Reg::Add(e,e,f,live);Reg::Add(g,g,h,live);
    Reg::Add(a,a,c,live);Reg::Add(e,e,g,live);Reg::Add(a,a,e,live);
    Reg::Adds(a,a,1.e-6f,live);Reg::StoreAlign(result,a,live);
}
template<bool isQuery>
__simd_vf__ inline void GdrPanelDivide(__ubuf__ int32_t* buf,__ubuf__ float* roots,uint16_t rows) {
    auto all=Reg::CreateMask<int32_t>();
    Reg::MaskReg boundary,upper,lower,iszero;
    Reg::RegTensor<int32_t> bits,mant,fraction,hidden,ones,zeroes,absMask,absolute,odd,lim,denReg;
    Reg::RegTensor<int32_t> err,twice,quad,lowerTest,neg,stepUp,stepDown,corrected;
    Reg::Duplicate(fraction,0x7fffff,all);Reg::Duplicate(hidden,0x800000,all);
    Reg::Duplicate(ones,1,all);Reg::Duplicate(zeroes,0,all);Reg::Duplicate(absMask,0x7fffffff,all);
    for(uint16_t row=0;row<rows;++row){
        Reg::RegTensor<float> root,x,val;
        Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(root,roots+row);
        Reg::And(denReg,(Reg::RegTensor<int32_t>&)root,fraction,all);Reg::Or(denReg,denReg,hidden,all);
        for(uint16_t block=0;block<2;++block){
            Reg::LoadAlign(x,(__ubuf__ float*)buf+row*128+block*64);
            Reg::Div((Reg::RegTensor<float>&)bits,x,root,all);
            Reg::And(absolute,bits,absMask,all);
            Reg::Compare<int32_t,CMPMODE::EQ>(iszero,absolute,zeroes,all);
            Reg::And(mant,bits,fraction,all);Reg::Or(mant,mant,hidden,all);
            Reg::And(odd,bits,ones,all);Reg::Sub(lim,denReg,odd,all);
            Reg::Mul(err,mant,denReg,all);
            Reg::Add(twice,err,err,all);Reg::Add(quad,twice,twice,all);
            Reg::Compare<int32_t,CMPMODE::EQ>(boundary,mant,hidden,all);
            Reg::Select(lowerTest,quad,twice,boundary);
            Reg::Sub(neg,zeroes,twice,all);
            Reg::Compare<int32_t,CMPMODE::GT>(upper,neg,lim,all);
            Reg::Compare<int32_t,CMPMODE::GT>(lower,lowerTest,lim,all);
            Reg::Select(stepUp,ones,zeroes,upper);Reg::Select(stepDown,ones,zeroes,lower);
            Reg::Add(corrected,bits,stepUp,all);Reg::Sub(corrected,corrected,stepDown,all);
            Reg::Select(corrected,bits,corrected,iszero);
            if constexpr(isQuery)Reg::Muls((Reg::RegTensor<float>&)corrected,(Reg::RegTensor<float>&)corrected,0.08838834613561630249f,all);
            Reg::DataCopy(buf+row*128+block*64,corrected,all);
        }
    }
}
// Replay needs only K times the incoming state. Project just the accepted rows.
template<uint16_t Width>
__simd_vf__ inline void projectSuffix(Fp k,Fp pivot,Fp v,Fp beta,Fp gates,Fp u,
                                      __ubuf__ uint32_t* changed,uint16_t first,uint16_t end) {
    auto mask=Reg::CreateMask<float>();
    auto integers=Reg::CreateMask<uint32_t>();
    static constexpr Reg::CastTrait toHalf={Reg::RegLayout::ZERO,Reg::SatMode::NO_SAT,
        Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toFloat={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    for(uint16_t part=0;part<2;++part) {
        Reg::RegTensor<float> sum[Width];
        #pragma unroll
        for(uint16_t i=0;i<Width;++i) {
            Reg::Duplicate(sum[i],0.f,mask);
        }
        for(uint16_t channel=0;channel<D;++channel) {
            Reg::RegTensor<float> word;
            Reg::LoadAlign(word,pivot+channel*D+part*64);
            #pragma unroll
            for(uint16_t i=0;i<Width;++i) {
                uint16_t row=first+i<end?first+i:end-1;
                Reg::RegTensor<float> key,g,term;
                Reg::RegTensor<half> rounded;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(key,k+row*D+channel);
                Reg::LoadAlign(g,gates+row*64);
                Reg::Mul(word,word,g,mask);
                Reg::Mul(term,key,word,mask);Reg::Add(sum[i],sum[i],term,mask);
                Reg::LoadAlign(term,u+row*D+part*64);Reg::Muls(term,term,1.f/1024.f,mask);
                Reg::Mul(term,term,key,mask);Reg::Add(word,word,term,mask);
                Reg::Cast<half,float,toHalf>(rounded,word,mask);
                Reg::Cast<float,half,toFloat>(word,rounded,mask);
            }
        }
        #pragma unroll
        for(uint16_t i=0;i<Width;++i) {
            uint16_t row=first+i;
            if(row<end) {
                Reg::RegTensor<float> val,b;
                Reg::RegTensor<uint32_t> previous,zero,one,flag,any;
                Reg::MaskReg equal;
                Reg::LoadAlign(val,v+row*D+part*64);Reg::Muls(val,val,1.f/1024.f,mask);
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(b,beta+row);
                Reg::Sub(val,val,sum[i],mask);Reg::Mul(val,val,b,mask);Reg::Muls(val,val,1024.f,mask);
                Reg::LoadAlign(previous,(__ubuf__ uint32_t*)u+row*D+part*64);
                Reg::Compare<uint32_t,CMPMODE::EQ>(equal,(Reg::RegTensor<uint32_t>&)val,previous,integers);
                Reg::Duplicate(zero,0U,integers);Reg::Duplicate(one,1U,integers);
                Reg::Select(flag,zero,one,equal);Reg::ReduceMax(any,flag,integers);
                Reg::StoreAlign<uint32_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(changed+part*T+row,any,integers);
                Reg::StoreAlign(u+row*D+part*64,val,mask);
            }
        }
    }
}

// Advance the on-chip boundary only for a whole group of certified ranks.
__simd_vf__ inline void advanceBoundary(Fp pivot,Fp k,Fp u,Fp step,uint16_t first,uint16_t end) {
    auto mask=Reg::CreateMask<float>();
    static constexpr Reg::CastTrait toHalf={Reg::RegLayout::ZERO,Reg::SatMode::NO_SAT,
        Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toFloat={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    for(uint16_t channel=0;channel<D;++channel) {
        for(uint16_t part=0;part<2;++part) {
            Reg::RegTensor<float> word,g,key,term;
            Reg::RegTensor<half> rounded;
            Reg::LoadAlign(word,pivot+channel*D+part*64);
            for(uint16_t row=first;row<end;++row) {
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(g,step+row);
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(key,k+row*D+channel);
                Reg::LoadAlign(term,u+row*D+part*64);Reg::Muls(term,term,1.f/1024.f,mask);
                Reg::Mul(word,word,g,mask);Reg::Mul(term,term,key,mask);Reg::Add(word,word,term,mask);
                Reg::Cast<half,float,toHalf>(rounded,word,mask);Reg::Cast<float,half,toFloat>(word,rounded,mask);
            }
            Reg::StoreAlign(pivot+channel*D+part*64,word,mask);
        }
    }
}

__aicore__ inline void certifyRanks(LocalTensor<float> k,LocalTensor<float> pivot,LocalTensor<float> values,
    LocalTensor<float> beta,LocalTensor<float> step,LocalTensor<float> ranks,LocalTensor<float> scratch,
    LocalTensor<float> gates,uint16_t n) {
    for(uint16_t row=0;row<n;++row) Duplicate(gates[row*64],step.GetValue(row),64);
    PipeBarrier<PIPE_ALL>();
    auto flags=scratch.ReinterpretCast<uint32_t>();
    auto output=(__ubuf__ uint32_t*)flags.GetPhyAddr();
    uint16_t first=0;
    while(first<n) {
        uint16_t boundary=(first/4+1)*4;
        uint16_t limit=boundary<n?boundary:n;
        uint16_t width=limit-first;
        if(width==1) projectSuffix<1>(ptr(k),ptr(pivot),ptr(values),ptr(beta),ptr(gates),ptr(ranks),output,first,limit);
        else if(width==2) projectSuffix<2>(ptr(k),ptr(pivot),ptr(values),ptr(beta),ptr(gates),ptr(ranks),output,first,limit);
        else projectSuffix<4>(ptr(k),ptr(pivot),ptr(values),ptr(beta),ptr(gates),ptr(ranks),output,first,limit);
        PipeBarrier<PIPE_ALL>();
        uint16_t end=first;
        while(end<limit) {
            auto delta=flags.GetValue(end)|flags.GetValue(T+end);
            ++end;
            if(delta) break;
        }
        advanceBoundary(ptr(pivot),ptr(k),ptr(ranks),ptr(step),first,end);
        PipeBarrier<PIPE_ALL>();
        first=end;
    }
}

// Each value lane recomputes the live K projections against the original seed.
// The predictor's ranks affect only the trial trajectory. All live ranks must
// satisfy the original beta * (V - K . decayed_state) equation bit for bit.
template<uint16_t Width,bool Full>
__simd_vf__ inline void projectPrefix(Fp seed,Fp k,Fp ranks,Fp gates,Fp sumsOut,uint16_t n) {
    auto mask=Reg::CreateMask<float>();
    static constexpr Reg::CastTrait toHalf={Reg::RegLayout::ZERO,Reg::SatMode::NO_SAT,
        Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toFloat={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    for(uint16_t part=0;part<2;++part) {
        Reg::RegTensor<float> sums[Width];
        #pragma unroll
        for(uint16_t row=0;row<Width;++row) Reg::Duplicate(sums[row],0.f,mask);
        for(uint16_t ch=0;ch<D;++ch) {
            Reg::RegTensor<float> word;
            Reg::LoadAlign(word,seed+ch*D+part*64);
            #pragma unroll
            for(uint16_t row=0;row<Width;++row) {
                if(!Full && row>=n) continue;
                Reg::RegTensor<float> key,gate,update,product;
                Reg::RegTensor<half> rounded;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(key,k+row*D+ch);
                Reg::LoadAlign(gate,gates+row*64);
                Reg::Mul(word,word,gate,mask);
                Reg::Mul(product,word,key,mask);Reg::Add(sums[row],sums[row],product,mask);
                Reg::LoadAlign(update,ranks+row*D+part*64);Reg::Muls(update,update,1.f/1024.f,mask);
                Reg::Mul(product,update,key,mask);Reg::Add(word,word,product,mask);
                Reg::Cast<half,float,toHalf>(rounded,word,mask);Reg::Cast<float,half,toFloat>(word,rounded,mask);
            }
            Reg::StoreAlign(seed+ch*D+part*64,word,mask);
        }
        #pragma unroll
        for(uint16_t row=0;row<Width;++row) Reg::StoreAlign(sumsOut+row*D+part*64,sums[row],mask);
    }
}

// Accepted prefixes of eight or sixteen rows are exact multiples of this panel.
// Each panel reads the rounded pivot left by its predecessor in on-chip memory.
__simd_vf__ inline void projectFourRowPanels(Fp seed,Fp k,Fp ranks,Fp gates,Fp sumsOut,uint16_t n) {
    auto mask=Reg::CreateMask<float>();
    static constexpr Reg::CastTrait toHalf={Reg::RegLayout::ZERO,Reg::SatMode::NO_SAT,
        Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait toFloat={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,
        Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    for(uint16_t part=0;part<2;++part) {
        for(uint16_t first=0;first<n;first+=4) {
            Reg::RegTensor<float> sums[4],decay[4],update[4];
            #pragma unroll
            for(uint16_t i=0;i<4;++i) {
                uint16_t row=first+i;
                Reg::Duplicate(sums[i],0.f,mask);
                Reg::LoadAlign(decay[i],gates+row*64);
                Reg::LoadAlign(update[i],ranks+row*D+part*64);
                Reg::Muls(update[i],update[i],1.f/1024.f,mask);
            }
            for(uint16_t ch=0;ch<D;++ch) {
                Reg::RegTensor<float> word;
                Reg::LoadAlign(word,seed+ch*D+part*64);
                #pragma unroll
                for(uint16_t i=0;i<4;++i) {
                    Reg::RegTensor<float> key,product;
                    Reg::RegTensor<half> rounded;
                    Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(key,k+(first+i)*D+ch);
                    Reg::Mul(word,word,decay[i],mask);
                    Reg::Mul(product,word,key,mask);
                    Reg::Add(sums[i],sums[i],product,mask);
                    Reg::Mul(product,update[i],key,mask);
                    Reg::Add(word,word,product,mask);
                    Reg::Cast<half,float,toHalf>(rounded,word,mask);
                    Reg::Cast<float,half,toFloat>(word,rounded,mask);
                }
                Reg::StoreAlign(seed+ch*D+part*64,word,mask);
            }
            #pragma unroll
            for(uint16_t i=0;i<4;++i) Reg::StoreAlign(sumsOut+(first+i)*D+part*64,sums[i],mask);
        }
    }
}

__simd_vf__ inline void checkPrefix(Fp v,Fp sums,Fp beta,Fp ranks,__ubuf__ uint32_t* flags,uint16_t n) {
    auto mask=Reg::CreateMask<float>();
    auto bits=Reg::CreateMask<uint32_t>();
    for(uint16_t part=0;part<2;++part) {
        Reg::RegTensor<uint32_t> any,zero,one;
        Reg::Duplicate(any,0U,bits);Reg::Duplicate(zero,0U,bits);Reg::Duplicate(one,1U,bits);
        for(uint16_t row=0;row<n;++row) {
            Reg::RegTensor<float> value,dot,b;
            Reg::RegTensor<uint32_t> guess,different;
            Reg::MaskReg equal;
            Reg::LoadAlign(value,v+row*D+part*64);Reg::LoadAlign(dot,sums+row*D+part*64);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(b,beta+row);
            Reg::Sub(value,value,dot,mask);Reg::Mul(value,value,b,mask);Reg::Muls(value,value,1024.f,mask);
            Reg::LoadAlign(guess,(__ubuf__ uint32_t*)ranks+row*D+part*64);
            Reg::Compare<uint32_t,CMPMODE::EQ>(equal,(Reg::RegTensor<uint32_t>&)value,guess,bits);
            Reg::Select(different,zero,one,equal);Reg::Or(any,any,different,bits);
        }
        Reg::ReduceMax(one,any,bits);
        Reg::StoreAlign<uint32_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(flags+part,one,bits);
    }
}

}
extern "C" __global__ __aicore__ void x90_chunk16_replay_ranks(
    GM_ADDR key, GM_ADDR value, GM_ADDR log_decay, GM_ADDR beta, GM_ADDR initial, GM_ADDR count,
    GM_ADDR ranks, GM_ADDR state, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data,tiling);
    auto mark=tensor<int32_t>(count);
    int32_t requested=mark.GetValue(0);
    if(requested<1 || requested>T) return;
    uint16_t n=static_cast<uint16_t>(requested);
    auto Q=tensor<half>(key),K=tensor<half>(key),V=tensor<half>(value),B=tensor<half>(beta);
    auto seedGM=tensor<half>(initial),Y=tensor<half>(state);
    auto G=tensor<float>(log_decay),R=tensor<float>(ranks);
    TPipe pipe; TBuf<TPosition::VECCALC> buf; pipe.InitBuffer(buf,131072);
    auto f=buf.Get<float>();
    auto q=f, k=f[panel], v=f[2*panel], u=f[3*panel], y=f[4*panel];
    auto causal=f[11008],gatePanel=f[13120];
    auto b=f[11552],norm=f[11584];
    auto gt=f[11648],bt=f[12160],seed=f[14400];
    auto stage=f[30784].ReinterpretCast<half>();
    DataCopy(gt,G,T*HV);DataCopy(stage,B,T*HV);PipeBarrier<PIPE_ALL>();
    Cast(bt,stage,RoundMode::CAST_NONE,T*HV);PipeBarrier<PIPE_ALL>();
    const DataCopyParams readKey{T,D/16,(HK-1)*D/16,0};
    const DataCopyParams readVal{T,D/16,(HV-1)*D/16,0};
    const DataCopyParams writeVal{T,D/16,0,(HV-1)*D/16};
    for(uint16_t h=GetBlockIdx()*data.headsPerCore;h<(GetBlockIdx()+1)*data.headsPerCore;++h) {
        DataCopy(stage,K[h*D],readKey);PipeBarrier<PIPE_ALL>();
        Cast(k,stage,RoundMode::CAST_NONE,panel);PipeBarrier<PIPE_V>();
        Mul(q,k,k,panel);PipeBarrier<PIPE_V>();
        auto offsets=f[12928].ReinterpretCast<uint32_t>();
        for(uint16_t i=0;i<T;++i) offsets.SetValue(i,8*i);
        PipeBarrier<PIPE_ALL>();
        GdrPanelSum(ptr(q),ptr(y),ptr(norm),(__ubuf__ uint32_t*)offsets.GetPhyAddr(),T);
        PipeBarrier<PIPE_ALL>();
        for(uint16_t row=0;row<T;++row) norm.SetValue(row,GdrCorrectSqrt(norm.GetValue(row)));
        PipeBarrier<PIPE_ALL>();
        GdrPanelDivide<false>((__ubuf__ int32_t*)k.GetPhyAddr(),ptr(norm),T);PipeBarrier<PIPE_ALL>();
        for(uint16_t vh=h*2;vh<h*2+2;++vh) {
            auto stepLog=f[12704],stepDecay=f[12736];
            for(uint16_t row=0;row<T;++row) {
                stepLog.SetValue(row,gt.GetValue(row*HV+vh));b.SetValue(row,bt.GetValue(row*HV+vh));
            }
            PipeBarrier<PIPE_ALL>();
            gatePolynomial(ptr(stepLog),ptr(y));PipeBarrier<PIPE_ALL>();
            Div(y[192],y[64],y[128],T);PipeBarrier<PIPE_ALL>();
            for(uint16_t row=0;row<n;++row) {
                float input=stepLog.GetValue(row),gate;
                if(input<=-103.97208404541015625f) gate=0.f;
                else if(input>=88.72283935546875f) {
                    GdrFloatBits inf;inf.i=0x7f800000;gate=inf.f;
                } else {
                    float ratio=GdrCorrectQuotient(y.GetValue(64+row),y.GetValue(128+row),y.GetValue(192+row));
                    gate=GdrBinaryScale(ratio,static_cast<int>(y.GetValue(row)));
                }
                stepDecay.SetValue(row,gate);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(stage,V[vh*D],readVal);
            PipeBarrier<PIPE_ALL>();Cast(v,stage,RoundMode::CAST_NONE,panel);PipeBarrier<PIPE_ALL>();
            for(uint16_t off=0;off<D*D;off+=panel) {
                DataCopy(stage,seedGM[vh*D*D+off],panel);PipeBarrier<PIPE_ALL>();
                Cast(seed[off],stage,RoundMode::CAST_NONE,panel);PipeBarrier<PIPE_ALL>();
            }
            DataCopy(u,R[vh*panel],panel);
            for(uint16_t row=0;row<n;++row) Duplicate(gatePanel[row*64],stepDecay.GetValue(row),64);
            PipeBarrier<PIPE_ALL>();
            if(n==1) projectPrefix<1,true>(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n==4) projectPrefix<4,true>(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n<4) projectPrefix<4,false>(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n==8) projectFourRowPanels(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n<8) projectPrefix<8,false>(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n==16) projectFourRowPanels(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            else if(n<16) projectPrefix<16,false>(ptr(seed),ptr(k),ptr(u),ptr(gatePanel),ptr(q),n);
            PipeBarrier<PIPE_ALL>();
            auto flags=causal.ReinterpretCast<uint32_t>();
            checkPrefix(ptr(v),ptr(q),ptr(b),ptr(u),(__ubuf__ uint32_t*)flags.GetPhyAddr(),n);
            PipeBarrier<PIPE_ALL>();
            if(flags.GetValue(0)|flags.GetValue(1)) {
                // Reload the untouched input. A stale trial cannot become the committed state.
                for(uint16_t off=0;off<D*D;off+=panel) {
                    DataCopy(stage,seedGM[vh*D*D+off],panel);PipeBarrier<PIPE_ALL>();
                    Cast(seed[off],stage,RoundMode::CAST_NONE,panel);PipeBarrier<PIPE_ALL>();
                }
                Muls(v,v,1024.f,panel);PipeBarrier<PIPE_V>();
                certifyRanks(k,seed,v,b,stepDecay,u,causal,y,n);
            }
            for(uint16_t j=0;j<D*D;j+=panel) {
                Cast(stage,seed[j],RoundMode::CAST_RINT,panel);PipeBarrier<PIPE_ALL>();
                DataCopy(Y[vh*D*D+j],stage,panel);PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
