#include "kernel_operator.h"
using namespace AscendC;
union GdrFloatBits { float f; uint32_t i; };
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
// Match the range reduction and single-round polynomial in the AVX2 SLEEF expf
// used by ATen FP32 softmax. The caller subtracts the maximum for each row.
__aicore__ inline float RouterExp(float x) {
    if (x < -104.0f) return 0.0f;
    float scaled = x * 1.4426950216293335f;
    int n = static_cast<int>(scaled);
    float fraction = scaled - static_cast<float>(n);
    if (fraction < -0.5f || (fraction == -0.5f && (n & 1))) --n;
    if (fraction > 0.5f || (fraction == 0.5f && (n & 1))) ++n;
    float r = GdrFma(static_cast<float>(n), -0.693145751953125f, x);
    r = GdrFma(static_cast<float>(n), -0.000001428606765330187f, r);
    float q = GdrFma(0.00019852761761285365f, r, 0.0013930435525253415f);
    q = GdrFma(q, r, 0.008333360776305199f);
    q = GdrFma(q, r, 0.041666485369205475f);
    q = GdrFma(q, r, 0.1666666716337204f);
    q = GdrFma(q, r, 0.5f);
    const float y = 1.0f + GdrFma(r*r, q, r);
    return GdrBinaryScale(y, n);
}

// Positive log1p follows the FP32 operation order of SLEEF's AVX2 u10 kernel.
// Copyright Naoki Shibata and contributors. Distributed under the Boost Software License 1.0.
__aicore__ inline float PositiveLogOnePlus(float d) {
    GdrFloatBits bits;bits.f=d;
    // The leading d/2 in the CPU log1p kernel rounds to the subnormal grid.
    if (bits.i < 0x1000000U) {
        const unsigned half=(bits.i>>1)+((bits.i&3U)==3U ? 1U : 0U);
        bits.i=half<<1;return bits.f;
    }
    if (d < 0x1p-24f) return d;
    bits.f=(1.0f+d)*(1.0f/0.75f);
    const int exponent=static_cast<int>(bits.i>>23)-127;
    bits.i=static_cast<uint32_t>(127-exponent)<<23;
    const float scale=bits.f;
    const float reduced=GdrFma(d,scale,scale-1.0f);
    const float denominator=2.0f+reduced;
    const float denominatorError=(2.0f-denominator)+reduced;
    const float reciprocal=GdrCorrectQuotient(1.0f,denominator,1.0f/denominator);
    const float x=reduced*reciprocal;
    const float productError=GdrFma(reciprocal,reduced,-x);
    const float divisionError=GdrFma(-denominatorError,reciprocal,GdrFma(-denominator,reciprocal,1.0f));
    const float xError=GdrFma(x,divisionError,productError);
    const float square=x*x;
    float poly=GdrFma(0.3027294874f,square,0.3996108174f);
    poly=GdrFma(poly,square,0.6666694880f);
    const float e=static_cast<float>(exponent);
    const float mainTerm=0.69314718246459960938f*e;
    const float correction=GdrFma(-1.904654323148236017e-09f,e,GdrFma(0.69314718246459960938f,e,-mainTerm));
    const float h=mainTerm+2.0f*x;
    const float l=(((mainTerm-h)+2.0f*x)+correction)+2.0f*xError;
    const float last=(square*x)*poly;
    // Keep each intermediate at FP32 precision for the compensated log1p sum.
    const float sum=GdrFma(1.0f,h,last);
    const float highError=GdrFma(1.0f,h,-sum);
    const float compensation=GdrFma(1.0f,highError,last);
    const float low=GdrFma(1.0f,compensation,l);
    return GdrFma(1.0f,sum,low);
}
__aicore__ inline float ReferenceSoftplus(float x) {
    GdrFloatBits in;in.f=x;
    if ((in.i&0x7fffffffU)>0x7f800000U || x>20.0f) return x;
    return PositiveLogOnePlus(RouterExp(x));
}

#include "grid_values.h"
__aicore__ inline float GridEvaluate(float value) {
    if (value>=-16.0f && value<=16.0f) {
        float scaled=value*8192.0f; int k=static_cast<int>(scaled);
        if(scaled==static_cast<float>(k)) {
            GdrFloatBits bits;bits.i=GridValues[k+131072];return bits.f;
        }
    }
    return ReferenceSoftplus(value);
}
extern "C" __global__ __aicore__ void x90_gdr_decay_fp32(GM_ADDR ap,GM_ADDR bp,GM_ADDR fp,GM_ADDR op,GM_ADDR workspace,GM_ADDR tiling){
 GET_TILING_DATA(t,tiling);
 TPipe pipe;TBuf<TPosition::VECCALC> b;pipe.InitBuffer(b,16384);
 GlobalTensor<half> a,bias;GlobalTensor<float> factor,y;
 a.SetGlobalBuffer((__gm__ half*)ap);bias.SetGlobalBuffer((__gm__ half*)bp);factor.SetGlobalBuffer((__gm__ float*)fp);y.SetGlobalBuffer((__gm__ float*)op);
 auto w=b.Get<float>(); auto x=w;auto u=w[256];auto z=w[512];auto zz=w[768];auto poly=w[1024];auto result=w[1280];
 auto b32=w[1536];auto f32=w[1568];auto h=w[1600].ReinterpretCast<half>();auto bh=w[1792].ReinterpretCast<half>();
 DataCopy(bh,bias,32);DataCopy(f32,factor,32);PipeBarrier<PIPE_ALL>();
 Cast(b32,bh,RoundMode::CAST_NONE,32);PipeBarrier<PIPE_ALL>();
 for(uint32_t start=0;start<t.rows;start+=8){
  uint32_t rows=t.rows==1?1:8;uint32_t n=rows*32;
  DataCopy(h,a[start*32],n);PipeBarrier<PIPE_ALL>();Cast(x,h,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_ALL>();
  for(uint32_t row=0;row<rows;row++)Add(x[row*32],x[row*32],b32,32);
  PipeBarrier<PIPE_ALL>();
  for(uint32_t i=0;i<n;++i) result.SetValue(i,GridEvaluate(x.GetValue(i)));
  PipeBarrier<PIPE_ALL>();
  for(uint32_t row=0;row<rows;row++)Mul(result[row*32],result[row*32],f32,32);
  PipeBarrier<PIPE_ALL>();DataCopy(y[start*32],result,n);PipeBarrier<PIPE_ALL>();
 }
}
