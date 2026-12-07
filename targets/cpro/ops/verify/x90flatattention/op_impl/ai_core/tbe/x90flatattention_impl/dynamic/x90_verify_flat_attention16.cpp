// Q/K/V and length are mandatory tensors. Both paths preserve the CPro FP32 reduction order.
#include "kernel_operator.h"
using namespace AscendC;
// The stock ReduceSum(256) reduces each vector register first, then reduces the
// 4 or 8 partials. Keep both trees so the rounded scores match the original.

template <uint32_t scoreStride = 1024>
__simd_vf__ inline void contextDotTile(__ubuf__ float *out,__ubuf__ float *q,__ubuf__ float *keys,__ubuf__ float *unused,uint32_t first,uint16_t span) {
    static_assert(GetVecLen()==256,"64 FP32 lanes required");
    constexpr uint16_t BATCH=2;
    auto all=Reg::CreateMask<float>();uint32_t nfour=4;auto four=Reg::UpdateMask<float>(nfour);
    for(uint16_t a=0;a<8;a+=BATCH) {
        Reg::RegTensor<float> q0[BATCH],q1[BATCH],q2[BATCH],q3[BATCH];
        Reg::UnalignReg store[BATCH];
        __ubuf__ float *dest[BATCH];
        #pragma unroll
        for(uint16_t z=0;z<BATCH;++z) {
             Reg::LoadAlign(q0[z],q+(a+z)*256);Reg::LoadAlign(q1[z],q+(a+z)*256+64);
             Reg::LoadAlign(q2[z],q+(a+z)*256+128);Reg::LoadAlign(q3[z],q+(a+z)*256+192);
             dest[z]=out+(a+z)*scoreStride+first;
        }
        for(uint16_t j=0;j<span;++j) {
            Reg::RegTensor<float> k0,k1,k2,k3;
            Reg::LoadAlign(k0,keys+j*256);Reg::LoadAlign(k1,keys+j*256+64);
            Reg::LoadAlign(k2,keys+j*256+128);Reg::LoadAlign(k3,keys+j*256+192);
            #pragma unroll
            for(uint16_t z=0;z<BATCH;++z) {
                Reg::RegTensor<float> p0,p1,p2,p3,s0,s1,s2,s3,even,odd,discard,ordered,sum;
                Reg::Mul(p0,k0,q0[z],all);Reg::Mul(p1,k1,q1[z],all);
                Reg::Mul(p2,k2,q2[z],all);Reg::Mul(p3,k3,q3[z],all);
                Reg::ReduceSum(s0,p0,all);Reg::ReduceSum(s1,p1,all);
                Reg::ReduceSum(s2,p2,all);Reg::ReduceSum(s3,p3,all);
                Reg::Add(even,s0,s1,all);Reg::Add(odd,s2,s3,all);
                Reg::Add(sum,even,odd,all);
                Reg::DataCopyUnAlign(dest[z],sum,store[z],1);
            }
        }
        #pragma unroll
        for(uint16_t z=0;z<BATCH;++z)Reg::DataCopyUnAlignPost(dest[z],store[z],0);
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
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w1,weights+1024+first+i);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w2,weights+2048+first+i);
            Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w3,weights+3072+first+i);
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

// Each physical lane reduces one of the eight query heads sharing a KV head.
template <uint32_t Heads, uint32_t Stride>
__simd_vf__ inline void contextSums(__ubuf__ float *weights, __ubuf__ float *output, uint16_t length) {
    static_assert(Heads == 8, "Physical GQA group must fit eight initialized gather lanes");
    uint32_t heads = Heads;
    auto active = Reg::UpdateMask<float>(heads);
    Reg::RegTensor<uint32_t> index, stride;
    Reg::RegTensor<float> value, sum;
    Reg::Arange((Reg::RegTensor<int32_t>&)index, static_cast<int32_t>(0));
    Reg::Duplicate(stride, Stride, active);
    Reg::Mul(index, index, stride, active);
    Reg::Duplicate(sum, 0.0f, active);
    for (uint16_t j = 0; j < length; ++j) {
        Reg::Gather(value, weights + j, index, active);
        Reg::Add(sum, sum, value, active);
    }
    Reg::StoreAlign(output, sum, active);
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

// The NC1HWC0 source is [dimension_group,token,16]. For one 64-lane register
// only the four 16-lane offsets vary. Reuse the same index vector for every row.
__simd_vf__ inline void contextRows(__ubuf__ float *out,__ubuf__ float *in,__ubuf__ uint32_t *offset) {
    auto all=Reg::CreateMask<float>();Reg::RegTensor<uint32_t> idx;Reg::LoadAlign(idx,offset);
    for(uint16_t row=0;row<16;++row)for(uint16_t quarter=0;quarter<4;++quarter) {
        Reg::RegTensor<float> x;Reg::Gather(x,in+(quarter*64+row)*16,idx,all);
        Reg::StoreAlign(out+row*256+quarter*64,x,all);
    }
}

template <uint32_t scoreStride = 1024>
__simd_vf__ inline void contextValueEight(__ubuf__ float *acc,__ubuf__ float *v,__ubuf__ float *weights,uint32_t first,uint16_t span) {
    constexpr uint32_t lanes=GetVecLen()/sizeof(float);auto mask=Reg::CreateMask<float>();
    for(uint16_t l=0;l<4;++l) {
        Reg::RegTensor<float> a[8],x,w;
        #pragma unroll
        for(uint16_t q=0;q<8;++q)Reg::LoadAlign(a[q],acc+q*256+l*lanes);
        for(uint16_t i=0;i<span;++i) {
            Reg::LoadAlign(x,v+i*256+l*lanes);
            #pragma unroll
            for(uint16_t q=0;q<8;++q) {
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(w,weights+q*scoreStride+first+i);
                Reg::MulAddDst(a[q],x,w,mask);
            }
        }
        #pragma unroll
        for(uint16_t q=0;q<8;++q)Reg::StoreAlign(acc+q*256+l*lanes,a[q],mask);
    }
}

// Reorder raw HALF bit patterns once; the workspace contains the original 16-bit
// representations in row order including signed zeros and subnormal values.
__simd_vf__ inline void transformBits(__ubuf__ uint16_t *out,__ubuf__ uint16_t *in,__ubuf__ uint16_t *perm) {
    Reg::RegTensor<uint16_t> idx,x;auto all=Reg::CreateMask<uint16_t>();Reg::LoadAlign(idx,perm);
    for(uint16_t t=0;t<16;++t)for(uint16_t h=0;h<2;++h) {
        Reg::Gather(x,in+(h*128+t)*16,idx,all);
        Reg::StoreAlign(out+t*256+h*128,x,all);
    }
}

#include "kernel_operator.h"
using namespace AscendC;
class TiledPackedAttention16 {
    static constexpr unsigned group=8, tile=16, d=256, capacity=2048, width=16, scoreStride=1280, cached=1024;
    TPipe pipe;
    TBuf<TPosition::A1> kvStore;
    TBuf<TPosition::VECCALC> arena;
    GlobalTensor<half> query, key, value, mask, output;
    GlobalTensor<int32_t> pages;
    template<HardEvent E> __aicore__ inline void fence() {
        auto id=static_cast<TEventID>(pipe.FetchEventID(E));SetFlag<E>(id);WaitFlag<E>(id);
    }
    __aicore__ inline void rowTile(LocalTensor<half> raw, LocalTensor<float> packed,
            LocalTensor<float> rows, LocalTensor<uint32_t> permutation,
            GlobalTensor<half> gm,unsigned head,unsigned first) {
        unsigned page=static_cast<unsigned>(pages.GetValue(first/32));
        const unsigned off=(page*2+head/8)*8192+(first%32)*16;
        DataCopy(raw,gm[off],DataCopyParams{16,tile,32-tile,0});fence<HardEvent::MTE2_V>();
        Cast(packed,raw,RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
        contextRows((__ubuf__ float*)rows.GetPhyAddr(),(__ubuf__ float*)packed.GetPhyAddr(),(__ubuf__ uint32_t*)permutation.GetPhyAddr());PipeBarrier<PIPE_V>();
    }
public:
    __aicore__ inline void run(GM_ADDR qv,GM_ADDR kv,GM_ADDR vv,GM_ADDR mv,GM_ADDR pv,GM_ADDR total,GM_ADDR yv) {
        GlobalTensor<int64_t> nt;nt.SetGlobalBuffer((__gm__ int64_t*)total,1);
        unsigned n=static_cast<unsigned>(nt.GetValue(0));if(n==0 || n>scoreStride)return;
        query.SetGlobalBuffer((__gm__ half*)qv);key.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kv));
        value.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(vv));mask.SetGlobalBuffer((__gm__ half*)mv);
        output.SetGlobalBuffer((__gm__ half*)yv);pages.SetGlobalBuffer((__gm__ int32_t*)pv,64);
        pipe.InitBuffer(arena,123*1024); pipe.InitBuffer(kvStore,1024*1024);
        // Eight GQA heads for one query, with at most 1280 score values per head.
        // The output accumulator reuses Q after QK; the raw DMA tile also serves as Q, mask or Y staging.
        auto scores=arena.Get<float>();auto qf=scores[group*scoreStride];
        auto packed=qf[group*d];auto rows=packed[tile*d];auto index=rows[tile*d].ReinterpretCast<uint32_t>();
        auto prod=index[64].ReinterpretCast<float>();auto dots=prod[128];
        auto raw=dots[16].ReinterpretCast<half>();auto acc=qf;auto qh=raw;auto yh=rows.ReinterpretCast<half>();
        auto halfIndex=index.ReinterpretCast<uint16_t>();
        for(unsigned j=0;j<128;++j)halfIndex.SetValue(j,j/16*tile*16+j%16);
        fence<HardEvent::S_V>();
        const unsigned padded=(n+15)/16*16;
        auto bank=kvStore.Get<half>();
        for(unsigned h=0;h<16;h+=8) {
            // Transform each physical KV row once for all eight GQA heads and 64 queries.
            for(unsigned j=0;j<n && j<cached;j+=tile) {
                for(unsigned which=0;which<2;++which) {
                    unsigned page=static_cast<unsigned>(pages.GetValue(j/32));
                    unsigned off=(page*2+h/8)*8192+(j%32)*16;
                    auto gm=which==0?key:value;
                    DataCopy(raw,gm[off],DataCopyParams{16,tile,32-tile,0});fence<HardEvent::MTE2_V>();
                    transformBits((__ubuf__ uint16_t*)rows.GetPhyAddr(),(__ubuf__ uint16_t*)raw.GetPhyAddr(),(__ubuf__ uint16_t*)halfIndex.GetPhyAddr());
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(bank[(which*cached+j)*d],rows.ReinterpretCast<half>(),tile*d);PipeBarrier<PIPE_ALL>();
                }
            }
            for(unsigned base=0;base<width;++base) {
            for(unsigned a=0;a<group;++a) {
                DataCopy(qh[a*d],query[(h+a%8)*width*d+base*16],DataCopyParams{16,1,width-1,0});

            }
            fence<HardEvent::MTE2_V>();fence<HardEvent::MTE2_S>();
            Cast(qf,qh,RoundMode::CAST_NONE,group*d);PipeBarrier<PIPE_V>();fence<HardEvent::V_MTE2>();
            for(unsigned j=0;j<n;j+=tile) {
                if(j<cached) {
                    DataCopy(raw,bank[j*d],tile*d);fence<HardEvent::MTE2_V>();Cast(rows,raw,RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
                } else {
                    unsigned page=static_cast<unsigned>(pages.GetValue(j/32));
                    const unsigned off=(page*2+h/8)*8192+(j%32)*16;
                    DataCopy(raw,key[off],DataCopyParams{16,tile,32-tile,0});fence<HardEvent::MTE2_V>();
                    transformBits((__ubuf__ uint16_t*)packed.GetPhyAddr(),(__ubuf__ uint16_t*)raw.GetPhyAddr(),(__ubuf__ uint16_t*)halfIndex.GetPhyAddr());
                    PipeBarrier<PIPE_V>();Cast(rows,packed.ReinterpretCast<half>(),RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
                }
                const unsigned span=n-j<tile?n-j:tile;
                contextDotTile<scoreStride>((__ubuf__ float*)scores.GetPhyAddr(),(__ubuf__ float*)qf.GetPhyAddr(),(__ubuf__ float*)rows.GetPhyAddr(),(__ubuf__ float*)prod.GetPhyAddr(),j,span);
                fence<HardEvent::V_MTE2>();
            }
            for(unsigned a=0;a<group;++a) {
                auto sc=scores[a*scoreStride];
                if ((a%8)==0) {
                    DataCopy(raw,mask[base*capacity],padded);fence<HardEvent::MTE2_V>();
                    Cast(packed,raw,RoundMode::CAST_NONE,padded);PipeBarrier<PIPE_V>();
                    ReduceMax(dots[8],packed,rows[1024],n);fence<HardEvent::V_S>();
                }
                Adds(sc,sc,0.0f,padded);PipeBarrier<PIPE_V>();
                Muls(sc,sc,0.0625f,padded);PipeBarrier<PIPE_V>();
                Add(sc,sc,packed,padded);PipeBarrier<PIPE_V>();
                ReduceMax(dots,sc,rows,n);
                fence<HardEvent::V_S>();
                float mx=dots.GetValue(0);bool visible=dots.GetValue(8)>-65504.0f;
                if(visible) {
                    Adds(sc,sc,-mx,padded);PipeBarrier<PIPE_V>();Exp(sc,sc,padded);fence<HardEvent::V_S>();
                } else {
                    Duplicate(sc,0.0f,padded);PipeBarrier<PIPE_V>();
                }
            }
            contextSums<group,scoreStride>((__ubuf__ float*)scores.GetPhyAddr(),
                                           (__ubuf__ float*)prod[64].GetPhyAddr(), n);
            fence<HardEvent::V_S>();
            for(unsigned a=0;a<group;++a) {
                float den=prod.GetValue(64+a);
                if(den==0)continue;
                auto sc=scores[a*scoreStride];
                union { float value; uint32_t bits; } divisor;
                divisor.value=den;
                contextExactDiv((__ubuf__ uint32_t*)sc.GetPhyAddr(),(__ubuf__ uint32_t*)packed.GetPhyAddr(),
                                (__ubuf__ uint32_t*)prod[96].GetPhyAddr(),divisor.bits,n);
                fence<HardEvent::V_S>();
                if(prod.ReinterpretCast<uint32_t>().GetValue(96)) {
                    for(unsigned j=0;j<n;++j)sc.SetValue(j,sc.GetValue(j)/den);
                    fence<HardEvent::S_V>();
                } else {
                    Adds(sc,packed,0.0f,padded);PipeBarrier<PIPE_V>();
                }
            }
            fence<HardEvent::S_V>();
            Duplicate(acc,0.0f,group*d);PipeBarrier<PIPE_V>();
            for(unsigned j=0;j<n;j+=tile) {
                if(j<cached) {
                    DataCopy(raw,bank[(cached+j)*d],tile*d);fence<HardEvent::MTE2_V>();Cast(rows,raw,RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
                } else {
                    unsigned page=static_cast<unsigned>(pages.GetValue(j/32));
                    const unsigned off=(page*2+h/8)*8192+(j%32)*16;
                    DataCopy(raw,value[off],DataCopyParams{16,tile,32-tile,0});fence<HardEvent::MTE2_V>();
                    transformBits((__ubuf__ uint16_t*)packed.GetPhyAddr(),(__ubuf__ uint16_t*)raw.GetPhyAddr(),(__ubuf__ uint16_t*)halfIndex.GetPhyAddr());
                    PipeBarrier<PIPE_V>();Cast(rows,packed.ReinterpretCast<half>(),RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
                }
                const unsigned span=n-j<tile?n-j:tile;
                contextValueEight<scoreStride>((__ubuf__ float*)acc.GetPhyAddr(),(__ubuf__ float*)rows.GetPhyAddr(),(__ubuf__ float*)scores.GetPhyAddr(),j,span);
                PipeBarrier<PIPE_V>();
                fence<HardEvent::V_MTE2>();
            }
            Cast(yh,acc,RoundMode::CAST_RINT,group*d);fence<HardEvent::V_MTE3>();
            for(unsigned a=0;a<group;++a)DataCopy(output[(h+a%8)*width*d+base*16],yh[a*d],DataCopyParams{16,1,0,width-1});
            fence<HardEvent::MTE3_V>();fence<HardEvent::MTE3_MTE2>();fence<HardEvent::S_MTE2>();
            }
        }
    }
};

// Independent FP32-accumulator reference for the Target's B=1,H=16,Hkv=2,D=256 packed ABI.
#include "kernel_operator.h"
using namespace AscendC;
class PackedAttentionReference {
    TPipe pipe;
    TBuf<TPosition::VECIN> q16, row16, mask16;
    TBuf<TPosition::VECCALC> q32, row32, prod, reduceWork, dotBuf, scores, acc;
    TBuf<TPosition::VECOUT> y16;
    GlobalTensor<half> q,k,v,mask,y;
    GlobalTensor<int32_t> pages;
    GlobalTensor<int64_t> allLen;
    template<HardEvent E> __aicore__ inline void sync() {
        TEventID e=static_cast<TEventID>(pipe.FetchEventID(E)); SetFlag<E>(e); WaitFlag<E>(e);
    }
  public:
    __aicore__ inline void run(GM_ADDR qv,GM_ADDR kv,GM_ADDR vv,GM_ADDR mv,GM_ADDR pv,
                               GM_ADDR al,GM_ADDR out) {
        q.SetGlobalBuffer((__gm__ half*)qv); k.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kv));
        v.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(vv)); mask.SetGlobalBuffer((__gm__ half*)mv);
        y.SetGlobalBuffer((__gm__ half*)out); pages.SetGlobalBuffer((__gm__ int32_t*)pv,64);
        allLen.SetGlobalBuffer((__gm__ int64_t*)al,1);
        constexpr uint32_t seq=16;
        auto n=static_cast<uint32_t>(allLen.GetValue(0));
        if((seq!=1&&seq!=16&&seq!=64)||n==0||n>2048) return;
        pipe.InitBuffer(q16,512);pipe.InitBuffer(row16,512);pipe.InitBuffer(mask16,4096);
        pipe.InitBuffer(q32,1024);pipe.InitBuffer(row32,1024);pipe.InitBuffer(prod,1024);
        pipe.InitBuffer(reduceWork,1024);pipe.InitBuffer(dotBuf,32);pipe.InitBuffer(scores,8192);
        pipe.InitBuffer(acc,1024);pipe.InitBuffer(y16,512);
        auto qa=q16.Get<half>(), kr=row16.Get<half>(), ma=mask16.Get<half>(), yo=y16.Get<half>();
        auto qf=q32.Get<float>(), kf=row32.Get<float>(), pr=prod.Get<float>();
        auto scratch=reduceWork.Get<float>(), ds=dotBuf.Get<float>(), sc=scores.Get<float>(), val=acc.Get<float>();
        const unsigned n16=(n+15)/16*16;
        for (unsigned h=0; h<16; ++h) for (unsigned t=0;t<seq;++t) {
            const unsigned qo=h*seq*256+t*16;
            DataCopy(qa,q[qo],DataCopyParams{16,1,static_cast<uint16_t>(seq-1),0});
            DataCopy(ma,mask[t*2048],n16);
            sync<HardEvent::MTE2_V>(); sync<HardEvent::MTE2_S>();
            // GE's FP32->FP16 Cast maps the target mask's -infinity to -65504 on X90.
            // The Target reference leaves the mixture of a fully masked physical query zero.
            bool anyVisible = false;
            for (unsigned j = 0; j < n; ++j) {
                if (static_cast<float>(ma.GetValue(j)) > -65504.0f) {
                    anyVisible = true;
                    break;
                }
            }
            if (!anyVisible) {
                Duplicate(yo, static_cast<half>(0), 256); sync<HardEvent::V_MTE3>();
                DataCopy(y[qo],yo,DataCopyParams{16,1,0,static_cast<uint16_t>(seq-1)});
                sync<HardEvent::MTE3_V>(); sync<HardEvent::S_MTE2>();
                continue;
            }
            Cast(qf,qa,RoundMode::CAST_NONE,256); PipeBarrier<PIPE_V>();
            float mx=-3.4028234e38f;
            for(unsigned j=0;j<n;++j) {
                const unsigned page=static_cast<unsigned>(pages.GetValue(j/32));
                if(page>=64) return;
                const unsigned off=(page*2+h/8)*8192+j%32*16;
                DataCopy(kr,k[off],DataCopyParams{16,1,31,0}); sync<HardEvent::MTE2_V>();
                Cast(kf,kr,RoundMode::CAST_NONE,256); PipeBarrier<PIPE_V>();
                Mul(pr,qf,kf,256); PipeBarrier<PIPE_V>();
                ReduceSum(ds,pr,scratch,256); sync<HardEvent::V_S>();
                float s=ds.GetValue(0)*0.0625f+static_cast<float>(ma.GetValue(j));
                sc.SetValue(j,s); mx=(s>mx?s:mx); sync<HardEvent::V_MTE2>();
            }
            for(unsigned j=n;j<n16;++j) sc.SetValue(j,-3.4028234e38f);
            sync<HardEvent::S_V>(); Adds(sc,sc,-mx,n16); PipeBarrier<PIPE_V>(); Exp(sc,sc,n16);
            sync<HardEvent::V_S>(); float sum=0;
            for(unsigned j=0;j<n;++j) sum+=sc.GetValue(j);
            Duplicate(val,0.0f,256); PipeBarrier<PIPE_V>();
            for(unsigned j=0;j<n;++j) {
                const unsigned page=static_cast<unsigned>(pages.GetValue(j/32));
                const unsigned off=(page*2+h/8)*8192+j%32*16;
                DataCopy(kr,v[off],DataCopyParams{16,1,31,0}); sync<HardEvent::MTE2_V>();
                Cast(kf,kr,RoundMode::CAST_NONE,256); PipeBarrier<PIPE_V>();
                Axpy(val,kf,sc.GetValue(j)/sum,256); PipeBarrier<PIPE_V>(); sync<HardEvent::V_MTE2>();
            }
            Cast(yo,val,RoundMode::CAST_RINT,256); sync<HardEvent::V_MTE3>();
            DataCopy(y[qo],yo,DataCopyParams{16,1,0,static_cast<uint16_t>(seq-1)});
            sync<HardEvent::MTE3_V>(); sync<HardEvent::S_MTE2>();
        }
    }
};

extern "C" __global__ __aicore__ void x90_verify_flat_attention16(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR mask, GM_ADDR pages, GM_ADDR length,
    GM_ADDR context, GM_ADDR workspace, GM_ADDR tiling) {
    GlobalTensor<int64_t> extent;
    extent.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(length),1);
    const int64_t n=extent.GetValue(0);
    if(n>0 && n<=1280) {
        TiledPackedAttention16 attention;
        attention.run(query,key,value,mask,pages,length,context);
    } else {
        PackedAttentionReference attention;
        attention.run(query,key,value,mask,pages,length,context);
    }
}
