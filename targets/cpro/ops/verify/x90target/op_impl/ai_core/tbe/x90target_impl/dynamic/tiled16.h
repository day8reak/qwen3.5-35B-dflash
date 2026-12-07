#pragma once
#include "kernel_operator.h"
#include "context_math.h"
#include "kernel_operator_list_tensor_intf.h"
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
        query.SetGlobalBuffer((__gm__ half*)qv);key.SetGlobalBuffer(ListTensorDesc(kv).GetDataPtr<half>(0));
        value.SetGlobalBuffer(ListTensorDesc(vv).GetDataPtr<half>(0));mask.SetGlobalBuffer((__gm__ half*)mv);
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
                    DataCopy(raw,bank[j*d],tile*d);PipeBarrier<PIPE_ALL>();Cast(rows,raw,RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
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
            for(unsigned a=0;a<group;++a)prod.ReinterpretCast<uint32_t>().SetValue(a,a*scoreStride);
            fence<HardEvent::S_V>();
            contextSums((__ubuf__ float*)scores.GetPhyAddr(),(__ubuf__ uint32_t*)prod.GetPhyAddr(),(__ubuf__ float*)prod[64].GetPhyAddr(),n);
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
                    DataCopy(raw,bank[(cached+j)*d],tile*d);PipeBarrier<PIPE_ALL>();Cast(rows,raw,RoundMode::CAST_NONE,tile*d);PipeBarrier<PIPE_V>();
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
