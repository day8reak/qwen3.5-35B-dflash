// Independent FP32-accumulator reference for the Target's B=1,H=16,Hkv=2,D=256 packed ABI.
#pragma once
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
using namespace AscendC;
class PackedAttentionReference {
    TPipe pipe;
    TBuf<TPosition::VECIN> q16, row16, mask16;
    TBuf<TPosition::VECCALC> q32, row32, prod, reduceWork, dotBuf, scores, acc;
    TBuf<TPosition::VECOUT> y16;
    GlobalTensor<half> q,k,v,mask,y;
    GlobalTensor<int32_t> pages;
    GlobalTensor<int64_t> qLen,allLen;
    template<HardEvent E> __aicore__ inline void sync() {
        TEventID e=static_cast<TEventID>(pipe.FetchEventID(E)); SetFlag<E>(e); WaitFlag<E>(e);
    }
  public:
    __aicore__ inline void run(GM_ADDR qv,GM_ADDR kv,GM_ADDR vv,GM_ADDR mv,GM_ADDR pv,
                               GM_ADDR ql,GM_ADDR al,GM_ADDR out) {
        q.SetGlobalBuffer((__gm__ half*)qv); k.SetGlobalBuffer(ListTensorDesc(kv).GetDataPtr<half>(0));
        v.SetGlobalBuffer(ListTensorDesc(vv).GetDataPtr<half>(0)); mask.SetGlobalBuffer((__gm__ half*)mv);
        y.SetGlobalBuffer((__gm__ half*)out); pages.SetGlobalBuffer((__gm__ int32_t*)pv,64);
        qLen.SetGlobalBuffer((__gm__ int64_t*)ql,1); allLen.SetGlobalBuffer((__gm__ int64_t*)al,1);
        auto seq=static_cast<uint32_t>(qLen.GetValue(0));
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
