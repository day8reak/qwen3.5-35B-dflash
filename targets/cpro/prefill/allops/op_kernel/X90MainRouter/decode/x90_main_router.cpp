#include "kernel_operator.h"
using namespace AscendC;
struct SelectEight {
    LocalTensor<float> logits;
    LocalTensor<int32_t> ids;
    __aicore__ inline int id(int i){ return ids.GetValue(i); }
    __aicore__ inline bool before(int i,int j){return logits.GetValue(id(i))>logits.GetValue(id(j));}
    __aicore__ inline void swap(int i,int j){const int save=id(i); ids.SetValue(i,id(j));ids.SetValue(j,save);}
    __aicore__ inline void insertion(int first,int last){
        for(int i=first+1;i<last;++i){int j=i;while(j>first && before(j,j-1)){swap(j,j-1);--j;}}
    }
    __aicore__ inline void adjust(int first,int hole,int len,int value){
        const int top=hole; int child=hole;
        while(child<(len-1)/2){child=2*(child+1);if(before(first+child,first+child-1))--child;
            ids.SetValue(first+hole,id(first+child));hole=child;}
        if((len&1)==0 && child==(len-2)/2){child=2*(child+1)-1;ids.SetValue(first+hole,id(first+child));hole=child;}
        while(hole>top){int parent=(hole-1)/2;if(!(logits.GetValue(id(first+parent))>logits.GetValue(value)))break;
            ids.SetValue(first+hole,id(first+parent));hole=parent;}
        ids.SetValue(first+hole,value);
    }
    __aicore__ inline void rareHeap(int first,int last){
        int len=8-first;
        for(int parent=len/2-1;parent>=0;--parent)adjust(first,parent,len,id(first+parent));
        for(int i=8;i<last;++i){if(before(i,first)){int v=id(i);ids.SetValue(i,id(first));adjust(first,0,len,v);}}
        swap(first,7);
    }
    __aicore__ inline void run(){
        for(int i=0;i<256;++i)ids.SetValue(i,i);
        int first=0,last=256;int depth=16;
        while(last-first>3){
            if(depth--==0){rareHeap(first,last);first=last;break;}
            int a=first+1,b=first+(last-first)/2,c=last-1;
            int median=before(a,b)?(before(b,c)?b:(before(a,c)?c:a)):(before(a,c)?a:(before(b,c)?c:b));
            swap(first,median);int l=first+1,r=last;
            while(true){while(before(l,first))++l;--r;while(before(first,r))--r;if(l>=r)break;swap(l,r);++l;}
            if(l<=7)first=l;else last=l;
        }
        insertion(first,last);insertion(0,7);
    }
};
extern "C" __global__ __aicore__ void x90_main_router(GM_ADDR input, GM_ADDR scores, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling){
    GET_TILING_DATA(config,tiling);
    GlobalTensor<half> x;GlobalTensor<uint32_t> y;GlobalTensor<int32_t> indexes;
    x.SetGlobalBuffer((__gm__ half*)input);y.SetGlobalBuffer((__gm__ uint32_t*)scores);indexes.SetGlobalBuffer((__gm__ int32_t*)indices);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf,8192);
    auto fp=buf.Get<float>();auto hx=fp[256].ReinterpretCast<half>();auto ids=fp[512].ReinterpretCast<int32_t>();auto norm=fp[768];auto quot=fp[800];auto halfOut=fp[832].ReinterpretCast<half>();auto packed=halfOut.ReinterpretCast<uint32_t>();
    for(uint32_t row=0;row<config.rows;++row){
        DataCopy(hx,x[row*256],256);PipeBarrier<PIPE_ALL>();Cast(fp,hx,RoundMode::CAST_NONE,256);PipeBarrier<PIPE_ALL>();
        SelectEight pick{fp,ids};pick.run();PipeBarrier<PIPE_ALL>();
        DataCopy(indexes[row*8],ids,8);PipeBarrier<PIPE_ALL>();
        float max=fp.GetValue(ids.GetValue(0));
        for(int i=0;i<8;++i)norm.SetValue(i,fp.GetValue(ids.GetValue(i))-max);
        PipeBarrier<PIPE_ALL>();Exp(quot,norm,8);PipeBarrier<PIPE_ALL>();
        float den=0.0f;for(int i=0;i<8;++i)den+=quot.GetValue(i);
        for(int i=0;i<8;++i)norm.SetValue(i,den);
        PipeBarrier<PIPE_ALL>();Div(quot,quot,norm,8);PipeBarrier<PIPE_V>();Cast(halfOut,quot,RoundMode::CAST_RINT,8);PipeBarrier<PIPE_ALL>();
        for(int i=0;i<4;++i)y.SetValue(row*4+i,packed.GetValue(i));PipeBarrier<PIPE_ALL>();
    }
}
