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
// Match the range reduction and single-round polynomial in the AVX2 SLEEF expf
// used by ATen FP32 softmax. The caller subtracts the maximum for each row.
__aicore__ inline float RouterExp(float x) {
    if (x < -104.0f) return 0.0f;
    float scaled = x * 1.4426950216293335f;
    int n = static_cast<int>(scaled);
    float fraction = scaled - static_cast<float>(n);
    if (fraction < -0.5f || (fraction == -0.5f && (n & 1))) --n;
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
        // Match the full-vocabulary FP32 softmax, then renormalize the selected eight probabilities.
        auto row_exp = fp[1024];
        auto lane_sum = fp[1344];
        auto one = fp[1376];
        auto denominator = fp[1408];
        auto inverse = fp[1440];
        Adds(row_exp, fp, -max, 256);
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
        for (int k = 0; k < 256; ++k) {
            row_exp.SetValue(k, RouterExp(row_exp.GetValue(k)));
        }
        PipeBarrier<PIPE_ALL>();
        Duplicate(lane_sum, 0.0f, 8);
        for (int i = 0; i < 256; i += 8) {
            Add(lane_sum, lane_sum, row_exp[i], 8);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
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
        for (int i = 0; i < 8; ++i) norm.SetValue(i, row_exp.GetValue(ids.GetValue(i)));
        PipeBarrier<PIPE_ALL>();
        Mul(quot, norm, inverse, 8);
        PipeBarrier<PIPE_ALL>();
        float selected_mass = 0.0f;
        for (int i = 0; i < 8; ++i) selected_mass += quot.GetValue(i);
        Duplicate(denominator, selected_mass, 8);
        PipeBarrier<PIPE_V>();
        Div(quot, quot, denominator, 8);
        PipeBarrier<PIPE_V>();
        Cast(halfOut, quot, RoundMode::CAST_RINT, 8);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<4;++i)y.SetValue(row*4+i,packed.GetValue(i));PipeBarrier<PIPE_ALL>();
    }
}
