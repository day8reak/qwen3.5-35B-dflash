#include "x90_routed_gmm_core.h"
extern "C" __global__ __aicore__ void x90_routed_gmm_fp32(GM_ADDR x,GM_ADDR w,GM_ADDR scale,GM_ADDR counts,GM_ADDR tokens,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(t,tiling);
    if(t.k==2048){ExpertTile<2048,1024,1024> op;op.run(x,w,scale,counts,tokens,y,nullptr,t.m);}
    else {ExpertTile<512,2048,1024> op;op.run(x,w,scale,counts,tokens,y,nullptr,t.m);}
}
