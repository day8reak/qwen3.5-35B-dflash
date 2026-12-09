#pragma once
#include "kernel_operator.h"
using namespace AscendC;
__simd_vf__ inline void reorder_tile(__ubuf__ uint16_t *out,__ubuf__ uint16_t *in,__ubuf__ uint16_t *perm) {
    Reg::RegTensor<uint16_t> idx,x;auto all=Reg::CreateMask<uint16_t>();Reg::LoadAlign(idx,perm);
    for(uint16_t t=0;t<16;++t)for(uint16_t h=0;h<2;++h) {
        Reg::Gather(x,in+(h*128+t)*16,idx,all);Reg::StoreAlign(out+t*256+h*128,x,all);
    }
}
