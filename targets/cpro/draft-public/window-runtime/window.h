#pragma once
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { DF192_ROWS=16,DF192_WIDTH=16384,DF192_HEADS=8,DF192_CAP=192,DF192_DIM=128 };
/* The original PackDraftFeaturesC16 maps a 4x4 patch per source token. */
static inline void window_pack(const uint16_t *source,uint16_t *dest,unsigned valid) {
    assert(valid<=DF192_ROWS);
    for(unsigned c=0;c<1024;c++)for(unsigned ty=0;ty<4;ty++)for(unsigned tx=0;tx<4;tx++) {
        unsigned row=ty*4+tx;
        for(unsigned y=0;y<4;y++) {
            uint16_t *dst=dest+((c*16+ty*4+y)*16+tx*4);
            if(row<valid)memcpy(dst,source+row*DF192_WIDTH+c*16+y*4,8);
            else memset(dst,0,8);
        }
    }
}
static inline void window_shift(uint16_t *bank,unsigned prior,unsigned drop) {
    assert(drop<=prior && prior<=DF192_CAP);
    for(unsigned h=0;h<DF192_HEADS;h++) {
        uint16_t *head=bank+h*DF192_CAP*DF192_DIM;
        memmove(head,head+drop*DF192_DIM,(prior-drop)*DF192_DIM*2);
        memset(head+(prior-drop)*DF192_DIM,0,(DF192_CAP-prior+drop)*DF192_DIM*2);
    }
}
static inline void window_commit(uint16_t *past,const uint16_t *present,unsigned start,unsigned valid) {
    assert(start+valid<=DF192_CAP);
    for(unsigned h=0;h<DF192_HEADS;h++) {
        size_t offset=(h*DF192_CAP+start)*DF192_DIM;
        memcpy(past+offset,present+offset,valid*DF192_DIM*2);
    }
}
