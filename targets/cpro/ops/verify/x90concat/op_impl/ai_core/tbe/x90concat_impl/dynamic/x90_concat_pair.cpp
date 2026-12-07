#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t kTile = 2048;
__aicore__ inline void CopyRow(LocalTensor<uint16_t> buf, GlobalTensor<uint16_t> src, GlobalTensor<uint16_t> dst, uint32_t n, bool aligned) {
    for (uint32_t pos = 0; pos < n; pos += kTile) {
        uint32_t count = n-pos < kTile ? n-pos : kTile;
        if (aligned && (count & 15) == 0) {
            DataCopy(buf, src[pos], count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dst[pos], buf, count);
        } else {
            DataCopyExtParams param{1, count * 2, 0, 0, 0};
            DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
            DataCopyPad(buf, src[pos], param, pad);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(dst[pos], buf, param);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
}
extern "C" __global__ __aicore__ void x90_concat_pair(GM_ADDR left, GM_ADDR right, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    GlobalTensor<uint16_t> a,b,d;
    a.SetGlobalBuffer((__gm__ uint16_t*)left);
    b.SetGlobalBuffer((__gm__ uint16_t*)right);
    d.SetGlobalBuffer((__gm__ uint16_t*)y);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 3*kTile*2);
    auto buf=ub.Get<uint16_t>();
    const uint32_t al=cfg.leftWords, bl=cfg.rightWords, width=al+bl;
    const bool narrow=((al|bl)&15) != 0 && width <= kTile/16;
    uint32_t r=0;
    if (narrow) {
        auto av=buf, bv=buf[kTile], joined=buf[2*kTile];
        for (; r+16<=cfg.rows; r+=16) {
            DataCopy(av, a[r*al], 16*al);
            DataCopy(bv, b[r*bl], 16*bl);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t row=0;row<16;++row) {
                for (uint32_t i=0;i<al;++i) joined.SetValue(row*width+i,av.GetValue(row*al+i));
                for (uint32_t i=0;i<bl;++i) joined.SetValue(row*width+al+i,bv.GetValue(row*bl+i));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(d[r*width], joined, 16*width);
            PipeBarrier<PIPE_ALL>();
        }
    }
    for (;r<cfg.rows;++r) {
        CopyRow(buf,a[r*al],d[r*width],al,((r*al|r*width)&15)==0);
        CopyRow(buf,b[r*bl],d[r*width+al],bl,((r*bl|(r*width+al))&15)==0);
    }
}
