#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t kTile = 2048;
template<unsigned width,unsigned left>
__simd_vf__ inline void MakeIndices(__ubuf__ uint32_t *output,uint32_t rows) {
    constexpr uint32_t lanes=GetVecLen()/sizeof(uint32_t);
    constexpr uint32_t magic=((1u<<20)+width-1)/width;
    Reg::RegTensor<uint32_t> factor,w,l,r,base;
    auto all=Reg::CreateMask<uint32_t>();
    Reg::Duplicate(factor,magic,all);Reg::Duplicate(w,width,all);Reg::Duplicate(l,left,all);
    Reg::Duplicate(r,width-left,all);Reg::Duplicate(base,rows*left-left,all);
    uint32_t remaining=rows*width;
    for(uint16_t j=0;j<(rows*width+lanes-1)/lanes;j++){
        Reg::RegTensor<uint32_t> i,wide,row,col,aa,bb,indices;
        Reg::Arange((Reg::RegTensor<int32_t>&)i,static_cast<int32_t>(j*lanes));
        auto live=Reg::UpdateMask<uint32_t>(remaining);
        Reg::Mul(wide,i,factor,live);Reg::ShiftRights(row,wide,(int16_t)20,live);
        Reg::Mul(wide,row,w,live);Reg::Sub(col,i,wide,live);
        Reg::Mul(aa,row,l,live);Reg::Mul(bb,row,r,live);Reg::Add(bb,bb,base,live);
        Reg::MaskReg isLeft;Reg::CompareScalar<uint32_t,CMPMODE::LT>(isLeft,col,static_cast<uint32_t>(left),live);
        Reg::Select(indices,aa,bb,isLeft);Reg::Add(indices,indices,col,live);Reg::Add(indices,indices,indices,live);
        Reg::StoreAlign(output+j*lanes,indices,live);
    }
}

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
    pipe.InitBuffer(ub, 64*1024);
    auto buf=ub.Get<uint16_t>();
    const uint32_t al=cfg.leftWords, bl=cfg.rightWords, width=al+bl;
    // For block-aligned inputs the DMA engine can interleave full rows in UB.
    // Both source strides are zero. The destination stride skips the other half-row.
    if (((al | bl) & 15u) == 0 && width <= 16384 && cfg.rows > 1) {
        const uint32_t cap = 32768u / width;
        for (uint32_t first = 0; first < cfg.rows; first += cap) {
            uint32_t n = cfg.rows - first;
            if (n > cap) n = cap;
            DataCopyParams leftTransfer{static_cast<uint16_t>(n),static_cast<uint16_t>(al/16),0,static_cast<uint16_t>(bl/16)};
            DataCopyParams rightTransfer{static_cast<uint16_t>(n),static_cast<uint16_t>(bl/16),0,static_cast<uint16_t>(al/16)};
            DataCopy(buf,a[first*al],leftTransfer);
            DataCopy(buf[al],b[first*bl],rightTransfer);
            PipeBarrier<PIPE_ALL>();
            DataCopy(d[first*width],buf,n*width);
            PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    const bool narrow=((al|bl)&15) != 0 && width <= kTile/16;
    uint32_t r=0;
    if (narrow && cfg.rows>=16) {
        // Read complete aligned groups. Byte offsets preserve the exact original FP16/FP32 bit pattern.
        constexpr uint32_t capacity = 8192;
        auto source=buf, joined=buf[capacity];
        auto index=buf[capacity*2].ReinterpretCast<uint32_t>();
        uint32_t rows = ((capacity/width)/16)*16;
        if (rows>cfg.rows) rows=(cfg.rows/16)*16;
        const uint32_t leftSize=rows*al;
        if(al==4 && width==5) {
            MakeIndices<5,4>((__ubuf__ uint32_t*)index.GetPhyAddr(),rows);
        } else if(al==4 && width==68) {
            MakeIndices<68,4>((__ubuf__ uint32_t*)index.GetPhyAddr(),rows);
        } else {
        for(uint32_t i=0;i<rows*width;++i) {
            uint32_t row=i/width,col=i%width;
            index.SetValue(i,2*(col<al ? row*al+col : leftSize+row*bl+(col-al)));
        }
        }
        PipeBarrier<PIPE_ALL>();
        for (;r+rows<=cfg.rows;r+=rows) {
            DataCopy(source,a[r*al],leftSize);
            DataCopy(source[leftSize],b[r*bl],rows*bl);
            PipeBarrier<PIPE_ALL>();
            Gather(joined,source,index,0,rows*width);
            PipeBarrier<PIPE_ALL>();
            DataCopy(d[r*width],joined,rows*width);
            PipeBarrier<PIPE_ALL>();
        }
    }
    for (;r<cfg.rows;++r) {
        CopyRow(buf,a[r*al],d[r*width],al,((r*al|r*width)&15)==0);
        CopyRow(buf,b[r*bl],d[r*width+al],bl,((r*bl|(r*width+al))&15)==0);
    }
}
