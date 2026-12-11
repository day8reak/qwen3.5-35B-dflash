#include "kernel_operator.h"
#include "dynamic_quant.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void dynamic_quant(GM_ADDR x,GM_ADDR y,GM_ADDR scale,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(t,tiling);
    if(!TILING_KEY_IS(10))return;
    const uint32_t width=t.rowLen, block=GetBlockIdx(),heads=t.headCoreNum,per=t.rowPerHeadCore;
    const uint32_t rows=block<heads?per:per-1;
    const uint32_t base=block<heads?block*per:block*rows+heads;
    if (rows == 0) return;
    // Double-buffered tiles of 16384 elems: 2*(32 KiB half + 16 KiB int8 + 256 B scales) + 1 KiB scratch = 98 KiB <= 128 KiB.
    constexpr uint32_t elems=16384, maxRows=64;
    uint32_t perTile=elems/width;
    if (perTile == 0) perTile = 1;
    if (perTile > maxRows) perTile = maxRows;
    GlobalTensor<half> xs;GlobalTensor<int8_t> ys;GlobalTensor<float> ss;
    xs.SetGlobalBuffer((__gm__ half*)x+base*width);ys.SetGlobalBuffer((__gm__ int8_t*)y+base*width);ss.SetGlobalBuffer((__gm__ float*)scale+base);
    TPipe pipe;TBuf<TPosition::VECCALC> buf;pipe.InitBuffer(buf, 2 * elems * 3 + 7 * maxRows * 4);
    auto hxBase = buf.Get<half>();
    LocalTensor<half> hx[2] = {hxBase[0], hxBase[elems]};
    auto codesBase = hxBase[2 * elems].ReinterpretCast<int8_t>();
    LocalTensor<int8_t> codes[2] = {codesBase[0], codesBase[elems]};
    auto metaBase = codesBase[2 * elems].ReinterpretCast<float>();
    LocalTensor<float> scales[2] = {metaBase[0], metaBase[maxRows]};
    auto maxima = metaBase[2 * maxRows];
    auto half63 = metaBase[3 * maxRows];
    auto invbuf = metaBase[4 * maxRows];
    auto selector = metaBase[5 * maxRows].ReinterpretCast<uint32_t>();

    auto mp = (__ubuf__ float*)maxima.GetPhyAddr();
    auto hmp = (__ubuf__ half*)maxima.GetPhyAddr();
    auto cut = (__ubuf__ float*)half63.GetPhyAddr();
    auto ip = (__ubuf__ float*)invbuf.GetPhyAddr();
    auto sflags = (__ubuf__ uint32_t*)selector.GetPhyAddr();

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    {
        const uint32_t n0 = rows < perTile ? rows : perTile;
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(hx[0], xs[0], n0 * width);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    uint32_t iter = 0;
    for(uint32_t start=0;start<rows;start+=perTile, ++iter){
        const uint32_t slot = iter & 1;
        const uint32_t n = rows-start<perTile?rows-start:perTile;
        const uint32_t nextStart = start + perTile;
        if (nextStart < rows) {
            const uint32_t nextSlot = (iter + 1) & 1;
            const uint32_t nextN = rows - nextStart < perTile ? rows - nextStart : perTile;
            WaitFlag<HardEvent::V_MTE2>(nextSlot);
            DataCopy(hx[nextSlot], xs[nextStart * width], nextN * width);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        auto xp = (__ubuf__ half*)hx[slot].GetPhyAddr();
        auto op = (__ubuf__ int8_t*)codes[slot].GetPhyAddr();
        auto scaleP = (__ubuf__ uint32_t*)scales[slot].GetPhyAddr();
        const uint16_t n16 = static_cast<uint16_t>(n);
        const uint16_t width16 = static_cast<uint16_t>(width);

        __VEC_SCOPE__ {
            auto all=Reg::CreateMask<uint16_t,Reg::MaskPattern::ALL>();Reg::RegTensor<uint16_t> mask,raw,largest;
            Reg::Duplicate(mask,static_cast<uint16_t>(0x7fff),all);
            for(uint16_t r=0;r<n16;++r){
                Reg::Duplicate(largest,static_cast<uint16_t>(0),all);
                for(uint16_t j=0;j<width16;j+=128){
                    Reg::DataCopy(raw,(__ubuf__ uint16_t*)xp+r*width16+j);Reg::And(raw,raw,mask,all);Reg::Max(largest,largest,raw,all);
                }
                Reg::ReduceMax(raw,largest,all);Reg::DataCopy<uint16_t,Reg::StoreDist::DIST_FIRST_ELEMENT_B16>((__ubuf__ uint16_t*)hmp+r,raw,all);
            }
        }
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
            uint32_t nmask=n;auto active=Reg::UpdateMask<float>(nmask);
            Reg::RegTensor<half> h;Reg::RegTensor<float> maxFp,halfFp,sentinel;
            Reg::RegTensor<uint32_t> bits,m,E,signif,num,s6,s7,f6,f7,v,tmp,a,b,c,d,one,zero,hidden,
                q,rem,adj,scaleBits,expR,invBits,extra,flags,seed,minus,selected,sh;
            Reg::MaskReg positive,lowerShift,larger,eq,hasHalf63;
            Reg::Duplicate(hidden,8388608u,active);Reg::Duplicate(one,1u,active);Reg::Duplicate(zero,0u,active);
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(h,hmp);Reg::Cast<float,half,up>(maxFp,h,active);
            Reg::DataCopy(mp,maxFp,active);
            bits=(Reg::RegTensor<uint32_t>&)maxFp;
            Reg::Compare<uint32_t,CMPMODE::NE>(positive,bits,zero,active);
            Reg::ShiftRights(E,bits,static_cast<int16_t>(23),active);
            Reg::Duplicate(tmp,0x7fffffu,active);Reg::And(m,bits,tmp,active);Reg::Or(m,m,hidden,active);
            Reg::ShiftRights(signif,m,static_cast<int16_t>(13),active);
            Reg::Duplicate(tmp,2032u,active);Reg::Compare<uint32_t,CMPMODE::GE>(lowerShift,signif,tmp,active);
            Reg::ShiftLefts(s6,m,static_cast<int16_t>(6),active);Reg::ShiftLefts(s7,m,static_cast<int16_t>(7),active);
            Reg::Select(num,s6,s7,lowerShift);Reg::Adds(v,num,63u,active);
            Reg::ShiftRights(a,v,static_cast<int16_t>(7),active);Reg::ShiftRights(b,v,static_cast<int16_t>(14),active);
            Reg::ShiftRights(c,v,static_cast<int16_t>(21),active);Reg::ShiftRights(d,v,static_cast<int16_t>(28),active);
            Reg::Add(q,a,b,active);Reg::Add(q,q,c,active);Reg::Add(q,q,d,active);
            Reg::ShiftLefts(tmp,q,static_cast<int16_t>(7),active);Reg::Sub(tmp,tmp,q,active);Reg::Sub(rem,v,tmp,active);
            Reg::ShiftRights(adj,rem,static_cast<int16_t>(7),active);Reg::Add(adj,adj,rem,active);Reg::Adds(adj,adj,1u,active);
            Reg::ShiftRights(adj,adj,static_cast<int16_t>(7),active);Reg::Add(q,q,adj,active);
            Reg::Duplicate(f6,6u,active);Reg::Duplicate(f7,7u,active);Reg::Select(sh,f6,f7,lowerShift);Reg::Sub(expR,E,sh,active);
            Reg::ShiftLefts(expR,expR,static_cast<int16_t>(23),active);Reg::Sub(tmp,q,hidden,active);Reg::Add(scaleBits,expR,tmp,active);
            Reg::Select(scaleBits,scaleBits,zero,positive);Reg::DataCopy(scaleP,scaleBits,active);
            Reg::ShiftLefts(tmp,q,static_cast<int16_t>(7),active);Reg::Sub(tmp,tmp,q,active);Reg::Sub(tmp,tmp,num,active);
            Reg::ShiftRights(extra,q,static_cast<int16_t>(18),active);
            Reg::Compare<int32_t,CMPMODE::GT>(hasHalf63,(Reg::RegTensor<int32_t>&)tmp,(Reg::RegTensor<int32_t>&)extra,active);
            Reg::Muls(halfFp,maxFp,0.5f,active);Reg::Duplicate(sentinel,-1.f,active);
            Reg::Select(halfFp,halfFp,sentinel,hasHalf63);Reg::DataCopy(cut,halfFp,active);
            Reg::Duplicate(tmp,127u,active);Reg::And(a,signif,tmp,active);Reg::ShiftRights(b,signif,static_cast<int16_t>(7),active);
            Reg::Add(a,a,b,active);Reg::Compare<uint32_t,CMPMODE::EQ>(eq,a,tmp,active);Reg::Select(flags,one,zero,eq);
            Reg::Select(flags,flags,one,positive);Reg::DataCopy(sflags,flags,active);
            Reg::Duplicate(a,2032u,active);Reg::Duplicate(b,4064u,active);Reg::Compare<uint32_t,CMPMODE::LE>(lowerShift,signif,a,active);
            Reg::Select(seed,a,b,lowerShift);Reg::Sub(rem,seed,signif,active);Reg::Duplicate(q,1u,active);
            for(uint16_t bit=0;bit<23;++bit){
                Reg::ShiftLefts(rem,rem,static_cast<int16_t>(1),active);
                Reg::Compare<uint32_t,CMPMODE::GE>(larger,rem,signif,active);Reg::Sub(minus,rem,signif,active);Reg::Select(rem,minus,rem,larger);
                Reg::Select(selected,one,zero,larger);Reg::ShiftLefts(q,q,static_cast<int16_t>(1),active);Reg::Or(q,q,selected,active);
            }
            Reg::ShiftLefts(rem,rem,static_cast<int16_t>(1),active);Reg::Compare<uint32_t,CMPMODE::GT>(larger,rem,signif,active);
            Reg::Select(adj,one,zero,larger);Reg::Add(q,q,adj,active);
            Reg::Duplicate(a,260u,active);Reg::Duplicate(b,259u,active);Reg::Select(expR,a,b,lowerShift);Reg::Sub(expR,expR,E,active);
            Reg::ShiftLefts(expR,expR,static_cast<int16_t>(23),active);Reg::Sub(tmp,q,hidden,active);Reg::Add(invBits,expR,tmp,active);
            Reg::Select(invBits,invBits,zero,positive);Reg::DataCopy((__ubuf__ uint32_t*)ip,invBits,active);
        }
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait floorInt={Reg::RegLayout::UNKNOWN,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_FLOOR};
            static constexpr Reg::CastTrait toFloat={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait nearest={Reg::RegLayout::UNKNOWN,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
            Reg::RegTensor<float> a,inv,one,limit,only63,m63,fp,mag,ratio,lo,hi,mid,lhs,rhs,value,negative,zero;
            Reg::RegTensor<int32_t> q;Reg::RegTensor<half> h;Reg::RegTensor<float> hp,hm,cv,negcv;
            Reg::MaskReg gt,eq,except,sign;uint32_t lanes=64;auto bytes=Reg::UpdateMask<uint8_t>(lanes);
            Reg::Duplicate(one,1.f,all);Reg::Duplicate(limit,127.f,all);Reg::Duplicate(m63,63.f,all);Reg::Duplicate(zero,0.f,all);
            for(uint16_t r=0;r<n16;++r){
                Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(a,mp+r);Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(only63,cut+r);
                Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(inv,ip+r);
                Reg::Muls(hp,a,0.5f,all);Reg::Neg(hm,hp,all);
                Reg::Compare<float,CMPMODE::EQ>(eq,hp,only63,all);
                Reg::Duplicate(cv,64.f,all);Reg::Select(cv,m63,cv,eq);Reg::Neg(negcv,cv,all);
                if(!sflags[r]){
                    for(uint16_t j=0;j<width16;j+=64){
                        Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(h,xp+r*width16+j);
                        Reg::Cast<float,half,up>(fp,h,all);Reg::Mul(value,fp,inv,all);
                        Reg::Compare<float,CMPMODE::EQ>(eq,fp,hp,all);Reg::Select(value,cv,value,eq);
                        Reg::Compare<float,CMPMODE::EQ>(eq,fp,hm,all);Reg::Select(value,negcv,value,eq);
                        Reg::Cast<int32_t,float,nearest>(q,value,all);
                        Reg::Pack((Reg::RegTensor<uint16_t>&)q,(Reg::RegTensor<uint32_t>&)q);
                        Reg::Pack((Reg::RegTensor<uint8_t>&)q,(Reg::RegTensor<uint16_t>&)q);
                        Reg::DataCopy(op+r*width16+j,(Reg::RegTensor<int8_t>&)q,bytes);
                    }
                    continue;
                }
                for(uint16_t j=0;j<width16;j+=64){
                    Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(h,xp+r*width16+j);Reg::Cast<float,half,up>(fp,h,all);Reg::Abs(mag,fp,all);
                    Reg::Mul(ratio,mag,inv,all);Reg::Cast<int32_t,float,floorInt>(q,ratio,all);Reg::Cast<float,int32_t,toFloat>(lo,q,all);
                    Reg::Adds(hi,lo,1.f,all);Reg::Adds(mid,lo,0.5f,all);
                    Reg::Muls(lhs,mag,127.f,all);Reg::Mul(rhs,mid,a,all);
                    Reg::Compare<float,CMPMODE::GT>(gt,lhs,rhs,all);Reg::Compare<float,CMPMODE::EQ>(eq,lhs,rhs,all);
                    Reg::Select(value,hi,lo,gt);Reg::Select(value,mid,value,eq);
                    Reg::Compare<float,CMPMODE::EQ>(except,mag,only63,all);Reg::Select(value,m63,value,except);
                    Reg::Neg(negative,value,all);Reg::Compare<float,CMPMODE::LT>(sign,fp,zero,all);Reg::Select(value,negative,value,sign);
                    Reg::Cast<int32_t,float,nearest>(q,value,all);
                    Reg::Pack((Reg::RegTensor<uint16_t>&)q,(Reg::RegTensor<uint32_t>&)q);
                    Reg::Pack((Reg::RegTensor<uint8_t>&)q,(Reg::RegTensor<uint16_t>&)q);
                    Reg::DataCopy(op+r*width16+j,(Reg::RegTensor<int8_t>&)q,bytes);
                }
            }
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(ys[start*width], codes[slot], n*width);
        DataCopyExtParams sp{1, static_cast<uint32_t>(n*4), 0, 0, 0};
        DataCopyPad(ss[start], scales[slot], sp);
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    PipeBarrier<PIPE_ALL>();
}
