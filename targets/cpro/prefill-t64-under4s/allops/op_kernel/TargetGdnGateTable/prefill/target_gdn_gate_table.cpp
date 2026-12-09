#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void target_gdn_gate_table(GM_ADDR core,GM_ADDR gamma,GM_ADDR gate,GM_ADDR tablePtr,GM_ADDR output,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(data,tiling);
    constexpr uint32_t H=128,tile=7680;
    uint32_t words=data.rows*H;
    GlobalTensor<half> xg,zg,gg,yg;GlobalTensor<float> table;
    xg.SetGlobalBuffer((__gm__ half*)core);zg.SetGlobalBuffer((__gm__ half*)gate);
    gg.SetGlobalBuffer((__gm__ half*)gamma);yg.SetGlobalBuffer((__gm__ half*)output);
    table.SetGlobalBuffer((__gm__ float*)tablePtr);
    TPipe pipe;TBuf<TPosition::VECCALC> store;pipe.InitBuffer(store,16384*4+tile*8+H*2);
    auto lookup=store.Get<float>();auto silu=lookup[16384];auto xf=silu[tile].ReinterpretCast<half>();
    auto zf=xf[tile];auto gf=zf[tile];DataCopy(gf,gg,H);PipeBarrier<PIPE_ALL>();
    for(uint32_t off=0;off<words;off+=tile){
        uint32_t n=words-off<tile?words-off:tile;
        DataCopy(xf,xg[off],n);DataCopy(zf,zg[off],n);PipeBarrier<PIPE_ALL>();
        auto keys=(__ubuf__ uint16_t*)zf.GetPhyAddr();
        auto result=(__ubuf__ float*)silu.GetPhyAddr();
        auto base=(__ubuf__ float*)lookup.GetPhyAddr();
        for(uint32_t page=0;page<4;++page){
            DataCopy(lookup,table[page*16384],16384);
            PipeBarrier<PIPE_ALL>();
            __VEC_SCOPE__ {
                constexpr uint32_t width=GetVecLen()/sizeof(float);
                Reg::RegTensor<uint16_t> narrow;
                Reg::RegTensor<uint32_t> index,idxMask,actualPage,pageReg,mapped;
                Reg::RegTensor<float> piece,old;
                Reg::Duplicate(idxMask,16383u);Reg::Duplicate(pageReg,page);
                uint32_t rem=n;
                for(uint16_t block=0;block<(n+width-1)/width;++block){
                    Reg::MaskReg mask=Reg::UpdateMask<float>(rem),take;
                    Reg::DataCopy<uint16_t,Reg::LoadDist::DIST_UNPACK_B16>(narrow,keys+block*width);
                    static constexpr Reg::CastTrait ext={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
                    Reg::Cast<uint32_t,uint16_t,ext>(index,narrow,mask);
                    Reg::And(mapped,index,idxMask,mask);
                    Reg::ShiftRights(actualPage,index,static_cast<int16_t>(14),mask);
                    Reg::Compare<uint32_t,CMPMODE::EQ>(take,actualPage,pageReg,mask);
                    Reg::Gather(piece,base,mapped,mask);
                    if(page){Reg::DataCopy(old,result+block*width);Reg::Select(piece,piece,old,take);}
                    Reg::DataCopy(result+block*width,piece,mask);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }

        auto xp=(__ubuf__ half*)xf.GetPhyAddr();auto gp=(__ubuf__ half*)gf.GetPhyAddr();
        auto sp=(__ubuf__ float*)silu.GetPhyAddr();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait down={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
            Reg::MaskReg all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
            uint32_t two=2;Reg::MaskReg pairMask=Reg::UpdateMask<float>(two);
            Reg::RegTensor<float> ga,gb,a,b,sa,sb,ra,rb,even,odd,scale,ones,za,zb;
            Reg::RegTensor<half> raw;
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,gp);Reg::Cast<float,half,up>(ga,raw,all);
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,gp+64);Reg::Cast<float,half,up>(gb,raw,all);
            Reg::Duplicate(ones,1.f,all);
            for(uint16_t row=0;row<n/128;++row){
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,xp+row*128);Reg::Cast<float,half,up>(a,raw,all);
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(raw,xp+row*128+64);Reg::Cast<float,half,up>(b,raw,all);
                Reg::Mul(sa,a,a,all);Reg::Mul(sb,b,b,all);Reg::ReduceSum(ra,sa,all);Reg::ReduceSum(rb,sb,all);
                Reg::Interleave(even,odd,ra,rb);Reg::ReduceSum(ra,even,pairMask);Reg::Duplicate(scale,ra,all);
                Reg::Muls(scale,scale,1.0f/128,all);Reg::Adds(scale,scale,0.000001f,all);
                Reg::Sqrt(scale,scale,all);Reg::Div(scale,ones,scale,all);
                Reg::DataCopy(za,sp+row*128);Reg::DataCopy(zb,sp+row*128+64);
                Reg::Mul(a,a,scale,all);Reg::Mul(b,b,scale,all);Reg::Mul(a,a,ga,all);Reg::Mul(b,b,gb,all);
                Reg::Mul(a,a,za,all);Reg::Mul(b,b,zb,all);
                Reg::Cast<half,float,down>(raw,a,all);Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(xp+row*128,raw,all);
                Reg::Cast<half,float,down>(raw,b,all);Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(xp+row*128+64,raw,all);
            }
        }
        PipeBarrier<PIPE_ALL>();DataCopy(yg[off],xf,n);PipeBarrier<PIPE_ALL>();
    }
}
