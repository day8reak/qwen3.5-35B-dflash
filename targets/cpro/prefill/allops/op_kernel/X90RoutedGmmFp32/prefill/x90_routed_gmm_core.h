#pragma once
#include "kernel_operator.h"
using namespace AscendC;
namespace {
// Fused 1-row gate/up dequant + FP16-rounded SwiGLU + absmax + INT8 quantization in a single register pass.
// Matches post() -> ExpertSwiGlu() -> Normalize() rounding boundaries while eliminating 2 UB round-trips.
__simd_vf__ inline void FusedUpRow(__ubuf__ int32_t* dp, __ubuf__ float* sp, __ubuf__ float* tokenPtr,
                                   __ubuf__ half* roundedTmp, __ubuf__ int8_t* outCodes, __ubuf__ float* outScale) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> token, maxFp, zero;
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tokenPtr);
    Reg::Duplicate(maxFp, 0.0f, all);
    Reg::Duplicate(zero, 0.0f, all);
    for (uint16_t j = 0; j < 512; j += 64) {
        Reg::RegTensor<float> scale, term, gateSum, upSum, gate, up, denom, act, actF, absAct;
        Reg::RegTensor<int32_t> dot;
        Reg::RegTensor<half> hGate, hUp, hAct;
        // Gate (cols 0..511)
        Reg::DataCopy(scale, sp + j);
        Reg::DataCopy(dot, dp + j);
        Reg::Cast<float, int32_t, i2f>(term, dot, all);
        Reg::Mul(gateSum, term, scale, all);
        for (uint16_t g = 1; g < 8; ++g) {
            Reg::DataCopy(scale, sp + g * 1024 + j);
            Reg::DataCopy(dot, dp + g * 1024 + j);
            Reg::Cast<float, int32_t, i2f>(term, dot, all);
            Reg::Mul(term, term, scale, all);
            Reg::Add(gateSum, gateSum, term, all);
        }
        Reg::Mul(gateSum, gateSum, token, all);
        Reg::Cast<half, float, f2h>(hGate, gateSum, all);
        Reg::Cast<float, half, promote>(gate, hGate, all);
        // Up (cols 512..1023)
        Reg::DataCopy(scale, sp + 512 + j);
        Reg::DataCopy(dot, dp + 512 + j);
        Reg::Cast<float, int32_t, i2f>(term, dot, all);
        Reg::Mul(upSum, term, scale, all);
        for (uint16_t g = 1; g < 8; ++g) {
            Reg::DataCopy(scale, sp + g * 1024 + 512 + j);
            Reg::DataCopy(dot, dp + g * 1024 + 512 + j);
            Reg::Cast<float, int32_t, i2f>(term, dot, all);
            Reg::Mul(term, term, scale, all);
            Reg::Add(upSum, upSum, term, all);
        }
        Reg::Mul(upSum, upSum, token, all);
        Reg::Cast<half, float, f2h>(hUp, upSum, all);
        Reg::Cast<float, half, promote>(up, hUp, all);
        // SwiGLU(gate) * up -> FP16 round + running absmax
        Reg::Muls(denom, gate, -1.0f, all);
        Reg::Exp(denom, denom, all);
        Reg::Adds(denom, denom, 1.0f, all);
        Reg::Div(act, gate, denom, all);
        Reg::Mul(act, act, up, all);
        Reg::Cast<half, float, f2h>(hAct, act, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(roundedTmp + j, hAct, all);
        Reg::Cast<float, half, promote>(actF, hAct, all);
        Reg::Abs(absAct, actF, all);
        Reg::Max(maxFp, maxFp, absAct, all);
    }
    Reg::RegTensor<float> redMax, a, scOut, one, limit, den, inv;
    Reg::MaskReg positive;
    Reg::ReduceMax(redMax, maxFp, all);
    Reg::Duplicate(a, redMax, all);
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(limit, 127.0f, all);
    Reg::Muls(scOut, a, 1.0f / 127.0f, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outScale, scOut, all);
    Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
    Reg::Select(den, a, one, positive);
    Reg::Div(inv, limit, den, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t j = 0; j < 512; j += 64) {
        Reg::RegTensor<half> v;
        Reg::RegTensor<float> fp, val;
        Reg::RegTensor<int32_t> q;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(v, roundedTmp + j);
        Reg::Cast<float, half, promote>(fp, v, all);
        Reg::Mul(val, fp, inv, all);
        Reg::Cast<int32_t, float, nearest>(q, val, all);
        Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
        Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
        Reg::DataCopy(outCodes + j, (Reg::RegTensor<int8_t>&)q, bytes);
    }
}

__simd_vf__ inline void ExpertSwiGlu(__ubuf__ half* interleaved, __ubuf__ half* output,
                                    uint16_t rows) {
    auto live = Reg::CreateMask<float>();
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                         Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    for (uint16_t row = 0; row < rows; ++row) {
        for (uint16_t col = 0; col < 512; col += 64) {
            Reg::RegTensor<half> gateHalf, upHalf, rounded;
            Reg::RegTensor<float> gate, up, denominator, activated;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(gateHalf, interleaved + row * 1024 + col);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(upHalf, interleaved + row * 1024 + 512 + col);
            Reg::Cast<float, half, promote>(gate, gateHalf, live);
            Reg::Cast<float, half, promote>(up, upHalf, live);
            Reg::Muls(denominator, gate, -1.f, live);
            Reg::Exp(denominator, denominator, live);
            Reg::Adds(denominator, denominator, 1.f, live);
            Reg::Div(activated, gate, denominator, live);
            Reg::Mul(activated, activated, up, live);
            Reg::Cast<half, float, nearest>(rounded, activated, live);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(output + row * 512 + col, rounded, live);
        }
    }
}

__simd_vf__ inline void Normalize(__ubuf__ half* act,__ubuf__ int8_t* codes,__ubuf__ float* scales,uint16_t rows) {
    auto allH=Reg::CreateMask<uint16_t>();auto all=Reg::CreateMask<float>();
    uint32_t lanes=64;auto bytes=Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait promote={Reg::RegLayout::ZERO,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait nearest={Reg::RegLayout::UNKNOWN,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
    Reg::RegTensor<uint16_t> clean;Reg::Duplicate(clean,uint16_t(0x7fff),allH);
    for(uint16_t r=0;r<rows;r++){
        Reg::RegTensor<uint16_t> bits,maximum,reduced;
        Reg::Duplicate(maximum,uint16_t(0),allH);
        for(uint16_t j=0;j<512;j+=128){
            Reg::DataCopy(bits,(__ubuf__ uint16_t*)act+r*512+j);Reg::And(bits,bits,clean,allH);Reg::Max(maximum,maximum,bits,allH);
        }
        Reg::ReduceMax(reduced,maximum,allH);
        Reg::RegTensor<half> v;Reg::RegTensor<float> a,scale,inv,one,limit,zero,den,fp,val;Reg::MaskReg positive;
        Reg::Duplicate((Reg::RegTensor<half>&)maximum,(Reg::RegTensor<half>&)reduced,allH);
        Reg::Cast<float,half,promote>(a,(Reg::RegTensor<half>&)maximum,all);
        Reg::Duplicate(one,1.f,all);Reg::Duplicate(zero,0.f,all);Reg::Duplicate(limit,127.f,all);
        Reg::Muls(scale,a,1.f/127.f,all);Reg::DataCopy<float,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scales+r,scale,all);
        Reg::Compare<float,CMPMODE::GT>(positive,a,zero,all);Reg::Select(den,a,one,positive);Reg::Div(inv,limit,den,all);
        for(uint16_t j=0;j<512;j+=64){
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(v,act+r*512+j);
            Reg::Cast<float,half,promote>(fp,v,all);Reg::Mul(val,fp,inv,all);
            Reg::RegTensor<int32_t> q;Reg::Cast<int32_t,float,nearest>(q,val,all);
            Reg::Pack((Reg::RegTensor<uint16_t>&)q,(Reg::RegTensor<uint32_t>&)q);
            Reg::Pack((Reg::RegTensor<uint8_t>&)q,(Reg::RegTensor<uint16_t>&)q);
            Reg::DataCopy(codes+r*512+j,(Reg::RegTensor<int8_t>&)q,bytes);
        }
    }
}

template<uint32_t K, uint32_t N, uint32_t W, bool FusedActivation = false>
class ExpertTile {
    static constexpr uint32_t G=K/256;
    static constexpr uint32_t subRows=8;
    static constexpr uint32_t sliceK=W==1024?128:256;
    TBuf<TPosition::VECCALC> work;
    TBuf<TPosition::A1> lhs,relay;
    TBuf<TPosition::B1> rhs;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    LocalTensor<float> acc, packedScale, tokens;
    LocalTensor<int32_t> dots,counts;
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> w;
    // ATC specializes this kernel for the scale dtype in the PyTorch graph.
    using ScaleStorage = DTYPE_SCALE;
    static constexpr bool compact = sizeof(ScaleStorage) == sizeof(float);
    GlobalTensor<ScaleStorage> scales;
    GlobalTensor<float> tokenGM;
    GlobalTensor<int32_t> countGM;
    GlobalTensor<half> y;
    TBuf<TPosition::VECCALC> activationWork;
    GlobalTensor<int8_t> outputCodes;
    GlobalTensor<float> outputScales;

    // The dequantization epilogue supplies one or two rows at a time. Keep their
    // INT8 codes and scales until all valid rows of this expert tile are ready.
    static constexpr uint32_t activationWidth = 512;
    static constexpr uint32_t tensorRows = 16;

    __aicore__ inline LocalTensor<int8_t> tileCodes() {
        auto scratch = activationWork.Get<half>();
        return scratch[2 * activationWidth].template ReinterpretCast<int8_t>();
    }

    __aicore__ inline void stageActivation(uint32_t offset, uint16_t rows, LocalTensor<half> interleaved) {
        auto rounded = activationWork.Get<half>();
        auto codes = tileCodes();
        auto scales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
        ExpertSwiGlu((__ubuf__ half*)interleaved.GetPhyAddr(), (__ubuf__ half*)rounded.GetPhyAddr(), rows);
        PipeBarrier<PIPE_V>();
        Normalize((__ubuf__ half*)rounded.GetPhyAddr(), (__ubuf__ int8_t*)codes[offset * activationWidth].GetPhyAddr(),
                  (__ubuf__ float*)scales[offset].GetPhyAddr(), rows);
        PipeBarrier<PIPE_V>();
    }

    static constexpr uint32_t relayRows =
        ((K == 2048 && N == W && compact) || (K == 512 && N == 2 * W && compact)) ? 28 : 16;

    __aicore__ inline void writeActivationTile(uint32_t row, uint32_t valid) {
        auto codes = tileCodes();
        auto scales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(outputCodes[row * activationWidth], codes, valid * activationWidth);
        DataCopyExtParams copy{1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0};
        DataCopyPad(outputScales[row], scales, copy);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    struct Tile {
        uint32_t expert;
        uint32_t row;
        uint32_t valid;
    };

    __aicore__ inline void activation(uint32_t row, uint32_t valid) {
        auto buf=lhs.Get<int8_t>();
        Nd2NzParams change{};
        change.ndNum=1;change.nValue=valid;change.dValue=K;
        change.srcDValue=K;change.dstNzC0Stride=16;change.dstNzNStride=1;
        DataCopy(buf,x[row*K],change);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(a.Get<int8_t>(),buf,{0,static_cast<uint8_t>(K/32),1,0,0,false,0});
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
    }
    template<bool overlap = false>
    __aicore__ inline void product(uint32_t expert, uint32_t col, uint32_t valid,
                                   uint32_t relayRow = 0, Tile previous = {}, uint32_t previousRelayRow = 0) {
        constexpr uint32_t steps=K/64;
        constexpr uint32_t slotBytes=64*W/2;
        auto ca=a.Get<int8_t>();auto cb=b.Get<uint8_t>();auto cc=c.Get<int32_t>();
        FixpipeParamsV220 fp{};fp.mSize=valid;fp.nSize=W;fp.srcStride=16;fp.dstStride=W;fp.quantPre=QuantMode_t::NoQuant;
        for(uint32_t t=0;t<=steps;++t) {
            if(t<steps) {
                uint32_t slot=t%2;
                if(t>=2)WaitFlag<HardEvent::M_MTE2>(slot+4);
                uint64_t pos=(uint64_t)expert*K*N/2+(uint64_t)t*64*N/2+col*32;
                LoadData(cb[slot*slotBytes],w[pos],{0,static_cast<uint8_t>(W/16),1,0,0,false,0});
                SetFlag<HardEvent::MTE2_M>(slot+4);
            }
            if(t) {
                uint32_t step=t-1,slot=step%2,g=step/4,bank=g%2;
                if(step%4==0 && g>=2)WaitFlag<HardEvent::FIX_M>(bank+2);
                WaitFlag<HardEvent::MTE2_M>(slot+4);
                mad_s8s4((__cc__ int32_t*)cc[bank*16*W].GetPhyAddr(),(__ca__ int8_t*)ca[step*64*16].GetPhyAddr(),
                    (__cb__ void*)cb[slot*slotBytes].GetPhyAddr(),0,16,64,W,0,false,false,step%4==0);
                SetFlag<HardEvent::M_MTE2>(slot+4);
                if(step%4==3) {
                    SetFlag<HardEvent::M_FIX>(bank+2);WaitFlag<HardEvent::M_FIX>(bank+2);
                    Fixpipe<int32_t,int32_t,CFG_ROW_MAJOR>(relay.Get<int32_t>()[(g*relayRows+relayRow)*W],cc[bank*16*W],fp);
                    SetFlag<HardEvent::FIX_M>(bank+2);
                    if constexpr (overlap) {
                        // Two K256 groups have been issued. The previous expert's
                        // completed L1 rows and its UB scales are private to VECTOR.
                        if (step == 7) post<true>(previous.expert, previous.row, previous.valid, 0, previousRelayRow);
                    }
                }
            }
        }
        WaitFlag<HardEvent::M_MTE2>(4);WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);WaitFlag<HardEvent::FIX_M>(3);
        PipeBarrier<PIPE_ALL>();
    }
    // Down weights store the two column panels of each K64 fragment adjacently.
    // Alternate L0B slots and L0C banks by output panel. Each bank still receives
    // its original four K64 terms in order before completing a K256 group.
    template<bool overlap = false>
    __aicore__ inline void downProduct(uint32_t expert, uint32_t valid,
                                       uint32_t relayRow = 0, Tile previous = {}, uint32_t previousRelayRow = 0) {
        constexpr uint32_t panels = 2;
        constexpr uint32_t fragmentBytes = 64 * W / 2;
        constexpr uint32_t fragments = (K / 64) * panels;
        auto matrixA = a.Get<int8_t>();
        auto matrixB = b.Get<uint8_t>();
        auto partial = c.Get<int32_t>();
        auto groups = relay.Get<int32_t>();
        const uint64_t origin = static_cast<uint64_t>(expert) * K * N / 2;
        FixpipeParamsV220 fix{};
        fix.mSize = valid;
        fix.nSize = W;
        fix.srcStride = 16;
        fix.dstStride = W;
        fix.quantPre = QuantMode_t::NoQuant;
        for (uint32_t issue = 0; issue <= fragments; ++issue) {
            if (issue < fragments) {
                const uint32_t slot = issue % panels;
                if (issue >= panels) WaitFlag<HardEvent::M_MTE2>(4 + slot);
                LoadData(matrixB[slot * fragmentBytes], w[origin + issue * fragmentBytes],
                         {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
                SetFlag<HardEvent::MTE2_M>(4 + slot);
            }
            if (issue == 0) continue;
            const uint32_t fragment = issue - 1;
            const uint32_t panel = fragment % panels;
            const uint32_t kStep = fragment / panels;
            const uint32_t group = kStep / 4;
            const bool first = kStep % 4 == 0;
            if (first && group != 0) WaitFlag<HardEvent::FIX_M>(2 + panel);
            WaitFlag<HardEvent::MTE2_M>(4 + panel);
            mad_s8s4((__cc__ int32_t*)partial[panel * 16 * W].GetPhyAddr(),
                     (__ca__ int8_t*)matrixA[kStep * 64 * 16].GetPhyAddr(),
                     (__cb__ void*)matrixB[panel * fragmentBytes].GetPhyAddr(),
                     0, 16, 64, W, 0, false, false, first);
            SetFlag<HardEvent::M_MTE2>(4 + panel);
            if (kStep % 4 == 3) {
                SetFlag<HardEvent::M_FIX>(2 + panel);
                WaitFlag<HardEvent::M_FIX>(2 + panel);
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(groups[((panel * G + group) * relayRows + relayRow) * W],
                                                         partial[panel * 16 * W], fix);
                SetFlag<HardEvent::FIX_M>(2 + panel);
            }
            if constexpr (overlap) {
                // Each prior panel has two completed K256 groups in separate
                // L1 rows. Issue its VECTOR work while this expert consumes L0B.
                if (fragment == 3 || fragment == 11) {
                    const uint32_t previousCol = fragment == 3 ? 0 : W;
                    post<true>(previous.expert, previous.row, previous.valid, previousCol, previousRelayRow);
                }
            }
        }
        for (uint32_t panel = 0; panel < panels; ++panel) {
            WaitFlag<HardEvent::M_MTE2>(4 + panel);
            WaitFlag<HardEvent::FIX_M>(2 + panel);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // Group dots retain their original INT32 precision in L1. The epilogue
    // visits each K256 group in order and casts only after the token scale.
    template<bool overlap = false>
    __aicore__ inline void post(uint32_t expert, uint32_t row, uint32_t valid,
                                uint32_t col, uint32_t relayRow = 0) {
        constexpr bool bothPanels = overlap && N == 2 * W;
        constexpr uint32_t scaleStride = bothPanels ? N : W;
        // The prior down expert has 32 KiB of full-column scales in UB. Seven
        // rows of two INT32 groups and seven FP16 output rows fit before tokens.
        constexpr uint32_t height = G == 8 ? (compact ? 2 : 1) : ((bothPanels && !compact) ? 7 : 8);
        constexpr uint32_t scaleWords = sizeof(ScaleStorage) / sizeof(float);
        constexpr uint32_t scalesPerLine = 32 / sizeof(ScaleStorage);
        auto scalesUB=work.Get<ScaleStorage>();
        auto dotUB=work.Get<int32_t>()[scaleWords*G*scaleStride];
        auto outUB=work.Get<float>()[G*(scaleWords*scaleStride+height*W)].template ReinterpretCast<half>();
        if constexpr (!overlap) {
            DataCopy(scalesUB,scales[(uint64_t)expert*G*N+col],
                     {static_cast<uint16_t>(G),static_cast<uint16_t>(W/scalesPerLine),static_cast<uint16_t>((N-W)/scalesPerLine),0});
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (FusedActivation && compact && K == 2048 && N == W && W == 1024) {
            auto codes = tileCodes();
            auto outScales = codes[tensorRows * activationWidth].template ReinterpretCast<float>();
            auto rounded = activationWork.Get<half>();
            auto invBuf = rounded[activationWidth].template ReinterpretCast<float>();
            auto sp = (__ubuf__ float*)scalesUB.GetPhyAddr();
            auto dp = (__ubuf__ int32_t*)dotUB.GetPhyAddr();
            auto rp = (__ubuf__ half*)rounded.GetPhyAddr();
            auto ip = (__ubuf__ float*)invBuf.GetPhyAddr();
            for (uint32_t r = 0; r < valid; ++r) {
                DataCopy(dotUB, relay.Get<int32_t>()[(relayRow + r) * W],
                         {static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                          static_cast<uint16_t>((relayRows - 1) * W / 8), 0});
                if constexpr (overlap) {
                    SetFlag<HardEvent::MTE1_V>(1);
                    WaitFlag<HardEvent::MTE1_V>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
                auto tp = (__ubuf__ float*)tokens[row + r].GetPhyAddr();
                auto cp = (__ubuf__ int8_t*)codes[r * activationWidth].GetPhyAddr();
                auto osp = (__ubuf__ float*)outScales[r].GetPhyAddr();
                __VEC_SCOPE__ {
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    Reg::RegTensor<float> token, maxFp, zero;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp);
                    Reg::Duplicate(maxFp, 0.0f, all);
                    Reg::Duplicate(zero, 0.0f, all);
                    for (uint16_t j = 0; j < 512; j += 64) {
                        Reg::RegTensor<float> scale, term, gateSum, upSum, gate, up, denom, act, actF, absAct;
                        Reg::RegTensor<int32_t> dot;
                        Reg::RegTensor<half> hGate, hUp, hAct;
                        Reg::DataCopy(scale, sp + j);
                        Reg::DataCopy(dot, dp + j);
                        Reg::Cast<float, int32_t, i2f>(term, dot, all);
                        Reg::Mul(gateSum, term, scale, all);
                        for (uint16_t g = 1; g < 8; ++g) {
                            Reg::DataCopy(scale, sp + g * 1024 + j);
                            Reg::DataCopy(dot, dp + g * 1024 + j);
                            Reg::Cast<float, int32_t, i2f>(term, dot, all);
                            Reg::Mul(term, term, scale, all);
                            Reg::Add(gateSum, gateSum, term, all);
                        }
                        Reg::Mul(gateSum, gateSum, token, all);
                        Reg::Cast<half, float, f2h>(hGate, gateSum, all);
                        Reg::Cast<float, half, promote>(gate, hGate, all);

                        Reg::DataCopy(scale, sp + 512 + j);
                        Reg::DataCopy(dot, dp + 512 + j);
                        Reg::Cast<float, int32_t, i2f>(term, dot, all);
                        Reg::Mul(upSum, term, scale, all);
                        for (uint16_t g = 1; g < 8; ++g) {
                            Reg::DataCopy(scale, sp + g * 1024 + 512 + j);
                            Reg::DataCopy(dot, dp + g * 1024 + 512 + j);
                            Reg::Cast<float, int32_t, i2f>(term, dot, all);
                            Reg::Mul(term, term, scale, all);
                            Reg::Add(upSum, upSum, term, all);
                        }
                        Reg::Mul(upSum, upSum, token, all);
                        Reg::Cast<half, float, f2h>(hUp, upSum, all);
                        Reg::Cast<float, half, promote>(up, hUp, all);

                        Reg::Muls(denom, gate, -1.0f, all);
                        Reg::Exp(denom, denom, all);
                        Reg::Adds(denom, denom, 1.0f, all);
                        Reg::Div(act, gate, denom, all);
                        Reg::Mul(act, act, up, all);
                        Reg::Cast<half, float, f2h>(hAct, act, all);
                        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(rp + j, hAct, all);
                        Reg::Cast<float, half, promote>(actF, hAct, all);
                        Reg::Abs(absAct, actF, all);
                        Reg::Max(maxFp, maxFp, absAct, all);
                    }
                    Reg::RegTensor<float> redMax, a, scOut, one, limit, den, inv;
                    Reg::MaskReg positive;
                    Reg::ReduceMax(redMax, maxFp, all);
                    Reg::Duplicate(a, redMax, all);
                    Reg::Duplicate(one, 1.0f, all);
                    Reg::Duplicate(limit, 127.0f, all);
                    Reg::Muls(scOut, a, 1.0f / 127.0f, all);
                    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(osp, scOut, all);
                    Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
                    Reg::Select(den, a, one, positive);
                    Reg::Div(inv, limit, den, all);
                    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ip, inv, all);
                }
                SetFlag<HardEvent::V_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                PipeBarrier<PIPE_V>();
                __VEC_SCOPE__ {
                    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    uint32_t lanes = 64;
                    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
                    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
                    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
                    Reg::RegTensor<float> inv;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip);
                    for (uint16_t j = 0; j < 512; j += 64) {
                        Reg::RegTensor<half> v;
                        Reg::RegTensor<float> fp, val;
                        Reg::RegTensor<int32_t> q;
                        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(v, rp + j);
                        Reg::Cast<float, half, promote>(fp, v, all);
                        Reg::Mul(val, fp, inv, all);
                        Reg::Cast<int32_t, float, nearest>(q, val, all);
                        Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                        Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                        Reg::DataCopy(cp + j, (Reg::RegTensor<int8_t>&)q, bytes);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            writeActivationTile(row, valid);
            return;
        }
        for(uint32_t start=0;start<valid;start+=height) {
            uint16_t rows=valid-start<height?valid-start:height;
            DataCopy(dotUB,relay.Get<int32_t>()[((N == 2 * W ? col / W : 0) * G * relayRows + relayRow+start) * W],{
                     static_cast<uint16_t>(G),static_cast<uint16_t>(rows*W/8),
                     static_cast<uint16_t>((relayRows-rows)*W/8),0});
            if constexpr (overlap) {
                SetFlag<HardEvent::MTE1_V>(1);
                WaitFlag<HardEvent::MTE1_V>(1);
            } else {
                PipeBarrier<PIPE_ALL>();
            }
            auto sp=(__ubuf__ float*)scalesUB.GetPhyAddr();
            if constexpr (bothPanels) sp += col * scaleWords;
            auto dp=(__ubuf__ int32_t*)dotUB.GetPhyAddr();
            auto tp=(__ubuf__ float*)tokens[row+start].GetPhyAddr();
            auto hp=(__ubuf__ half*)outUB.GetPhyAddr();
            __VEC_SCOPE__ {
                auto all=Reg::CreateMask<float,Reg::MaskPattern::ALL>();
                static constexpr Reg::CastTrait i2f={Reg::RegLayout::UNKNOWN,Reg::SatMode::UNKNOWN,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
                static constexpr Reg::CastTrait f2h={Reg::RegLayout::ZERO,Reg::SatMode::SAT,Reg::MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
                Reg::RegTensor<float> scale,unused,term,sum,token;
                Reg::RegTensor<int32_t> dot;
                Reg::RegTensor<half> out;
                for(uint16_t r=0;r<rows;++r) {
                    Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(token,tp+r);
                    for(uint16_t j=0;j<static_cast<uint16_t>(W);j+=64) {
                        if constexpr (compact) Reg::DataCopy(scale,sp+j);
                        else Reg::DataCopy<float,Reg::LoadDist::DIST_DINTLV_B32>(scale,unused,sp+2*j);
                        Reg::DataCopy(dot,dp+r*W+j);
                        Reg::Cast<float,int32_t,i2f>(term,dot,all);
                        Reg::Mul(sum,term,scale,all);
                        for(uint16_t g=1;g<static_cast<uint16_t>(G);++g) {
                            if constexpr (compact) Reg::DataCopy(scale,sp+(g*scaleStride+j));
                            else Reg::DataCopy<float,Reg::LoadDist::DIST_DINTLV_B32>(scale,unused,sp+2*(g*scaleStride+j));
                            Reg::DataCopy(dot,dp+(g*rows+r)*W+j);
                            Reg::Cast<float,int32_t,i2f>(term,dot,all);
                            Reg::Mul(term,term,scale,all);
                            Reg::Add(sum,sum,term,all);
                        }
                        Reg::Mul(sum,sum,token,all);
                        Reg::Cast<half,float,f2h>(out,sum,all);
                        Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(hp+r*W+j,out,all);
                    }
                }
            }
            if constexpr (FusedActivation) {
                static_assert(K == 2048 && N == W && W == 1024 && height == 2,
                              "The fused activation stages two complete gate/up rows");
                // The next L1-to-UB transfer may reuse dotUB in either path.
                SetFlag<HardEvent::V_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(1);
                PipeBarrier<PIPE_V>();
                stageActivation(start, rows, outUB);
            } else {
                if constexpr (overlap) {
                    SetFlag<HardEvent::V_MTE1>(1);
                    WaitFlag<HardEvent::V_MTE1>(1);
                    SetFlag<HardEvent::V_MTE3>(1);
                    WaitFlag<HardEvent::V_MTE3>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(y[(uint64_t)(row+start)*N+col],outUB,{rows,static_cast<uint16_t>(W/16),0,static_cast<uint16_t>((N-W)/16)});
                if constexpr (overlap) {
                    SetFlag<HardEvent::MTE3_V>(1);
                    WaitFlag<HardEvent::MTE3_V>(1);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        if constexpr (FusedActivation) writeActivationTile(row, valid);
    }

    __aicore__ inline void upperTile(Tile current, Tile &previous, uint32_t &previousRelayRow) {
        const bool overlap = previous.valid && previous.valid + current.valid <= relayRows;
        uint32_t relayRow = 0;
        if (overlap) {
            relayRow = previousRelayRow == 0 ? relayRows - current.valid : 0;
            DataCopy(work.Get<ScaleStorage>(), scales[(uint64_t)previous.expert * G * N], G * W);
            SetFlag<HardEvent::MTE2_V>(0);
        } else if (previous.valid) {
            post(previous.expert, previous.row, previous.valid, 0, previousRelayRow);
        }
        activation(current.row, current.valid);
        if (overlap) {
            WaitFlag<HardEvent::MTE2_V>(0);
            product<true>(current.expert, 0, current.valid, relayRow, previous, previousRelayRow);
        } else {
            product(current.expert, 0, current.valid);
        }
        previous = current;
        previousRelayRow = relayRow;
    }

    __aicore__ inline void finishDown(Tile tile, uint32_t relayRow) {
        for (uint32_t col = 0; col < N; col += W) {
            post(tile.expert, tile.row, tile.valid, col, relayRow);
        }
    }

    __aicore__ inline void lowerTile(Tile current, Tile &previous, uint32_t &previousRelayRow) {
        const bool overlap = previous.valid && previous.valid + current.valid <= relayRows;
        uint32_t relayRow = 0;
        if (overlap) {
            relayRow = previousRelayRow == 0 ? relayRows - current.valid : 0;
            DataCopy(work.Get<ScaleStorage>(), scales[(uint64_t)previous.expert * G * N], G * N);
            SetFlag<HardEvent::MTE2_V>(0);
        } else if (previous.valid) {
            finishDown(previous, previousRelayRow);
        }
        activation(current.row, current.valid);
        if (overlap) {
            WaitFlag<HardEvent::MTE2_V>(0);
            downProduct<true>(current.expert, current.valid, relayRow, previous, previousRelayRow);
        } else {
            downProduct(current.expert, current.valid);
        }
        previous = current;
        previousRelayRow = relayRow;
    }
    __aicore__ static inline uint32_t packTile(uint32_t expert, uint32_t row, uint32_t valid) {
        return (expert << 16) | (row << 5) | (valid - 1U);
    }

    __aicore__ static inline Tile unpackTile(uint32_t packed) {
        return {packed >> 16, (packed >> 5) & 0x7ffU, (packed & 0x1fU) + 1U};
    }

    __aicore__ inline void upFetchActivationSlice(uint32_t row, uint32_t valid, uint32_t slot,
                                                  LocalTensor<int8_t>& lhsBase,
                                                  LocalTensor<int8_t>& caBase) {
        constexpr uint32_t actBytes = K * 16;
        Nd2NzParams change{};
        change.ndNum = 1; change.nValue = valid; change.dValue = K;
        change.srcDValue = K; change.dstNzC0Stride = 16; change.dstNzNStride = 1;
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        DataCopy(lhsBase[slot * actBytes], x[row * K], change);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // TPipe::Init() reserves HardEvent::M_MTE1 IDs 0,1,2 on KirinX90 silicon.
        WaitFlag<HardEvent::M_MTE1>(4 + slot);
        LoadData(caBase[slot * actBytes], lhsBase[slot * actBytes],
                 {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        SetFlag<HardEvent::MTE1_M>(slot);
    }

    __aicore__ inline void upLoadWeightStep(uint32_t expert, uint32_t step, uint32_t bSlot,
                                            LocalTensor<uint8_t>& cbBase) {
        constexpr uint32_t slotBytes = 64 * W / 2;
        const uint64_t pos = static_cast<uint64_t>(expert) * K * N / 2 +
                             static_cast<uint64_t>(step) * slotBytes;
        WaitFlag<HardEvent::M_MTE2>(4 + bSlot);
        LoadData(cbBase[bSlot * slotBytes], w[pos],
                 {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(4 + bSlot);
    }

    __aicore__ inline void upLoadScales(uint32_t expert, uint32_t scSlot, LocalTensor<float>& scalesBase) {
        constexpr uint32_t scaleElems = G * W;
        WaitFlag<HardEvent::V_MTE2>(scSlot);
        DataCopy(scalesBase[scSlot * scaleElems], scales[static_cast<uint64_t>(expert) * G * N], scaleElems);
        SetFlag<HardEvent::MTE2_V>(scSlot);
    }

    __aicore__ inline void upRunPostRow(const Tile& pt, uint32_t pRelayRow, uint32_t pSlot, uint32_t r,
                                        LocalTensor<int32_t>& relBase, LocalTensor<int32_t>& dotUB,
                                        LocalTensor<float>& scalesBase, LocalTensor<float>& tokensLocal,
                                        LocalTensor<half>& roundedTmp, LocalTensor<float>& invTmp,
                                        LocalTensor<int8_t>& codesBase) {
        constexpr uint32_t upRelayRows = 30;
        constexpr uint32_t scaleElems = G * W;
        constexpr uint32_t codeSlotBytes = tensorRows * activationWidth + tensorRows * sizeof(float);
        const uint32_t localRow = r & 15U;
        WaitFlag<HardEvent::V_MTE1>(0);
        DataCopy(dotUB, relBase[(pRelayRow + r) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(W / 8),
                                static_cast<uint16_t>((upRelayRows - 1) * (W / 8)), 0});
        SetFlag<HardEvent::MTE1_V>(0);
        WaitFlag<HardEvent::MTE1_V>(0);
        if (r == 0) {
            WaitFlag<HardEvent::MTE2_V>(pSlot);
        }
        if (localRow == 0) {
            WaitFlag<HardEvent::MTE3_V>(pSlot);
        }
        auto codesDst = codesBase[pSlot * codeSlotBytes];
        auto scalesDst = codesDst[tensorRows * activationWidth].template ReinterpretCast<float>();
        auto dp = (__ubuf__ int32_t*)dotUB.GetPhyAddr();
        auto sp = (__ubuf__ float*)scalesBase[pSlot * scaleElems].GetPhyAddr();
        auto tp = (__ubuf__ float*)tokensLocal[pt.row + r].GetPhyAddr();
        auto rp = (__ubuf__ half*)roundedTmp.GetPhyAddr();
        auto ip = (__ubuf__ float*)invTmp.GetPhyAddr();
        auto cp = (__ubuf__ int8_t*)codesDst[localRow * activationWidth].GetPhyAddr();
        auto outSp = (__ubuf__ float*)scalesDst[localRow].GetPhyAddr();
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> token, maxFp, zero;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp);
            Reg::Duplicate(maxFp, 0.0f, all);
            Reg::Duplicate(zero, 0.0f, all);
            for (uint16_t j = 0; j < 512; j += 64) {
                Reg::RegTensor<float> scale, term, gateSum, upSum, gate, up, denom, act, actF, absAct;
                Reg::RegTensor<int32_t> dot;
                Reg::RegTensor<half> hGate, hUp, hAct;
                Reg::DataCopy(scale, sp + j);
                Reg::DataCopy(dot, dp + j);
                Reg::Cast<float, int32_t, i2f>(term, dot, all);
                Reg::Mul(gateSum, term, scale, all);
                for (uint16_t g = 1; g < 8; ++g) {
                    Reg::DataCopy(scale, sp + g * 1024 + j);
                    Reg::DataCopy(dot, dp + g * 1024 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::Mul(term, term, scale, all);
                    Reg::Add(gateSum, gateSum, term, all);
                }
                Reg::Mul(gateSum, gateSum, token, all);
                Reg::Cast<half, float, f2h>(hGate, gateSum, all);
                Reg::Cast<float, half, promote>(gate, hGate, all);

                Reg::DataCopy(scale, sp + 512 + j);
                Reg::DataCopy(dot, dp + 512 + j);
                Reg::Cast<float, int32_t, i2f>(term, dot, all);
                Reg::Mul(upSum, term, scale, all);
                for (uint16_t g = 1; g < 8; ++g) {
                    Reg::DataCopy(scale, sp + g * 1024 + 512 + j);
                    Reg::DataCopy(dot, dp + g * 1024 + 512 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::Mul(term, term, scale, all);
                    Reg::Add(upSum, upSum, term, all);
                }
                Reg::Mul(upSum, upSum, token, all);
                Reg::Cast<half, float, f2h>(hUp, upSum, all);
                Reg::Cast<float, half, promote>(up, hUp, all);

                Reg::Muls(denom, gate, -1.0f, all);
                Reg::Exp(denom, denom, all);
                Reg::Adds(denom, denom, 1.0f, all);
                Reg::Div(act, gate, denom, all);
                Reg::Mul(act, act, up, all);
                Reg::Cast<half, float, f2h>(hAct, act, all);
                Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(rp + j, hAct, all);
                Reg::Cast<float, half, promote>(actF, hAct, all);
                Reg::Abs(absAct, actF, all);
                Reg::Max(maxFp, maxFp, absAct, all);
            }
            Reg::RegTensor<float> redMax, a, scOut, one, limit, den, inv;
            Reg::MaskReg positive;
            Reg::ReduceMax(redMax, maxFp, all);
            Reg::Duplicate(a, redMax, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(limit, 127.0f, all);
            Reg::Muls(scOut, a, 1.0f / 127.0f, all);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(outSp, scOut, all);
            Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
            Reg::Select(den, a, one, positive);
            Reg::Div(inv, limit, den, all);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ip, inv, all);
        }
        SetFlag<HardEvent::V_MTE1>(0);
        if (r == pt.valid - 1) {
            SetFlag<HardEvent::V_MTE2>(pSlot);
        }
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            uint32_t lanes = 64;
            auto bytes = Reg::UpdateMask<uint8_t>(lanes);
            static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> inv;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(inv, ip);
            for (uint16_t j = 0; j < 512; j += 64) {
                Reg::RegTensor<half> v;
                Reg::RegTensor<float> fp, val;
                Reg::RegTensor<int32_t> q;
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(v, rp + j);
                Reg::Cast<float, half, promote>(fp, v, all);
                Reg::Mul(val, fp, inv, all);
                Reg::Cast<int32_t, float, nearest>(q, val, all);
                Reg::Pack((Reg::RegTensor<uint16_t>&)q, (Reg::RegTensor<uint32_t>&)q);
                Reg::Pack((Reg::RegTensor<uint8_t>&)q, (Reg::RegTensor<uint16_t>&)q);
                Reg::DataCopy(cp + j, (Reg::RegTensor<int8_t>&)q, bytes);
            }
        }
        if (localRow == 15U || r == pt.valid - 1) {
            const uint32_t chunkBase = r & ~15U;
            const uint32_t chunkRows = localRow + 1U;
            SetFlag<HardEvent::V_MTE3>(pSlot);
            WaitFlag<HardEvent::V_MTE3>(pSlot);
            DataCopy(outputCodes[(pt.row + chunkBase) * activationWidth], codesDst, chunkRows * activationWidth);
            DataCopyExtParams copy{1, static_cast<uint32_t>(chunkRows * sizeof(float)), 0, 0, 0};
            DataCopyPad(outputScales[pt.row + chunkBase], scalesDst, copy);
            SetFlag<HardEvent::MTE3_V>(pSlot);
        }
    }

    __aicore__ inline void downFetchActivationSlice(uint32_t row, uint32_t valid, uint32_t slot,
                                                    LocalTensor<int8_t>& lhsBase,
                                                    LocalTensor<int8_t>& caBase) {
        constexpr uint32_t actBytes = K * 16;
        Nd2NzParams change{};
        change.ndNum = 1; change.nValue = valid; change.dValue = K;
        change.srcDValue = K; change.dstNzC0Stride = 16; change.dstNzNStride = 1;
        WaitFlag<HardEvent::MTE1_MTE2>(slot);
        DataCopy(lhsBase[slot * actBytes], x[row * K], change);
        SetFlag<HardEvent::MTE2_MTE1>(slot);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // TPipe::Init() reserves HardEvent::M_MTE1 IDs 0,1,2 on KirinX90 silicon.
        WaitFlag<HardEvent::M_MTE1>(4 + slot);
        LoadData(caBase[slot * actBytes], lhsBase[slot * actBytes],
                 {0, static_cast<uint8_t>(K / 32), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE1_MTE2>(slot);
        SetFlag<HardEvent::MTE1_M>(slot);
    }

    __aicore__ inline void downFetchScales(uint32_t expert, uint32_t shSlot,
                                           LocalTensor<float>& scalesBase) {
        constexpr uint32_t scaleElems = G * N;
        WaitFlag<HardEvent::V_MTE2>(2 + shSlot);
        DataCopy(scalesBase[shSlot * scaleElems], scales[static_cast<uint64_t>(expert) * G * N], scaleElems);
        SetFlag<HardEvent::MTE2_V>(2 + shSlot);
    }

    __aicore__ inline void downLoadFrag(uint32_t expert, uint32_t frag, uint32_t bSlot,
                                        LocalTensor<uint8_t>& cbBase) {
        constexpr uint32_t fragmentBytes = 64 * W / 2;
        const uint64_t origin = static_cast<uint64_t>(expert) * K * N / 2;
        WaitFlag<HardEvent::M_MTE2>(4 + bSlot);
        LoadData(cbBase[bSlot * fragmentBytes], w[origin + static_cast<uint64_t>(frag) * fragmentBytes],
                 {0, static_cast<uint8_t>(W / 16), 1, 0, 0, false, 0});
        SetFlag<HardEvent::MTE2_M>(4 + bSlot);
    }

    __aicore__ inline void downRunChunk(const Tile& pt, uint32_t relSlot, uint32_t shSlot,
                                        uint32_t panel, uint32_t start, uint32_t chunkId,
                                        bool isFirst, bool isLast,
                                        LocalTensor<int32_t>& relBase, LocalTensor<int32_t>& dotBase,
                                        LocalTensor<float>& scalesBase, LocalTensor<float>& tokensLocal,
                                        LocalTensor<half>& outBase) {
        constexpr uint32_t panels = 2;
        constexpr uint32_t height = 3;
        constexpr uint32_t scaleElems = G * N;
        constexpr uint32_t dotElems = G * height * W;
        constexpr uint32_t outElems = height * W;
        constexpr uint16_t W16 = static_cast<uint16_t>(W);
        constexpr uint16_t N16 = static_cast<uint16_t>(N);
        const uint32_t rows = (pt.valid - start < height) ? (pt.valid - start) : height;
        const uint32_t cSlot = chunkId & 1;
        auto dotDst = dotBase[cSlot * dotElems];
        auto outDst = outBase[cSlot * outElems];
        WaitFlag<HardEvent::V_MTE1>(cSlot);
        DataCopy(dotDst, relBase[(((relSlot * panels + panel) * G * 16) + start) * W],
                 DataCopyParams{static_cast<uint16_t>(G), static_cast<uint16_t>(rows * W / 8),
                                static_cast<uint16_t>((16 - rows) * W / 8), 0});
        SetFlag<HardEvent::MTE1_V>(cSlot);
        WaitFlag<HardEvent::MTE1_V>(cSlot);
        if (isFirst) WaitFlag<HardEvent::MTE2_V>(2 + shSlot);
        WaitFlag<HardEvent::MTE3_V>(cSlot);

        auto sp = (__ubuf__ float*)scalesBase[shSlot * scaleElems].GetPhyAddr() + panel * W;
        auto dp = (__ubuf__ int32_t*)dotDst.GetPhyAddr();
        auto tp = (__ubuf__ float*)tokensLocal[pt.row + start].GetPhyAddr();
        auto hp = (__ubuf__ half*)outDst.GetPhyAddr();
        const uint16_t rows16 = static_cast<uint16_t>(rows);
        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            static constexpr Reg::CastTrait i2f = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            Reg::RegTensor<float> scale0, scale1, term, sum, token;
            Reg::RegTensor<int32_t> dot;
            Reg::RegTensor<half> out;
            for (uint16_t j = 0; j < W16; j += 64) {
                Reg::DataCopy(scale0, sp + j);
                Reg::DataCopy(scale1, sp + N16 + j);
                for (uint16_t r = 0; r < rows16; ++r) {
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(token, tp + r);
                    Reg::DataCopy(dot, dp + r * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::Mul(sum, term, scale0, all);
                    Reg::DataCopy(dot, dp + (rows16 + r) * W16 + j);
                    Reg::Cast<float, int32_t, i2f>(term, dot, all);
                    Reg::MulAddDst(sum, term, scale1, all);
                    Reg::Mul(sum, sum, token, all);
                    Reg::Cast<half, float, f2h>(out, sum, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(hp + r * W16 + j, out, all);
                }
            }
        }
        SetFlag<HardEvent::V_MTE1>(cSlot);
        if (isLast) SetFlag<HardEvent::V_MTE2>(2 + shSlot);
        SetFlag<HardEvent::V_MTE3>(cSlot);
        WaitFlag<HardEvent::V_MTE3>(cSlot);
        DataCopy(y[(uint64_t)(pt.row + start) * N + panel * W], outDst,
                 DataCopyParams{rows16, static_cast<uint16_t>(W / 16), 0, static_cast<uint16_t>((N - W) / 16)});
        SetFlag<HardEvent::MTE3_V>(cSlot);
    }

    __aicore__ inline void runPipelinedUp(uint32_t maxRows) {
        static_assert(FusedActivation && compact && K == 2048 && N == W && W == 1024);
        constexpr uint32_t upRelayRows = 30;
        constexpr uint32_t steps = K / 64; // 32
        constexpr uint32_t slotBytes = 64 * W / 2; // 32 KiB
        constexpr uint32_t actBytes = K * 16; // 32 KiB
        constexpr uint32_t codeSlotBytes = tensorRows * activationWidth + tensorRows * sizeof(float); // 8256 B
        constexpr uint32_t scaleElems = G * W; // 8192 floats = 32 KiB
        constexpr uint32_t dotElems = G * W;   // 8192 int32s = 32 KiB

        TPipe pipe;
        // UB layout (122.2 KiB <= 128 KiB, supporting M up to 2048 for T64/T128/T256):
        // scalesBase[2*scaleElems]: 64 KiB | dotUB: 32 KiB | roundedTmp: 1 KiB | invTmp: 32 B
        // codesBase[2*codeSlotBytes]: 16.125 KiB | tokensLocal(2048 f32): 8 KiB | countsLocal: 1 KiB
        // L1 layout: lhs(64 KiB) + relay(8*30*1024*4 = 960 KiB) = 1024 KiB exact.
        pipe.InitBuffer(work, 124 * 1024);
        pipe.InitBuffer(lhs, 2 * actBytes);
        pipe.InitBuffer(relay, G * upRelayRows * W * sizeof(int32_t));
        pipe.InitBuffer(a, 2 * actBytes);
        pipe.InitBuffer(b, 2 * slotBytes);
        pipe.InitBuffer(c, 2 * 16 * W * sizeof(int32_t));

        auto ubF = work.Get<float>();
        auto dotUB = ubF[2 * scaleElems].template ReinterpretCast<int32_t>(); // 64..96 KiB
        auto roundedTmp = ubF[2 * scaleElems + dotElems].template ReinterpretCast<half>(); // 96..97 KiB
        auto invTmp = ubF[2 * scaleElems + dotElems + activationWidth / 2]; // 97 KiB (8 floats = 32B)
        auto codesBase = invTmp[8].template ReinterpretCast<int8_t>(); // 97.03..113.16 KiB
        auto tokensLocal = codesBase[2 * codeSlotBytes].template ReinterpretCast<float>(); // +8 KiB
        auto countsLocal = tokensLocal[2048].template ReinterpretCast<int32_t>();           // +1 KiB

        DataCopy(countsLocal, countGM, 256);
        DataCopy(tokensLocal, tokenGM, maxRows);
        PipeBarrier<PIPE_ALL>();

        uint32_t list[400];
        uint32_t numTiles = 0;
        uint32_t baseRow = 0;
        auto countsU64 = countsLocal.template ReinterpretCast<uint64_t>();
        for (uint32_t pair = 0; pair < 128; ++pair) {
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                if (total > maxRows) return;
                uint32_t offset = 0;
                while (offset < total && numTiles < 400) {
                    const uint32_t rem = total - offset;
                    const uint32_t batch = (rem <= upRelayRows) ? rem : ((rem <= 32U) ? 16U : upRelayRows);
                    list[numTiles++] = packTile(expert, baseRow + offset, batch);
                    offset += batch;
                }
                baseRow += total;
            }
        }
        if (numTiles == 0) return;

        auto lhsBase = lhs.Get<int8_t>();
        auto relBase = relay.Get<int32_t>();
        auto caBase = a.Get<int8_t>();
        auto cbBase = b.Get<uint8_t>();
        auto ccBase = c.Get<int32_t>();

        // Event allocation (never touching auto-sync #7 or TPipe's M_MTE1 0,1,2):
        // lhs[0,1]: MTE1_MTE2 / MTE2_MTE1 (0,1)
        // a[0,1]: M_MTE1 (4,5) / MTE1_M (0,1)
        // b[0,1]: M_MTE2 / MTE2_M (4,5)
        // c[0,1]: FIX_M / M_FIX (2,3)
        // relay halves[0,1]: FIX_MTE1 / MTE1_FIX (0,1)
        // dotUB: V_MTE1 / MTE1_V (0)
        // scalesUB[0,1]: V_MTE2 / MTE2_V (0,1)
        // tileCodesBuf[0,1]: MTE3_V / V_MTE3 (0,1)
        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::M_MTE2>(4);    SetFlag<HardEvent::M_MTE2>(5);
        SetFlag<HardEvent::FIX_M>(2);     SetFlag<HardEvent::FIX_M>(3);
        SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE2>(0);    SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);

        const Tile firstTile = unpackTile(list[0]);
        bool actPrefetched = false;
        if (firstTile.valid <= 16U) {
            upFetchActivationSlice(firstTile.row, firstTile.valid, 0, lhsBase, caBase);
            actPrefetched = true;
        }
        upLoadScales(firstTile.expert, 0, ubF);
        upLoadWeightStep(firstTile.expert, 0, 0, cbBase);

        uint32_t globalStep = 0;
        uint32_t prevRelayRow = 0;
        bool hasPrev = false;
        uint32_t prevIdx = 0;

        for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile curr = unpackTile(list[tIdx]);
            const Tile nextTile = (tIdx + 1 < numTiles) ? unpackTile(list[tIdx + 1]) : Tile{};
            const uint32_t tSlot = tIdx & 1;
            const uint32_t nextSlot = (tIdx + 1) & 1;
            const uint32_t prevSlot = prevIdx & 1;

            bool overlapPrev = false;
            uint32_t currRelayRow = 0;
            const Tile prev = hasPrev ? unpackTile(list[prevIdx]) : Tile{};
            if (hasPrev) {
                if (prev.valid + curr.valid <= upRelayRows) {
                    overlapPrev = true;
                    currRelayRow = (prevRelayRow == 0) ? (upRelayRows - curr.valid) : 0;
                } else {
                    // Combined rows > 30: drain prev before writing relayRow 0.
                    WaitFlag<HardEvent::FIX_MTE1>(prevSlot);
                    for (uint32_t r = 0; r < prev.valid; ++r) {
                        upRunPostRow(prev, prevRelayRow, prevSlot, r,
                                     relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                    }
                    SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                    // Ensure prev's MTE1 reads from relay finish before curr's Fixpipe writes relayRow 0.
                    SetFlag<HardEvent::MTE1_FIX>(2);
                    WaitFlag<HardEvent::MTE1_FIX>(2);
                    if (tIdx + 1 < numTiles) {
                        upLoadScales(nextTile.expert, nextSlot, ubF);
                    }
                    currRelayRow = 0;
                }
            } else if (tIdx + 1 < numTiles) {
                upLoadScales(nextTile.expert, nextSlot, ubF);
            }

            if (curr.valid <= 16U) {
                if (!actPrefetched) {
                    upFetchActivationSlice(curr.row, curr.valid, tSlot, lhsBase, caBase);
                }
                if (tIdx + 1 < numTiles && nextTile.valid <= 16U) {
                    upFetchActivationSlice(nextTile.row, nextTile.valid, nextSlot, lhsBase, caBase);
                    actPrefetched = true;
                } else {
                    actPrefetched = false;
                }

                FixpipeParamsV220 fp{};
                fp.mSize = curr.valid; fp.nSize = W; fp.srcStride = 16; fp.dstStride = W;
                fp.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (overlapPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t prevRowDone = 0;
                for (uint32_t step = 0; step < steps; ++step) {
                    const uint32_t bSlot = globalStep & 1;
                    const uint32_t nextBSlot = (globalStep + 1) & 1;
                    if (step + 1 < steps) {
                        upLoadWeightStep(curr.expert, step + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        upLoadWeightStep(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t g = step >> 2;
                    const uint32_t bank = g & 1;
                    const bool first = (step & 3) == 0;
                    const bool last = (step & 3) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2 + bank);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[bank * 16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[tSlot * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (step == steps - 1) SetFlag<HardEvent::M_MTE1>(4 + tSlot);

                    if (last) {
                        SetFlag<HardEvent::M_FIX>(2 + bank);
                        WaitFlag<HardEvent::M_FIX>(2 + bank);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow) * W], ccBase[bank * 16 * W], fp);
                        SetFlag<HardEvent::FIX_M>(2 + bank);
                    }

                    if (overlapPrev && prevRowDone < prev.valid) {
                        upRunPostRow(prev, prevRelayRow, prevSlot, prevRowDone,
                                     relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                        ++prevRowDone;
                        if (prevRowDone == prev.valid) {
                            SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                            if (tIdx + 1 < numTiles) {
                                upLoadScales(nextTile.expert, nextSlot, ubF);
                            }
                        }
                    }
                    ++globalStep;
                }
            } else {
                // Multi-tile L0B weight reuse (17..30 rows): load each 32 KiB weight slice ONCE
                // and compute both 16-row (ca[0]->cc[0]) and tail-row (ca[1]->cc[1]) sub-tiles.
                const uint32_t m1 = curr.valid - 16U;
                upFetchActivationSlice(curr.row, 16U, 0, lhsBase, caBase);
                upFetchActivationSlice(curr.row + 16U, m1, 1, lhsBase, caBase);
                actPrefetched = false;

                FixpipeParamsV220 fp0{};
                fp0.mSize = 16U; fp0.nSize = W; fp0.srcStride = 16; fp0.dstStride = W;
                fp0.quantPre = QuantMode_t::NoQuant;
                FixpipeParamsV220 fp1{};
                fp1.mSize = m1; fp1.nSize = W; fp1.srcStride = 16; fp1.dstStride = W;
                fp1.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (overlapPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t prevRowDone = 0;
                for (uint32_t step = 0; step < steps; ++step) {
                    const uint32_t bSlot = globalStep & 1;
                    const uint32_t nextBSlot = (globalStep + 1) & 1;
                    if (step + 1 < steps) {
                        upLoadWeightStep(curr.expert, step + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        upLoadWeightStep(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t g = step >> 2;
                    const bool first = (step & 3) == 0;
                    const bool last = (step & 3) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[0].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[0 * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    if (last) SetFlag<HardEvent::M_FIX>(2);

                    if (first) WaitFlag<HardEvent::FIX_M>(3);
                    mad_s8s4((__cc__ int32_t*)ccBase[16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[1 * actBytes + step * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * slotBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (step == steps - 1) {
                        SetFlag<HardEvent::M_MTE1>(4);
                        SetFlag<HardEvent::M_MTE1>(5);
                    }

                    if (last) {
                        WaitFlag<HardEvent::M_FIX>(2);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow) * W], ccBase[0], fp0);
                        SetFlag<HardEvent::FIX_M>(2);
                        SetFlag<HardEvent::M_FIX>(3);
                        WaitFlag<HardEvent::M_FIX>(3);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[(g * upRelayRows + currRelayRow + 16U) * W], ccBase[16 * W], fp1);
                        SetFlag<HardEvent::FIX_M>(3);
                    }

                    if (overlapPrev && prevRowDone < prev.valid) {
                        upRunPostRow(prev, prevRelayRow, prevSlot, prevRowDone,
                                     relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
                        ++prevRowDone;
                        if (prevRowDone == prev.valid) {
                            SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                            if (tIdx + 1 < numTiles) {
                                upLoadScales(nextTile.expert, nextSlot, ubF);
                            }
                        }
                    }
                    ++globalStep;
                }
            }
            SetFlag<HardEvent::FIX_MTE1>(tSlot);
            hasPrev = true;
            prevIdx = tIdx;
            prevRelayRow = currRelayRow;
        }
        // Drain final tile's post.
        {
            const Tile lastTile = unpackTile(list[prevIdx]);
            const uint32_t lastSlot = prevIdx & 1;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t r = 0; r < lastTile.valid; ++r) {
                upRunPostRow(lastTile, prevRelayRow, lastSlot, r,
                             relBase, dotUB, ubF, tokensLocal, roundedTmp, invTmp, codesBase);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::M_MTE2>(4);    WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);     WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::V_MTE1>(0);
        WaitFlag<HardEvent::V_MTE2>(0);    WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void runPipelinedDown(uint32_t maxRows) {
        static_assert(!FusedActivation && compact && K == 512 && N == 2048 && W == 1024);
        constexpr uint32_t panels = 2;
        constexpr uint32_t fragments = (K / 64) * panels; // 16
        constexpr uint32_t fragmentBytes = 64 * W / 2;    // 32 KiB
        constexpr uint32_t actBytes = K * 16;             // 8 KiB
        constexpr uint32_t height = 3;
        constexpr uint32_t scaleElems = G * N;            // 4096 floats = 16 KiB
        constexpr uint32_t dotElems = G * height * W;     // 6144 int32s = 24 KiB
        constexpr uint32_t outElems = height * W;         // 3072 halfs = 6 KiB

        TPipe pipe;
        // UB: 3*16 KiB scales + 2*24 KiB dot + 2*6 KiB out + 8 KiB tokens(2048) + 1 KiB counts = 117 KiB <= 128 KiB.
        pipe.InitBuffer(work, 118 * 1024);
        pipe.InitBuffer(lhs, 2 * actBytes);
        pipe.InitBuffer(relay, 2 * panels * G * 16 * W * sizeof(int32_t)); // 512 KiB L1
        pipe.InitBuffer(a, 2 * actBytes);
        pipe.InitBuffer(b, 2 * fragmentBytes);
        pipe.InitBuffer(c, 2 * 16 * W * sizeof(int32_t));

        auto ubF = work.Get<float>();
        auto dotBase = ubF[3 * scaleElems].template ReinterpretCast<int32_t>();
        auto outBase = dotBase[2 * dotElems].template ReinterpretCast<half>();
        auto tokensLocal = outBase[2 * outElems].template ReinterpretCast<float>();
        auto countsLocal = tokensLocal[2048].template ReinterpretCast<int32_t>();

        DataCopy(countsLocal, countGM, 256);
        DataCopy(tokensLocal, tokenGM, maxRows);
        PipeBarrier<PIPE_ALL>();

        uint32_t list[400];
        uint32_t numTiles = 0;
        uint32_t baseRow = 0;
        auto countsU64 = countsLocal.template ReinterpretCast<uint64_t>();
        for (uint32_t pair = 0; pair < 128; ++pair) {
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                if (total > maxRows) return;
                uint32_t offset = 0;
                while (offset < total && numTiles < 400) {
                    const uint32_t rem = total - offset;
                    const uint32_t batch = rem < 32U ? rem : 32U;
                    list[numTiles++] = packTile(expert, baseRow + offset, batch);
                    offset += batch;
                }
                baseRow += total;
            }
        }
        if (numTiles == 0) return;

        auto lhsBase = lhs.Get<int8_t>();
        auto relBase = relay.Get<int32_t>();
        auto caBase = a.Get<int8_t>();
        auto cbBase = b.Get<uint8_t>();
        auto ccBase = c.Get<int32_t>();

        // Event allocation (never touching auto-sync #7 or TPipe's M_MTE1 0,1,2):
        // lhs[0,1]: MTE1_MTE2 / MTE2_MTE1 (0,1)
        // a[0,1]: M_MTE1 (4,5) / MTE1_M (0,1)
        // b[0,1]: M_MTE2 / MTE2_M (4,5)
        // c[0,1]: FIX_M / M_FIX (2,3)
        // relay[0,1]: FIX_MTE1 / MTE1_FIX (0,1)
        // scalesUB[0,1,2]: V_MTE2 / MTE2_V (2,3,4)
        // dotUB[0,1]: V_MTE1 / MTE1_V (0,1)
        // outUB[0,1]: MTE3_V / V_MTE3 (0,1)
        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::M_MTE1>(4);    SetFlag<HardEvent::M_MTE1>(5);
        SetFlag<HardEvent::M_MTE2>(4);    SetFlag<HardEvent::M_MTE2>(5);
        SetFlag<HardEvent::FIX_M>(2);     SetFlag<HardEvent::FIX_M>(3);
        SetFlag<HardEvent::MTE1_FIX>(0);  SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::V_MTE2>(2);    SetFlag<HardEvent::V_MTE2>(3); SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);

        const Tile firstTile = unpackTile(list[0]);
        bool actPrefetched = false;
        if (firstTile.valid <= 16U) {
            downFetchActivationSlice(firstTile.row, firstTile.valid, 0, lhsBase, caBase);
            actPrefetched = true;
        }
        downFetchScales(firstTile.expert, 0, ubF);
        downLoadFrag(firstTile.expert, 0, 0, cbBase);

        uint32_t globalFrag = 0;
        bool hasPrev = false;
        uint32_t prevIdx = 0;

        for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const Tile curr = unpackTile(list[tIdx]);
            const Tile nextTile = (tIdx + 1 < numTiles) ? unpackTile(list[tIdx + 1]) : Tile{};
            const uint32_t tSlot = tIdx & 1;
            const uint32_t currShSlot = tIdx % 3;
            const uint32_t prevSlot = prevIdx & 1;
            const uint32_t prevShSlot = prevIdx % 3;
            const Tile prev = hasPrev ? unpackTile(list[prevIdx]) : Tile{};

            if (curr.valid <= 16U) {
                const uint32_t chunksPerPanel = hasPrev ? ((prev.valid + height - 1) / height) : 0;
                const uint32_t totalChunks = chunksPerPanel * panels;

                if (!actPrefetched) {
                    downFetchActivationSlice(curr.row, curr.valid, tSlot, lhsBase, caBase);
                }
                if (tIdx + 1 < numTiles) {
                    if (nextTile.valid <= 16U) {
                        downFetchActivationSlice(nextTile.row, nextTile.valid, (tIdx + 1) & 1, lhsBase, caBase);
                        actPrefetched = true;
                    } else {
                        actPrefetched = false;
                    }
                    downFetchScales(nextTile.expert, (tIdx + 1) % 3, ubF);
                } else {
                    actPrefetched = false;
                }

                FixpipeParamsV220 fix{};
                fix.mSize = curr.valid; fix.nSize = W; fix.srcStride = 16; fix.dstStride = W;
                fix.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(tSlot);
                WaitFlag<HardEvent::MTE1_FIX>(tSlot);
                if (hasPrev) WaitFlag<HardEvent::FIX_MTE1>(prevSlot);

                uint32_t chunkDone = 0;
                for (uint32_t frag = 0; frag < fragments; ++frag) {
                    const uint32_t bSlot = globalFrag & 1;
                    const uint32_t nextBSlot = (globalFrag + 1) & 1;
                    if (frag + 1 < fragments) {
                        downLoadFrag(curr.expert, frag + 1, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        downLoadFrag(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t panel = frag % panels;
                    const uint32_t kStep = frag / panels;
                    const uint32_t group = kStep / 4;
                    const bool first = (kStep % 4) == 0;
                    const bool last = (kStep % 4) == 3;

                    if (first) WaitFlag<HardEvent::FIX_M>(2 + panel);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[panel * 16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[tSlot * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (frag == fragments - 1) SetFlag<HardEvent::M_MTE1>(4 + tSlot);

                    if (last) {
                        SetFlag<HardEvent::M_FIX>(2 + panel);
                        WaitFlag<HardEvent::M_FIX>(2 + panel);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((tSlot * panels + panel) * G + group) * 16 * W],
                            ccBase[panel * 16 * W], fix);
                        SetFlag<HardEvent::FIX_M>(2 + panel);
                    }

                    if (hasPrev && chunkDone < totalChunks) {
                        const uint32_t p = chunkDone / chunksPerPanel;
                        const uint32_t s = (chunkDone % chunksPerPanel) * height;
                        downRunChunk(prev, prevSlot, prevShSlot, p, s, chunkDone,
                                     chunkDone == 0, chunkDone + 1 == totalChunks,
                                     relBase, dotBase, ubF, tokensLocal, outBase);
                        ++chunkDone;
                        if (chunkDone == totalChunks) SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                    }
                    ++globalFrag;
                }
                SetFlag<HardEvent::FIX_MTE1>(tSlot);
                hasPrev = true;
                prevIdx = tIdx;
            } else {
                // Multi-tile L0B weight reuse (17..32 rows): panel-first execution loads each 32 KiB
                // weight fragment ONCE for both 16-row (ca[0]->cc[0]) and tail-row (ca[1]->cc[1]) sub-tiles,
                // overlapping Panel 0 Vector reduction with Panel 1 Cube.
                if (hasPrev) {
                    const uint32_t chunksPerPanel = (prev.valid + height - 1) / height;
                    const uint32_t totalChunks = chunksPerPanel * panels;
                    WaitFlag<HardEvent::FIX_MTE1>(prevSlot);
                    for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
                        const uint32_t p = cIdx / chunksPerPanel;
                        const uint32_t s = (cIdx % chunksPerPanel) * height;
                        downRunChunk(prev, prevSlot, prevShSlot, p, s, cIdx,
                                     cIdx == 0, cIdx + 1 == totalChunks,
                                     relBase, dotBase, ubF, tokensLocal, outBase);
                    }
                    SetFlag<HardEvent::MTE1_FIX>(prevSlot);
                    hasPrev = false;
                }

                const uint32_t m1 = curr.valid - 16U;
                const Tile sub0{curr.expert, curr.row, 16U};
                const Tile sub1{curr.expert, curr.row + 16U, m1};
                const uint32_t c0 = (16U + height - 1) / height; // 6
                const uint32_t c1 = (m1 + height - 1) / height;  // 1..6
                const uint32_t panelChunks = c0 + c1;

                downFetchActivationSlice(curr.row, 16U, 0, lhsBase, caBase);
                downFetchActivationSlice(curr.row + 16U, m1, 1, lhsBase, caBase);

                FixpipeParamsV220 fix0{};
                fix0.mSize = 16U; fix0.nSize = W; fix0.srcStride = 16; fix0.dstStride = W;
                fix0.quantPre = QuantMode_t::NoQuant;
                FixpipeParamsV220 fix1{};
                fix1.mSize = m1; fix1.nSize = W; fix1.srcStride = 16; fix1.dstStride = W;
                fix1.quantPre = QuantMode_t::NoQuant;

                WaitFlag<HardEvent::MTE1_M>(0);
                WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::MTE1_FIX>(0);
                WaitFlag<HardEvent::MTE1_FIX>(1);

                // Panel 0 Cube (kStep = 0..7, even fragments 0,2,4,6,8,10,12,14).
                for (uint32_t kStep = 0; kStep < 8U; ++kStep) {
                    const uint32_t bSlot = globalFrag & 1;
                    const uint32_t nextBSlot = (globalFrag + 1) & 1;
                    const uint32_t nextFrag = (kStep + 1 < 8U) ? ((kStep + 1) * panels) : 1U;
                    downLoadFrag(curr.expert, nextFrag, nextBSlot, cbBase);

                    const uint32_t group = kStep >> 2;
                    const bool first = (kStep & 3U) == 0;
                    const bool last = (kStep & 3U) == 3U;

                    if (first) WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[0].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[0 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    if (last) SetFlag<HardEvent::M_FIX>(2);

                    if (first) WaitFlag<HardEvent::FIX_M>(3);
                    mad_s8s4((__cc__ int32_t*)ccBase[16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[1 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);

                    if (last) {
                        WaitFlag<HardEvent::M_FIX>(2);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((0 * panels + 0) * G + group) * 16 * W], ccBase[0], fix0);
                        SetFlag<HardEvent::FIX_M>(2);
                        SetFlag<HardEvent::M_FIX>(3);
                        WaitFlag<HardEvent::M_FIX>(3);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((1 * panels + 0) * G + group) * 16 * W], ccBase[16 * W], fix1);
                        SetFlag<HardEvent::FIX_M>(3);
                    }
                    ++globalFrag;
                }
                SetFlag<HardEvent::FIX_MTE1>(0);
                WaitFlag<HardEvent::FIX_MTE1>(0);

                // Panel 1 Cube (kStep = 0..7, odd fragments 1,3,5,7,9,11,13,15) overlapped with Panel 0 Vector.
                uint32_t p0Done = 0;
                for (uint32_t kStep = 0; kStep < 8U; ++kStep) {
                    const uint32_t bSlot = globalFrag & 1;
                    const uint32_t nextBSlot = (globalFrag + 1) & 1;
                    if (kStep + 1 < 8U) {
                        downLoadFrag(curr.expert, (kStep + 1) * panels + 1U, nextBSlot, cbBase);
                    } else if (tIdx + 1 < numTiles) {
                        downLoadFrag(nextTile.expert, 0, nextBSlot, cbBase);
                    }

                    const uint32_t group = kStep >> 2;
                    const bool first = (kStep & 3U) == 0;
                    const bool last = (kStep & 3U) == 3U;

                    if (first) WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::MTE2_M>(4 + bSlot);
                    mad_s8s4((__cc__ int32_t*)ccBase[0].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[0 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    if (last) SetFlag<HardEvent::M_FIX>(2);

                    if (first) WaitFlag<HardEvent::FIX_M>(3);
                    mad_s8s4((__cc__ int32_t*)ccBase[16 * W].GetPhyAddr(),
                             (__ca__ int8_t*)caBase[1 * actBytes + kStep * 64 * 16].GetPhyAddr(),
                             (__cb__ void*)cbBase[bSlot * fragmentBytes].GetPhyAddr(),
                             0, 16, 64, W, 0, false, false, first);
                    SetFlag<HardEvent::M_MTE2>(4 + bSlot);
                    if (kStep == 7U) {
                        SetFlag<HardEvent::M_MTE1>(4);
                        SetFlag<HardEvent::M_MTE1>(5);
                    }

                    if (last) {
                        WaitFlag<HardEvent::M_FIX>(2);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((0 * panels + 1) * G + group) * 16 * W], ccBase[0], fix0);
                        SetFlag<HardEvent::FIX_M>(2);
                        SetFlag<HardEvent::M_FIX>(3);
                        WaitFlag<HardEvent::M_FIX>(3);
                        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                            relBase[((1 * panels + 1) * G + group) * 16 * W], ccBase[16 * W], fix1);
                        SetFlag<HardEvent::FIX_M>(3);
                    }

                    // Run up to 2 Panel 0 Vector chunks per kStep (16 slots >= max 12 chunks).
                    for (uint32_t rep = 0; rep < 2U && p0Done < panelChunks; ++rep, ++p0Done) {
                        const bool isSub0 = p0Done < c0;
                        const uint32_t s = (isSub0 ? p0Done : (p0Done - c0)) * height;
                        downRunChunk(isSub0 ? sub0 : sub1, isSub0 ? 0U : 1U, currShSlot, 0U, s, p0Done,
                                     p0Done == 0, false, relBase, dotBase, ubF, tokensLocal, outBase);
                    }
                    ++globalFrag;
                }
                SetFlag<HardEvent::FIX_MTE1>(1);
                WaitFlag<HardEvent::FIX_MTE1>(1);

                // Prefetch nextTile activation & scales while Panel 1 Vector drains.
                if (tIdx + 1 < numTiles) {
                    if (nextTile.valid <= 16U) {
                        downFetchActivationSlice(nextTile.row, nextTile.valid, (tIdx + 1) & 1, lhsBase, caBase);
                        actPrefetched = true;
                    } else {
                        actPrefetched = false;
                    }
                    downFetchScales(nextTile.expert, (tIdx + 1) % 3, ubF);
                } else {
                    actPrefetched = false;
                }

                for (uint32_t p1Idx = 0; p1Idx < panelChunks; ++p1Idx) {
                    const bool isSub0 = p1Idx < c0;
                    const uint32_t s = (isSub0 ? p1Idx : (p1Idx - c0)) * height;
                    downRunChunk(isSub0 ? sub0 : sub1, isSub0 ? 0U : 1U, currShSlot, 1U, s,
                                 panelChunks + p1Idx, false, p1Idx + 1 == panelChunks,
                                 relBase, dotBase, ubF, tokensLocal, outBase);
                }
                SetFlag<HardEvent::MTE1_FIX>(0);
                SetFlag<HardEvent::MTE1_FIX>(1);
                hasPrev = false;
            }
        }
        // Drain final tile if it was single-tile (multi-tile drains itself).
        if (hasPrev) {
            const Tile lastTile = unpackTile(list[prevIdx]);
            const uint32_t lastSlot = prevIdx & 1;
            const uint32_t lastShSlot = prevIdx % 3;
            const uint32_t chunksPerPanel = (lastTile.valid + height - 1) / height;
            const uint32_t totalChunks = chunksPerPanel * panels;
            WaitFlag<HardEvent::FIX_MTE1>(lastSlot);
            for (uint32_t cIdx = 0; cIdx < totalChunks; ++cIdx) {
                const uint32_t p = cIdx / chunksPerPanel;
                const uint32_t s = (cIdx % chunksPerPanel) * height;
                downRunChunk(lastTile, lastSlot, lastShSlot, p, s, cIdx,
                             cIdx == 0, cIdx + 1 == totalChunks,
                             relBase, dotBase, ubF, tokensLocal, outBase);
            }
            SetFlag<HardEvent::MTE1_FIX>(lastSlot);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::M_MTE1>(4);    WaitFlag<HardEvent::M_MTE1>(5);
        WaitFlag<HardEvent::M_MTE2>(4);    WaitFlag<HardEvent::M_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(2);     WaitFlag<HardEvent::FIX_M>(3);
        WaitFlag<HardEvent::MTE1_FIX>(0);  WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::V_MTE2>(2);    WaitFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        PipeBarrier<PIPE_ALL>();
    }

public:
    __aicore__ inline void run(GM_ADDR xp,GM_ADDR wp,GM_ADDR scale,GM_ADDR list,GM_ADDR t,GM_ADDR out,GM_ADDR outScale=nullptr,uint32_t maxRows=512){
        x.SetGlobalBuffer((__gm__ int8_t*)xp);w.SetGlobalBuffer((__gm__ uint8_t*)wp);scales.SetGlobalBuffer((__gm__ ScaleStorage*)scale);
        countGM.SetGlobalBuffer((__gm__ int32_t*)list);tokenGM.SetGlobalBuffer((__gm__ float*)t);if constexpr (FusedActivation) {
            outputCodes.SetGlobalBuffer((__gm__ int8_t*)out);
            outputScales.SetGlobalBuffer((__gm__ float*)outScale);
        } else {
            y.SetGlobalBuffer((__gm__ half*)out);
        }
        const uint32_t cores=GetBlockNum(),block=GetBlockIdx();
        if constexpr (FusedActivation && compact && K == 2048 && N == W && W == 1024) {
            if (cores == 1) {
                runPipelinedUp(maxRows);
                return;
            }
        }
        if constexpr (!FusedActivation && compact && K == 512 && N == 2 * W && W == 1024) {
            if (cores == 1) {
                runPipelinedDown(maxRows);
                return;
            }
        }
        TPipe pipe;
        pipe.InitBuffer(work,(26*W+768)*4);
        pipe.InitBuffer(lhs,K*16);
        pipe.InitBuffer(relay,(N/W)*G*relayRows*W*4);
        if constexpr (relayRows == 16) {
            pipe.InitBuffer(rhs,sliceK*W/2);
        }
        pipe.InitBuffer(a,K*16);pipe.InitBuffer(b,sliceK*W/2);pipe.InitBuffer(c,2*16*W*4);
        if constexpr (FusedActivation) {
            // Rounded FP16 row + inv scratch + up to 16 rows of INT8 codes and FP32 scales.
            pipe.InitBuffer(activationWork, 2 * activationWidth * sizeof(half) + tensorRows * (activationWidth + sizeof(float)));
        }
        acc=work.Get<float>();dots=acc[16*W].template ReinterpretCast<int32_t>();packedScale=acc[24*W];
        tokens=acc[26*W];counts=acc[26*W+512].template ReinterpretCast<int32_t>();
        DataCopy(counts,countGM,256);DataCopy(tokens,tokenGM,512);PipeBarrier<PIPE_ALL>();
        Tile pending{};
        uint32_t pendingRelayRow = 0;
        uint32_t base=0,taskBase=0;
        auto countsU64 = counts.template ReinterpretCast<uint64_t>();
        for(uint32_t pair=0;pair<128;++pair){
            const uint64_t packed = countsU64.GetValue(pair);
            if (packed == 0) continue;
            for(uint32_t sub=0;sub<2;++sub){
                const uint32_t expert = (pair << 1) | sub;
                const uint32_t total = static_cast<uint32_t>((packed >> (sub * 32)) & 0xffffffffULL);
                if (total == 0) continue;
                const uint32_t tiles = (total + 15) >> 4;
                const uint32_t first = (block + cores - taskBase % cores) % cores;
                for(uint32_t i=first;i<tiles;i+=cores){
                    const uint32_t row=base+i*16, valid=total-i*16<16?total-i*16:16;
                    if constexpr (K == 2048 && N == W && compact) {
                        upperTile({expert, row, valid}, pending, pendingRelayRow);
                        continue;
                    }
                    if constexpr (K == 512 && N == 2 * W) {
                        lowerTile({expert, row, valid}, pending, pendingRelayRow);
                        continue;
                    }
                    activation(row,valid);
                    if constexpr (N == 2 * W) downProduct(expert, valid);
                    for(uint32_t col=0;col<N;col+=W){
                        if constexpr (N == W) product(expert,col,valid);
                        post(expert,row,valid,col);
                    }
                }
                base+=total;taskBase+=tiles;
            }
        }
        if constexpr (K == 2048 && N == W && compact) {
            if (pending.valid) post(pending.expert, pending.row, pending.valid, 0, pendingRelayRow);
        }
        if constexpr (K == 512 && N == 2 * W) {
            if (pending.valid) finishDown(pending, pendingRelayRow);
        }
    }
};
}
