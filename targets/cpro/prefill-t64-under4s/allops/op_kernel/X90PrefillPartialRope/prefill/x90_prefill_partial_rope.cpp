#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr Reg::CastTrait kHalfRne = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The parent converts all Q/K channels through binary32, which quiets signaling NaNs
// while preserving the half sign, NaN payload, finite values and infinities.
__aicore__ inline void QuietTail(LocalTensor<half> buffer, uint16_t count) {
    auto p = reinterpret_cast<__ubuf__ uint16_t*>(buffer.GetPhyAddr());
    __VEC_SCOPE__ {
        constexpr uint16_t lanes = GetVecLen()/sizeof(uint16_t);
        auto all = Reg::CreateMask<uint16_t,Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint16_t> signless, inf, quiet, word, mag, patched;
        Reg::MaskReg nan;
        Reg::Duplicate(signless, static_cast<uint16_t>(0x7fff), all);
        Reg::Duplicate(inf, static_cast<uint16_t>(0x7c00), all);
        Reg::Duplicate(quiet, static_cast<uint16_t>(0x0200), all);
        for (uint16_t block=0; block<count/lanes; ++block) {
            Reg::DataCopy(word,p+block*lanes);
            Reg::And(mag,word,signless,all);
            Reg::Compare<uint16_t,CMPMODE::GT>(nan,mag,inf,all);
            Reg::Or(patched,word,quiet,all);
            Reg::Select(word,patched,word,nan);
            Reg::DataCopy(p+block*lanes,word,all);
        }
    }
}

// The L300 high-level Cast<float -> half> saturates infinities/overflows to max finite.
__aicore__ inline void NarrowIeee(LocalTensor<half> dst, LocalTensor<float> src, uint16_t rows) {
    auto in = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
    auto out = reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr());
    __VEC_SCOPE__ {
        Reg::RegTensor<float> value;
        Reg::RegTensor<half> result;
        auto all = Reg::CreateMask<float,Reg::MaskPattern::ALL>();
        for (uint16_t row = 0; row < rows; ++row) {
            Reg::DataCopy(value, in + row * 64);
            Reg::Cast<half,float,kHalfRne>(result, value, all);
            Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(out + row * 64, result, all);
        }
    }
}

// Raw unsigned magnitudes distinguish NaN, Inf, finite max and all signed-zero encodings.
__aicore__ inline void MaxInputMagnitude(LocalTensor<uint16_t> dst, LocalTensor<half> x,
                                         LocalTensor<half> cosSin, uint16_t rows) {
    auto data = reinterpret_cast<__ubuf__ uint16_t*>(x.GetPhyAddr());
    auto tables = reinterpret_cast<__ubuf__ uint16_t*>(cosSin.GetPhyAddr());
    auto out = reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr());
    __VEC_SCOPE__ {
        constexpr uint16_t lanes = GetVecLen()/sizeof(uint16_t);
        auto all = Reg::CreateMask<uint16_t,Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint16_t> signless, largest, word;
        Reg::Duplicate(signless, static_cast<uint16_t>(0x7fff), all);
        Reg::Duplicate(largest, static_cast<uint16_t>(0), all);
        for (uint16_t block=0; block < rows*64/lanes; ++block) {
            Reg::DataCopy(word, data + block*lanes);
            Reg::And(word, word, signless, all);
            Reg::Max(largest, largest, word, all);
        }
        for (uint16_t block=0; block < 512/lanes; ++block) {
            Reg::DataCopy(word, tables + block*lanes);
            Reg::And(word, word, signless, all);
            Reg::Max(largest, largest, word, all);
        }
        Reg::ReduceMax(word, largest, all);
        Reg::DataCopy(out, word, all);
    }
}

// Products of finite binary16 values are exactly representable in binary32.
// A non-finite input produces either infinity or a NaN. A zero return represents a finite product.
__aicore__ inline uint16_t NonfiniteProduct(uint16_t lhs, uint16_t rhs) {
    uint16_t a=lhs & 0x7fff, b=rhs & 0x7fff;
    if (b > 0x7c00) return rhs | 0x0200;
    if (a > 0x7c00) return lhs | 0x0200;
    if (a != 0x7c00 && b != 0x7c00) return 0;
    if (a == 0 || b == 0) return 0xfe00;
    return ((lhs ^ rhs) & 0x8000) | 0x7c00;
}

__aicore__ inline void PreserveNonfinite(LocalTensor<half> dst, LocalTensor<half> x,
                                         LocalTensor<half> cos, LocalTensor<half> sin,
                                         uint16_t heads, uint16_t rows) {
    auto out=dst.ReinterpretCast<uint16_t>(), vals=x.ReinterpretCast<uint16_t>();
    auto c=cos.ReinterpretCast<uint16_t>(), s=sin.ReinterpretCast<uint16_t>();
    for (uint16_t row=0; row<rows; ++row) {
        uint16_t pos=(row/heads)*64;
        for (uint16_t dim=0; dim<64; ++dim) {
            uint16_t a=vals.GetValue(row*64+dim), b=vals.GetValue(row*64+(dim^32));
            uint16_t cc=c.GetValue(pos+dim), ss=s.GetValue(pos+dim);
            uint16_t left=NonfiniteProduct(a,cc);
            uint16_t right=NonfiniteProduct(dim<32 ? static_cast<uint16_t>(b^0x8000) : b,ss);
            if ((right & 0x7fff) > 0x7c00) out.SetValue(row*64+dim,right);
            else if ((left & 0x7fff) > 0x7c00) out.SetValue(row*64+dim,left);
            else if (left && right && left != right) out.SetValue(row*64+dim,0xfe00);
            else if (left || right) out.SetValue(row*64+dim,left ? left : right);
        }
    }
}
}  // namespace

extern "C" __global__ __aicore__ void x90_prefill_partial_rope(GM_ADDR x, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg,tiling);
    constexpr uint32_t tokensPerTile = 4;
    constexpr uint32_t widths = 64;
    constexpr uint32_t tailWidth = 192;
    constexpr uint32_t maxRows = tokensPerTile * 16;
    constexpr uint32_t tableLen = tokensPerTile * widths;
    const uint32_t heads = cfg.heads;
    const uint32_t rows = tokensPerTile * heads;
    GlobalTensor<half> input, out, cosTable, sinTable;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    cosTable.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos));
    sinTable.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sin));
    TPipe pipe;
    TBuf<TPosition::VECCALC> bank;
    pipe.InitBuffer(bank, 96 * 1024);
    auto tail = bank.Get<half>();
    auto prefix = tail[maxRows * tailWidth];
    auto cosIn = prefix[maxRows * widths];
    auto sinIn = cosIn[tableLen];
    auto values = sinIn[tableLen].ReinterpretCast<float>();
    auto direct = values[maxRows * widths];
    auto rotated = direct[maxRows * widths];
    auto cosF = rotated[maxRows * widths];
    auto sinF = cosF[tableLen];
    auto rounded = sinF[tableLen].ReinterpretCast<half>();
    auto magnitude = rounded[maxRows * widths].ReinterpretCast<uint16_t>();
    for (uint32_t t = 0; t < 64; t += tokensPerTile) {
        const uint32_t offset = t * heads * 256;
        const uint16_t bursts = static_cast<uint16_t>(rows);
        DataCopy(prefix,input[offset],DataCopyParams{bursts,4,12,0});
        DataCopy(tail,input[offset + widths],DataCopyParams{bursts,12,4,0});
        DataCopy(cosIn,cosTable[t * widths],tableLen);
        DataCopy(sinIn,sinTable[t * widths],tableLen);
        PipeBarrier<PIPE_ALL>();
        QuietTail(tail,rows * tailWidth);
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[offset + widths],tail,DataCopyParams{bursts,12,0,4});
        Cast(values,prefix,RoundMode::CAST_NONE,rows * widths);
        Cast(cosF,cosIn,RoundMode::CAST_NONE,tableLen);
        Cast(sinF,sinIn,RoundMode::CAST_NONE,tableLen);
        PipeBarrier<PIPE_V>();
        const uint8_t repeats = static_cast<uint8_t>(heads);
        for (uint32_t token = 0; token < tokensPerTile; ++token) {
            const uint32_t base = token * heads * widths;
            const uint32_t table = token * widths;
            Mul<float>(direct[base],values[base],cosF[table],64,repeats,{1,1,1,8,8,0});
            Muls<float>(rotated[base],values[base + 32],-1.0f,32,repeats,{1,1,8,8});
            PipeBarrier<PIPE_V>();
            Mul<float>(rotated[base],rotated[base],sinF[table],32,repeats,{1,1,1,8,8,0});
            Mul<float>(rotated[base + 32],values[base],sinF[table + 32],32,repeats,{1,1,1,8,8,0});
        }
        PipeBarrier<PIPE_V>();
        Add(direct,direct,rotated,rows * widths);
        PipeBarrier<PIPE_V>();
        NarrowIeee(rounded,direct,rows);
        MaxInputMagnitude(magnitude,prefix,cosIn,rows);
        PipeBarrier<PIPE_ALL>();
        if (magnitude.GetValue(0) >= 0x7c00) {
            PreserveNonfinite(rounded,prefix,cosIn,sinIn,heads,rows);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[offset],rounded,DataCopyParams{bursts,4,0,12});
        PipeBarrier<PIPE_ALL>();
    }
}
