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
    GET_TILING_DATA(cfg, tiling);
    constexpr uint32_t kHeadDim = 256;
    constexpr uint32_t kRotDim = 64;
    const uint32_t heads = cfg.heads;
    const uint32_t totalTokens = cfg.tokens;
    // Choose tokensPerTile so each double-buffered slot is <= 32 KiB:
    // heads=16 -> 4 tokens (4*16*256*2 = 32 KiB); heads=2 -> 16 tokens (16*2*256*2 = 16 KiB).
    const uint32_t tokensPerTile = (heads == 16) ? 4 : 16;
    const uint32_t tileElems = tokensPerTile * heads * kHeadDim;
    const uint32_t tabElems = tokensPerTile * kRotDim;
    const uint32_t numTiles = totalTokens / tokensPerTile;

    GlobalTensor<half> input, out, cosTable, sinTable;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    cosTable.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos));
    sinTable.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sin));

    // UB layout (~78 KiB <= 128 KiB):
    // xBase[2 * 16384 half] (64 KiB) | cosBase[2 * 1024 half] (4 KiB) | sinBase[2 * 1024 half] (4 KiB)
    // tmpF[(16*64 + 64) float] (4.25 KiB)
    constexpr uint32_t kMaxTileElems = 4 * 16 * kHeadDim;  // 16384 halfs = 32 KiB
    constexpr uint32_t kMaxTabElems = 16 * kRotDim;        // 1024 halfs = 2 KiB
    TPipe pipe;
    TBuf<TPosition::VECCALC> bank;
    pipe.InitBuffer(bank, 80 * 1024);
    auto xBase = bank.Get<half>();
    auto cosBase = xBase[2 * kMaxTileElems];
    auto sinBase = cosBase[2 * kMaxTabElems];
    auto tmpF = sinBase[2 * kMaxTabElems].ReinterpretCast<float>();

    SetFlag<HardEvent::MTE3_MTE2>(0);
    SetFlag<HardEvent::MTE3_MTE2>(1);

    if (numTiles > 0) {
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        DataCopy(xBase[0], input[0], tileElems);
        DataCopy(cosBase[0], cosTable[0], tabElems);
        DataCopy(sinBase[0], sinTable[0], tabElems);
        SetFlag<HardEvent::MTE2_V>(0);
    }
    const uint16_t tokCount16 = static_cast<uint16_t>(tokensPerTile);
    const uint16_t heads16 = static_cast<uint16_t>(heads);
    auto tmpPtr = reinterpret_cast<__ubuf__ float*>(tmpF.GetPhyAddr());

    for (uint32_t ti = 0; ti < numTiles; ++ti) {
        const uint32_t slot = ti & 1;
        if (ti + 1 < numTiles) {
            const uint32_t nextSlot = (ti + 1) & 1;
            const uint32_t nextTok0 = (ti + 1) * tokensPerTile;
            WaitFlag<HardEvent::MTE3_MTE2>(nextSlot);
            DataCopy(xBase[nextSlot * kMaxTileElems], input[nextTok0 * heads * kHeadDim], tileElems);
            DataCopy(cosBase[nextSlot * kMaxTabElems], cosTable[nextTok0 * kRotDim], tabElems);
            DataCopy(sinBase[nextSlot * kMaxTabElems], sinTable[nextTok0 * kRotDim], tabElems);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(slot);

        auto xp = reinterpret_cast<__ubuf__ half*>(xBase[slot * kMaxTileElems].GetPhyAddr());
        auto cp = reinterpret_cast<__ubuf__ half*>(cosBase[slot * kMaxTabElems].GetPhyAddr());
        auto sp = reinterpret_cast<__ubuf__ half*>(sinBase[slot * kMaxTabElems].GetPhyAddr());

        __VEC_SCOPE__ {
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            uint32_t m32 = 32;
            auto mask32 = Reg::UpdateMask<float>(m32);
            static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            Reg::RegTensor<half> hc, hs, hx0, hx1, hout;
            Reg::RegTensor<float> cLo, cHi, sLo, sHi, xLo, xHi, oLo, oHi, negSLo, fullF;
            for (uint16_t tok = 0; tok < tokCount16; ++tok) {
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc, cp + tok * 64);
                Reg::Cast<float, half, h2f>(cLo, hc, mask32);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc, cp + tok * 64 + 32);
                Reg::Cast<float, half, h2f>(cHi, hc, mask32);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + tok * 64);
                Reg::Cast<float, half, h2f>(sLo, hs, mask32);
                Reg::Neg(negSLo, sLo, mask32);
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hs, sp + tok * 64 + 32);
                Reg::Cast<float, half, h2f>(sHi, hs, mask32);

                const uint32_t tokOff = static_cast<uint32_t>(tok) * heads16 * 256;
                for (uint16_t h = 0; h < heads16; ++h) {
                    const uint32_t rowOff = tokOff + static_cast<uint32_t>(h) * 256;
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx0, xp + rowOff);
                    Reg::Cast<float, half, h2f>(xLo, hx0, mask32);
                    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx1, xp + rowOff + 32);
                    Reg::Cast<float, half, h2f>(xHi, hx1, mask32);

                    Reg::Mul(oLo, xLo, cLo, mask32);
                    Reg::MulAddDst(oLo, xHi, negSLo, mask32);
                    Reg::Mul(oHi, xHi, cHi, mask32);
                    Reg::MulAddDst(oHi, xLo, sHi, mask32);

                    Reg::DataCopy(tmpPtr + h * 64, oLo, mask32);
                    Reg::DataCopy(tmpPtr + h * 64 + 32, oHi, mask32);
                }
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                for (uint16_t h = 0; h < heads16; ++h) {
                    const uint32_t rowOff = tokOff + static_cast<uint32_t>(h) * 256;
                    Reg::DataCopy(fullF, tmpPtr + h * 64);
                    Reg::Cast<half, float, kHalfRne>(hout, fullF, all);
                    Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(xp + rowOff, hout, all);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        const uint32_t tok0 = ti * tokensPerTile;
        DataCopy(out[tok0 * heads * kHeadDim], xBase[slot * kMaxTileElems], tileElems);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }

    WaitFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
}
