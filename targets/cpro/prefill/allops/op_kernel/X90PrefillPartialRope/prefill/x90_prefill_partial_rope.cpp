#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr Reg::CastTrait kHalfRne = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
}  // namespace

extern "C" __global__ __aicore__ void x90_prefill_partial_rope(GM_ADDR x, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    constexpr uint32_t kHeadDim = 256;
    constexpr uint32_t kRotDim = 64;
    const uint32_t heads = cfg.heads;
    const uint32_t totalTokens = cfg.tokens;
    // Choose tokensPerTile so each double-buffered slot is <= 32 KiB:
    // heads=16 -> min(T, 4) tokens; heads=2 -> min(T, 16) tokens (supports T=1 Decode and T=64/128/256 Prefill).
    const uint32_t maxTokensPerTile = (heads == 16) ? 4 : 16;
    const uint32_t tokensPerTile = (totalTokens < maxTokensPerTile) ? totalTokens : maxTokensPerTile;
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
