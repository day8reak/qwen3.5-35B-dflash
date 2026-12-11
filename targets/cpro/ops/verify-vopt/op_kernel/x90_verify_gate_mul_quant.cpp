#include "kernel_operator.h"
using namespace AscendC;

// Fused ctx * sigmoid(gate) + DynamicQuant (supports M=16 AND M=8!).
// Input:  ctx[M, 4096] FP16, gate[M, 4096] FP16
// Output: codes[M, 4096] INT8, scales[M] FP32
// Eliminates X90TargetSigmoid4096 + Mul + DynamicQuant = 30 ops across 10 Full-Attn layers!
namespace VerifyGateMulQuant {

constexpr uint32_t kWidth = 4096;
constexpr uint32_t kTileRows = 2;
constexpr uint32_t kTileElems = kTileRows * kWidth;

__simd_vf__ inline void GateMulQuantRow(
    __ubuf__ half* ctxRow, __ubuf__ half* gateRow, __ubuf__ int8_t* codeRow, __ubuf__ float* scaleOut) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto allH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> one, clamp20, maxFp, zero, limit;
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(clamp20, 20.0f, all);
    Reg::Duplicate(maxFp, 0.0f, all);
    Reg::Duplicate(zero, 0.0f, all);
    Reg::Duplicate(limit, 127.0f, all);

    for (uint16_t j = 0; j < kWidth; j += 64) {
        Reg::RegTensor<half> hc, hg, hs, hp;
        Reg::RegTensor<float> gf, arg, sig, pf, af;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hc, ctxRow + j);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hg, gateRow + j);
        Reg::Cast<float, half, h2f>(gf, hg, all);
        Reg::Muls(arg, gf, -1.0f, all);
        Reg::Min(arg, arg, clamp20, all);
        Reg::Exp(arg, arg, all);
        Reg::Adds(arg, arg, 1.0f, all);
        Reg::Div(sig, one, arg, all);
        Reg::Cast<half, float, f2h>(hs, sig, all);
        Reg::Mul(hp, hc, hs, allH);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(ctxRow + j, hp, all);
        Reg::Cast<float, half, h2f>(pf, hp, all);
        Reg::Abs(af, pf, all);
        Reg::Max(maxFp, maxFp, af, all);
    }

    Reg::RegTensor<float> redMax, a, scOut, den, invQ;
    Reg::MaskReg positive;
    Reg::ReduceMax(redMax, maxFp, all);
    Reg::Duplicate(a, redMax, all);
    Reg::Div(scOut, a, limit, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut, scOut, all);
    Reg::Compare<float, CMPMODE::GT>(positive, a, zero, all);
    Reg::Select(den, a, one, positive);
    Reg::Div(invQ, limit, den, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint16_t j = 0; j < kWidth; j += 64) {
        Reg::RegTensor<half> hv;
        Reg::RegTensor<float> fp, val;
        Reg::RegTensor<int32_t> q;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, ctxRow + j);
        Reg::Cast<float, half, h2f>(fp, hv, all);
        Reg::Mul(val, fp, invQ, all);
        Reg::Cast<int32_t, float, nearest>(q, val, all);
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint16_t>&>(q), reinterpret_cast<Reg::RegTensor<uint32_t>&>(q));
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint8_t>&>(q), reinterpret_cast<Reg::RegTensor<uint16_t>&>(q));
        Reg::DataCopy(codeRow + j, reinterpret_cast<Reg::RegTensor<int8_t>&>(q), bytes);
    }
}

template<uint32_t kRows>
__aicore__ inline void Run(GM_ADDR ctx, GM_ADDR gate, GM_ADDR codes, GM_ADDR scales) {
    GlobalTensor<half> ctxGm, gateGm;
    GlobalTensor<int8_t> codesGm;
    GlobalTensor<float> scalesGm;
    ctxGm.SetGlobalBuffer((__gm__ half*)ctx);
    gateGm.SetGlobalBuffer((__gm__ half*)gate);
    codesGm.SetGlobalBuffer((__gm__ int8_t*)codes);
    scalesGm.SetGlobalBuffer((__gm__ float*)scales);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 84 * 1024);

    auto ctxBase   = buf.Get<half>();
    auto gateBase  = ctxBase[2 * kTileElems];
    auto codeBase  = gateBase[2 * kTileElems].ReinterpretCast<int8_t>();
    auto scalesAll = codeBase[2 * kTileElems].ReinterpretCast<float>();

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    constexpr uint32_t kTiles = kRows / kTileRows;
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(ctxBase[0], ctxGm[0], kTileElems);
    DataCopy(gateBase[0], gateGm[0], kTileElems);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t t = 0; t < kTiles; ++t) {
        const uint32_t slot = t & 1;
        if (t + 1 < kTiles) {
            const uint32_t nxt = (t + 1) & 1;
            WaitFlag<HardEvent::V_MTE2>(nxt);
            DataCopy(ctxBase[nxt * kTileElems], ctxGm[(t + 1) * kTileElems], kTileElems);
            DataCopy(gateBase[nxt * kTileElems], gateGm[(t + 1) * kTileElems], kTileElems);
            SetFlag<HardEvent::MTE2_V>(nxt);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        for (uint32_t r = 0; r < kTileRows; ++r) {
            GateMulQuantRow(
                (__ubuf__ half*)ctxBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ half*)gateBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ int8_t*)codeBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ float*)scalesAll[t * kTileRows + r].GetPhyAddr());
        }

        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(codesGm[t * kTileElems], codeBase[slot * kTileElems], kTileElems);
        SetFlag<HardEvent::MTE3_V>(slot);
    }

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(scalesGm, scalesAll, kRows);
    PipeBarrier<PIPE_ALL>();
}
} // namespace VerifyGateMulQuant

extern "C" __global__ __aicore__ void x90_verify_gate_mul_quant(
    GM_ADDR ctx, GM_ADDR gate, GM_ADDR codes, GM_ADDR scales, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        VerifyGateMulQuant::Run<8>(ctx, gate, codes, scales);
    } else {
        VerifyGateMulQuant::Run<16>(ctx, gate, codes, scales);
    }
}
