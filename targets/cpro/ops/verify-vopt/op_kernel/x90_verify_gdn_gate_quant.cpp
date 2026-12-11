#include "kernel_operator.h"
using namespace AscendC;

// Fused TargetGdnGate + DynamicQuant (supports M=16 AND M=8!).
// Input:  core[M, 4096] FP16, gamma[128] FP16, gate[M, 4096] FP16
// Output: codes[M, 4096] INT8, scales[M] FP32
// Eliminates 30x DynamicQuant + 30x 128 KB DDR roundtrips across 30 GDN layers!
namespace VerifyGdnGateQuant {

constexpr uint32_t kWidth = 4096;
constexpr uint32_t kHeads = 32;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kTileRows = 2;
constexpr uint32_t kTileElems = kTileRows * kWidth; // 8192

__simd_vf__ inline void GdnGateQuantRow(
    __ubuf__ half* coreRow, __ubuf__ half* gateRow, __ubuf__ float* gammaF,
    __ubuf__ int8_t* codeRow, __ubuf__ float* scaleOut, __ubuf__ float* scalarScratch) {
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t lanes = 64;
    auto bytes = Reg::UpdateMask<uint8_t>(lanes);
    static constexpr Reg::CastTrait h2f = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait f2h = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                           Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait nearest = {Reg::RegLayout::UNKNOWN, Reg::SatMode::SAT,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    Reg::RegTensor<float> g0, g1, one, maxFp, zero, limit;
    Reg::LoadAlign(g0, gammaF);
    Reg::LoadAlign(g1, gammaF + 64);
    Reg::Duplicate(one, 1.0f, all);
    Reg::Duplicate(maxFp, 0.0f, all);
    Reg::Duplicate(zero, 0.0f, all);
    Reg::Duplicate(limit, 127.0f, all);

    // Pass 1: RMSNorm(core, gamma) * SiLU(gate) -> FP16 in-place in coreRow + track absmax
    for (uint16_t h = 0; h < kHeads; ++h) {
        __ubuf__ half* cp = coreRow + h * kHeadDim;
        __ubuf__ half* gp = gateRow + h * kHeadDim;
        Reg::RegTensor<half> hx0, hx1, hz0, hz1;
        Reg::RegTensor<float> x0, x1, sq0, sq1, s, inv, z0, z1, d0, d1, silu0, silu1, a0, a1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx0, cp);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hx1, cp + 64);
        Reg::Cast<float, half, h2f>(x0, hx0, all);
        Reg::Cast<float, half, h2f>(x1, hx1, all);
        Reg::Mul(sq0, x0, x0, all);
        Reg::Mul(sq1, x1, x1, all);
        Reg::Add(sq0, sq0, sq1, all);
        Reg::ReduceSum(s, sq0, all);
        Reg::Muls(s, s, 1.0f / 128.0f, all);
        Reg::Adds(s, s, 1e-6f, all);
        Reg::Sqrt(s, s, all);
        Reg::Div(inv, one, s, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scalarScratch, inv, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, scalarScratch);

        Reg::Mul(x0, x0, inv, all);
        Reg::Mul(x1, x1, inv, all);
        Reg::Mul(x0, x0, g0, all);
        Reg::Mul(x1, x1, g1, all);

        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hz0, gp);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hz1, gp + 64);
        Reg::Cast<float, half, h2f>(z0, hz0, all);
        Reg::Cast<float, half, h2f>(z1, hz1, all);
        Reg::Muls(d0, z0, -1.0f, all);
        Reg::Muls(d1, z1, -1.0f, all);
        Reg::Exp(d0, d0, all);
        Reg::Exp(d1, d1, all);
        Reg::Adds(d0, d0, 1.0f, all);
        Reg::Adds(d1, d1, 1.0f, all);
        Reg::Div(silu0, z0, d0, all);
        Reg::Div(silu1, z1, d1, all);

        Reg::Mul(x0, x0, silu0, all);
        Reg::Mul(x1, x1, silu1, all);
        Reg::Cast<half, float, f2h>(hx0, x0, all);
        Reg::Cast<half, float, f2h>(hx1, x1, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(cp, hx0, all);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(cp + 64, hx1, all);

        Reg::Cast<float, half, h2f>(a0, hx0, all);
        Reg::Cast<float, half, h2f>(a1, hx1, all);
        Reg::Abs(a0, a0, all);
        Reg::Abs(a1, a1, all);
        Reg::Max(maxFp, maxFp, a0, all);
        Reg::Max(maxFp, maxFp, a1, all);
    }

    // Pass 2: DynamicQuant over 4096 FP16 elements -> INT8 codes + FP32 scale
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
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, coreRow + j);
        Reg::Cast<float, half, h2f>(fp, hv, all);
        Reg::Mul(val, fp, invQ, all);
        Reg::Cast<int32_t, float, nearest>(q, val, all);
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint16_t>&>(q), reinterpret_cast<Reg::RegTensor<uint32_t>&>(q));
        Reg::Pack(reinterpret_cast<Reg::RegTensor<uint8_t>&>(q), reinterpret_cast<Reg::RegTensor<uint16_t>&>(q));
        Reg::DataCopy(codeRow + j, reinterpret_cast<Reg::RegTensor<int8_t>&>(q), bytes);
    }
}

template<uint32_t kRows>
__aicore__ inline void Run(GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR codes, GM_ADDR scales) {
    GlobalTensor<half> coreGm, gammaGm, gateGm;
    GlobalTensor<int8_t> codesGm;
    GlobalTensor<float> scalesGm;
    coreGm.SetGlobalBuffer((__gm__ half*)core);
    gammaGm.SetGlobalBuffer((__gm__ half*)gamma, kHeadDim);
    gateGm.SetGlobalBuffer((__gm__ half*)gate);
    codesGm.SetGlobalBuffer((__gm__ int8_t*)codes);
    scalesGm.SetGlobalBuffer((__gm__ float*)scales);

    // UB: core[2](32KB) + gate[2](32KB) + codes[2](16KB) + gamma(512B) + scales(64B) + scratch(256B) = ~82 KB << 128 KB
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 88 * 1024);

    auto coreBase  = buf.Get<half>();                                       // 2 * 8192 half = 32 KB
    auto gateBase  = coreBase[2 * kTileElems];                              // 2 * 8192 half = 32 KB
    auto codeBase  = gateBase[2 * kTileElems].ReinterpretCast<int8_t>();    // 2 * 8192 int8 = 16 KB
    auto gammaF    = codeBase[2 * kTileElems].ReinterpretCast<float>();     // 128 float = 512 B
    auto scalesAll = gammaF[kHeadDim];                                      // 16 float = 64 B
    auto scratch   = scalesAll[16];                                         // 64 float = 256 B

    DataCopy(coreBase[0], gammaGm, kHeadDim);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(gammaF, coreBase[0], RoundMode::CAST_NONE, kHeadDim);
    PipeBarrier<PIPE_ALL>();

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    constexpr uint32_t kTiles = kRows / kTileRows;
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(coreBase[0], coreGm[0], kTileElems);
    DataCopy(gateBase[0], gateGm[0], kTileElems);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t t = 0; t < kTiles; ++t) {
        const uint32_t slot = t & 1;
        if (t + 1 < kTiles) {
            const uint32_t nxt = (t + 1) & 1;
            WaitFlag<HardEvent::V_MTE2>(nxt);
            DataCopy(coreBase[nxt * kTileElems], coreGm[(t + 1) * kTileElems], kTileElems);
            DataCopy(gateBase[nxt * kTileElems], gateGm[(t + 1) * kTileElems], kTileElems);
            SetFlag<HardEvent::MTE2_V>(nxt);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);

        for (uint32_t r = 0; r < kTileRows; ++r) {
            GdnGateQuantRow(
                (__ubuf__ half*)coreBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ half*)gateBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ float*)gammaF.GetPhyAddr(),
                (__ubuf__ int8_t*)codeBase[slot * kTileElems + r * kWidth].GetPhyAddr(),
                (__ubuf__ float*)scalesAll[t * kTileRows + r].GetPhyAddr(),
                (__ubuf__ float*)scratch.GetPhyAddr());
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
} // namespace VerifyGdnGateQuant

extern "C" __global__ __aicore__ void x90_verify_gdn_gate_quant(
    GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR codes, GM_ADDR scales, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    if (t.rows == 8) {
        VerifyGdnGateQuant::Run<8>(core, gamma, gate, codes, scales);
    } else {
        VerifyGdnGateQuant::Run<16>(core, gamma, gate, codes, scales);
    }
}
