#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kHeads = 16;
constexpr uint32_t kDim = 128;
constexpr uint32_t kStateElements = kDim * kDim;
constexpr uint32_t kFloatLanes = 64;
constexpr uint32_t kHalfVector = 128;
constexpr float kQueryScale = 0.08838834764831845f;
constexpr half kL2Epsilon = static_cast<half>(1.0e-6f);

constexpr MicroAPI::CastTrait kHalfToFloat = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kFloatToHalf = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

struct UbLayout {
    __ubuf__ float *state;
    __ubuf__ half *qRaw;
    __ubuf__ half *kRaw;
    __ubuf__ half *vRaw;
    __ubuf__ half *qNorm;
    __ubuf__ half *kNorm;
    __ubuf__ half *core;
    __ubuf__ half *a;
    __ubuf__ half *b;
    __ubuf__ half *dtBias;
    __ubuf__ float *aLog;
    __ubuf__ half *betaHalf;
    __ubuf__ float *beta;
    __ubuf__ float *decayFactor;
    __ubuf__ float *delta;
    __ubuf__ float *qNormFloat;
    __ubuf__ float *kNormFloat;
};

__aicore__ inline UbLayout MakeUbLayout(uint32_t sequence)
{
    __ubuf__ half *base = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    UbLayout layout;
    layout.state = reinterpret_cast<__ubuf__ float *>(base);
    layout.qRaw = base + kStateElements * 2U;
    layout.kRaw = layout.qRaw + kHalfVector;
    layout.vRaw = layout.kRaw + kHalfVector;
    layout.qNorm = layout.vRaw + kHalfVector;
    layout.kNorm = layout.qNorm + kHalfVector;
    layout.core = layout.kNorm + kHalfVector;
    layout.a = layout.core + kHalfVector;
    layout.b = layout.a + sequence * kHeads;
    layout.dtBias = layout.b + sequence * kHeads;
    layout.aLog = reinterpret_cast<__ubuf__ float *>(layout.dtBias + 64U);
    layout.betaHalf = reinterpret_cast<__ubuf__ half *>(layout.aLog + 32U);
    layout.beta = reinterpret_cast<__ubuf__ float *>(layout.betaHalf + 64U);
    layout.decayFactor = layout.beta + sequence * kHeads;
    layout.delta = layout.decayFactor + sequence * kHeads;
    layout.qNormFloat = layout.delta + kHalfVector;
    layout.kNormFloat = layout.qNormFloat + kHalfVector;
    return layout;
}

__aicore__ inline void NormalizeFp16(__ubuf__ half *dst, __ubuf__ half *src)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg all =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg one =
            MicroAPI::CreateMask<half, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<half> value;
        MicroAPI::RegTensor<half> square;
        MicroAPI::RegTensor<half> sum;
        MicroAPI::RegTensor<half> variance;
        MicroAPI::RegTensor<half> correction;
        MicroAPI::RegTensor<half> inverse;
        MicroAPI::DataCopy(value, src);
        MicroAPI::Mul(square, value, value, all);
        MicroAPI::ReduceSum(sum, square, all);
        MicroAPI::Adds(sum, sum, kL2Epsilon, one);
        MicroAPI::Duplicate(variance, sum, all);
        MicroAPI::Rsqrt(sum, sum, one);
        MicroAPI::Mul(correction, variance, sum, one);
        MicroAPI::Mul(correction, correction, sum, one);
        MicroAPI::Muls(correction, correction, static_cast<half>(-0.5f), one);
        MicroAPI::Adds(correction, correction, static_cast<half>(1.5f), one);
        MicroAPI::Mul(sum, sum, correction, one);
        MicroAPI::Duplicate(inverse, sum, all);
        MicroAPI::Mul(value, value, inverse, all);
        MicroAPI::DataCopy(dst, value, all);
    }
}

template <bool kApplyQueryScale>
__aicore__ inline void CacheNormFp32(
    __ubuf__ float *dst, __ubuf__ half *src)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> halfA;
        MicroAPI::RegTensor<half> halfB;
        MicroAPI::RegTensor<float> floatA;
        MicroAPI::RegTensor<float> floatB;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            halfA, src);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            halfB, src + kFloatLanes);
        MicroAPI::Cast<float, half, kHalfToFloat>(floatA, halfA, mask);
        MicroAPI::Cast<float, half, kHalfToFloat>(floatB, halfB, mask);
        if constexpr (kApplyQueryScale) {
            MicroAPI::Muls(floatA, floatA, kQueryScale, mask);
            MicroAPI::Muls(floatB, floatB, kQueryScale, mask);
        }
        MicroAPI::DataCopy(dst, floatA, mask);
        MicroAPI::DataCopy(dst + kFloatLanes, floatB, mask);
    }
}

__aicore__ inline void PrepareGateRow(
    __ubuf__ float *betaOut, __ubuf__ float *decayOut,
    __ubuf__ half *a,
    __ubuf__ half *b, __ubuf__ half *dtBias, __ubuf__ float *aLog)
{
    __VEC_SCOPE__ {
        uint32_t activeHeads = kHeads;
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(activeHeads);
        MicroAPI::RegTensor<half> bHalf;
        MicroAPI::RegTensor<float> bFloat;
        MicroAPI::RegTensor<float> denominator;
        MicroAPI::RegTensor<half> rounded;
        MicroAPI::RegTensor<float> betaFloat;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(bHalf, b);
        MicroAPI::Cast<float, half, kHalfToFloat>(bFloat, bHalf, mask);
        MicroAPI::Muls(bFloat, bFloat, -1.0f, mask);
        MicroAPI::Exp(bFloat, bFloat, mask);
        MicroAPI::Adds(denominator, bFloat, 1.0f, mask);
        MicroAPI::Duplicate(bFloat, 1.0f, mask);
        MicroAPI::Div(bFloat, bFloat, denominator, mask);
        MicroAPI::Cast<half, float, kFloatToHalf>(rounded, bFloat, mask);
        MicroAPI::Cast<float, half, kHalfToFloat>(betaFloat, rounded, mask);
        MicroAPI::DataCopy(betaOut, betaFloat, mask);
    }
    __VEC_SCOPE__ {
        uint32_t activeHeads = kHeads;
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(activeHeads);
        MicroAPI::RegTensor<half> aHalf;
        MicroAPI::RegTensor<half> dtHalf;
        MicroAPI::RegTensor<float> x;
        MicroAPI::RegTensor<float> dt;
        MicroAPI::RegTensor<float> positive;
        MicroAPI::RegTensor<float> tail;
        MicroAPI::RegTensor<float> aLogReg;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(aHalf, a);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dtHalf, dtBias);
        MicroAPI::Cast<float, half, kHalfToFloat>(x, aHalf, mask);
        MicroAPI::Cast<float, half, kHalfToFloat>(dt, dtHalf, mask);
        MicroAPI::Add(x, x, dt, mask);
        MicroAPI::Maxs(positive, x, 0.0f, mask);
        MicroAPI::Abs(tail, x, mask);
        MicroAPI::Muls(tail, tail, -1.0f, mask);
        MicroAPI::Exp(tail, tail, mask);
        MicroAPI::Adds(tail, tail, 1.0f, mask);
        MicroAPI::Ln(tail, tail, mask);
        MicroAPI::Add(x, positive, tail, mask);
        MicroAPI::DataCopy(aLogReg, aLog);
        MicroAPI::Exp(aLogReg, aLogReg, mask);
        MicroAPI::Muls(aLogReg, aLogReg, -1.0f, mask);
        MicroAPI::Mul(x, x, aLogReg, mask);
        MicroAPI::Exp(x, x, mask);
        MicroAPI::DataCopy(decayOut, x, mask);
    }
}

__aicore__ inline void FirstPass(
    __ubuf__ float *state, __ubuf__ float *delta,
    __ubuf__ float *kNorm, __ubuf__ half *vRaw,
    __ubuf__ float *betaAddress, __ubuf__ float *decayAddress)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> decay;
        MicroAPI::RegTensor<float> kv0;
        MicroAPI::RegTensor<float> kv1;
        MicroAPI::Duplicate(kv0, 0.0f, mask);
        MicroAPI::Duplicate(kv1, 0.0f, mask);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(decay, decayAddress);
        for (uint16_t key = 0; key < kDim; ++key) {
            MicroAPI::RegTensor<float> kValue;
            MicroAPI::RegTensor<float> state0;
            MicroAPI::RegTensor<float> state1;
            MicroAPI::RegTensor<float> weighted0;
            MicroAPI::RegTensor<float> weighted1;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                kValue, kNorm + key);
            MicroAPI::DataCopy(state0, state + key * kDim);
            MicroAPI::DataCopy(state1, state + key * kDim + kFloatLanes);
            MicroAPI::Mul(state0, state0, decay, mask);
            MicroAPI::Mul(state1, state1, decay, mask);
            MicroAPI::Mul(weighted0, state0, kValue, mask);
            MicroAPI::Mul(weighted1, state1, kValue, mask);
            MicroAPI::Add(kv0, kv0, weighted0, mask);
            MicroAPI::Add(kv1, kv1, weighted1, mask);
            MicroAPI::DataCopy(state + key * kDim, state0, mask);
            MicroAPI::DataCopy(state + key * kDim + kFloatLanes, state1, mask);
        }
        MicroAPI::RegTensor<half> vHalf0;
        MicroAPI::RegTensor<half> vHalf1;
        MicroAPI::RegTensor<float> v0;
        MicroAPI::RegTensor<float> v1;
        MicroAPI::RegTensor<float> beta;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vHalf0, vRaw);
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(vHalf1, vRaw + kFloatLanes);
        MicroAPI::Cast<float, half, kHalfToFloat>(v0, vHalf0, mask);
        MicroAPI::Cast<float, half, kHalfToFloat>(v1, vHalf1, mask);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(beta, betaAddress);
        MicroAPI::Sub(v0, v0, kv0, mask);
        MicroAPI::Sub(v1, v1, kv1, mask);
        MicroAPI::Mul(v0, v0, beta, mask);
        MicroAPI::Mul(v1, v1, beta, mask);
        MicroAPI::DataCopy(delta, v0, mask);
        MicroAPI::DataCopy(delta + kFloatLanes, v1, mask);
    }
}

__aicore__ inline void SecondPass(
    __ubuf__ float *state, __ubuf__ float *delta,
    __ubuf__ float *qNorm, __ubuf__ float *kNorm, __ubuf__ half *core)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg mask =
            MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> delta0;
        MicroAPI::RegTensor<float> delta1;
        MicroAPI::RegTensor<float> out0;
        MicroAPI::RegTensor<float> out1;
        MicroAPI::DataCopy(delta0, delta);
        MicroAPI::DataCopy(delta1, delta + kFloatLanes);
        MicroAPI::Duplicate(out0, 0.0f, mask);
        MicroAPI::Duplicate(out1, 0.0f, mask);
        for (uint16_t key = 0; key < kDim; ++key) {
            MicroAPI::RegTensor<float> kValue;
            MicroAPI::RegTensor<float> qValue;
            MicroAPI::RegTensor<float> state0;
            MicroAPI::RegTensor<float> state1;
            MicroAPI::RegTensor<float> update0;
            MicroAPI::RegTensor<float> update1;
            MicroAPI::RegTensor<float> weighted0;
            MicroAPI::RegTensor<float> weighted1;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                kValue, kNorm + key);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                qValue, qNorm + key);
            MicroAPI::DataCopy(state0, state + key * kDim);
            MicroAPI::DataCopy(state1, state + key * kDim + kFloatLanes);
            MicroAPI::Mul(update0, delta0, kValue, mask);
            MicroAPI::Mul(update1, delta1, kValue, mask);
            MicroAPI::Add(state0, state0, update0, mask);
            MicroAPI::Add(state1, state1, update1, mask);
            MicroAPI::Mul(weighted0, state0, qValue, mask);
            MicroAPI::Mul(weighted1, state1, qValue, mask);
            MicroAPI::Add(out0, out0, weighted0, mask);
            MicroAPI::Add(out1, out1, weighted1, mask);
            MicroAPI::DataCopy(state + key * kDim, state0, mask);
            MicroAPI::DataCopy(state + key * kDim + kFloatLanes, state1, mask);
        }
        MicroAPI::RegTensor<half> coreHalf0;
        MicroAPI::RegTensor<half> coreHalf1;
        MicroAPI::Cast<half, float, kFloatToHalf>(coreHalf0, out0, mask);
        MicroAPI::Cast<half, float, kFloatToHalf>(coreHalf1, out1, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(core, coreHalf0, mask);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
            core + kFloatLanes, coreHalf1, mask);
    }
}

__aicore__ inline void ProcessEvents(
    GM_ADDR qRaw, GM_ADDR kRaw, GM_ADDR vRaw, GM_ADDR a, GM_ADDR b,
    GM_ADDR dtBias, GM_ADDR aLog, GM_ADDR state, GM_ADDR core,
    GM_ADDR newState, GM_ADDR checkpointState, uint32_t sequence, uint32_t blockIdx,
    bool saveCheckpoint, uint32_t inputTokenStride = kHeads * kDim,
    uint32_t kInputOffset = 0U, uint32_t vInputOffset = 0U)
{
    __gm__ half *qGm = reinterpret_cast<__gm__ half *>(qRaw);
    __gm__ half *kGm = reinterpret_cast<__gm__ half *>(kRaw);
    __gm__ half *vGm = reinterpret_cast<__gm__ half *>(vRaw);
    __gm__ half *aGm = reinterpret_cast<__gm__ half *>(a);
    __gm__ half *bGm = reinterpret_cast<__gm__ half *>(b);
    __gm__ half *dtGm = reinterpret_cast<__gm__ half *>(dtBias);
    __gm__ float *aLogGm = reinterpret_cast<__gm__ float *>(aLog);
    __gm__ float *stateGm = reinterpret_cast<__gm__ float *>(state);
    __gm__ half *coreGm = reinterpret_cast<__gm__ half *>(core);
    __gm__ float *newStateGm = reinterpret_cast<__gm__ float *>(newState);
    __gm__ float *checkpointGm = reinterpret_cast<__gm__ float *>(checkpointState);
    UbLayout ub = MakeUbLayout(sequence);

    copy_gm_to_ubuf(ub.a, aGm, 0, 1,
        static_cast<uint16_t>(sequence), 0, 0);
    copy_gm_to_ubuf(ub.b, bGm, 0, 1,
        static_cast<uint16_t>(sequence), 0, 0);
    copy_gm_to_ubuf(ub.dtBias, dtGm, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ub.aLog, aLogGm, 0, 1, 2, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, (event_t)0);
    wait_flag(PIPE_MTE2, PIPE_V, (event_t)0);
    for (uint32_t token = 0; token < sequence; ++token) {
        PrepareGateRow(ub.beta + token * kHeads,
            ub.decayFactor + token * kHeads,
            ub.a + token * kHeads, ub.b + token * kHeads,
            ub.dtBias, ub.aLog);
    }
    pipe_barrier(PIPE_ALL);

    const uint32_t firstHead = blockIdx * 4U;
    for (uint32_t localHead = 0; localHead < 4U; ++localHead) {
        const uint32_t head = firstHead + localHead;
        copy_gm_to_ubuf(ub.state, stateGm + head * kStateElements,
            0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, (event_t)0);
        wait_flag(PIPE_MTE2, PIPE_V, (event_t)0);
        for (uint32_t token = 0; token < sequence; ++token) {
            if (token != 0U) {
                wait_flag(PIPE_V, PIPE_MTE2, (event_t)3);
            }
            const uint64_t inputOffset =
                static_cast<uint64_t>(token) * inputTokenStride + head * kDim;
            const uint64_t outputOffset =
                (static_cast<uint64_t>(token) * kHeads + head) * kDim;
            copy_gm_to_ubuf(ub.qRaw, qGm + inputOffset, 0, 1, 8, 0, 0);
            copy_gm_to_ubuf(ub.kRaw, kGm + inputOffset + kInputOffset,
                0, 1, 8, 0, 0);
            copy_gm_to_ubuf(ub.vRaw, vGm + inputOffset + vInputOffset,
                0, 1, 8, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, (event_t)0);
            wait_flag(PIPE_MTE2, PIPE_V, (event_t)0);
            NormalizeFp16(ub.qNorm, ub.qRaw);
            NormalizeFp16(ub.kNorm, ub.kRaw);
            CacheNormFp32<true>(ub.qNormFloat, ub.qNorm);
            CacheNormFp32<false>(ub.kNormFloat, ub.kNorm);
            // Token zero's checkpoint DMA reads ub.state.  Do not let the
            // next FirstPass mutate that buffer until MTE3 has completed the
            // checkpoint (and core) stores from the preceding token.
            if (token != 0U) {
                wait_flag(PIPE_MTE3, PIPE_V, (event_t)1);
            }
            FirstPass(ub.state, ub.delta, ub.kNormFloat, ub.vRaw,
                ub.beta + token * kHeads + head,
                ub.decayFactor + token * kHeads + head);
            SecondPass(ub.state, ub.delta, ub.qNormFloat, ub.kNormFloat,
                ub.core);
            set_flag(PIPE_V, PIPE_MTE2, (event_t)3);
            set_flag(PIPE_V, PIPE_MTE3, (event_t)0);
            wait_flag(PIPE_V, PIPE_MTE3, (event_t)0);
            copy_ubuf_to_gm(coreGm + outputOffset, ub.core,
                0, 1, 8, 0, 0);
            if (saveCheckpoint && sequence >= 2U && token == 0U) {
                copy_ubuf_to_gm(checkpointGm + head * kStateElements, ub.state,
                    0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_V, (event_t)1);
        }
        wait_flag(PIPE_V, PIPE_MTE2, (event_t)3);
        wait_flag(PIPE_MTE3, PIPE_V, (event_t)1);
        copy_ubuf_to_gm(newStateGm + head * kStateElements, ub.state,
            0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, (event_t)2);
        wait_flag(PIPE_MTE3, PIPE_MTE2, (event_t)2);
    }
}

__aicore__ inline void ProcessBarrier(
    GM_ADDR qRaw, GM_ADDR kRaw, GM_ADDR vRaw, GM_ADDR a, GM_ADDR b,
    GM_ADDR dtBias, GM_ADDR aLog, GM_ADDR state, GM_ADDR core,
    GM_ADDR newState, GM_ADDR checkpointState, uint32_t sequence, uint32_t blockIdx,
    bool saveCheckpoint, uint32_t inputTokenStride = kHeads * kDim,
    uint32_t headsPerBlock = 4U, uint32_t kInputOffset = 0U,
    uint32_t vInputOffset = 0U)
{
    __gm__ half *qGm = reinterpret_cast<__gm__ half *>(qRaw);
    __gm__ half *kGm = reinterpret_cast<__gm__ half *>(kRaw);
    __gm__ half *vGm = reinterpret_cast<__gm__ half *>(vRaw);
    __gm__ half *aGm = reinterpret_cast<__gm__ half *>(a);
    __gm__ half *bGm = reinterpret_cast<__gm__ half *>(b);
    __gm__ half *dtGm = reinterpret_cast<__gm__ half *>(dtBias);
    __gm__ float *aLogGm = reinterpret_cast<__gm__ float *>(aLog);
    __gm__ float *stateGm = reinterpret_cast<__gm__ float *>(state);
    __gm__ half *coreGm = reinterpret_cast<__gm__ half *>(core);
    __gm__ float *newStateGm = reinterpret_cast<__gm__ float *>(newState);
    __gm__ float *checkpointGm = reinterpret_cast<__gm__ float *>(checkpointState);
    UbLayout ub = MakeUbLayout(sequence);

    copy_gm_to_ubuf(ub.a, aGm, 0, 1,
        static_cast<uint16_t>(sequence), 0, 0);
    copy_gm_to_ubuf(ub.b, bGm, 0, 1,
        static_cast<uint16_t>(sequence), 0, 0);
    copy_gm_to_ubuf(ub.dtBias, dtGm, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(ub.aLog, aLogGm, 0, 1, 2, 0, 0);
    pipe_barrier(PIPE_ALL);
    for (uint32_t token = 0; token < sequence; ++token) {
        PrepareGateRow(ub.beta + token * kHeads,
            ub.decayFactor + token * kHeads,
            ub.a + token * kHeads, ub.b + token * kHeads,
            ub.dtBias, ub.aLog);
    }
    pipe_barrier(PIPE_ALL);

    const uint32_t firstHead = blockIdx * headsPerBlock;
    for (uint32_t localHead = 0; localHead < headsPerBlock; ++localHead) {
        const uint32_t head = firstHead + localHead;
        copy_gm_to_ubuf(ub.state, stateGm + head * kStateElements,
            0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
        pipe_barrier(PIPE_ALL);
        for (uint32_t token = 0; token < sequence; ++token) {
            const uint64_t inputOffset =
                static_cast<uint64_t>(token) * inputTokenStride + head * kDim;
            const uint64_t outputOffset =
                (static_cast<uint64_t>(token) * kHeads + head) * kDim;
            copy_gm_to_ubuf(ub.qRaw, qGm + inputOffset, 0, 1, 8, 0, 0);
            copy_gm_to_ubuf(ub.kRaw, kGm + inputOffset + kInputOffset,
                0, 1, 8, 0, 0);
            copy_gm_to_ubuf(ub.vRaw, vGm + inputOffset + vInputOffset,
                0, 1, 8, 0, 0);
            pipe_barrier(PIPE_ALL);
            NormalizeFp16(ub.qNorm, ub.qRaw);
            NormalizeFp16(ub.kNorm, ub.kRaw);
            CacheNormFp32<true>(ub.qNormFloat, ub.qNorm);
            CacheNormFp32<false>(ub.kNormFloat, ub.kNorm);
            FirstPass(ub.state, ub.delta, ub.kNormFloat, ub.vRaw,
                ub.beta + token * kHeads + head,
                ub.decayFactor + token * kHeads + head);
            SecondPass(ub.state, ub.delta, ub.qNormFloat, ub.kNormFloat,
                ub.core);
            pipe_barrier(PIPE_ALL);
            copy_ubuf_to_gm(coreGm + outputOffset, ub.core,
                0, 1, 8, 0, 0);
            if (saveCheckpoint && sequence >= 2U && token == 0U) {
                copy_ubuf_to_gm(checkpointGm + head * kStateElements, ub.state,
                    0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
            }
            pipe_barrier(PIPE_ALL);
        }
        copy_ubuf_to_gm(newStateGm + head * kStateElements, ub.state,
            0, 1, static_cast<uint16_t>(kStateElements / 8U), 0, 0);
        pipe_barrier(PIPE_ALL);
    }
}
}  // namespace

#ifndef QWEN35_LINEAR_ATTENTION_INCLUDE_IMPL
extern "C" __global__ __aicore__ void gated_delta_net(
    GM_ADDR q_raw, GM_ADDR k_raw, GM_ADDR v_raw, GM_ADDR a, GM_ADDR b,
    GM_ADDR dt_bias, GM_ADDR a_log, GM_ADDR state, GM_ADDR core,
    GM_ADDR new_state, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(12)) {
        ProcessBarrier(q_raw, q_raw, q_raw, a, b, dt_bias, a_log, state,
            core, new_state, new_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), false,
            3U * kHeads * kDim, 4U,
            kHeads * kDim, 2U * kHeads * kDim);
        return;
    }
    if (TILING_KEY_IS(11)) {
        ProcessEvents(q_raw, q_raw, q_raw, a, b, dt_bias, a_log, state,
            core, new_state, new_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), false,
            3U * kHeads * kDim, kHeads * kDim, 2U * kHeads * kDim);
        return;
    }
    if (TILING_KEY_IS(2)) {
        ProcessBarrier(q_raw, k_raw, v_raw, a, b, dt_bias, a_log, state,
            core, new_state, new_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), false);
    } else {
        ProcessEvents(q_raw, k_raw, v_raw, a, b, dt_bias, a_log, state,
            core, new_state, new_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), false);
    }
}

extern "C" __global__ __aicore__ void gated_delta_net_checkpoint(
    GM_ADDR q_raw, GM_ADDR k_raw, GM_ADDR v_raw, GM_ADDR a, GM_ADDR b,
    GM_ADDR dt_bias, GM_ADDR a_log, GM_ADDR state, GM_ADDR core,
    GM_ADDR new_state, GM_ADDR checkpoint_state, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(12)) {
        ProcessBarrier(q_raw, q_raw, q_raw, a, b, dt_bias, a_log, state,
            core, new_state, checkpoint_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), true,
            3U * kHeads * kDim, 4U,
            kHeads * kDim, 2U * kHeads * kDim);
        return;
    }
    if (TILING_KEY_IS(11)) {
        ProcessEvents(q_raw, q_raw, q_raw, a, b, dt_bias, a_log, state,
            core, new_state, checkpoint_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), true,
            3U * kHeads * kDim, kHeads * kDim, 2U * kHeads * kDim);
        return;
    }
    if (TILING_KEY_IS(2)) {
        ProcessBarrier(q_raw, k_raw, v_raw, a, b, dt_bias, a_log, state,
            core, new_state, checkpoint_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), true);
    } else {
        ProcessEvents(q_raw, k_raw, v_raw, a, b, dt_bias, a_log, state,
            core, new_state, checkpoint_state, tilingData.sequence,
            static_cast<uint32_t>(GetBlockIdx()), true);
    }
}
#endif
