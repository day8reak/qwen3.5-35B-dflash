#pragma once
#include "kernel_operator.h"
using namespace AscendC;

// Pre-convert 4xwidth FP16 mask -> FP32 maskF once before the 8-head loop, applying tail live mask
// completely in vector (zero scalar UB SetValue -> zero MTE2.S/MTE3.S #7 auto-sync stalls!).
__simd_vf__ inline void PrepareMaskRowsF32(__ubuf__ float* maskF, __ubuf__ half* maskH,
                                           uint16_t width, uint16_t live) {
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> blocked;
    Reg::RegTensor<int32_t> ramp, liveV, colV;
    Reg::Duplicate(blocked, -3.402823466e38f, all);
    Reg::Duplicate(liveV, static_cast<int32_t>(live), allI);
    Reg::Arange(ramp, 0);
    #pragma clang loop unroll(disable)
    for (uint16_t row = 0; row < 4; ++row) {
        const uint32_t base = static_cast<uint32_t>(row) * width;
        #pragma clang loop unroll(disable)
        for (uint16_t col = 0; col < width; col += 64) {
            Reg::RegTensor<half> mh;
            Reg::RegTensor<float> mf;
            Reg::MaskReg keepM, inRange;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(mh, maskH + base + col);
            Reg::Cast<float, half, promote>(mf, mh, all);
            Reg::CompareScalar<float, CMPMODE::GT>(keepM, mf, -65504.0f, all);
            Reg::Select(mf, mf, blocked, keepM);
            Reg::Adds(colV, ramp, static_cast<int32_t>(col), allI);
            Reg::Compare<int32_t, CMPMODE::LT>(inRange, colV, liveV, allI);
            Reg::Select(mf, mf, blocked, inRange);
            Reg::DataCopy(maskF + base + col, mf, all);
        }
    }
}

// 2x-interleaved Softmax over 4 rows using pre-converted FP32 maskF (only 1x2048 FP32 work buffer!).
__simd_vf__ inline void SoftmaxWindowRows(__ubuf__ half* dst, __ubuf__ half* scores, __ubuf__ float* maskF,
                                          __ubuf__ float* work, uint16_t width) {
    static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> minimum, limit, zero, one;
    Reg::Duplicate(minimum, -3.402823466e38f, all);
    Reg::Duplicate(limit, -3.402823e38f, all);
    Reg::Duplicate(zero, 0.f, all);
    Reg::Duplicate(one, 1.f, all);
    #pragma clang loop unroll(disable)
    for (uint16_t row = 0; row < 4; ++row) {
        const uint32_t base = static_cast<uint32_t>(row) * width;
        __ubuf__ half* scRow = scores + base;
        __ubuf__ float* mfRow = maskF + base;
        __ubuf__ half* dstRow = dst + base;
        Reg::RegTensor<float> highest0 = minimum, highest1 = minimum;
        #pragma clang loop unroll(disable)
        for (uint16_t col = 0; col + 128 <= width; col += 128) {
            Reg::RegTensor<half> s0, s1;
            Reg::RegTensor<float> q0, q1, m0, m1, v0, v1;
            Reg::MaskReg k0, k1;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(s0, scRow + col);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(s1, scRow + col + 64);
            Reg::DataCopy(m0, mfRow + col);
            Reg::DataCopy(m1, mfRow + col + 64);
            Reg::Cast<float, half, promote>(q0, s0, all);
            Reg::Cast<float, half, promote>(q1, s1, all);
            Reg::Compare<float, CMPMODE::GT>(k0, m0, limit, all);
            Reg::Compare<float, CMPMODE::GT>(k1, m1, limit, all);
            Reg::Add(v0, q0, m0, all);
            Reg::Add(v1, q1, m1, all);
            Reg::Select(v0, v0, minimum, k0);
            Reg::Select(v1, v1, minimum, k1);
            Reg::Max(highest0, highest0, v0, all);
            Reg::Max(highest1, highest1, v1, all);
            Reg::DataCopy(work + col, v0, all);
            Reg::DataCopy(work + col + 64, v1, all);
        }
        if (width & 64) {
            const uint16_t col = width - 64;
            Reg::RegTensor<half> s0;
            Reg::RegTensor<float> q0, m0, v0;
            Reg::MaskReg k0;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(s0, scRow + col);
            Reg::DataCopy(m0, mfRow + col);
            Reg::Cast<float, half, promote>(q0, s0, all);
            Reg::Compare<float, CMPMODE::GT>(k0, m0, limit, all);
            Reg::Add(v0, q0, m0, all);
            Reg::Select(v0, v0, minimum, k0);
            Reg::Max(highest0, highest0, v0, all);
            Reg::DataCopy(work + col, v0, all);
        }
        Reg::Max(highest0, highest0, highest1, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> mx;
        Reg::ReduceMax(mx, highest0, all);
        Reg::Duplicate(mx, mx, all);
        Reg::MaskReg visible;
        Reg::Compare<float, CMPMODE::GT>(visible, mx, limit, all);
        Reg::Select(mx, mx, zero, visible);
        Reg::RegTensor<float> sum0, sum1;
        Reg::Duplicate(sum0, 0.f, all);
        Reg::Duplicate(sum1, 0.f, all);
        #pragma clang loop unroll(disable)
        for (uint16_t col = 0; col + 128 <= width; col += 128) {
            Reg::RegTensor<float> v0, v1;
            Reg::DataCopy(v0, work + col);
            Reg::DataCopy(v1, work + col + 64);
            Reg::ExpSub(v0, v0, mx, all);
            Reg::ExpSub(v1, v1, mx, all);
            Reg::Select(v0, v0, zero, visible);
            Reg::Select(v1, v1, zero, visible);
            Reg::Add(sum0, sum0, v0, all);
            Reg::Add(sum1, sum1, v1, all);
            Reg::DataCopy(work + col, v0, all);
            Reg::DataCopy(work + col + 64, v1, all);
        }
        if (width & 64) {
            const uint16_t col = width - 64;
            Reg::RegTensor<float> v0;
            Reg::DataCopy(v0, work + col);
            Reg::ExpSub(v0, v0, mx, all);
            Reg::Select(v0, v0, zero, visible);
            Reg::Add(sum0, sum0, v0, all);
            Reg::DataCopy(work + col, v0, all);
        }
        Reg::Add(sum0, sum0, sum1, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> den, recip;
        Reg::ReduceSum(den, sum0, all);
        Reg::Duplicate(den, den, all);
        Reg::Select(den, den, one, visible);
        Reg::Div(recip, one, den, all);
        #pragma clang loop unroll(disable)
        for (uint16_t col = 0; col + 128 <= width; col += 128) {
            Reg::RegTensor<float> v0, v1;
            Reg::RegTensor<half> p0, p1;
            Reg::DataCopy(v0, work + col);
            Reg::DataCopy(v1, work + col + 64);
            Reg::Mul(v0, v0, recip, all);
            Reg::Mul(v1, v1, recip, all);
            Reg::Cast<half, float, narrow>(p0, v0, all);
            Reg::Cast<half, float, narrow>(p1, v1, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dstRow + col, p0, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dstRow + col + 64, p1, all);
        }
        if (width & 64) {
            const uint16_t col = width - 64;
            Reg::RegTensor<float> v0;
            Reg::RegTensor<half> p0;
            Reg::DataCopy(v0, work + col);
            Reg::Mul(v0, v0, recip, all);
            Reg::Cast<half, float, narrow>(p0, v0, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dstRow + col, p0, all);
        }
    }
}

