#pragma once
#include "kernel_operator.h"
using namespace AscendC;

__simd_vf__ inline void SoftmaxWindowRows(__ubuf__ half* dst, __ubuf__ half* scores, __ubuf__ half* masks,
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
    for (uint16_t row = 0; row < 4; ++row) {
        const uint32_t base = row * width;
        Reg::RegTensor<float> highest = minimum;
        for (uint16_t col = 0; col < width; col += 64) {
            Reg::RegTensor<half> score, mask;
            Reg::RegTensor<float> q, m, v;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(score, scores + base + col);
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(mask, masks + base + col);
            Reg::Cast<float, half, promote>(q, score, all);
            Reg::Cast<float, half, promote>(m, mask, all);
            // GE can encode a blocked key as the lowest finite FP16 value.
            Reg::MaskReg keep;
            Reg::CompareScalar<float, CMPMODE::GT>(keep, m, -65504.0f, all);
            Reg::Add(v, q, m, all);
            Reg::Select(v, v, minimum, keep);
            Reg::Max(highest, highest, v, all);
            Reg::DataCopy(work + base + col, v, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> mx;
        Reg::ReduceMax(mx, highest, all);
        Reg::Duplicate(mx, mx, all);
        Reg::MaskReg visible;
        Reg::Compare<float, CMPMODE::GT>(visible, mx, limit, all);
        Reg::Select(mx, mx, zero, visible);
        Reg::RegTensor<float> sumVec;
        Reg::Duplicate(sumVec, 0.f, all);
        for (uint16_t col = 0; col < width; col += 64) {
            Reg::RegTensor<float> v;
            Reg::DataCopy(v, work + base + col);
            Reg::ExpSub(v, v, mx, all);
            Reg::Select(v, v, zero, visible);
            Reg::Add(sumVec, sumVec, v, all);
            Reg::DataCopy(work + base + col, v, all);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<float> den, recip;
        Reg::ReduceSum(den, sumVec, all);
        Reg::Duplicate(den, den, all);
        Reg::Select(den, den, one, visible);
        Reg::Div(recip, one, den, all);
        for (uint16_t col = 0; col < width; col += 64) {
            Reg::RegTensor<float> v;
            Reg::RegTensor<half> prob;
            Reg::DataCopy(v, work + base + col);
            Reg::Mul(v, v, recip, all);
            Reg::Cast<half, float, narrow>(prob, v, all);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(dst + base + col, prob, all);
        }
    }
}

