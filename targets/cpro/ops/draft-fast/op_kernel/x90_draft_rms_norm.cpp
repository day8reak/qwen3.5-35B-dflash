#include "kernel_operator.h"
using namespace AscendC;

namespace {
// Ultra-fast vectorized Draft RMSNorm (zero inner PipeBarrier<PIPE_ALL>(), zero scalar UB readback!).
__simd_vf__ inline void sumSq128(__ubuf__ float* xf, __ubuf__ float* tmp, uint32_t curRows) {
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> epsv, invv;
    Reg::Duplicate(invv, 1.0f / 128.0f, all);
    Reg::Duplicate(epsv, 1.0e-6f, all);
    for (uint32_t r = 0; r < curRows; ++r) {
        __ubuf__ float* rp = xf + r * 128;
        Reg::RegTensor<float> v0, v1, sq, s0;
        Reg::LoadAlign(v0, rp);
        Reg::LoadAlign(v1, rp + 64);
        Reg::Mul(sq, v0, v0, all);
        Reg::MulAddDst(sq, v1, v1, all);
        Reg::ReduceSum(s0, sq, all);
        Reg::Mul(s0, s0, invv, all);
        Reg::Add(s0, s0, epsv, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + r, s0, all);
    }
}

__simd_vf__ inline void applyNorm128(__ubuf__ float* xf, __ubuf__ float* gf, __ubuf__ float* tmp, uint32_t curRows) {
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> g0, g1;
    Reg::LoadAlign(g0, gf);
    Reg::LoadAlign(g1, gf + 64);
    for (uint32_t r = 0; r < curRows; ++r) {
        __ubuf__ float* rp = xf + r * 128;
        Reg::RegTensor<float> v0, v1, rstd;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rstd, tmp + r);
        Reg::LoadAlign(v0, rp);
        Reg::LoadAlign(v1, rp + 64);
        Reg::Mul(v0, v0, rstd, all);
        Reg::Mul(v1, v1, rstd, all);
        Reg::Mul(v0, v0, g0, all);
        Reg::Mul(v1, v1, g1, all);
        Reg::StoreAlign(rp, v0, all);
        Reg::StoreAlign(rp + 64, v1, all);
    }
}

__simd_vf__ inline void sumSq2048(__ubuf__ float* xf, __ubuf__ float* tmp, uint32_t curRows) {
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> epsv, invv;
    Reg::Duplicate(invv, 1.0f / 2048.0f, all);
    Reg::Duplicate(epsv, 1.0e-6f, all);
    for (uint32_t r = 0; r < curRows; ++r) {
        __ubuf__ float* rp = xf + r * 2048;
        Reg::RegTensor<float> v, acc, s0;
        Reg::LoadAlign(v, rp);
        Reg::Mul(acc, v, v, all);
        for (uint32_t j = 64; j < 2048; j += 64) {
            Reg::LoadAlign(v, rp + j);
            Reg::MulAddDst(acc, v, v, all);
        }
        Reg::ReduceSum(s0, acc, all);
        Reg::Mul(s0, s0, invv, all);
        Reg::Add(s0, s0, epsv, all);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmp + r, s0, all);
    }
}

__simd_vf__ inline void applyNorm2048(__ubuf__ float* xf, __ubuf__ float* gf, __ubuf__ float* tmp, uint32_t curRows) {
    auto all = Reg::CreateMask<float>();
    for (uint32_t r = 0; r < curRows; ++r) {
        __ubuf__ float* rp = xf + r * 2048;
        Reg::RegTensor<float> v, g, rstd;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rstd, tmp + r);
        for (uint32_t j = 0; j < 2048; j += 64) {
            Reg::LoadAlign(v, rp + j);
            Reg::LoadAlign(g, gf + j);
            Reg::Mul(v, v, rstd, all);
            Reg::Mul(v, v, g, all);
            Reg::StoreAlign(rp + j, v, all);
        }
    }
}

class DraftRmsNormOp {
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<half> xg, gg, yg;
public:
    __aicore__ inline void run(GM_ADDR x, GM_ADDR g, GM_ADDR y, uint32_t rows, uint32_t cols) {
        xg.SetGlobalBuffer((__gm__ half*)x);
        gg.SetGlobalBuffer((__gm__ half*)g);
        yg.SetGlobalBuffer((__gm__ half*)y);
        TPipe pipe;
        pipe.InitBuffer(ub, 81920);
        auto buf = ub.Get<float>();
        const uint32_t batch = (cols == 128) ? 64 : 4;
        auto gf   = buf[0];
        auto xf   = buf[2048];
        auto xh   = buf[10240].ReinterpretCast<half>();
        auto yh   = buf[14336].ReinterpretCast<half>();
        auto gh   = buf[18432].ReinterpretCast<half>();
        auto tmp  = buf[19456];

        DataCopy(gh, gg, cols);
        Duplicate(tmp, 1.0f, 64);
        PipeBarrier<PIPE_ALL>();
        Cast(gf, gh, RoundMode::CAST_NONE, cols);
        PipeBarrier<PIPE_V>();

        for (uint32_t r0 = 0; r0 < rows; r0 += batch) {
            const uint32_t curRows = (rows - r0 < batch) ? (rows - r0) : batch;
            const uint32_t curEle = curRows * cols;
            DataCopy(xh, xg[r0 * cols], curEle);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, xh, RoundMode::CAST_NONE, curEle);
            PipeBarrier<PIPE_V>();
            if (cols == 128) {
                sumSq128((__ubuf__ float*)xf.GetPhyAddr(), (__ubuf__ float*)tmp.GetPhyAddr(), curRows);
                PipeBarrier<PIPE_V>();
                Rsqrt(tmp, tmp, 64);
                PipeBarrier<PIPE_V>();
                applyNorm128((__ubuf__ float*)xf.GetPhyAddr(), (__ubuf__ float*)gf.GetPhyAddr(),
                             (__ubuf__ float*)tmp.GetPhyAddr(), curRows);
            } else {
                sumSq2048((__ubuf__ float*)xf.GetPhyAddr(), (__ubuf__ float*)tmp.GetPhyAddr(), curRows);
                PipeBarrier<PIPE_V>();
                Rsqrt(tmp, tmp, 64);
                PipeBarrier<PIPE_V>();
                applyNorm2048((__ubuf__ float*)xf.GetPhyAddr(), (__ubuf__ float*)gf.GetPhyAddr(),
                              (__ubuf__ float*)tmp.GetPhyAddr(), curRows);
            }
            PipeBarrier<PIPE_V>();
            Cast(yh, xf, RoundMode::CAST_RINT, curEle);
            PipeBarrier<PIPE_ALL>();
            DataCopy(yg[r0 * cols], yh, curEle);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace

extern "C" __global__ __aicore__ void x90_draft_rms_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    DraftRmsNormOp op;
    op.run(x, gamma, y, t.rows, t.cols);
}
