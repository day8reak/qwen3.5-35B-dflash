#include "kernel_operator.h"
using namespace AscendC;

namespace {
__simd_vf__ inline void gdnGateTile(__ubuf__ float* x, __ubuf__ float* z, __ubuf__ float* gamma, uint16_t numHeads) {
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> g0, g1;
    Reg::LoadAlign(g0, gamma);
    Reg::LoadAlign(g1, gamma + 64);
    for (uint16_t h = 0; h < numHeads; ++h) {
        __ubuf__ float* xp = x + h * 128;
        __ubuf__ float* zp = z + h * 128;
        Reg::RegTensor<float> x0, x1, sq0, sq1, s, z0, z1, nz0, nz1, e0, e1, silu0, silu1;
        Reg::LoadAlign(x0, xp);
        Reg::LoadAlign(x1, xp + 64);
        Reg::Mul(sq0, x0, x0, all);
        Reg::Mul(sq1, x1, x1, all);
        Reg::Add(sq0, sq0, sq1, all);
        Reg::ReduceSum(s, sq0, all);
        // s[0] = sum(x^2); broadcast via scalar? Or Muls + Adds + Sqrt + Rsqrt in vector!
        Reg::Muls(s, s, 1.0f / 128.0f, all);
        Reg::Adds(s, s, 1e-6f, all);
        Reg::Sqrt(s, s, all);
        Reg::RegTensor<float> one, inv;
        Reg::Duplicate(one, 1.0f, all);
        Reg::Div(inv, one, s, all);
        // Broadcast lane 0 of inv via store+brc? Simpler: store inv[0] to tmp or broadcast!
        // Actually in __simd_vf__, ReduceSum writes lane 0; broadcast using StoreAlign + LoadAlign DIST_BRC_B32
        Reg::StoreAlign<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(xp, inv, all);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, xp);

        Reg::Mul(x0, x0, inv, all);
        Reg::Mul(x1, x1, inv, all);
        Reg::Mul(x0, x0, g0, all);
        Reg::Mul(x1, x1, g1, all);

        Reg::LoadAlign(z0, zp);
        Reg::LoadAlign(z1, zp + 64);
        Reg::Muls(nz0, z0, -1.0f, all);
        Reg::Muls(nz1, z1, -1.0f, all);
        Reg::Exp(e0, nz0, all);
        Reg::Exp(e1, nz1, all);
        Reg::Adds(e0, e0, 1.0f, all);
        Reg::Adds(e1, e1, 1.0f, all);
        Reg::Div(silu0, z0, e0, all);
        Reg::Div(silu1, z1, e1, all);

        Reg::Mul(x0, x0, silu0, all);
        Reg::Mul(x1, x1, silu1, all);
        Reg::StoreAlign(xp, x0, all);
        Reg::StoreAlign(xp + 64, x1, all);
    }
}
}

extern "C" __global__ __aicore__ void target_gdn_gate(
    GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    constexpr uint32_t H = 128, tileHeads = 16, tile = tileHeads * H; // 2048 elements = 16 heads/tile
    const uint32_t blk = GetBlockIdx();
    const uint32_t nblk = GetBlockNum();
    const uint32_t headsPerCore = (data.rows + nblk - 1) / nblk;
    const uint32_t h0 = blk * headsPerCore;
    if (h0 >= data.rows) return;
    const uint32_t h1 = (h0 + headsPerCore < data.rows) ? (h0 + headsPerCore) : data.rows;

    GlobalTensor<half> xg, zg, gg, yg;
    xg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(core));
    zg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma), H);
    yg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output));

    TPipe pipe;
    TBuf<TPosition::VECCALC> mem;
    pipe.InitBuffer(mem, (tile * 2 + H + tile * 2 + H) * sizeof(float));
    auto x = mem.Get<float>();           // [0 .. tile-1]
    auto z = x[tile];                    // [tile .. 2*tile-1]
    auto gain = z[tile];                 // [H]
    auto xf = gain[H].ReinterpretCast<half>(); // [tile]
    auto zf = xf[tile];                        // [tile]
    auto gf = zf[tile];                        // [H]

    DataCopy(gf, gg, H);
    PipeBarrier<PIPE_ALL>();
    Cast(gain, gf, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t h = h0; h < h1; h += tileHeads) {
        const uint32_t nh = (h1 - h < tileHeads) ? (h1 - h) : tileHeads;
        const uint32_t n = nh * H;
        const uint32_t off = h * H;
        DataCopy(xf, xg[off], n);
        DataCopy(zf, zg[off], n);
        PipeBarrier<PIPE_ALL>();
        Cast(x, xf, RoundMode::CAST_NONE, n);
        Cast(z, zf, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        gdnGateTile((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)z.GetPhyAddr(),
                    (__ubuf__ float*)gain.GetPhyAddr(), static_cast<uint16_t>(nh));
        PipeBarrier<PIPE_V>();
        Cast(xf, x, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_ALL>();
        DataCopy(yg[off], xf, n);
        PipeBarrier<PIPE_ALL>();
    }
}
