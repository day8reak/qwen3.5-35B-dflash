#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "native_pv_geometry.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t rows = 512;
constexpr uint32_t columns = 256;
constexpr uint32_t capacity = 2048;
constexpr uint32_t reductionTile = 64;
using Matrix = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
constexpr MatmulConfig pvConfig = GetMDLConfig();
}

// Model-private input contract: prob is the dense X90WindowSoftmax result;
// value is the dense X90PackGqa output for the same valid length.
extern "C" __global__ __aicore__ void x90_gqa_window_pv(
    GM_ADDR probabilities, GM_ADDR values, GM_ADDR length, GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(cfg, tiling);
    GlobalTensor<int64_t> count;
    count.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(length));
    const int64_t valid = count.GetValue(0);
    const uint32_t totalRows = cfg.rows;
    if (valid < 0 || valid > capacity || (totalRows != 512 && totalRows != 1024 && totalRows != 2048)) return;

    const uint32_t prefix = (static_cast<uint32_t>(valid) + reductionTile - 1) / reductionTile * reductionTile;
    // WindowSoftmax and PackGqa both emit exact zeros in [valid, prefix). When valid==0, keep one zero tile.
    const uint32_t activeK = valid > 0 ? prefix : reductionTile;

    GlobalTensor<half> p, v, y;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probabilities));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result));
    TPipe pipe;
    TCubeTiling geometry{};
    NativePvGeometry(geometry);
    MatmulImpl<Matrix, Matrix, Matrix, Matrix, pvConfig> multiply;
    multiply.SetSubBlockIdx(0);
    multiply.Init(&geometry, &pipe);
    multiply.SetHF32(false, 0);
    // GM stride of P is always 2048; V and Y have stride 256. Tile in 512-row slabs matching NativePvGeometry.
    multiply.SetOrgShape(rows, columns, capacity, capacity, columns);
    for (uint32_t row = 0; row < totalRows; row += rows) {
        multiply.SetSingleShape(rows, columns, activeK);
        multiply.SetTensorA(p[row * capacity], false);
        multiply.SetTensorB(v, false);
        multiply.IterateAll(y[row * columns], 0);
    }
    PipeBarrier<PIPE_ALL>();
    multiply.End();
    SetAtomicNone();
}
