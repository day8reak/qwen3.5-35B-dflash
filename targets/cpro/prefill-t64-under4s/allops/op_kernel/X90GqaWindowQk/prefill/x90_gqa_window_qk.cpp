#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "native_qk_geometry.h"

using namespace AscendC;
using namespace matmul;
namespace {
constexpr uint32_t M=512, N=2048, K=256;
// The stock arch31 MatMulV3 kernel selects this public Matmul configuration.
constexpr MatmulConfig nativeQkConfig = GetMDLConfig();
using A = MatmulType<TPosition::GM,CubeFormat::ND,half,false>;
using B = MatmulType<TPosition::GM,CubeFormat::ND,half,true>;
using Y = MatmulType<TPosition::GM,CubeFormat::ND,half,false>;

// WindowSoftmax only reads [0, ceil64(live)). Only clear [live, ceil64(live)) so full 64-token chunks write zero suffix.
__aicore__ inline void clearSuffix(GlobalTensor<half>& score, uint32_t live, TPipe& pipe) {
    const uint32_t end = live == 0 ? 64 : ((live + 63) / 64) * 64;
    if (live >= end) return;
    const uint32_t clearCols = end - live;
    constexpr uint32_t rowsPerCopy=16;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, rowsPerCopy * 64 * sizeof(half));
    auto zeros=buffer.Get<half>();
    Duplicate(zeros,static_cast<half>(0.0f),rowsPerCopy * 64);
    PipeBarrier<PIPE_ALL>();
    if (live%16==0) {
        DataCopyParams copy{rowsPerCopy,static_cast<uint16_t>(clearCols/16),0,static_cast<uint16_t>((N-clearCols)/16)};
        for(uint32_t row=0;row<M;row+=rowsPerCopy) DataCopy(score[row*N+live],zeros,copy);
    } else {
        DataCopyExtParams copy{rowsPerCopy,clearCols*2,0,(N-clearCols)*2,0};
        for(uint32_t row=0;row<M;row+=rowsPerCopy) DataCopyPad(score[row*N+live],zeros,copy);
    }
    PipeBarrier<PIPE_ALL>();
}
}
extern "C" __global__ __aicore__ void x90_gqa_window_qk(GM_ADDR qa,GM_ADDR ka,GM_ADDR len,
    GM_ADDR output,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(cfg,tiling);
    GlobalTensor<int64_t> count;count.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(len));
    const int64_t length=count.GetValue(0);
    if (length<0 || length>N || cfg.rows!=M) return;
    const uint32_t live=static_cast<uint32_t>(length);
    GlobalTensor<half> q,k,score;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qa));
    k.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ka));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output));
    TPipe pipe;
    if(live) {
        TCubeTiling t{};NativeQkGeometry(t);
        MatmulImpl<A,B,Y,Y,nativeQkConfig> mm;
        mm.SetSubBlockIdx(0); mm.Init(&t,&pipe); mm.SetHF32(false,0);
        mm.SetOrgShape(M,N,K,K,N);
        // Logical matrix strides remain physical N=2048. Only the N tile count
        // changes. K is one intact 256-term product in the native Matmul implementation.
        const uint32_t active=(live+15)/16*16;
        for(uint32_t row=0;row<M;row+=t.singleCoreM) {
            const uint32_t rows=M-row<static_cast<uint32_t>(t.singleCoreM)?M-row:t.singleCoreM;
            for(uint32_t col=0;col<active;col+=t.singleCoreN) {
                const uint32_t width=active-col<static_cast<uint32_t>(t.singleCoreN)?active-col:t.singleCoreN;
                mm.SetSingleShape(rows,width,K);
                mm.SetTensorA(q[row*K],false);
                mm.SetTensorB(k[col*K],true);
                mm.IterateAll(score[row*N+col],0);
            }
        }
        PipeBarrier<PIPE_ALL>();
        mm.End();SetAtomicNone();
    }
    clearSuffix(score,live,pipe);
}
