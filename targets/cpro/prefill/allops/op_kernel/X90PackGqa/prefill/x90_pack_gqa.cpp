#include "transpose.h"
extern "C" __global__ __aicore__ void x90_pack_gqa(GM_ADDR qa,GM_ADDR ka,GM_ADDR va,GM_ADDR pa,GM_ADDR la,GM_ADDR qo,GM_ADDR ko,GM_ADDR vo,GM_ADDR workspace,GM_ADDR tiling){
    GET_TILING_DATA(cfg,tiling);
    GlobalTensor<half> q,k,v,qout,kout,vout;GlobalTensor<int32_t> pages;GlobalTensor<int64_t> lengths;
    q.SetGlobalBuffer((__gm__ half*)qa);k.SetGlobalBuffer((__gm__ half*)ka);v.SetGlobalBuffer((__gm__ half*)va);
    qout.SetGlobalBuffer((__gm__ half*)qo);kout.SetGlobalBuffer((__gm__ half*)ko);vout.SetGlobalBuffer((__gm__ half*)vo);
    pages.SetGlobalBuffer((__gm__ int32_t*)pa);lengths.SetGlobalBuffer((__gm__ int64_t*)la);
    TPipe pipe;TBuf<TPosition::VECCALC> arena;pipe.InitBuffer(arena,64*1024);
    auto base=arena.Get<half>();
    auto idx=base[16384].ReinterpretCast<uint16_t>();
    for(uint32_t j=0;j<128;++j)idx.SetValue(j,j/16*256+j%16);
    const uint32_t t=cfg.tokens,head=cfg.head,columns=cfg.columns;
    if(t==1){
        auto raw=base;
        DataCopy(raw,q[head*8*256],8*256);PipeBarrier<PIPE_ALL>();Muls(raw,raw,(half)0.0625f,2048);PipeBarrier<PIPE_ALL>();DataCopy(qout,raw,2048);PipeBarrier<PIPE_ALL>();
    }else{
        // Query arrives directly in ND [1, 64, 16, 256]. Double-buffer 32-token slices per head.
        LocalTensor<half> qBuf[2] = {base[0], base[8192]};
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        uint32_t step = 0;
        for(uint32_t h=0;h<8;++h){
            for(uint32_t tok0=0;tok0<t;tok0+=32){
                const uint32_t slot = step & 1;
                WaitFlag<HardEvent::MTE3_MTE2>(slot);
                DataCopy(qBuf[slot], q[(tok0 * 16 + head * 8 + h) * 256], DataCopyParams{32, 16, 240, 0});
                SetFlag<HardEvent::MTE2_V>(slot);
                WaitFlag<HardEvent::MTE2_V>(slot);
                Muls(qBuf[slot], qBuf[slot], (half)0.0625f, 8192);
                SetFlag<HardEvent::V_MTE3>(slot);
                WaitFlag<HardEvent::V_MTE3>(slot);
                DataCopy(qout[(h * t + tok0) * 256], qBuf[slot], 8192);
                SetFlag<HardEvent::MTE3_MTE2>(slot);
                ++step;
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        PipeBarrier<PIPE_ALL>();
    }
    const int64_t length = lengths.GetValue(0);
    const uint32_t live = length <= 0 ? 0 : (length < columns ? static_cast<uint32_t>(length) : columns);
    const uint32_t liveTilesEnd = (live + 15) / 16 * 16;
    // Double-buffer K/V 16-row tiles (raw[0..1], linear[0..1] occupy first 32 KiB; idx sits at +32 KiB).
    LocalTensor<half> raw[2] = {base[0], base[4096]};
    LocalTensor<half> linear[2] = {base[8192], base[12288]};
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    uint32_t kvStep = 0;
    for (uint32_t j = 0; j < liveTilesEnd; j += 16) {
        const uint32_t page = static_cast<uint32_t>(pages.GetValue(j / 32));
        for (uint32_t role = 0; role < 2; ++role) {
            const uint32_t slot = kvStep & 1;
            auto gm = role == 0 ? k : v;
            auto dst = role == 0 ? kout : vout;
            WaitFlag<HardEvent::V_MTE2>(slot);
            DataCopy(raw[slot], gm[(page * 2 + head) * 8192 + (j % 32) * 16], DataCopyParams{16, 16, 16, 0});
            SetFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);
            reorder_tile((__ubuf__ uint16_t*)linear[slot].GetPhyAddr(), (__ubuf__ uint16_t*)raw[slot].GetPhyAddr(),
                         (__ubuf__ uint16_t*)idx.GetPhyAddr());
            SetFlag<HardEvent::V_MTE2>(slot);
            if (live - j < 16) {
                PipeBarrier<PIPE_V>();
                Duplicate(linear[slot][(live - j) * 256], (half)0, (16 - (live - j)) * 256);
            }
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(dst[j * 256], linear[slot], 4096);
            SetFlag<HardEvent::MTE3_V>(slot);
            ++kvStep;
        }
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
    // WindowQk reads only k[0..ceil16(live)); WindowPv reads v[0..activeK) where activeK = ceil64(live) (64 if live==0).
    const uint32_t activeK = live == 0 ? 64 : (live + 63) / 64 * 64;
    if (liveTilesEnd < activeK) {
        const uint32_t padRows = activeK - liveTilesEnd;
        Duplicate(base, (half)0, padRows * 256);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(vout[liveTilesEnd * 256], base, padRows * 256);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}
