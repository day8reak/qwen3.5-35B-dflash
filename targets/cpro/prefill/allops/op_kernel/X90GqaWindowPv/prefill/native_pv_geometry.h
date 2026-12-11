#pragma once
// Public KirinX90 tiler for fixed (512,2048) @ (2048,256) half ND matrices.
__aicore__ inline void NativePvGeometry(TCubeTiling& t) {
    t.usedCoreNum = 1;
    t.M = 512;
    t.N = 256;
    t.Ka = 2048;
    t.Kb = 2048;
    t.singleCoreM = 512;
    t.singleCoreN = 256;
    t.singleCoreK = 2048;
    t.baseM = 128;
    t.baseN = 256;
    t.baseK = 64;
    t.depthA1 = 32;
    t.depthB1 = 4;
    t.stepM = 1;
    t.stepN = 1;
    t.shareL1Size = 655360;
    t.shareL0CSize = 131072;
    t.batchM = 1;
    t.batchN = 1;
    t.singleBatchM = 1;
    t.singleBatchN = 1;
    t.stepKa = 16;
    t.stepKb = 2;
    t.dbL0A = 2;
    t.dbL0B = 2;
    t.dbL0C = 1;
}
