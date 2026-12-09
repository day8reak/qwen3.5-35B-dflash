#pragma once
// Fixed T64 QK geometry computed with the KirinX90 CANN host tiler for ND M512/N2048/K256.
__aicore__ inline void NativeQkGeometry(TCubeTiling& t) {
    t.usedCoreNum = 1;
    t.M = 512;
    t.N = 2048;
    t.Ka = 256;
    t.Kb = 256;
    t.singleCoreM = 512;
    t.singleCoreN = 2048;
    t.singleCoreK = 256;
    t.baseM = 128;
    t.baseN = 256;
    t.baseK = 64;
    t.depthA1 = 4;
    t.depthB1 = 16;
    t.stepM = 1;
    t.stepN = 2;
    t.shareL1Size = 589824;
    t.shareL0CSize = 131072;
    t.batchM = 1;
    t.batchN = 1;
    t.singleBatchM = 1;
    t.singleBatchN = 1;
    t.stepKa = 2;
    t.stepKb = 4;
    t.dbL0A = 2;
    t.dbL0B = 2;
    t.dbL0C = 1;
}
