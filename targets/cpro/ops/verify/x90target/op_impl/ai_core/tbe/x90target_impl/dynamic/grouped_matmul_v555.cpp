#include "gmm_s8s4.h"
__global__ __aicore__ void grouped_matmul_v555(GM_ADDR x, GM_ADDR weight, GM_ADDR scale,
    GM_ADDR groupList, GM_ADDR perTokenScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_MEMBER(GMMTilingDataV555, gmmBaseParams, base, tiling);
    GmmX90::GroupedInt8 calc;
    calc.Run(x, weight, scale, groupList, perTokenScale, y, base);
}
