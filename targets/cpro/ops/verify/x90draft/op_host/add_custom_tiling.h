
#ifndef OP_HOST_ADDCUSTOM_TILING_H
#define OP_HOST_ADDCUSTOM_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
  // AddCustom算子使用了2个tiling参数：totalLength与tileNum 
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);     // 总计算数据量 
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);         // 每个核上总计算数据分块个数
END_TILING_DATA_DEF;

// 注册tiling数据到对应的算子 
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}

#endif // OP_HOST_ADDCUSTOM_TILING_H
