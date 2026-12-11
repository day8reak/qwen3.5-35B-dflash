/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file adn_fused_infer_attention_tiling_mla.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_MLA_NEW_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_MLA_NEW_H_

#include "register/tilingdata_base.h"
#include "lib/tiling_api.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"

namespace optiling {
const uint32_t MAX_AIC_CORE_NUM = 26; // 25 + 1 保证数组8字节对齐

BEGIN_TILING_DATA_DEF(IncreFlashAttentionBaseParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(float, scaleValue)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup) // G
TILING_DATA_FIELD_DEF(uint32_t, actualLenQDims)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDims)
TILING_DATA_FIELD_DEF(uint32_t, antiquantMode)
TILING_DATA_FIELD_DEF(uint32_t, attenMaskFlag) // 根据指针判， 待删除
TILING_DATA_FIELD_DEF(uint32_t, attenMaskSize) //  待删除
TILING_DATA_FIELD_DEF(uint32_t, outputLayout) // 输出Layout
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionBaseParamsMlaOp, IncreFlashAttentionBaseParamsMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionCoreParamsMla) // TND 分核相关 26 保证数组8字节对齐
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, coreBEnd);
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, coreSidxEnd);
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, coreS1OuterEnd);
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, coreS2End);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionCoreParamsMlaOp, IncreFlashAttentionCoreParamsMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSingleCoreParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, singleProcessSInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, groupSplitSize); // G 切分
TILING_DATA_FIELD_DEF(uint32_t, s1SplitSize);    // S 切分
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSingleCoreParamsMlaOp, IncreFlashAttentionSingleCoreParamsMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSingleCoreTensorSizeMla)
TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSingleCoreTensorSizeMlaOp, IncreFlashAttentionSingleCoreTensorSizeMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSplitKVParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, s2)             // S2切分份数
TILING_DATA_FIELD_DEF(uint32_t, sInnerLoopSize) 
TILING_DATA_FIELD_DEF(uint32_t, accumOutSize)   // FD workspace
TILING_DATA_FIELD_DEF(uint32_t, logSumExpSize)  // FD workspace
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSplitKVParamsMlaOp, IncreFlashAttentionSplitKVParamsMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionTNDSplitCoreParamsMla) // TND flashDecode相关
TILING_DATA_FIELD_DEF(uint32_t, tndFDCoreArrLen);
TILING_DATA_FIELD_DEF(uint32_t, reserve);
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, balanceFDCoreBArr);  // Bidx
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, balanceFDCoreS1Arr); // s1Idx  BS1 考虑和轴，删掉一个数组
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, balanceFDCoreKVSplitArr); // 规约任务对应的切分份数
TILING_DATA_FIELD_DEF_ARR(uint32_t, MAX_AIC_CORE_NUM, balanceFDCoreStartKVSplitNum); // 当前核的第一个块对应的S2外切索引
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionTNDSplitCoreParamsMlaOp, IncreFlashAttentionTNDSplitCoreParamsMla)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionTilingDataMla)
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionBaseParamsMla, baseParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSplitKVParamsMla, splitKVParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionTNDSplitCoreParamsMla, tndSplitCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionCoreParamsMla, increFlashAttentionCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSingleCoreParamsMla, increFlashAttentionSingleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSingleCoreTensorSizeMla, increFlashAttentionSingleCoreTensorSize);
END_TILING_DATA_DEF

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_MLA_NEW_H_
