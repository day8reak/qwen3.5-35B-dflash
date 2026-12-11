#include <map>
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/
/*!
 * \file dynamic_quant_tiling.cpp
 * \brief
 */
#include "cpro_pub_stub.h"
#include "dynamic_quant_tiling.h"


#include "register/op_impl_registry.h"
//#include "log/log.h"
#include "math_util.h"
#include "tiling/platform/platform_ascendc.h"

//#include "platform/platform_infos_def.h"
#include "error_util.h"

using namespace ge;
using namespace AscendC;

namespace optiling {


constexpr uint32_t OUTPUT_NUM_DYNAMIC_QUANT = 2;
constexpr uint32_t OUTPUT_NUM_DYNAMIC_QUANT_V2 = 3;
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t SMOOTH_INDEX = 1;
constexpr uint32_t GROUP_INDEX = 2;
constexpr uint32_t DST_TYPE_ATTR_INDEX = 0;
constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t SCALE_INDEX = 1;
constexpr uint32_t OFFSET_INDEX = 2;
constexpr uint32_t ONE = 1;
constexpr uint32_t FP16_DB_SMOOTH_UB_SIZE = 19;
constexpr uint32_t FP16_DB_UB_SIZE = 13;
constexpr uint32_t FP16_SMOOTH_UB_SIZE = 17;
constexpr uint32_t FP16_UB_SIZE = 11;

constexpr uint32_t MOE_UB_SIZE = 17;

constexpr uint32_t BF16_DB_SMOOTH_UB_SIZE = 19;
constexpr uint32_t BF16_DB_UB_SIZE = 13;
constexpr uint32_t BF16_SMOOTH_UB_SIZE = 17;
constexpr uint32_t BF16_UB_SIZE = 11;

constexpr uint32_t ONE_REPEAT_ELE = 64;
constexpr uint32_t MEMORY_ALLOC_COEFFICIENT = 12;
constexpr uint32_t MIN_ROW_LENGTH_THRESHOLD = 128;
constexpr uint32_t NUM_TWO_FIVE_SIX = 256;
constexpr uint32_t MULTI_ROW_HAS_SMOOTH_SPLIT = 15;
constexpr uint32_t MULTI_ROW_NO_SMOOTH_SPLIT = 11;

constexpr uint32_t SYS_WORKSPACE_SIZE = 16777216; // @TODO: 16MB
constexpr uint32_t COMPARE_INT = 255;
constexpr uint32_t B_ASCEND_HW_NUMCORES = 40;
constexpr uint32_t P_ASCEND_HUW_NUMCORE = 8;
constexpr uint32_t NUM_SIXTEEN = 16;
constexpr uint32_t FIFTEEN = 15;
constexpr uint32_t ALIGEN_EIGHT = 8;
constexpr uint32_t SEVEN = 7;
constexpr uint32_t RESERVED_LENGTH = 1024;
constexpr uint32_t UB_ALIG_NUM = 32;
constexpr uint32_t FLOAT_NUM_ONE_RPT = 128;
constexpr uint32_t MAX_EXPERT_NUM = 1024;
constexpr uint32_t MOE_SMOOTH_NUM = 2;
constexpr int64_t TILING_KEY_BF16 = 0;
constexpr int64_t TILING_KEY_HALF = 1;
constexpr int64_t TILING_KEY_DB_BF16 = 2;
constexpr int64_t TILING_KEY_DB_HALF = 3;
constexpr int64_t TILING_KEY_LARGE_SHAPE = 6;
constexpr int64_t TILING_KEY_MOE = 7;
constexpr int64_t TILING_KEY_MOE_LARGE_SHAPE = 8;
constexpr int64_t TILING_KEY_MULTI_ROW = 10;
constexpr int64_t TILING_KEY_SPECIAL_LAST_DIM = 100;
constexpr uint32_t MAX_ROW_LEN_SPECIAL = 16384;
constexpr int64_t EVEN_FACTOR = 2;

static std::map<const ge::DataType, const uint32_t> g_dTypeLen = {{ge::DT_INT32, 4}, {ge::DT_INT64, 8}};

template <uint32_t base, typename T = uint32_t>
auto AlignUp(T a) -> T
{
    return (a + base - 1) / base * base;
}

class DynamicQuantTiling
{
public:
    DynamicQuantTiling() = default;
    ~DynamicQuantTiling() = default;
    DynamicQuantTilingData tilingData;
    ge::graphStatus RunFusionKernelTiling(gert::TilingContext* context);

private:
    void SetTilingKey(gert::TilingContext* context, ge::DataType dataType, bool useDb);
    ge::graphStatus CheckInputDtype(gert::TilingContext* context);
    ge::graphStatus CheckOutputDtype(gert::TilingContext* context);
    ge::graphStatus CheckOpInpuShape(gert::TilingContext* context);
    ge::graphStatus CheckOpOutputShape(gert::TilingContext* context);
    ge::graphStatus CheckAttrs(gert::TilingContext* context);
    ge::graphStatus CheckOpShape(gert::TilingContext* context);
    ge::graphStatus CheckOpDim(
        const gert::StorageShape* shape1, const gert::StorageShape* shape2, uint32_t shape1Dim, uint32_t shape2Dim);
    ge::graphStatus CheckOpParams(gert::TilingContext* context);
    void ResetLargeTilingParams();
    void SetTilingData(gert::TilingContext* context, ge::DataType xDtype);
    void CalculateMaxUbSizePerRow(ge::DataType xDtype);
    bool SetSpecialTilingForDs(gert::TilingContext* context);
    bool CalcTilingForMultiRow(gert::TilingContext* context);
    bool CheckMultiRowPreconditions(gert::TilingContext* context, uint32_t& maxUbLen);
    void CalculateMultiRowCoreDistribution(uint32_t maxUbLen, uint32_t& perCoreLoop, uint32_t& extraRows);
    ge::graphStatus GetCompileInfo(gert::TilingContext* context);

private:
    uint32_t vectorCoreNum{0};
    uint64_t ubSize{0};

    uint32_t coreNum;
    uint32_t rowLen;
    uint32_t headCoreNum;
    uint32_t rowPerHeadCore;
    uint32_t rowPerTailCore;
    uint32_t multiRowNumHeadCore;
    uint32_t multiRowNumTailCore;

    uint32_t rowNum;
    uint32_t rowNumPerMinTask;
    uint32_t scaleNumPerMinTask;
    uint32_t rowNumPerTask;
    uint32_t taskNum;
    uint32_t wholeTaskNum;
    uint32_t ubPerRow;
    uint32_t ubPerRowNew;

    uint32_t innerLoopEle = 0;
    uint32_t innerLoopTimes = 0;
    uint32_t innerLoopTail = 0;

    uint32_t groupNum = 0;
    uint32_t groupDtypeSize = 0;
    bool hasSmooth = false;

    int32_t yDtype;
};


ge::graphStatus DynamicQuantTiling::CheckOpDim(
    const gert::StorageShape* shape1, const gert::StorageShape* shape2, uint32_t shape1Dim, uint32_t shape2Dim)
{
    if (shape1Dim != shape2Dim) {
        std::cout << "ERROR, dim not equal. shape1Dim= " << shape1Dim << ", shape2Dim= " << shape2Dim << std::endl;
        return ge::GRAPH_FAILED;
    }

    for (uint32_t i = 0; i < shape1Dim; i++) {
        if (shape1->GetStorageShape().GetDim(i) != shape2->GetStorageShape().GetDim(i)) {
            std::cout << "ERROR, [" << i << "] dim not equal. shape1Dim= " << shape1->GetStorageShape().GetDim(i)
                 << ", shape2Dim= " << shape2->GetStorageShape().GetDim(i) << std::endl;
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckOpInpuShape(gert::TilingContext* context)
{
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    if (xDimNum == 1U) {
        OP_LOGE(context, "x shape dimension is less than 2!");
        return ge::GRAPH_FAILED;
    }
    int64_t xDimLast = xShape->GetStorageShape().GetDim(xDimNum - 1);

    if (yDtype == ge::DT_INT4) {
        OP_CHECK_IF(
            (xDimLast % EVEN_FACTOR),
            OP_LOGE(context, "if y datatype is int4, the last dim(%ld) of x should be an even number",
                xDimLast),
            return ge::GRAPH_FAILED);
    }

    auto smoothShape = context->GetOptionalInputShape(SMOOTH_INDEX); // 1, smooth_scales
    if (smoothShape != nullptr) {
        auto groupShape = context->GetOptionalInputShape(GROUP_INDEX); // 2, group_index
        if (groupShape != nullptr) {
            groupNum = groupShape->GetStorageShape().GetDim(groupShape->GetStorageShape().GetDimNum() - 1);
            OP_CHECK_IF(
                (groupNum > MAX_EXPERT_NUM), // 1024
                OP_LOGE(context, "moe expert nums exceed maximum, the maximum is 1024."),
                return ge::GRAPH_FAILED);
        }

        size_t smoothDimNum = smoothShape->GetStorageShape().GetDimNum();
        // 针对moe场景下的校验
        if (groupNum >= 1U) {
            OP_CHECK_IF(
                (smoothDimNum != MOE_SMOOTH_NUM),
                OP_LOGE(context, "In moe scenario, smooth_scales dim num must be two."),
                return ge::GRAPH_FAILED);
            int64_t smoothDimFirst = smoothShape->GetStorageShape().GetDim(0);
            if (groupNum != static_cast<uint32_t>(smoothDimFirst)) {
                OP_LOGE(context,
                    "moe expert and smooth_scales first dim is not equal! expert nums is :%u, smooth_scales is:%ld",
                    groupNum, smoothDimFirst);
                return ge::GRAPH_FAILED;
            }
        } else {
            if (smoothDimNum != 1U) {
                OP_LOGE(context, "smooth_scales dim num not one");
                return ge::GRAPH_FAILED;
            }
        }
        int64_t smoothDimLast = smoothShape->GetStorageShape().GetDim(smoothDimNum - 1);
        if (xDimLast != smoothDimLast) {
            OP_LOGE(context, "x and smooth_scales last dim is not equal! x is :%ld, smooth_scales is:%ld",
                xDimLast, smoothDimLast);
            return ge::GRAPH_FAILED;
        }
        hasSmooth = true;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckOpOutputShape(gert::TilingContext* context)
{
    auto xShape = context->GetInputShape(X_INDEX);
    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    auto yShape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    size_t yDimNum = yShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(
        (CheckOpDim(xShape, yShape, xDimNum, yDimNum) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "x and y shape is inconsistency."),
        return ge::GRAPH_FAILED);

    auto scaleShape = context->GetOutputShape(SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    size_t scaleDimNum = scaleShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(
        (CheckOpDim(xShape, scaleShape, xDimNum - 1, scaleDimNum) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "scale shape is wrong, must be same as before x exclude the last dim."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckOpShape(gert::TilingContext* context)
{
    OP_CHECK_IF(
        (CheckOpInpuShape(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "input shape check failed!"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpOutputShape(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "output shape check failed!"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckOutputDtype(gert::TilingContext* context)
{
    auto yDesc = context->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    yDtype = yDesc->GetDataType();
    if (yDtype != ge::DataType::DT_INT8 && yDtype != ge::DataType::DT_INT4) {
        OP_LOGE(context, "y dtype is support int8 or int4!");
        return ge::GRAPH_FAILED;
    }

    auto scaleDesc = context->GetOutputDesc(SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleDesc);
    auto scaleDtype = scaleDesc->GetDataType();
    if (scaleDtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(context, "scale dtype is only support fp32!");
        return ge::GRAPH_FAILED;
    }

    if (context->GetComputeNodeOutputNum() == OUTPUT_NUM_DYNAMIC_QUANT_V2) {
        auto offsetDesc = context->GetOutputDesc(OFFSET_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, offsetDesc);
        auto offsetDtype = scaleDesc->GetDataType();
        if (offsetDtype != ge::DataType::DT_FLOAT) {
            OP_LOGE(context, "offset dtype is only support fp32!");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckInputDtype(gert::TilingContext* context)
{
    auto xDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    auto xDtype = xDesc->GetDataType();
    if (xDtype != ge::DataType::DT_FLOAT16 && xDtype != ge::DataType::DT_BF16) {
        OP_LOGE(context, "x dtype is only support fp16 or bf16.");
        return ge::GRAPH_FAILED;
    }

    auto smoothDesc = context->GetOptionalInputDesc(SMOOTH_INDEX);
    if (smoothDesc != nullptr) {
        auto smoothDtype = smoothDesc->GetDataType();
        if (smoothDtype != ge::DataType::DT_FLOAT16 && smoothDtype != ge::DataType::DT_BF16) {
            OP_LOGE(context, "smooth dtype is only support fp16 or bf16.");
            return ge::GRAPH_FAILED;
        }
        if (xDtype != smoothDtype) {
            OP_LOGE(context, "x and smooth_scales dtype is not equal.");
            return ge::GRAPH_FAILED;
        }

        auto groupDesc = context->GetOptionalInputDesc(GROUP_INDEX);
        if (groupDesc != nullptr) {
            auto groupDtype = groupDesc->GetDataType();
            if (groupDtype != ge::DataType::DT_INT32) {
                OP_LOGE(context, "group dtype is only support int32.");
                return ge::GRAPH_FAILED;
            }
            groupDtypeSize = g_dTypeLen[groupDtype];
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckAttrs(gert::TilingContext* context)
{

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicQuantTiling::CheckOpParams(gert::TilingContext* context)
{
    OP_CHECK_IF(
        (CheckInputDtype(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "x or smooth_scales dtype is invalid"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOutputDtype(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "op output dtype is invalid"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckAttrs(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "op attrs is invalid."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpShape(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "input or output shape is invalid"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void DynamicQuantTiling::ResetLargeTilingParams()
{
    innerLoopEle = 0U;
    innerLoopTimes = 0U;
    innerLoopTail = 0U;
    groupNum = 0U;
    hasSmooth = false;
}

void DynamicQuantTiling::SetTilingData(gert::TilingContext* context, ge::DataType xDtype)
{
    
}

/**
 * Calculate the maximum ub space required for each row
 * @param context: ge::TilingContext
 */
void DynamicQuantTiling::CalculateMaxUbSizePerRow(ge::DataType xDtype)
{
    // Align RowLen
    uint32_t alignedRowLen = AlignUp<NUM_SIXTEEN>(rowLen);
    uint32_t alignedGroupNumLen = 0;
    if (groupNum > 0U) {
        alignedGroupNumLen = AlignUp<ALIGEN_EIGHT>(groupNum);
        ubPerRowNew = alignedGroupNumLen * groupDtypeSize + MOE_UB_SIZE * alignedRowLen;
        tilingData.set_alignGroupNum(alignedGroupNumLen);
    } else {
        if (hasSmooth) {
            ubPerRow = FP16_DB_SMOOTH_UB_SIZE * alignedRowLen;
            ubPerRowNew = FP16_SMOOTH_UB_SIZE * alignedRowLen;
        } else {
            ubPerRow = FP16_DB_UB_SIZE * alignedRowLen;
            ubPerRowNew = FP16_UB_SIZE * alignedRowLen;
        }
    }
}

ge::graphStatus DynamicQuantTiling::GetCompileInfo(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const DynamicQuantCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    std::cout << "$$$$$$$$$$$$$$$$$   " << vectorCoreNum << "   " << ubSize << std::endl;
    OP_CHECK_IF(
        (vectorCoreNum <= 0 || ubSize <= 0),
        OP_LOGE(context, "RunFusionKernelTiling GetCompileInfo Failed, coreNum:%u, ubSize:%lu.",
            vectorCoreNum, ubSize),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}



bool DynamicQuantTiling::CheckMultiRowPreconditions(gert::TilingContext* context, uint32_t& maxUbLen)
{
    std::cout << "==> CheckMultiRowPreconditions in to call GetOptionalInputDesc" << std::endl;
    // 仅非moe场景、对称量化可以使用当前模板
    auto groupDesc = context->GetOptionalInputDesc(GROUP_INDEX);
    if (groupDesc != nullptr) {
        return false;
    }

std::cout << "==> CheckMultiRowPreconditions in to GetComputeNodeOutputNum= " << context->GetComputeNodeOutputNum() << std::endl;
    // 仅非moe场景、对称量化可以使用当前模板
    if (context->GetComputeNodeOutputNum() == OUTPUT_NUM_DYNAMIC_QUANT_V2) {
        return false;
    }

    maxUbLen = ubSize - RESERVED_LENGTH - (NUM_TWO_FIVE_SIX + ONE_REPEAT_ELE + MEMORY_ALLOC_COEFFICIENT * ONE_REPEAT_ELE * sizeof(float));

    if (hasSmooth) {
        maxUbLen = maxUbLen / MULTI_ROW_HAS_SMOOTH_SPLIT / ONE_REPEAT_ELE * ONE_REPEAT_ELE;
    } else {
        maxUbLen = maxUbLen / MULTI_ROW_NO_SMOOTH_SPLIT / ONE_REPEAT_ELE * ONE_REPEAT_ELE;
    }

    maxUbLen = std::min(maxUbLen, static_cast<uint32_t>(COMPARE_INT * ONE_REPEAT_ELE)); // 限制单个指令repeat的次数

/// max ub size = 128KB, 122880B


    std::cout << "==> CheckMultiRowPreconditions: hasSmooth= " << hasSmooth 
        << ", maxUbLen= " << maxUbLen << ", rowLen= " << rowLen
        << std::endl;
    // 仅尾轴8的倍数对齐场景走入分支
    if (rowLen < MIN_ROW_LENGTH_THRESHOLD || rowLen > maxUbLen || (rowLen % ALIGEN_EIGHT) != 0) {
        return false;
    }

    std::cout << "==> CheckMultiRowPreconditions over" << std::endl;
    return true;
}

void DynamicQuantTiling::CalculateMultiRowCoreDistribution(uint32_t maxUbLen, uint32_t& perCoreLoop, uint32_t& extraRows)
{
    // 先用满ub再分核
    uint32_t maxHandleRowsPerUb = maxUbLen / rowLen; // 单个核单次处理的行数
    maxHandleRowsPerUb = std::min(maxHandleRowsPerUb, rowNum);

    uint32_t perCoreMinLoop = 1; // 每个核至少计算的循环次数，用于调优，当前固定为1
    uint32_t rowLoops = maxHandleRowsPerUb == 0 ? 0 : rowNum / maxHandleRowsPerUb; // 所有核完整循环计算的总次数
    perCoreLoop = rowLoops / vectorCoreNum; // 每个核计算的循环次数

    if (perCoreLoop < perCoreMinLoop) {
        coreNum = rowLoops / perCoreMinLoop;
        if (likely(coreNum != 0)) {
            perCoreLoop = perCoreMinLoop;
        } else {
            perCoreLoop = 0;
            coreNum = 1;
        }
    } else {
        coreNum = perCoreLoop == 0 ? 1 : rowLoops / perCoreLoop;
    }
    coreNum = std::min(vectorCoreNum, coreNum);

    extraRows = rowNum - coreNum * perCoreLoop * maxHandleRowsPerUb; // 未平均分配的行数
}

bool DynamicQuantTiling::CalcTilingForMultiRow(gert::TilingContext* context)
{
    uint32_t maxUbLen;

    std::cout << "==> CalcTilingForMultiRow in to call CheckMultiRowPreconditions" << std::endl;
    if (!CheckMultiRowPreconditions(context, maxUbLen)) {
        return false;
    }

    std::cout << "==> CalcTilingForMultiRow in to call SetTilingKey to 10" << std::endl;
    context->SetTilingKey(TILING_KEY_MULTI_ROW); // 10

    uint32_t perCoreLoop, extraRows;
    CalculateMultiRowCoreDistribution(maxUbLen, perCoreLoop, extraRows);

    uint32_t maxHandleRowsPerUb = maxUbLen / rowLen;
    maxHandleRowsPerUb = std::min(maxHandleRowsPerUb, rowNum);

    uint32_t perCoreTailRows = extraRows / coreNum; // 未平均分配的行数均分至当前所有核上
    headCoreNum = extraRows % coreNum; // 需额外多处理一行的核数
    tilingData.set_coreNum(coreNum);
    tilingData.set_rowLen(rowLen);
    tilingData.set_headCoreNum(headCoreNum); // headCore的核数,会比非headCore多处理一行
    tilingData.set_rowPerHeadCore(perCoreLoop * maxHandleRowsPerUb + perCoreTailRows + 1); // 每个headCore要处理的行数

    tilingData.set_multiRowNumHeadCore(maxHandleRowsPerUb); // 每次ub最多载入的行数
    tilingData.set_multiRowNumTailCore(maxHandleRowsPerUb); // 暂时用不到

    tilingData.set_hasSmooth(hasSmooth ? 1 : 0);
    tilingData.set_ubSize(ubSize);
    OP_LOGI(context, "rowNum:%u vectorCoreNum:%u rowLen:%u, tiling coreNum:%u "
        "headCoreNum:%u rowPerHeadCore:%u multiRowNumHeadCore:%u multiRowNumTailCore:%u hasSmooth:%d",
        rowNum, vectorCoreNum, rowLen, tilingData.get_coreNum(), tilingData.get_headCoreNum(),
        tilingData.get_rowPerHeadCore(), tilingData.get_multiRowNumHeadCore(),
        tilingData.get_multiRowNumTailCore(), hasSmooth);

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    workSpaces[0] = SYS_WORKSPACE_SIZE;

    OP_LOGI(context, "workspace size: %ld", workSpaces[0]);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(coreNum);
    return true;
}

ge::graphStatus DynamicQuantTiling::RunFusionKernelTiling(gert::TilingContext* context)
{
    std::cout << "==> RunFusionKernelTiling in" << std::endl;
    ResetLargeTilingParams();
    OP_CHECK_IF(
        (GetCompileInfo(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "RunFusionKernelTiling GetCompileInfo failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (CheckOpParams(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "RunFusionKernelTiling CheckOpParams failed."),
        return ge::GRAPH_FAILED);
    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);

    rowLen = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1);
    OP_CHECK_IF(
        (rowLen == 0),
        OP_LOGE(context, "RunFusionKernelTiling CheckOpParams failed."),
        return ge::GRAPH_FAILED);

    size_t dimNum = xShape->GetStorageShape().GetDimNum() - 1;
    uint64_t tempHeadCoreNum = 1;
    for (size_t i = 0; i < dimNum; i++) {
        tempHeadCoreNum *= xShape->GetStorageShape().GetDim(i);
    }
    rowNum = tempHeadCoreNum;

    std::cout << "==> RunFusionKernelTiling in to call CalcTilingForMultiRow" << std::endl;
    if (CalcTilingForMultiRow(context)) {
        std::cout << "==> RunFusionKernelTiling in to call CalcTilingForMultiRow and return success" << std::endl;
        return ge::GRAPH_SUCCESS;
    }
    // For 910B
    std::cout << "==> RunFusionKernelTiling in, doesn't support" << std::endl;
    return ge::GRAPH_FAILED;
}

static ge::graphStatus CheckTilingContext(gert::TilingContext* context)
{
    if (context == nullptr || (context->GetRawTilingData() == nullptr) ||
        (context->GetRawTilingData()->GetData() == nullptr) || (context->GetWorkspaceSizes(1) == nullptr) ||
        context->GetWorkspaceNum() <= 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForDynamicQuant(gert::TilingContext* context)
{
    if (CheckTilingContext(context) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    ge::graphStatus ret = ge::GRAPH_FAILED;

    std::cout << "==> TilingForDynamicQuant in" << std::endl;
    static thread_local DynamicQuantTiling tiling;
    ret = tiling.RunFusionKernelTiling(context);
    std::cout << "==> TilingForDynamicQuant over" << std::endl;
    return ret;
}

static ge::graphStatus TilingPrepareForDynamicQuant(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<DynamicQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);

    OP_CHECK_IF(
        (compileInfo->vectorCoreNum <= 0 || compileInfo->ubSize <= 0),
        OP_LOGE(context, "DynamicQuant GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%lu.",
            compileInfo->vectorCoreNum, compileInfo->ubSize),
        return ge::GRAPH_FAILED);
    OP_LOGD(context, "GetCoreNum:%d, ubSize:%lu", compileInfo->vectorCoreNum, compileInfo->ubSize);

    return ge::GRAPH_SUCCESS;
}

#if 0
IMPL_OP_OPTILING(DynamicQuant)
    .Tiling(optiling::TilingForDynamicQuant)
    .TilingParse<DynamicQuantCompileInfo>(TilingPrepareForDynamicQuant);

IMPL_OP_OPTILING(DynamicQuantV2)
    .Tiling(optiling::TilingForDynamicQuant)
    .TilingParse<DynamicQuantCompileInfo>(TilingPrepareForDynamicQuant);
#endif

} // namespace optiling
