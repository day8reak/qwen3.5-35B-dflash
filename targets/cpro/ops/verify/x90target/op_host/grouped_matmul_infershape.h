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
 * \file grouped_matmul_infershape.cpp
 * \brief Shape inference for GroupedMatmulV555 (A8W4 MSD on Ascend 310P)
 */
#include <algorithm>
#include "cpro_pub_stub.h"
#include "register/op_impl_registry.h"
//#include "log/log.h"
#include "grouped_matmul_host_util.h"

using namespace ge;
namespace ops {

using namespace GroupedMatmulV555;

static ge::graphStatus InferShape4GroupedMatmulV555(gert::InferShapeContext* context)
{
std::cout << "======> InferShape4GroupedMatmulV555 start" << std::endl;

    // x: [totalM, K], weight: [groupNum, N, K] (int4-packed), y: [totalM, N]
    auto xShape = context->GetInputShape(X_INDEX);
    auto wShape = context->GetInputShape(WEIGHT_INDEX);
    if (xShape == nullptr || wShape == nullptr) {
        return GRAPH_FAILED;
    }

    size_t xDimNum = xShape->GetDimNum();
    size_t wDimNum = wShape->GetDimNum();
    if (xDimNum < 2 || wDimNum < 2) {
        return GRAPH_FAILED;
    }


std::cout << "======> InferShape4GroupedMatmulV555 2222" << std::endl;
    int64_t m = xShape->GetDim(0);
    // On 310P A8W4 path, scale shape is authoritative for N: [groupNum, quantGroupNum, N].
    // Weight metadata can appear in multiple equivalent layouts before op_api canonicalization.
    int64_t n = -1;
    auto scaleShape = context->GetInputShape(SCALE_INDEX);
    if (scaleShape != nullptr && scaleShape->GetDimNum() >= 3) {
        n = scaleShape->GetDim(scaleShape->GetDimNum() - 1);
    }
    if (n <= 0) {
        n = wShape->GetDim(wDimNum - 2);  // fallback
    }

    // Determine number of output tensors
    size_t numY = context->GetComputeNodeOutputNum();
    for (size_t i = 0; i < numY; i++) {
        auto yShape = context->GetOutputShape(i);
        if (yShape == nullptr) {
            return GRAPH_FAILED;
        }
        // For single tensor case: y shape = [M, N]
        yShape->SetDimNum(2);
        yShape->SetDim(0, m);
        yShape->SetDim(1, n);
    }


std::cout << "======> InferShape4GroupedMatmulV555 3333" << std::endl;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GroupedMatmulV555(gert::InferDataTypeContext* context)
{
    (void)context;
    // Output dtype matches what the user specified (fp16 or bf16)
    // The framework handles this based on the def.cpp DataType lists
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ops
