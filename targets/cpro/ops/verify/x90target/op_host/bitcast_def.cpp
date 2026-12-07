/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bitcast_tiling.h"
#include "register/op_def_registry.h"
#include "cpro_pub_stub.h"

using namespace optiling;
namespace ops {

static ge::graphStatus InferShape4Bitcast(gert::InferShapeContext* context)
{
        std::cout << "======> InferShape4Bitcast 111" << std::endl;
    const gert::Shape* x1_shape = context->GetInputShape(0);
    size_t xDimNum = x1_shape->GetDimNum();

    gert::Shape* y_shape = context->GetOutputShape(0);
    y_shape->SetDimNum(xDimNum+1);
    for (size_t i = 0; i < xDimNum; i++) {
        y_shape->SetDim(i, x1_shape->GetDim(i));
    }
    y_shape->SetDim(xDimNum, 8);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType4Bitcast(gert::InferDataTypeContext* context)
{
        std::cout << "======> InferDataType4Bitcast 111" << std::endl;

    context->SetOutputDataType(0, ge::DT_INT4);
    return ge::GRAPH_SUCCESS;
}

constexpr uint32_t SYS_WORKSPACE_SIZE = 16U * 1024U * 1024U;

extern "C" ge::graphStatus TilingBC(gert::TilingContext* context) {
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    std::cout << "======> TilingBC 111" << std::endl;

    auto xTensor = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xTensor);

    BitcastTilingData tilingData;

    // Override some tiling parameters
    tilingData.set_length(xTensor->GetStorageShape().GetShapeSize());
    std::cout << "BitcastTiling &&&&&: " << xTensor->GetStorageShape().GetShapeSize() << '\n';
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = SYS_WORKSPACE_SIZE;

    return ge::GRAPH_SUCCESS;
}

class Bitcast : public OpDef {
public:
    explicit Bitcast(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT4})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ops::InferShape4Bitcast);
        this->SetInferDataType(ops::InferDataType4Bitcast);

        this->AICore().SetTiling(TilingBC);
        this->AICore().AddConfig("kirinx90");
    }
};

OP_ADD(Bitcast);
}  // namespace ops
