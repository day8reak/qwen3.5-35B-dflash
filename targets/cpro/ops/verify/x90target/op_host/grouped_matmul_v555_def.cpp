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
 * \file grouped_matmul_def.cpp
 * \brief Operator definition for GroupedMatmulV555 (A8W4 MSD on Ascend 310P)
 */

#include "register/op_def_registry.h"
#include "grouped_matmul_tiling.cpp.h"
#include "grouped_matmul_infershape.h"

namespace ops {
class GroupedMatmulV555 : public OpDef {
public:
    explicit GroupedMatmulV555(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});
        this->Input("group_list")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
        this->Input("per_token_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ops::InferShape4GroupedMatmulV555);
        this->SetInferDataType(ops::InferDataType4GroupedMatmulV555);
        this->AICore().SetTiling(optiling::TilingGMM);

        //this->SetInferShape(ops::DynamicQuantInferShape).SetInferDataType(ops::DynamicQuantInferDataType);
//        this->AICore().SetTiling(optiling::TilingForDynamicQuant);
        this->AICore().AddConfig("kirinx90");
    }
};

OP_ADD(GroupedMatmulV555);
}  // namespace ops
