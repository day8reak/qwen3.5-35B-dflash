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
 * \file dynamic_quant_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include "dynamic_quant_infershape.h"
#include "dynamic_quant_tiling.h"
#include "dynamic_quant_tiling_base.h"

using namespace ge;
using namespace optiling;

namespace ops {
class DynamicQuant : public OpDef
{
public:
    explicit DynamicQuant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // this->Input("smooth_scales")
        //     .ParamType(OPTIONAL)
        //     .DataType({ge::DT_FLOAT16})
        //     .Format({ge::FORMAT_ND});

        // this->Input("group_index")
        //     .ParamType(OPTIONAL)
        //     .DataType({ge::DT_INT32})
        //     .Format({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});

        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        //this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_INT8);


        //this->DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);

    // __NPU_ARCH__ == 300x
    // __CCE_AICORE__ == DAV_M300, 220
        /*
        */
        this->SetInferShape(ops::DynamicQuantInferShape).SetInferDataType(ops::DynamicQuantInferDataType);
        this->AICore().SetTiling(optiling::TilingForDynamicQuant);

        this->AICore().AddConfig("kirinx90");
    }
};

OP_ADD(DynamicQuant);
} // namespace ops
