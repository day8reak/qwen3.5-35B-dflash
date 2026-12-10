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
 * \file moe_init_routing_v3_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"
#include "moe_init_routing_v3_tiling_base.h"
#include "moe_init_routing_v3_tiling.h"
#include "moe_init_routing_v3_infershape.h"

namespace ops {
class MoeInitRoutingV3 : public OpDef {
public:
    explicit MoeInitRoutingV3(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
            // .AutoContiguous();
        this->Input("expert_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
            // .AutoContiguous();
        this->Input("scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
            // .AutoContiguous();
        this->Input("offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
            // .AutoContiguous();
        this->Output("expanded_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("expanded_row_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("expert_tokens_count_or_cumsum")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("expanded_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
            // .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("active_num").AttrType(OPTIONAL).Int(-1);
        this->Attr("expert_capacity").AttrType(OPTIONAL).Int(-1);
        this->Attr("expert_num").AttrType(OPTIONAL).Int(-1);
        this->Attr("drop_pad_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("expert_tokens_num_type").AttrType(OPTIONAL).Int(0);
        this->Attr("expert_tokens_num_flag").AttrType(OPTIONAL).Bool(false);
        this->Attr("quant_mode").AttrType(OPTIONAL).Int(-1);
        this->Attr("active_expert_range").AttrType(OPTIONAL).ListInt({0, 0});
        this->Attr("row_idx_type").AttrType(OPTIONAL).Int(0);

        // this->AICore().AddConfig("kirinx90");
        // this->SetInferShape(ge::InferShape);
        // this->SetInferDataType(ge::InferDataType);

        this->SetInferShape(ops::InferShape4MoeInitRoutingV3);
        this->SetInferDataType(ops::InferDataType4MoeInitRoutingV3);

        // this->SetInferShapeRange(ops::InferShapeRange4MoeInitRoutingV3);
        OP_LOGD("MoeInitRoutingV3", "--MoeInitRouting Done");

        this->AICore()
            .SetTiling(optiling::TilingForMoeInitRoutingV3);
        // this->AICore().AddConfig("kirinx90");
        this->AICore().AddConfig("kirinx90");
    }
};

OP_ADD(MoeInitRoutingV3);
}  // namespace ops
