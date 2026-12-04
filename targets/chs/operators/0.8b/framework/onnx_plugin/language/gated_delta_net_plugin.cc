/* Copyright (C) 2020-2021. Huawei Technologies Co., Ltd. All
rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.
 * You may not use this file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#include "register/register.h"
// #include "nlohmann/json.hpp"

namespace domi {
// Onnx ParseParams
Status ParseParamGatedDeltaNet(const ge::Operator& op_src, ge::Operator& op_dest) {
    return AutoMappingByOpFn(op_src, op_dest);
}

// register GatedDeltaNet op info to GE
REGISTER_CUSTOM_OP("GatedDeltaNet")     // Set the registration name of operator
    .FrameworkType(ONNX)   // Operator name with the original framework
    .OriginOpType("GatedDeltaNet")      // Set the original frame type of the operator
    .ParseParamsByOperatorFn(ParseParamGatedDeltaNet);

REGISTER_CUSTOM_OP("GatedDeltaNetCheckpoint")
    .FrameworkType(ONNX)
    .OriginOpType("GatedDeltaNetCheckpoint")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
