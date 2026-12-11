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
 * \file adn_fused_infer_attention_tiling_base.h
 * \brief
 */
#ifndef IFA_TILING_BASE_DEFINE_H
#define IFA_TILING_BASE_DEFINE_H

#include <cstdint>
#include <string>
#include <vector>
#include <queue>
#include <map>
#include <set>
using namespace ge;
namespace optiling {

const std::map<ge::DataType, std::string> DATATYPE_TO_STRING_MAP = {
    {ge::DT_UNDEFINED, "DT_UNDEFINED"},           // Used to indicate a DataType field has not been set.
    {ge::DT_FLOAT, "DT_FLOAT"},                   // float type
    {ge::DT_FLOAT16, "DT_FLOAT16"},               // fp16 type
    {ge::DT_INT8, "DT_INT8"},                     // int8 type
    {ge::DT_INT16, "DT_INT16"},                   // int16 type
    {ge::DT_UINT16, "DT_UINT16"},                 // uint16 type
    {ge::DT_UINT8, "DT_UINT8"},                   // uint8 type
    {ge::DT_INT32, "DT_INT32"},                   // uint32 type
    {ge::DT_INT64, "DT_INT64"},                   // int64 type
    {ge::DT_UINT32, "DT_UINT32"},                 // unsigned int32
    {ge::DT_UINT64, "DT_UINT64"},                 // unsigned int64
    {ge::DT_BOOL, "DT_BOOL"},                     // bool type
    {ge::DT_DOUBLE, "DT_DOUBLE"},                 // double type
    {ge::DT_DUAL, "DT_DUAL"},                     // dual output type
    {ge::DT_DUAL_SUB_INT8, "DT_DUAL_SUB_INT8"},   // dual output int8 type
    {ge::DT_DUAL_SUB_UINT8, "DT_DUAL_SUB_UINT8"}, // dual output uint8 type
    // {ge::DT_COMPLEX32, "DT_COMPLEX32"},           // complex32 type
    // {ge::DT_COMPLEX64, "DT_COMPLEX64"},           // complex64 type
    // {ge::DT_COMPLEX128, "DT_COMPLEX128"},         // complex128 type
    // {ge::DT_QINT8, "DT_QINT8"},                   // qint8 type
    // {ge::DT_QINT16, "DT_QINT16"},                 // qint16 type
    // {ge::DT_QINT32, "DT_QINT32"},                 // qint32 type
    // {ge::DT_QUINT8, "DT_QUINT8"},                 // quint8 type
    // {ge::DT_QUINT16, "DT_QUINT16"},               // quint16 type
    {ge::DT_RESOURCE, "DT_RESOURCE"},             // resource type
    // {ge::DT_STRING_REF, "DT_STRING_REF"},         // string ref type
    {ge::DT_STRING, "DT_STRING"},                 // string type
    // {ge::DT_VARIANT, "DT_VARIANT"},               // dt_variant type
    // {ge::DT_BF16, "DT_BFLOAT16"},                 // dt_bfloat16 type
    {ge::DT_INT4, "DT_INT4"},                     // dt_variant type
    // {ge::DT_UINT1, "DT_UINT1"},                   // dt_variant type
    // {ge::DT_INT2, "DT_INT2"},                     // dt_variant type
    {ge::DT_UINT2, "DT_UINT2"}                    // dt_variant type
};

constexpr uint32_t QUERY_INPUT_INDEX = 0;
constexpr uint32_t KEY_INPUT_INDEX = 1;
constexpr uint32_t VALUE_INPUT_INDEX = 2;
constexpr uint32_t PSE_SHIFT_INPUT_INDEX = 3;
constexpr uint32_t ATTEN_MASK_INPUT_INDEX = 4;
constexpr uint32_t ACT_SEQ_LEN_Q_INPUT_INDEX = 5;
constexpr uint32_t ACT_SEQ_LEN_INPUT_INDEX = 6;
constexpr uint32_t DEQUANT_SCALE_1_INPUT_INDEX = 7;
constexpr uint32_t QUANT_SCALE_1_INPUT_INDEX = 8;
constexpr uint32_t DEQUANT_SCALE_2_INPUT_INDEX = 9;
constexpr uint32_t QUANT_SCALE_2_INPUT_INDEX = 10;
constexpr uint32_t QUANT_OFFSET_2_INPUT_INDEX = 11;
constexpr uint32_t ANTIQUANT_SCALE_INPUT_INDEX = 12;
constexpr uint32_t ANTIQUANT_OFFSET_INPUT_INDEX = 13;
constexpr uint32_t BLOCK_TABLE_INPUT_INDEX = 14;
constexpr uint32_t KV_PADDING_SIZE_INPUT_INDEX = 15;
constexpr uint32_t ALL_Q_LEN_INPUT_INDEX = 16;
constexpr uint32_t PER_TOKEN_Split_B = 0;
constexpr uint32_t PER_TOKEN_Split_S = 1;
constexpr uint32_t BNSD_B_IDX = 0;
constexpr uint32_t BNSD_N_IDX = 1;
constexpr uint32_t BNSD_S_IDX = 2;
constexpr uint32_t BNSD_D_IDX = 3;
constexpr uint32_t BSND_B_IDX = 0;
constexpr uint32_t BSND_S_IDX = 1;
constexpr uint32_t BSND_N_IDX = 2;
constexpr uint32_t BSND_D_IDX = 3;
constexpr uint32_t BSH_B_IDX = 0;
constexpr uint32_t BSH_S_IDX = 1;
constexpr uint32_t BSH_H_IDX = 2;
constexpr uint32_t DIM_BH = 2;
constexpr uint32_t BH_B_IDX = 0;
constexpr uint32_t BH_H_IDX = 1;
constexpr uint32_t BND_B_IDX = 0;
constexpr uint32_t BND_N_IDX = 1;
constexpr uint32_t BND_D_IDX = 2;
constexpr uint32_t OUTPUT_INDEX = 0;
constexpr uint32_t NUM_HEADS_ATTR_INDEX = 0;
constexpr uint32_t SCALE_VALUE_ATTR_INDEX = 1;
constexpr uint32_t LAYOUT_ATTR_INDEX = 2;
constexpr uint32_t KV_NUM_HEADS_ATTR_INDEX = 3;
constexpr uint32_t BLOCK_SIZE_ATTR_INDEX = 4;
constexpr uint32_t INNER_PRECISE_ATTR_INDEX = 5;
constexpr uint32_t FP32_BYTES = 4;
constexpr uint32_t PSE_SHIFT_B = 0;
constexpr uint32_t PSE_SHIFT_N = 1;
constexpr uint32_t PSE_SHIFT_S0 = 2;
constexpr uint32_t PSE_SHIFT_S1 = 3;
constexpr uint32_t ITER_NUM = 2;
constexpr uint32_t HIGH_PRECISION_ITER_NUM = 3;  // 高精度场景的迭代次数
constexpr uint32_t KVINT4_ITER_NUM = 4;  // kv int4量化的迭代次数
constexpr uint32_t IFA_HIGH_PRECISION = 0;
constexpr uint32_t IFA_HIGH_PERFORMANCE = 1;
constexpr int64_t MSD_VEC_LOAD = 1024;
constexpr uint32_t MAX_BLOCK_SIZE = 512;
constexpr uint32_t COPYND2NZ_SRC_STRIDE_LIMITATION = 65535;
constexpr uint32_t DEFAULT_QUERY_SEQ_STEP = 16;
}// namespace optiling


#endif // IFA_TILING_BASE_DEFINE_H