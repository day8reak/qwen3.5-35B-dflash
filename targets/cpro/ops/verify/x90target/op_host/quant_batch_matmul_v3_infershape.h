/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file quant_batch_matmul_v3_infershape.cpp
 * \brief Inline shape inference for QuantBatchMatmulV4444 (no common/ deps)
 */
#include "register/op_impl_registry.h"

#include <limits>
#define QBM_A8W4
#define QBM_A8W4_INT32_CARRIER
namespace ops
{
    constexpr size_t QBM_MAX_SHAPE_SIZE = 6;
    constexpr size_t QBM_MIN_SHAPE_SIZE = 2;

    static ge::graphStatus InferShapeForQuantBatchMatmulV4444(gert::InferShapeContext *context)
    {
        auto shape_x1 = context->GetInputShape(0);
        auto shape_x2 = context->GetInputShape(1);
        if (shape_x1 == nullptr || shape_x2 == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        auto dim_a = shape_x1->GetDimNum();
        auto dim_b = shape_x2->GetDimNum();
        if (dim_a < QBM_MIN_SHAPE_SIZE || dim_a > QBM_MAX_SHAPE_SIZE ||
            dim_b < QBM_MIN_SHAPE_SIZE || dim_b > QBM_MAX_SHAPE_SIZE)
        {
            return ge::GRAPH_FAILED;
        }

        // x1: [..., M, K]
        int64_t M = shape_x1->GetDim(dim_a - 2);

        // A8W4 uses the compact [B*K,N/2] carrier. A8W8 accepts ND or its
        // blocked ZN descriptor.
        int64_t N = 0;
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_INT32_CARRIER)
        constexpr int64_t A8W4_CARRIER_DIVISOR = 8;
#else
        constexpr int64_t A8W4_CARRIER_DIVISOR = 2;
#endif
        auto shape_scale = context->GetInputShape(2);
        if (shape_scale == nullptr || shape_scale->GetDimNum() == 0U)
        {
            return ge::GRAPH_FAILED;
        }
        bool scalarScale = shape_scale->GetDimNum() == 1U &&
            shape_scale->GetDim(0) == 1;
        if (scalarScale)
        {
            int64_t last = shape_x2->GetDim(dim_b - 1U);
            if (dim_b >= 4U && last == 32 &&
                shape_x2->GetDim(dim_b - 2U) == 16)
            {
                N = shape_x2->GetDim(dim_b - 3U) * 16;
            }
            else
            {
                // Compact carrier. INT8 exposes [B*K,N/2]; INT32 groups the
                // identical byte stream as [B*K,N/8].
                if (dim_b != 2U || last <= 0 ||
                    last > std::numeric_limits<int64_t>::max() /
                        A8W4_CARRIER_DIVISOR)
                {
                    return ge::GRAPH_FAILED;
                }
                N = last * A8W4_CARRIER_DIVISOR;
            }
        }
        else
        {
            N = shape_scale->GetDim(shape_scale->GetDimNum() - 1U);
        }
#else
        if (dim_b >= 4U && shape_x2->GetDim(dim_b - 1U) == 16)
        {
            N = shape_x2->GetDim(dim_b - 4U) * 16;
        }
        else
        {
            N = shape_x2->GetDim(dim_b - 1U);
        }
#endif
        if (M <= 0 || N <= 0)
        {
            return ge::GRAPH_FAILED;
        }

        // Output shape: batch dims from x1 + [M, N]
        auto output_shape = context->GetOutputShape(0);
        if (output_shape == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        output_shape->SetDimNum(dim_a);
        for (size_t i = 0; i < dim_a - 2; ++i)
        {
            output_shape->SetDim(i, shape_x1->GetDim(i));
        }
        output_shape->SetDim(dim_a - 2, M);
        output_shape->SetDim(dim_a - 1, N);
        return ge::GRAPH_SUCCESS;
    }
    static ge::graphStatus InferDataType4QuantMatmul(gert::InferDataTypeContext *context)
    {
        (void)context;
        // The operator definition fixes the output type to fp16.
        return ge::GRAPH_SUCCESS;
    }
} // namespace
