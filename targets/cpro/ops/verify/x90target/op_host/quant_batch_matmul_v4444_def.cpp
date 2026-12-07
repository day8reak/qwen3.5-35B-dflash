/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file quant_batch_matmul_v3_def.cpp
 * \brief Op definition for QuantBatchMatmulV4444
 *
 * A8W8 default or packed-I4ZN A8W4 with online correction.
 * Both variants use the same four-input ABI. Specialized for Ascend310B.
 */

#include "register/op_def_registry.h"
#include "quant_batch_matmul_v3_infershape.h"
#include "quant_batch_matmul_v3_tiling.cpp.h"
#define QBM_A8W4_INT32_CARRIER
#define QBM_A8W4
// #define QBM_A8W4_FP32_SCALE_ONLY
// #define QBM_A8W4_FP32_BITS_SCALE
#define QBM_A8W4_DIRECT_FP16_K256_SCALE

namespace ops
{
    class QuantBatchMatmulV4444 : public OpDef
    {
    public:
        explicit QuantBatchMatmulV4444(const char *name) : OpDef(name)
        {
            // A8W8 stores one INT8 weight per byte. A8W4 exposes the same
            // compact I4ZN bytes through INT8 or INT32 carrier elements.
            this->Input("x1").ParamType(REQUIRED)
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                .DataType({ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                .DataType({ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                // Two scale ABIs (FLOAT and bit-exact INT32 carrier), for
                // both formats.
                .DataType({ge::DT_INT8, ge::DT_INT8,
                           ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#else
                // OpDef dtype/format arrays are positional complete
                // signatures, not independent sets. Register FP16/FP32/INT64
                // scale for both ND and OMC-normalized NCHW model inputs.
                .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8,
                           ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#endif
#else
                .DataType({ge::DT_INT8})
                .Format({ge::FORMAT_ND})
#endif
                .IgnoreContiguous();
#if defined(QBM_A8W4_INT32_CARRIER)
            this->Input("x2").ParamType(REQUIRED)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                .DataType({ge::DT_INT32, ge::DT_INT32,
                           ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#else
                .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                           ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#endif
                .IgnoreContiguous();
#elif defined(QBM_A8W4)
            this->Input("x2").ParamType(REQUIRED)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                .DataType({ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                .DataType({ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW})
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                .DataType({ge::DT_INT8, ge::DT_INT8,
                           ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#else
                .DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8,
                           ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
#endif
                .IgnoreContiguous();
#else
            this->Input("x2").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND}).IgnoreContiguous();
#endif
#if defined(QBM_A8W4)
            // A8W4 accepts numerical FP16/FP32 scales or the operator's
            // native packed carrier: INT64 whose low 32 bits are the
            // IEEE-754 FP32 scale and whose upper 32 bits are unused.
            this->Input("scale").ParamType(REQUIRED)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                // Native [K/256,N] FP16 scale: no adapter expansion and no
                // packed uint64 scale workspace.
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW});
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                // Cast-proof ABI: the carrier is INT32, while every element
                // contains the bit-exact IEEE-754 FP32 scale. This prevents
                // GE from inserting its FLOAT32 -> FLOAT16 adaptation.
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW});
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                // Put the cast-proof carrier first: GE uses the leading
                // signature while canonicalizing custom-op inputs.
                .DataType({ge::DT_INT32, ge::DT_FLOAT,
                           ge::DT_INT32, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW});
#else
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT64,
                           ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW});
#endif
#else
            this->Input("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
#endif

            this->Input("pertoken_scale").ParamType(REQUIRED)
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW});
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_NCHW});
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16,
                           ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW});
#else
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                           ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                     ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW});
#endif
#else
                .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
#endif
            this->Output("y").ParamType(REQUIRED)
#if defined(QBM_A8W4)
#if defined(QBM_A8W4_DIRECT_FP16_K256_SCALE)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
#elif defined(QBM_A8W4_FP32_BITS_SCALE)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
#elif defined(QBM_A8W4_FP32_SCALE_ONLY)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16,
                           ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_ND, ge::FORMAT_ND});
#else
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                           ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
#endif
#else
                .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
#endif

            this->SetInferDataType(ops::InferDataType4QuantMatmul);
            this->SetInferShape(ops::InferShapeForQuantBatchMatmulV4444);
            this->AICore().SetTiling(optiling::TilingQBM);
            this->AICore().AddConfig("kirinx90");
        }
    };

    OP_ADD(QuantBatchMatmulV4444);
} // namespace ops
