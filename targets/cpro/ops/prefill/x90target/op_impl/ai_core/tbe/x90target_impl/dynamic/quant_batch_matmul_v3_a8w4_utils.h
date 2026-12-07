/*!
 * \file quant_batch_matmul_v3_a8w4_utils.h
 * \brief Minimal device utilities for the QBM A8W4 kernel.
 */
#pragma once

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace QBM_A8W4_CORE
{
    template <typename T>
    __aicore__ inline T AlignUp(T value, T alignment)
    {
        return (value + alignment - 1) / alignment * alignment;
    }
} // namespace QBM_A8W4_CORE
