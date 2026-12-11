/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <hiptensor/hiptensor_types.h>

namespace hiptensor
{
    // The data types the reduction kernels serve: A, C and D have one data type T, and the
    // compute type is T, or f32 when T is a 16-bit type.
    inline bool isSupportedReductionTypeCombination(hiptensorDataType_t          typeA,
                                                    hiptensorDataType_t          typeC,
                                                    hiptensorDataType_t          typeD,
                                                    hiptensorComputeDescriptor_t typeCompute)
    {
        if(typeC != typeA || typeD != typeA)
        {
            return false;
        }

        switch(typeA)
        {
        case HIPTENSOR_R_16F:
            return typeCompute == HIPTENSOR_COMPUTE_DESC_16F
                   || typeCompute == HIPTENSOR_COMPUTE_DESC_32F;
        case HIPTENSOR_R_16BF:
            return typeCompute == HIPTENSOR_COMPUTE_DESC_16BF
                   || typeCompute == HIPTENSOR_COMPUTE_DESC_32F;
        case HIPTENSOR_R_32F:
            return typeCompute == HIPTENSOR_COMPUTE_DESC_32F;
        case HIPTENSOR_R_64F:
            return typeCompute == HIPTENSOR_COMPUTE_DESC_64F;
        default:
            return false;
        }
    }

    // The compute type of the reduction kernel instances: they accumulate a 16-bit compute type
    // in f32.
    inline hiptensorComputeDescriptor_t
        reductionKernelComputeType(hiptensorComputeDescriptor_t typeCompute)
    {
        return (typeCompute == HIPTENSOR_COMPUTE_DESC_16F
                || typeCompute == HIPTENSOR_COMPUTE_DESC_16BF)
                   ? HIPTENSOR_COMPUTE_DESC_32F
                   : typeCompute;
    }
} // namespace hiptensor
