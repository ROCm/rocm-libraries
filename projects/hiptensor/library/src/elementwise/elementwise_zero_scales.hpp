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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

#ifndef HIPTENSOR_ELEMENTWISE_ZERO_SCALES_HPP
#define HIPTENSOR_ELEMENTWISE_ZERO_SCALES_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include <hiptensor/hiptensor_types.h>

#include "backends/common/launch_config.hpp"
#include "data_types.hpp"

namespace hiptensor
{
    // Largest rank of the output the zero-scale elementwise kernel addresses.
    constexpr std::size_t kElementwiseZeroScalesMaxRank = 8;

    // Whether `scale`, a scalar of the type `typeScalar`, is zero. nullptr, and a scalar type the
    // elementwise operations don't take, read as nonzero.
    inline bool isZeroElementwiseScale(void const* scale, hiptensorDataType_t typeScalar)
    {
        switch(typeScalar)
        {
        case HIPTENSOR_R_16F:
        case HIPTENSOR_R_16BF:
        case HIPTENSOR_R_32F:
        case HIPTENSOR_R_64F:
            return scale != nullptr
                   && readVal<double>(scale, convertToComputeType(typeScalar)) == 0.0;
        default:
            return false;
        }
    }

    // One input of an elementwise operation: its tensor and modes, its data, its unary operator
    // and its scaling factor.
    struct ElementwiseZeroScalesInput
    {
        hiptensorTensorDescriptor const* desc;
        int32_t const*                   modes;
        void const*                      data;
        hiptensorOperator_t              op;
        double                           scale;
    };

    // Runs, on cfg.stream, an elementwise operation in which some input's scaling factor is zero:
    // at every element of D,
    //   one input (permutation):  D = alpha * opA(A)
    //   two inputs (binary):      D = opAC(alpha * opA(A), gamma * opC(C)),  binaryOps = {opAC}
    //   three inputs (trinary):   D = opABC(opAB(alpha * opA(A), beta * opB(B)), gamma * opC(C)),
    //                             binaryOps = {opAB, opABC}
    // An input whose scaling factor is zero is not read and its operator is not applied: its term
    // is zero, so NaN or Inf in it, or produced by its operator, does not reach D, and its data
    // may be nullptr. The other terms are computed as the Composable Kernel elementwise kernels
    // compute them (the same unary, scaling and binary operators, rounded to D's data type after
    // each), which take every tensor of one data type. Each input is indexed along D's modes and
    // broadcast along those it lacks. Returns HIPTENSOR_STATUS_NOT_SUPPORTED for an output of more
    // than kElementwiseZeroScalesMaxRank modes or a data type other than f16, bf16, f32 and f64.
    // Logs errors and, with HIPTENSOR_LOG_LEVEL_PERF_TRACE, a performance trace as apiFuncName.
    hiptensorStatus_t elementwiseZeroScales(char const* apiFuncName,
                                            std::vector<ElementwiseZeroScalesInput> const& inputs,
                                            std::vector<hiptensorOperator_t> const& binaryOps,
                                            hiptensorTensorDescriptor const&        descD,
                                            int32_t const*                          modeD,
                                            void*                                   D,
                                            backend::LaunchConfig const&            cfg);
} // namespace hiptensor

#endif // HIPTENSOR_ELEMENTWISE_ZERO_SCALES_HPP
