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

#ifndef HIPTENSOR_REDUCTION_EPILOGUE_HPP
#define HIPTENSOR_REDUCTION_EPILOGUE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hiptensor/hiptensor_types.h>

#include "data_types.hpp"

namespace hiptensor
{
    // Largest rank of the output the reduction epilogue addresses.
    constexpr std::size_t kReductionEpilogueMaxRank = 8;

    // The strides of `desc`, whose modes are `modes`, along the modes `outModes` of an output
    // with extents `outLengths`: the strides the reduction epilogue and its CPU reference take
    // for A and C. False when `desc` lacks one of the modes or has another extent along it.
    inline bool stridesAlongModes(hiptensorTensorDescriptor const& desc,
                                  int32_t const*                   modes,
                                  std::vector<int32_t> const&      outModes,
                                  std::vector<std::size_t> const&  outLengths,
                                  std::vector<std::size_t>&        strides)
    {
        auto const rank = desc.mLengths.size();
        strides.clear();
        for(std::size_t i = 0; i < outModes.size(); i++)
        {
            auto const pos = static_cast<std::size_t>(
                std::distance(modes, std::find(modes, modes + rank, outModes[i])));
            if(pos == rank || i >= outLengths.size() || desc.mLengths[pos] != outLengths[i])
            {
                return false;
            }
            strides.push_back(desc.mStrides[pos]);
        }
        return true;
    }

    // The part of a reduction that does not reduce, on the caller's stream:
    //   D = alpha * opA(A) + beta * opC(C)
    // at every index of D. `lengths` are D's extents; `stridesD`, `stridesA` and `stridesC` are
    // the strides of the three tensors along those modes. The terms are computed in double for
    // f64 data and in float otherwise. A is not read and opA not applied when alpha is 0 (A may
    // then be nullptr and `stridesA` empty), and C is not read and opC not applied when beta is 0
    // (C may then be nullptr). Computes the reductions whose output keeps every mode of A, which
    // have nothing to reduce, and the reductions with alpha 0, D = beta * opC(C). Returns
    // HIPTENSOR_STATUS_NOT_SUPPORTED for an output of more than kReductionEpilogueMaxRank modes
    // or a data type other than f16, bf16, f32 and f64.
    hiptensorStatus_t reductionEpilogue(hiptensorDataType_t             type,
                                        std::vector<std::size_t> const& lengths,
                                        std::vector<std::size_t> const& stridesD,
                                        void*                           D,
                                        std::vector<std::size_t> const& stridesA,
                                        void const*                     A,
                                        hiptensorOperator_t             opA,
                                        double                          alpha,
                                        std::vector<std::size_t> const& stridesC,
                                        void const*                     C,
                                        hiptensorOperator_t             opC,
                                        double                          beta,
                                        hipStream_t                     stream);
} // namespace hiptensor

#endif // HIPTENSOR_REDUCTION_EPILOGUE_HPP
