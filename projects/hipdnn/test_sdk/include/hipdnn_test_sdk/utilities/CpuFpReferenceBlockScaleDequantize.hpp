// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/BlockScaleValidation.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>
#include <vector>

namespace hipdnn_test_sdk::utilities
{

class CpuFpReferenceBlockScaleDequantize
{
public:
    /// Block scale dequantize: Y[i] = X[i] * scale[block_of(i)]
    ///
    /// blockSize entries map to the trailing dimensions of the tensor.
    /// For a tensor with N dims and blockSize with K entries, blockSize[i]
    /// applies to dimension (N - K + i). scale_index[d] = x_index[d] / blockSize[i]
    /// for blocked trailing dims, and scale_index[d] = x_index[d] for leading dims.
    ///
    /// @param x                Input tensor (blocked low-precision data)
    /// @param scale            Per-block scale tensor
    /// @param y                Output tensor (dequantized, same shape as x)
    /// @param blockSize        Block size for each blocked dimension (from attributes)
    /// @param isNegativeScale  If true, scale represents negative exponent: Y = X * 2^(-scale)
    template <class XDataType, class ScaleDataType, class YDataType, class ComputeDataType = float>
    static void dequantize(const hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                           const hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                           hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                           const std::vector<int32_t>& blockSize,
                           bool isNegativeScale = false)
    {
        static_assert(std::is_same_v<ComputeDataType, float>
                          || std::is_same_v<ComputeDataType, double>,
                      "BlockScaleDequantize only supports float or double compute type.");

        validateBlockScaleDequantizeParams(x, scale, y, blockSize);

        const auto& xDims = x.dims();
        const auto& scaleDims = scale.dims();

        // blockSize entries map to the trailing dimensions of the tensor.
        // validateBlockScaleDequantizeParams ensures blockSize.size() <= xDims.size() and
        // scaleDims[d] >= ceil(xDims[d] / effectiveBlockSize[d]) (padded scales allowed).
        std::vector<int64_t> effectiveBlockSize(xDims.size(), 1);
        const size_t leadingDims = xDims.size() - blockSize.size();
        for(size_t i = 0; i < blockSize.size(); ++i)
        {
            effectiveBlockSize[leadingDims + i] = static_cast<int64_t>(blockSize[i]);
        }

        const auto dequantizeFunc = [&](const std::vector<int64_t>& xIndices) {
            // Compute scale indices by dividing by block size for blocked dims.
            // Size to scale rank — getIndex() throws if indices.size() > strides().size().
            std::vector<int64_t> scaleIndices(scaleDims.size());
            for(size_t d = 0; d < scaleDims.size(); ++d)
            {
                scaleIndices[d] = xIndices[d] / effectiveBlockSize[d];
            }

            const auto xVal = static_cast<ComputeDataType>(x.getHostValue(xIndices));
            const auto scaleVal = static_cast<ComputeDataType>(scale.getHostValue(scaleIndices));

            ComputeDataType yVal;
            if(isNegativeScale)
            {
                // Negative scale: Y = X * 2^(-scale_value)
                yVal = xVal * std::pow(static_cast<ComputeDataType>(2.0), -scaleVal);
            }
            else
            {
                // Normal scale: Y = X * scale
                yVal = xVal * scaleVal;
            }

            y.setHostValue(static_cast<YDataType>(yVal), xIndices);
        };

        const auto parallelFunc
            = hipdnn_test_sdk::detail::makeParallelTensorFunctor(dequantizeFunc, xDims);
        parallelFunc(std::thread::hardware_concurrency());

        y.memory().markHostModified();
    }
};

} // namespace hipdnn_test_sdk::utilities
