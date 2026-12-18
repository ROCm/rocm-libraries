// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_test_sdk::utilities
{

/// Returns true if `mode` is supported by the CPU and GPU convolution reference paths.
constexpr bool isSupportedConvMode(hipdnn_flatbuffers_sdk::data_objects::ConvMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
    return mode == ConvMode::CROSS_CORRELATION || mode == ConvMode::CONVOLUTION;
}

namespace conv_validation_detail
{

inline bool tensorElementCountFitsInInt64(const std::vector<int64_t>& dims)
{
    int64_t product = 1;
    for(const int64_t dim : dims)
    {
        if(dim <= 0)
        {
            return false;
        }
        if(dim > std::numeric_limits<int64_t>::max() / product)
        {
            return false;
        }
        product *= dim;
    }
    return true;
}

inline bool checkConvolutionParamsImpl(const std::vector<int64_t>& xDims,
                                       const std::vector<int64_t>& wDims,
                                       const std::vector<int64_t>& yDims,
                                       const std::vector<int64_t>& strides,
                                       const std::vector<int64_t>& dilations,
                                       const std::vector<int64_t>& prePadding,
                                       const std::vector<int64_t>& postPadding,
                                       std::string* errorOut)
{
    const auto fail = [&](const std::string& message) {
        if(errorOut != nullptr)
        {
            *errorOut = message;
        }
        return false;
    };

    const auto nDims = xDims.size();
    if(nDims < 3)
    {
        return fail("Input tensor must have at least 3 dimensions (N, C, spatial...)");
    }

    const auto nSpatialDims = nDims - 2;

    if(wDims.size() != nDims)
    {
        return fail("Weight tensor must have the same number of dimensions as input");
    }

    if(yDims.size() != nDims)
    {
        return fail("Output tensor must have the same number of dimensions as input");
    }

    for(size_t i = 0; i < nDims; ++i)
    {
        if(xDims[i] <= 0)
        {
            return fail("Input tensor dimensions must be positive");
        }
        if(wDims[i] <= 0)
        {
            return fail("Weight tensor dimensions must be positive");
        }
        if(yDims[i] <= 0)
        {
            return fail("Output tensor dimensions must be positive");
        }
    }

    if(!tensorElementCountFitsInInt64(xDims))
    {
        return fail("Input tensor element count overflows int64_t");
    }

    if(!tensorElementCountFitsInInt64(wDims))
    {
        return fail("Weight tensor element count overflows int64_t");
    }

    if(!tensorElementCountFitsInInt64(yDims))
    {
        return fail("Output tensor element count overflows int64_t");
    }

    if(yDims[0] != xDims[0])
    {
        return fail("Output tensor batch size " + std::to_string(yDims[0])
                    + " does not match input batch size " + std::to_string(xDims[0]));
    }

    if(yDims[1] != wDims[0])
    {
        return fail("Output tensor channel count " + std::to_string(yDims[1])
                    + " does not match weight output-channel count " + std::to_string(wDims[0]));
    }

    if(xDims[1] % wDims[1] != 0)
    {
        return fail("Input tensor channel count " + std::to_string(xDims[1])
                    + " must be divisible by weight input-channel count "
                    + std::to_string(wDims[1]));
    }

    const int64_t nGroups = xDims[1] / wDims[1];
    if(wDims[0] % nGroups != 0)
    {
        return fail("Weight output-channel count " + std::to_string(wDims[0])
                    + " must be divisible by group count " + std::to_string(nGroups));
    }

    if(strides.size() != nSpatialDims)
    {
        return fail("Strides must have exactly " + std::to_string(nSpatialDims)
                    + " elements for this convolution");
    }

    if(dilations.size() != nSpatialDims)
    {
        return fail("Dilations must have exactly " + std::to_string(nSpatialDims)
                    + " elements for this convolution");
    }

    if(prePadding.size() != nSpatialDims)
    {
        return fail("PrePadding must have exactly " + std::to_string(nSpatialDims)
                    + " elements for this convolution");
    }

    if(postPadding.size() != nSpatialDims)
    {
        return fail("PostPadding must have exactly " + std::to_string(nSpatialDims)
                    + " elements for this convolution");
    }

    for(size_t i = 0; i < nSpatialDims; ++i)
    {
        if(strides[i] <= 0)
        {
            return fail("Stride values must be positive");
        }

        if(dilations[i] <= 0)
        {
            return fail("Dilation values must be positive");
        }

        if(prePadding[i] < 0)
        {
            return fail("PrePadding values must be non-negative");
        }

        if(postPadding[i] < 0)
        {
            return fail("PostPadding values must be non-negative");
        }

        if(wDims[i + 2] > 1
           && dilations[i] > (std::numeric_limits<int64_t>::max() - 1) / (wDims[i + 2] - 1))
        {
            return fail("Dilated kernel size overflows int64_t at spatial dimension "
                        + std::to_string(i));
        }
        const int64_t kernelSize = (dilations[i] * (wDims[i + 2] - 1)) + 1;

        if(prePadding[i] > std::numeric_limits<int64_t>::max() - xDims[i + 2])
        {
            return fail("Padded input size overflows int64_t at spatial dimension "
                        + std::to_string(i));
        }
        const int64_t xPlusPre = xDims[i + 2] + prePadding[i];

        if(postPadding[i] > std::numeric_limits<int64_t>::max() - xPlusPre)
        {
            return fail("Padded input size overflows int64_t at spatial dimension "
                        + std::to_string(i));
        }
        const int64_t paddedInput = xPlusPre + postPadding[i];

        if(paddedInput < kernelSize)
        {
            return fail("Padded input size " + std::to_string(paddedInput)
                        + " is smaller than dilated kernel size " + std::to_string(kernelSize)
                        + " at spatial dimension " + std::to_string(i));
        }

        const int64_t expectedOutputDim = ((paddedInput - kernelSize) / strides[i]) + 1;

        if(expectedOutputDim != yDims[i + 2])
        {
            return fail("Output dimension " + std::to_string(yDims[i + 2])
                        + " at spatial dimension " + std::to_string(i)
                        + " does not match expected dimension "
                        + std::to_string(expectedOutputDim));
        }
    }

    return true;
}

} // namespace conv_validation_detail

/// Non-throwing convolution parameter check (dims, channel/group divisibility, strides,
/// dilations, paddings, and output spatial formula).
inline bool checkConvolutionParams(const std::vector<int64_t>& xDims,
                                   const std::vector<int64_t>& wDims,
                                   const std::vector<int64_t>& yDims,
                                   const std::vector<int64_t>& strides,
                                   const std::vector<int64_t>& dilations,
                                   const std::vector<int64_t>& prePadding,
                                   const std::vector<int64_t>& postPadding)
{
    return conv_validation_detail::checkConvolutionParamsImpl(
        xDims, wDims, yDims, strides, dilations, prePadding, postPadding, nullptr);
}

/// TensorBase non-throwing overload — delegates to the dims-based overload.
template <typename T1, typename T2, typename T3>
bool checkConvolutionParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                            const hipdnn_data_sdk::utilities::TensorBase<T2>& w,
                            const hipdnn_data_sdk::utilities::TensorBase<T3>& y,
                            const std::vector<int64_t>& strides,
                            const std::vector<int64_t>& dilations,
                            const std::vector<int64_t>& prePadding,
                            const std::vector<int64_t>& postPadding)
{
    return checkConvolutionParams(
        x.dims(), w.dims(), y.dims(), strides, dilations, prePadding, postPadding);
}

/// FlatBuffers node-level validation helper shared by CPU and GPU convolution plan builders.
/// Checks convMode, non-null tensor dims/strides with matching rank, non-null conv vectors,
/// and checkConvolutionParams.
template <typename ConvAttributes>
bool checkConvolutionNodeParams(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* xTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* wTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* yTensor,
    const ConvAttributes& nodeAttributes)
{
    if(!isSupportedConvMode(nodeAttributes.conv_mode()))
    {
        return false;
    }

    for(const auto* tensor : {xTensor, wTensor, yTensor})
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != tensor->strides()->size())
        {
            return false;
        }
    }

    if(nodeAttributes.stride() == nullptr || nodeAttributes.dilation() == nullptr
       || nodeAttributes.pre_padding() == nullptr || nodeAttributes.post_padding() == nullptr)
    {
        return false;
    }

    return checkConvolutionParams(
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(wTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.stride()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.dilation()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.pre_padding()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.post_padding()));
}

/// Validates convolution parameters against tensor dimensions, throwing std::invalid_argument
/// on any violation.
inline void validateConvolutionParams(const std::vector<int64_t>& xDims,
                                      const std::vector<int64_t>& wDims,
                                      const std::vector<int64_t>& yDims,
                                      const std::vector<int64_t>& strides,
                                      const std::vector<int64_t>& dilations,
                                      const std::vector<int64_t>& prePadding,
                                      const std::vector<int64_t>& postPadding)
{
    std::string errorMsg;
    if(!conv_validation_detail::checkConvolutionParamsImpl(
           xDims, wDims, yDims, strides, dilations, prePadding, postPadding, &errorMsg))
    {
        throw std::invalid_argument(errorMsg);
    }
}

/// TensorBase convenience overload — delegates to the dims-based overload.
template <typename T1, typename T2, typename T3>
void validateConvolutionParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                               const hipdnn_data_sdk::utilities::TensorBase<T2>& w,
                               const hipdnn_data_sdk::utilities::TensorBase<T3>& y,
                               const std::vector<int64_t>& strides,
                               const std::vector<int64_t>& dilations,
                               const std::vector<int64_t>& prePadding,
                               const std::vector<int64_t>& postPadding)
{
    validateConvolutionParams(
        x.dims(), w.dims(), y.dims(), strides, dilations, prePadding, postPadding);
}

} // namespace hipdnn_test_sdk::utilities
