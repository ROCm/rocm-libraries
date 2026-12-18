// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_common_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_test_sdk::utilities
{

/// Returns true if `mode` is supported by the CPU and GPU resample reference paths.
constexpr bool isSupportedResampleMode(hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::ResampleMode;
    return mode == ResampleMode::MAXPOOL || mode == ResampleMode::AVGPOOL_EXCLUDE_PADDING
           || mode == ResampleMode::AVGPOOL_INCLUDE_PADDING;
}

/// Returns true if `paddingMode` is supported by the CPU and GPU resample reference paths.
constexpr bool
    isSupportedResamplePaddingMode(hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PaddingMode;
    return paddingMode == PaddingMode::ZERO_PAD || paddingMode == PaddingMode::NEG_INF_PAD;
}

namespace resample_validation_detail
{

enum class ValidationErrorKind
{
    RUNTIME_ERROR,
    INVALID_ARGUMENT
};

inline bool spatialElementCountFitsInInt32(const std::vector<int64_t>& dims)
{
    int64_t product = 1;
    for(size_t i = 2; i < dims.size(); ++i)
    {
        if(dims[i] <= 0 || dims[i] > std::numeric_limits<int32_t>::max() / product)
        {
            return false;
        }
        product *= dims[i];
    }
    return true;
}

inline bool
    checkResampleCommonParamsImpl(const std::vector<int64_t>& inputDims,
                                  const std::vector<int64_t>& inputStrides,
                                  const std::vector<int64_t>& outputDims,
                                  const std::vector<int64_t>& outputStrides,
                                  const std::vector<int64_t>& prePadding,
                                  const std::vector<int64_t>& postPadding,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& window,
                                  hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                                  hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                                  std::string* errorOut,
                                  ValidationErrorKind* errorKindOut)
{
    const auto fail = [&](ValidationErrorKind kind, const std::string& message) {
        if(errorOut != nullptr)
        {
            *errorOut = message;
        }
        if(errorKindOut != nullptr)
        {
            *errorKindOut = kind;
        }
        return false;
    };

    if(!isSupportedResampleMode(resampleMode))
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "Resample received an unsupported resample mode.");
    }

    if(!isSupportedResamplePaddingMode(paddingMode))
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "Resample received an unsupported padding mode.");
    }

    const auto nDims = inputDims.size();
    if(nDims < 3 || nDims > 5 || nDims != outputDims.size())
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "Resample supports matching 3D, 4D, or 5D IO tensors.");
    }

    if(inputStrides.size() != nDims || outputStrides.size() != outputDims.size())
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "Resample requires IO tensor strides rank to match dims rank.");
    }

    for(size_t i = 0; i < nDims; ++i)
    {
        if(inputDims[i] <= 0 || outputDims[i] <= 0)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample IO tensor dimensions must be positive.");
        }
    }

    if(inputDims[0] != outputDims[0] || inputDims[1] != outputDims[1])
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "Resample requires matching N and C dimensions for IO tensors.");
    }

    const auto spatialDims = nDims - 2;
    if(prePadding.size() != spatialDims || postPadding.size() != spatialDims
       || stride.size() != spatialDims || window.size() != spatialDims)
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "Resample spatial parameters must have rank equal to the tensor spatial rank.");
    }

    for(size_t i = 0; i < spatialDims; ++i)
    {
        if(prePadding[i] < 0)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample spatial parameter prePadding must have non-negative values.");
        }
        if(postPadding[i] < 0)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample spatial parameter postPadding must have non-negative values.");
        }
        if(stride[i] <= 0)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample spatial parameter stride must have positive values.");
        }
        if(window[i] <= 0)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample spatial parameter window must have positive values.");
        }
    }

    return true;
}

inline bool
    checkResampleFwdParamsImpl(const std::vector<int64_t>& xDims,
                               const std::vector<int64_t>& xStrides,
                               const std::vector<int64_t>& yDims,
                               const std::vector<int64_t>& yStrides,
                               const std::vector<int64_t>& prePadding,
                               const std::vector<int64_t>& postPadding,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& window,
                               hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                               hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                               const std::vector<int64_t>* indexDims,
                               const std::vector<int64_t>* indexStrides,
                               std::optional<bool> generateIndex,
                               std::string* errorOut,
                               ValidationErrorKind* errorKindOut)
{
    const auto fail = [&](ValidationErrorKind kind, const std::string& message) {
        if(errorOut != nullptr)
        {
            *errorOut = message;
        }
        if(errorKindOut != nullptr)
        {
            *errorKindOut = kind;
        }
        return false;
    };

    if(!checkResampleCommonParamsImpl(xDims,
                                      xStrides,
                                      yDims,
                                      yStrides,
                                      prePadding,
                                      postPadding,
                                      stride,
                                      window,
                                      resampleMode,
                                      paddingMode,
                                      errorOut,
                                      errorKindOut))
    {
        return false;
    }

    const auto spatialDims = xDims.size() - 2;
    for(size_t i = 0; i < spatialDims; ++i)
    {
        if(prePadding[i] >= window[i] || postPadding[i] >= window[i])
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample forward requires padding size to be less than the window size "
                        "for each spatial dimension.");
        }

        if(prePadding[i] > std::numeric_limits<int64_t>::max() - xDims[i + 2])
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample forward padded input size overflows int64_t at spatial dim "
                            + std::to_string(i));
        }
        const int64_t xPlusPre = xDims[i + 2] + prePadding[i];
        if(postPadding[i] > std::numeric_limits<int64_t>::max() - xPlusPre)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample forward padded input size overflows int64_t at spatial dim "
                            + std::to_string(i));
        }
        const int64_t paddedXSize = xPlusPre + postPadding[i];

        if(window[i] > paddedXSize)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample forward window size: " + std::to_string(window[i])
                            + " exceeds padded input size: " + std::to_string(paddedXSize)
                            + " at spatial dim: " + std::to_string(i));
        }

        const int64_t expectedYDim = ((paddedXSize - window[i]) / stride[i]) + 1;
        if(expectedYDim <= 0 || yDims[i + 2] != expectedYDim)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample forward output shape mismatch for spatial dimension "
                            + std::to_string(i) + ". Expected: " + std::to_string(expectedYDim)
                            + ", Actual: " + std::to_string(yDims[i + 2]));
        }
    }

    const bool hasIndex = (indexDims != nullptr);
    if(hasIndex)
    {
        if(resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample forward supports index tensor output only for MAXPOOL resample "
                        "mode.");
        }

        if(indexStrides == nullptr || indexDims->size() != indexStrides->size())
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample forward requires index tensor strides rank to match dims rank.");
        }

        if(*indexDims != yDims)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample forward requires the index tensor dims to match the output "
                        "tensor.");
        }

        if(!spatialElementCountFitsInInt32(xDims))
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample max pooling with index tensor requires input spatial element "
                        "count to fit within int32_t.");
        }
    }

    if(generateIndex.has_value())
    {
        if((!*generateIndex && hasIndex) || (*generateIndex && !hasIndex))
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample forward generate_index flag is inconsistent with index tensor "
                        "presence.");
        }
    }

    return true;
}

inline bool
    checkResampleBwdParamsImpl(const std::vector<int64_t>& dyDims,
                               const std::vector<int64_t>& dyStrides,
                               const std::vector<int64_t>& dxDims,
                               const std::vector<int64_t>& dxStrides,
                               const std::vector<int64_t>& prePadding,
                               const std::vector<int64_t>& postPadding,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& window,
                               hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                               hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                               const std::vector<int64_t>* indexDims,
                               const std::vector<int64_t>* indexStrides,
                               std::string* errorOut,
                               ValidationErrorKind* errorKindOut)
{
    const auto fail = [&](ValidationErrorKind kind, const std::string& message) {
        if(errorOut != nullptr)
        {
            *errorOut = message;
        }
        if(errorKindOut != nullptr)
        {
            *errorKindOut = kind;
        }
        return false;
    };

    if(!checkResampleCommonParamsImpl(dyDims,
                                      dyStrides,
                                      dxDims,
                                      dxStrides,
                                      prePadding,
                                      postPadding,
                                      stride,
                                      window,
                                      resampleMode,
                                      paddingMode,
                                      errorOut,
                                      errorKindOut))
    {
        return false;
    }

    const auto spatialDims = dyDims.size() - 2;
    for(size_t i = 0; i < spatialDims; ++i)
    {
        if(prePadding[i] >= window[i] || postPadding[i] >= window[i])
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample backward requires padding size to be less than the window size "
                        "for each spatial dimension.");
        }

        if(prePadding[i] > std::numeric_limits<int64_t>::max() - dxDims[i + 2])
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample backward padded dx size overflows int64_t at spatial dim "
                            + std::to_string(i));
        }
        const int64_t dxPlusPre = dxDims[i + 2] + prePadding[i];
        if(postPadding[i] > std::numeric_limits<int64_t>::max() - dxPlusPre)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample backward padded dx size overflows int64_t at spatial dim "
                            + std::to_string(i));
        }
        const int64_t paddedDxSize = dxPlusPre + postPadding[i];

        if(window[i] > paddedDxSize)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample backward window size: " + std::to_string(window[i])
                            + " exceeds padded dx size: " + std::to_string(paddedDxSize)
                            + " at spatial dim: " + std::to_string(i));
        }

        const int64_t expectedDyDim = ((paddedDxSize - window[i]) / stride[i]) + 1;
        if(expectedDyDim <= 0 || dyDims[i + 2] != expectedDyDim)
        {
            return fail(ValidationErrorKind::RUNTIME_ERROR,
                        "Resample backward shape mismatch for spatial dimension "
                            + std::to_string(i)
                            + ". Expected Dy dim: " + std::to_string(expectedDyDim)
                            + ", Actual Dy dim: " + std::to_string(dyDims[i + 2]));
        }
    }

    const bool hasIndex = (indexDims != nullptr);
    if(resampleMode == hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
    {
        if(!hasIndex)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample backward max pooling requires an index tensor input.");
        }

        if(indexStrides == nullptr || indexDims->size() != indexStrides->size())
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample backward requires index tensor strides rank to match dims rank.");
        }

        if(*indexDims != dyDims)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample backward requires the index tensor dims to match the dy "
                        "tensor.");
        }

        if(!spatialElementCountFitsInInt32(dxDims))
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample max pooling with index tensor requires input spatial element "
                        "count to fit within int32_t.");
        }
    }
    else
    {
        if(hasIndex)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "Resample backward supports index tensor input only for MAXPOOL resample "
                        "mode.");
        }
    }

    return true;
}

[[noreturn]] inline void throwValidationError(ValidationErrorKind kind, const std::string& message)
{
    if(kind == ValidationErrorKind::INVALID_ARGUMENT)
    {
        throw std::invalid_argument(message);
    }
    throw std::runtime_error(message);
}

} // namespace resample_validation_detail

/// Non-throwing resample forward parameter check.
inline bool checkResampleFwdParams(const std::vector<int64_t>& xDims,
                                   const std::vector<int64_t>& xStrides,
                                   const std::vector<int64_t>& yDims,
                                   const std::vector<int64_t>& yStrides,
                                   const std::vector<int64_t>& prePadding,
                                   const std::vector<int64_t>& postPadding,
                                   const std::vector<int64_t>& stride,
                                   const std::vector<int64_t>& window,
                                   hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                                   hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                                   const std::vector<int64_t>* indexDims = nullptr,
                                   const std::vector<int64_t>* indexStrides = nullptr,
                                   std::optional<bool> generateIndex = std::nullopt)
{
    return resample_validation_detail::checkResampleFwdParamsImpl(xDims,
                                                                  xStrides,
                                                                  yDims,
                                                                  yStrides,
                                                                  prePadding,
                                                                  postPadding,
                                                                  stride,
                                                                  window,
                                                                  resampleMode,
                                                                  paddingMode,
                                                                  indexDims,
                                                                  indexStrides,
                                                                  generateIndex,
                                                                  nullptr,
                                                                  nullptr);
}

/// Non-throwing resample backward parameter check.
inline bool checkResampleBwdParams(const std::vector<int64_t>& dyDims,
                                   const std::vector<int64_t>& dyStrides,
                                   const std::vector<int64_t>& dxDims,
                                   const std::vector<int64_t>& dxStrides,
                                   const std::vector<int64_t>& prePadding,
                                   const std::vector<int64_t>& postPadding,
                                   const std::vector<int64_t>& stride,
                                   const std::vector<int64_t>& window,
                                   hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                                   hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                                   const std::vector<int64_t>* indexDims = nullptr,
                                   const std::vector<int64_t>* indexStrides = nullptr)
{
    return resample_validation_detail::checkResampleBwdParamsImpl(dyDims,
                                                                  dyStrides,
                                                                  dxDims,
                                                                  dxStrides,
                                                                  prePadding,
                                                                  postPadding,
                                                                  stride,
                                                                  window,
                                                                  resampleMode,
                                                                  paddingMode,
                                                                  indexDims,
                                                                  indexStrides,
                                                                  nullptr,
                                                                  nullptr);
}

/// FlatBuffers node-level validation helper shared by CPU and GPU resample forward plan builders.
inline bool checkResampleFwdNodeParams(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* xTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* yTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* indexTensor,
    const hipdnn_flatbuffers_sdk::data_objects::ResampleFwdAttributes& nodeAttributes)
{
    for(const auto* tensor : {xTensor, yTensor})
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != tensor->strides()->size())
        {
            return false;
        }
    }

    if(indexTensor != nullptr)
    {
        if(indexTensor->dims() == nullptr || indexTensor->strides() == nullptr
           || indexTensor->dims()->size() != indexTensor->strides()->size())
        {
            return false;
        }
    }

    if(nodeAttributes.pre_padding() == nullptr || nodeAttributes.post_padding() == nullptr
       || nodeAttributes.stride() == nullptr || nodeAttributes.window() == nullptr)
    {
        return false;
    }

    std::optional<std::vector<int64_t>> indexDims;
    std::optional<std::vector<int64_t>> indexStrides;
    if(indexTensor != nullptr)
    {
        indexDims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            indexTensor->dims());
        indexStrides = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            indexTensor->strides());
    }

    return checkResampleFwdParams(
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.pre_padding()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.post_padding()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.stride()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.window()),
        nodeAttributes.resample_mode(),
        nodeAttributes.padding_mode(),
        indexDims.has_value() ? &indexDims.value() : nullptr,
        indexStrides.has_value() ? &indexStrides.value() : nullptr,
        nodeAttributes.generate_index());
}

/// FlatBuffers node-level validation helper shared by CPU and GPU resample backward plan builders.
inline bool checkResampleBwdNodeParams(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* dyTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* dxTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* indexTensor,
    const hipdnn_flatbuffers_sdk::data_objects::ResampleBwdAttributes& nodeAttributes)
{
    for(const auto* tensor : {dyTensor, dxTensor})
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != tensor->strides()->size())
        {
            return false;
        }
    }

    if(indexTensor != nullptr)
    {
        if(indexTensor->dims() == nullptr || indexTensor->strides() == nullptr
           || indexTensor->dims()->size() != indexTensor->strides()->size())
        {
            return false;
        }
    }

    if(nodeAttributes.pre_padding() == nullptr || nodeAttributes.post_padding() == nullptr
       || nodeAttributes.stride() == nullptr || nodeAttributes.window() == nullptr)
    {
        return false;
    }

    std::optional<std::vector<int64_t>> indexDims;
    std::optional<std::vector<int64_t>> indexStrides;
    if(indexTensor != nullptr)
    {
        indexDims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            indexTensor->dims());
        indexStrides = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            indexTensor->strides());
    }

    return checkResampleBwdParams(
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(dyTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(dyTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(dxTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(dxTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.pre_padding()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.post_padding()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.stride()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.window()),
        nodeAttributes.resample_mode(),
        nodeAttributes.padding_mode(),
        indexDims.has_value() ? &indexDims.value() : nullptr,
        indexStrides.has_value() ? &indexStrides.value() : nullptr);
}

/// Validates resample forward parameters against tensor dimensions and strides, throwing
/// std::invalid_argument or std::runtime_error on any violation.
inline void
    validateResampleFwdParams(const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& xStrides,
                              const std::vector<int64_t>& yDims,
                              const std::vector<int64_t>& yStrides,
                              const std::vector<int64_t>& prePadding,
                              const std::vector<int64_t>& postPadding,
                              const std::vector<int64_t>& stride,
                              const std::vector<int64_t>& window,
                              hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                              hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                              const std::vector<int64_t>* indexDims = nullptr,
                              const std::vector<int64_t>* indexStrides = nullptr,
                              std::optional<bool> generateIndex = std::nullopt)
{
    std::string errorMsg;
    auto errorKind = resample_validation_detail::ValidationErrorKind::RUNTIME_ERROR;
    if(!resample_validation_detail::checkResampleFwdParamsImpl(xDims,
                                                               xStrides,
                                                               yDims,
                                                               yStrides,
                                                               prePadding,
                                                               postPadding,
                                                               stride,
                                                               window,
                                                               resampleMode,
                                                               paddingMode,
                                                               indexDims,
                                                               indexStrides,
                                                               generateIndex,
                                                               &errorMsg,
                                                               &errorKind))
    {
        resample_validation_detail::throwValidationError(errorKind, errorMsg);
    }
}

/// Validates resample backward parameters against tensor dimensions and strides, throwing
/// std::invalid_argument or std::runtime_error on any violation.
inline void
    validateResampleBwdParams(const std::vector<int64_t>& dyDims,
                              const std::vector<int64_t>& dyStrides,
                              const std::vector<int64_t>& dxDims,
                              const std::vector<int64_t>& dxStrides,
                              const std::vector<int64_t>& prePadding,
                              const std::vector<int64_t>& postPadding,
                              const std::vector<int64_t>& stride,
                              const std::vector<int64_t>& window,
                              hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
                              hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
                              const std::vector<int64_t>* indexDims = nullptr,
                              const std::vector<int64_t>* indexStrides = nullptr)
{
    std::string errorMsg;
    auto errorKind = resample_validation_detail::ValidationErrorKind::RUNTIME_ERROR;
    if(!resample_validation_detail::checkResampleBwdParamsImpl(dyDims,
                                                               dyStrides,
                                                               dxDims,
                                                               dxStrides,
                                                               prePadding,
                                                               postPadding,
                                                               stride,
                                                               window,
                                                               resampleMode,
                                                               paddingMode,
                                                               indexDims,
                                                               indexStrides,
                                                               &errorMsg,
                                                               &errorKind))
    {
        resample_validation_detail::throwValidationError(errorKind, errorMsg);
    }
}

} // namespace hipdnn_test_sdk::utilities
