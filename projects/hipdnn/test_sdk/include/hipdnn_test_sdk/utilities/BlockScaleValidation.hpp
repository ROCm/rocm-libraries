// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/block_scale_dequantize_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/block_scale_quantize_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_test_sdk::utilities
{

namespace block_scale_validation_detail
{

enum class ValidationErrorKind
{
    RUNTIME_ERROR,
    INVALID_ARGUMENT,
    OUT_OF_RANGE
};

[[noreturn]] inline void throwValidationError(ValidationErrorKind kind, const std::string& message)
{
    switch(kind)
    {
    case ValidationErrorKind::RUNTIME_ERROR:
        throw std::runtime_error(message);
    case ValidationErrorKind::OUT_OF_RANGE:
        throw std::out_of_range(message);
    case ValidationErrorKind::INVALID_ARGUMENT:
    default:
        throw std::invalid_argument(message);
    }
}

inline bool checkBlockScaleDequantizeParamsImpl(const std::vector<int64_t>& xDims,
                                                const std::vector<int64_t>& xStrides,
                                                const std::vector<int64_t>& scaleDims,
                                                const std::vector<int64_t>& scaleStrides,
                                                const std::vector<int64_t>& yDims,
                                                const std::vector<int64_t>& yStrides,
                                                const std::vector<int32_t>& blockSize,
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

    if(xDims.empty() || yDims.empty() || scaleDims.empty())
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "BlockScaleDequantize requires non-empty tensor dimensions.");
    }

    if(xDims.size() != xStrides.size() || scaleDims.size() != scaleStrides.size()
       || yDims.size() != yStrides.size())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleDequantize requires tensor dims and strides to have matching rank.");
    }

    if(xDims != yDims)
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleDequantize requires input and output tensors to have the same "
                    "dimensions.");
    }

    if(scaleDims.size() != xDims.size())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleDequantize: scale tensor rank (" + std::to_string(scaleDims.size())
                        + ") must equal input tensor rank (" + std::to_string(xDims.size()) + ").");
    }

    for(size_t d = 0; d < xDims.size(); ++d)
    {
        if(xDims[d] <= 0 || yDims[d] <= 0 || scaleDims[d] <= 0)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "BlockScaleDequantize requires all tensor dimensions to be positive.");
        }
    }

    if(blockSize.empty())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleDequantize requires non-empty blockSize.");
    }

    if(blockSize.size() > xDims.size())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleDequantize: blockSize entries (" + std::to_string(blockSize.size())
                        + ") cannot exceed input tensor rank (" + std::to_string(xDims.size())
                        + ").");
    }

    const size_t leadingDims = xDims.size() - blockSize.size();
    for(size_t i = 0; i < blockSize.size(); ++i)
    {
        if(blockSize[i] <= 0)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "BlockScaleDequantize requires positive block sizes.");
        }
    }

    for(size_t d = 0; d < xDims.size(); ++d)
    {
        const int64_t effectiveBlockSize
            = d < leadingDims ? 1 : static_cast<int64_t>(blockSize[d - leadingDims]);
        const int64_t expectedScaleDim = ((xDims[d] - 1) / effectiveBlockSize) + 1;
        if(scaleDims[d] < expectedScaleDim)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "BlockScaleDequantize: scale dim[" + std::to_string(d) + "] is "
                            + std::to_string(scaleDims[d]) + " but expected at least "
                            + std::to_string(expectedScaleDim) + " (ceil("
                            + std::to_string(xDims[d]) + " / " + std::to_string(effectiveBlockSize)
                            + ")).");
        }
    }

    return true;
}

inline bool checkBlockScaleQuantizeParamsImpl(const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& xStrides,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& yStrides,
                                              const std::vector<int64_t>& scaleDims,
                                              const std::vector<int64_t>& scaleStrides,
                                              int32_t blockSize,
                                              std::optional<int64_t> axis,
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

    if(xDims.empty() || yDims.empty() || scaleDims.empty())
    {
        return fail(ValidationErrorKind::RUNTIME_ERROR,
                    "BlockScaleQuantize requires non-empty tensor dimensions.");
    }

    if(xDims.size() != xStrides.size() || yDims.size() != yStrides.size()
       || scaleDims.size() != scaleStrides.size())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleQuantize requires tensor dims and strides to have matching rank.");
    }

    if(xDims != yDims)
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleQuantize requires input and output tensors to have the same "
                    "dimensions.");
    }

    if(scaleDims.size() != xDims.size())
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleQuantize: scale tensor rank (" + std::to_string(scaleDims.size())
                        + ") must equal input tensor rank (" + std::to_string(xDims.size()) + ").");
    }

    for(size_t d = 0; d < xDims.size(); ++d)
    {
        if(xDims[d] <= 0 || yDims[d] <= 0 || scaleDims[d] <= 0)
        {
            return fail(ValidationErrorKind::INVALID_ARGUMENT,
                        "BlockScaleQuantize requires all tensor dimensions to be positive.");
        }
    }

    if(blockSize <= 0)
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleQuantize requires a positive block size.");
    }

    const int64_t targetAxisImpl = axis.value_or(static_cast<int64_t>(xDims.size()) - 1);
    if(targetAxisImpl < 0 || targetAxisImpl >= static_cast<int64_t>(xDims.size()))
    {
        return fail(ValidationErrorKind::OUT_OF_RANGE,
                    "BlockScaleQuantize: axis " + std::to_string(targetAxisImpl)
                        + " is out of bounds for input tensor with rank "
                        + std::to_string(xDims.size()) + ".");
    }
    const auto targetAxis = static_cast<size_t>(targetAxisImpl);

    std::vector<int64_t> expectedScaleDims = xDims;
    expectedScaleDims[targetAxis] = ((xDims[targetAxis] - 1) / static_cast<int64_t>(blockSize)) + 1;
    if(scaleDims != expectedScaleDims)
    {
        return fail(ValidationErrorKind::INVALID_ARGUMENT,
                    "BlockScaleQuantize: scale tensor dimensions "
                        + hipdnn_data_sdk::utilities::vecToString(scaleDims)
                        + " do not match expected dimensions "
                        + hipdnn_data_sdk::utilities::vecToString(expectedScaleDims)
                        + " based on input tensor dimensions "
                        + hipdnn_data_sdk::utilities::vecToString(xDims) + " and block size "
                        + std::to_string(blockSize) + ".");
    }

    return true;
}

} // namespace block_scale_validation_detail

/// Non-throwing BlockScaleDequantize parameter check (with strides).
inline bool checkBlockScaleDequantizeParams(const std::vector<int64_t>& xDims,
                                            const std::vector<int64_t>& xStrides,
                                            const std::vector<int64_t>& scaleDims,
                                            const std::vector<int64_t>& scaleStrides,
                                            const std::vector<int64_t>& yDims,
                                            const std::vector<int64_t>& yStrides,
                                            const std::vector<int32_t>& blockSize,
                                            std::string* errorOut = nullptr)
{
    return block_scale_validation_detail::checkBlockScaleDequantizeParamsImpl(
        xDims, xStrides, scaleDims, scaleStrides, yDims, yStrides, blockSize, errorOut, nullptr);
}

/// Non-throwing BlockScaleDequantize parameter check (dims only).
inline bool checkBlockScaleDequantizeParams(const std::vector<int64_t>& xDims,
                                            const std::vector<int64_t>& scaleDims,
                                            const std::vector<int64_t>& yDims,
                                            const std::vector<int32_t>& blockSize,
                                            std::string* errorOut = nullptr)
{
    return checkBlockScaleDequantizeParams(
        xDims, xDims, scaleDims, scaleDims, yDims, yDims, blockSize, errorOut);
}

/// TensorBase non-throwing BlockScaleDequantize overload.
template <typename T1, typename T2, typename T3>
bool checkBlockScaleDequantizeParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                                     const hipdnn_data_sdk::utilities::TensorBase<T2>& scale,
                                     const hipdnn_data_sdk::utilities::TensorBase<T3>& y,
                                     const std::vector<int32_t>& blockSize)
{
    return checkBlockScaleDequantizeParams(
        x.dims(), x.strides(), scale.dims(), scale.strides(), y.dims(), y.strides(), blockSize);
}

/// FlatBuffers node-level validation helper shared by CPU and GPU BlockScaleDequantize plan
/// builders.
inline bool checkBlockScaleDequantizeNodeParams(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* xTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* scaleTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* yTensor,
    const hipdnn_flatbuffers_sdk::data_objects::BlockScaleDequantizeAttributes& nodeAttributes)
{
    for(const auto* tensor : {xTensor, scaleTensor, yTensor})
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != tensor->strides()->size())
        {
            return false;
        }
    }

    if(nodeAttributes.block_size() == nullptr)
    {
        return false;
    }

    return checkBlockScaleDequantizeParams(
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(scaleTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            scaleTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            nodeAttributes.block_size()));
}

/// Validates BlockScaleDequantize parameters, throwing std::runtime_error or std::invalid_argument
/// on violation.
inline void validateBlockScaleDequantizeParams(const std::vector<int64_t>& xDims,
                                               const std::vector<int64_t>& xStrides,
                                               const std::vector<int64_t>& scaleDims,
                                               const std::vector<int64_t>& scaleStrides,
                                               const std::vector<int64_t>& yDims,
                                               const std::vector<int64_t>& yStrides,
                                               const std::vector<int32_t>& blockSize)
{
    std::string errorMsg;
    auto errorKind = block_scale_validation_detail::ValidationErrorKind::INVALID_ARGUMENT;
    if(!block_scale_validation_detail::checkBlockScaleDequantizeParamsImpl(xDims,
                                                                           xStrides,
                                                                           scaleDims,
                                                                           scaleStrides,
                                                                           yDims,
                                                                           yStrides,
                                                                           blockSize,
                                                                           &errorMsg,
                                                                           &errorKind))
    {
        block_scale_validation_detail::throwValidationError(errorKind, errorMsg);
    }
}

/// TensorBase throwing BlockScaleDequantize convenience overload.
template <typename T1, typename T2, typename T3>
void validateBlockScaleDequantizeParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                                        const hipdnn_data_sdk::utilities::TensorBase<T2>& scale,
                                        const hipdnn_data_sdk::utilities::TensorBase<T3>& y,
                                        const std::vector<int32_t>& blockSize)
{
    validateBlockScaleDequantizeParams(
        x.dims(), x.strides(), scale.dims(), scale.strides(), y.dims(), y.strides(), blockSize);
}

/// Non-throwing BlockScaleQuantize parameter check (with strides).
inline bool checkBlockScaleQuantizeParams(const std::vector<int64_t>& xDims,
                                          const std::vector<int64_t>& xStrides,
                                          const std::vector<int64_t>& yDims,
                                          const std::vector<int64_t>& yStrides,
                                          const std::vector<int64_t>& scaleDims,
                                          const std::vector<int64_t>& scaleStrides,
                                          int32_t blockSize,
                                          std::optional<int64_t> axis = std::nullopt,
                                          std::string* errorOut = nullptr)
{
    return block_scale_validation_detail::checkBlockScaleQuantizeParamsImpl(xDims,
                                                                            xStrides,
                                                                            yDims,
                                                                            yStrides,
                                                                            scaleDims,
                                                                            scaleStrides,
                                                                            blockSize,
                                                                            axis,
                                                                            errorOut,
                                                                            nullptr);
}

/// Non-throwing BlockScaleQuantize parameter check (dims only).
inline bool checkBlockScaleQuantizeParams(const std::vector<int64_t>& xDims,
                                          const std::vector<int64_t>& yDims,
                                          const std::vector<int64_t>& scaleDims,
                                          int32_t blockSize,
                                          std::optional<int64_t> axis = std::nullopt,
                                          std::string* errorOut = nullptr)
{
    return checkBlockScaleQuantizeParams(
        xDims, xDims, yDims, yDims, scaleDims, scaleDims, blockSize, axis, errorOut);
}

/// TensorBase non-throwing BlockScaleQuantize overload.
template <typename T1, typename T2, typename T3>
bool checkBlockScaleQuantizeParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                                   const hipdnn_data_sdk::utilities::TensorBase<T2>& y,
                                   const hipdnn_data_sdk::utilities::TensorBase<T3>& scale,
                                   int32_t blockSize,
                                   std::optional<int64_t> axis = std::nullopt)
{
    return checkBlockScaleQuantizeParams(x.dims(),
                                         x.strides(),
                                         y.dims(),
                                         y.strides(),
                                         scale.dims(),
                                         scale.strides(),
                                         blockSize,
                                         axis);
}

/// FlatBuffers node-level validation helper shared by CPU and GPU BlockScaleQuantize plan
/// builders.
inline bool checkBlockScaleQuantizeNodeParams(
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* xTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* yTensor,
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* scaleTensor,
    const hipdnn_flatbuffers_sdk::data_objects::BlockScaleQuantizeAttributes& nodeAttributes)
{
    for(const auto* tensor : {xTensor, yTensor, scaleTensor})
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->size() != tensor->strides()->size())
        {
            return false;
        }
    }

    return checkBlockScaleQuantizeParams(
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(xTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(yTensor->strides()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(scaleTensor->dims()),
        hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
            scaleTensor->strides()),
        nodeAttributes.block_size(),
        nodeAttributes.axis());
}

/// Validates BlockScaleQuantize parameters, throwing std::runtime_error, std::out_of_range, or
/// std::invalid_argument on violation.
inline void validateBlockScaleQuantizeParams(const std::vector<int64_t>& xDims,
                                             const std::vector<int64_t>& xStrides,
                                             const std::vector<int64_t>& yDims,
                                             const std::vector<int64_t>& yStrides,
                                             const std::vector<int64_t>& scaleDims,
                                             const std::vector<int64_t>& scaleStrides,
                                             int32_t blockSize,
                                             std::optional<int64_t> axis = std::nullopt)
{
    std::string errorMsg;
    auto errorKind = block_scale_validation_detail::ValidationErrorKind::INVALID_ARGUMENT;
    if(!block_scale_validation_detail::checkBlockScaleQuantizeParamsImpl(xDims,
                                                                         xStrides,
                                                                         yDims,
                                                                         yStrides,
                                                                         scaleDims,
                                                                         scaleStrides,
                                                                         blockSize,
                                                                         axis,
                                                                         &errorMsg,
                                                                         &errorKind))
    {
        block_scale_validation_detail::throwValidationError(errorKind, errorMsg);
    }
}

/// TensorBase throwing BlockScaleQuantize convenience overload.
template <typename T1, typename T2, typename T3>
void validateBlockScaleQuantizeParams(const hipdnn_data_sdk::utilities::TensorBase<T1>& x,
                                      const hipdnn_data_sdk::utilities::TensorBase<T2>& y,
                                      const hipdnn_data_sdk::utilities::TensorBase<T3>& scale,
                                      int32_t blockSize,
                                      std::optional<int64_t> axis = std::nullopt)
{
    validateBlockScaleQuantizeParams(x.dims(),
                                     x.strides(),
                                     y.dims(),
                                     y.strides(),
                                     scale.dims(),
                                     scale.strides(),
                                     blockSize,
                                     axis);
}

} // namespace hipdnn_test_sdk::utilities
