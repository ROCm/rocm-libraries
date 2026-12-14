// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hipdnn_gpu_ref
{

class GpuFpReferenceBlockScale
{
public:
    static constexpr size_t MAX_TENSOR_RANK = 5;

    static std::optional<std::string> checkQuantize(const std::vector<int64_t>& xDims,
                                                    const std::vector<int64_t>& yDims,
                                                    const std::vector<int64_t>& scaleDims,
                                                    int32_t blockSize,
                                                    std::optional<int64_t> axis);
    static std::optional<std::string> checkDequantize(const std::vector<int64_t>& xDims,
                                                      const std::vector<int64_t>& yDims,
                                                      const std::vector<int64_t>& scaleDims,
                                                      const std::vector<int32_t>& blockSize);

    template <class XDataType, class YDataType, class ScaleDataType, class ComputeDataType = float>
    static void quantize(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                         hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                         hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                         int32_t blockSize,
                         std::optional<int64_t> axis = std::nullopt)
    {
        static_assert(IS_SUPPORTED_IO_TYPE<XDataType> && IS_SUPPORTED_IO_TYPE<YDataType>);
        static_assert(IS_SUPPORTED_SCALE_TYPE<ScaleDataType>);
        static_assert(std::is_same_v<ComputeDataType, float>);

        const auto targetAxis = validateQuantizeArguments(x.dims(),
                                                          y.dims(),
                                                          scale.dims(),
                                                          x.strides(),
                                                          y.strides(),
                                                          scale.strides(),
                                                          blockSize,
                                                          axis);
        const auto defines = buildDefines<XDataType, YDataType, ScaleDataType, ComputeDataType>();
        launchQuantize(x.memory().deviceData(),
                       x.dims(),
                       x.strides(),
                       y.memory().deviceData(),
                       y.strides(),
                       scale.memory().deviceData(),
                       scale.dims(),
                       scale.strides(),
                       blockSize,
                       targetAxis,
                       static_cast<double>(std::numeric_limits<YDataType>::lowest()),
                       static_cast<double>(std::numeric_limits<YDataType>::max()),
                       defines);
        y.memory().markDeviceModified();
        scale.memory().markDeviceModified();
    }

    template <class XDataType, class ScaleDataType, class YDataType, class ComputeDataType = float>
    static void dequantize(hipdnn_data_sdk::utilities::TensorBase<XDataType>& x,
                           hipdnn_data_sdk::utilities::TensorBase<ScaleDataType>& scale,
                           hipdnn_data_sdk::utilities::TensorBase<YDataType>& y,
                           const std::vector<int32_t>& blockSize,
                           bool isNegativeScale = false)
    {
        static_assert(IS_SUPPORTED_IO_TYPE<XDataType> && IS_SUPPORTED_IO_TYPE<YDataType>);
        static_assert(IS_SUPPORTED_SCALE_TYPE<ScaleDataType>);
        static_assert(std::is_same_v<ComputeDataType, float>);

        const auto effectiveBlockSize = validateDequantizeArguments(
            x.dims(), y.dims(), scale.dims(), x.strides(), y.strides(), scale.strides(), blockSize);
        const auto defines = buildDefines<XDataType, YDataType, ScaleDataType, ComputeDataType>();
        launchDequantize(x.memory().deviceData(),
                         x.dims(),
                         x.strides(),
                         scale.memory().deviceData(),
                         scale.strides(),
                         y.memory().deviceData(),
                         y.strides(),
                         effectiveBlockSize,
                         isNegativeScale,
                         defines);
        y.memory().markDeviceModified();
    }

    // Raw device pointers with run-time data types. The kernel is compiled by HipRTC for this
    // type combination the first time it is launched and cached after that; a compile failure
    // throws. Throws std::invalid_argument for a type no kernel can name or a `yType` whose
    // output range is not known.
    static void quantize(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
                         hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                         const void* x,
                         void* y,
                         void* scale,
                         const std::vector<int64_t>& xDims,
                         const std::vector<int64_t>& yDims,
                         const std::vector<int64_t>& scaleDims,
                         const std::vector<int64_t>& xStrides,
                         const std::vector<int64_t>& yStrides,
                         const std::vector<int64_t>& scaleStrides,
                         int32_t blockSize,
                         std::optional<int64_t> axis = std::nullopt);

    static void dequantize(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                           hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                           const void* x,
                           const void* scale,
                           void* y,
                           const std::vector<int64_t>& xDims,
                           const std::vector<int64_t>& scaleDims,
                           const std::vector<int64_t>& yDims,
                           const std::vector<int64_t>& xStrides,
                           const std::vector<int64_t>& scaleStrides,
                           const std::vector<int64_t>& yStrides,
                           const std::vector<int32_t>& blockSize,
                           bool isNegativeScale = false);

private:
    static void validateStrides(const std::vector<int64_t>& dims,
                                const std::vector<int64_t>& strides,
                                const char* tensorName);
    template <typename T>
    static constexpr bool IS_SUPPORTED_IO_TYPE
        = std::is_same_v<T, float> || std::is_same_v<T, hipdnn_data_sdk::types::half>
          || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16> || std::is_same_v<T, int8_t>
          || std::is_same_v<T, uint8_t> || std::is_same_v<T, int32_t>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp4_e2m1>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp6_e2m3>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp6_e3m2>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>;

    template <typename T>
    static constexpr bool IS_SUPPORTED_SCALE_TYPE
        = std::is_same_v<T, float> || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e8m0>;

    // The typed entry points always define GPU_REF_USE_HIP_MX, whatever their types.
    template <typename XDataType,
              typename YDataType,
              typename ScaleDataType,
              typename ComputeDataType>
    static std::vector<std::string> buildDefines()
    {
        return buildDefines(detail::nativeTypeToDataType<XDataType>(),
                            detail::nativeTypeToDataType<YDataType>(),
                            detail::nativeTypeToDataType<ScaleDataType>(),
                            detail::nativeTypeToDataType<ComputeDataType>(),
                            true);
    }

    // The defines from graph data types. GPU_REF_USE_HIP_MX (the HIP fp4/fp6/fp8-E8M0 headers) is
    // defined when `alwaysUseHipMx` is set or a role uses one of those types, so a run-time typed
    // graph without them compiles without the headers.
    static std::vector<std::string>
        buildDefines(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType yType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
                     hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                     bool alwaysUseHipMx = false);

    // Checks the strides and dims of a quantize and returns its blocked axis.
    static int64_t validateQuantizeArguments(const std::vector<int64_t>& xDims,
                                             const std::vector<int64_t>& yDims,
                                             const std::vector<int64_t>& scaleDims,
                                             const std::vector<int64_t>& xStrides,
                                             const std::vector<int64_t>& yStrides,
                                             const std::vector<int64_t>& scaleStrides,
                                             int32_t blockSize,
                                             std::optional<int64_t> axis);

    // Checks the strides and dims of a dequantize and returns the block size of every dimension.
    static std::vector<int64_t>
        validateDequantizeArguments(const std::vector<int64_t>& xDims,
                                    const std::vector<int64_t>& yDims,
                                    const std::vector<int64_t>& scaleDims,
                                    const std::vector<int64_t>& xStrides,
                                    const std::vector<int64_t>& yStrides,
                                    const std::vector<int64_t>& scaleStrides,
                                    const std::vector<int32_t>& blockSize);

    static void validateQuantize(const std::vector<int64_t>& xDims,
                                 const std::vector<int64_t>& yDims,
                                 const std::vector<int64_t>& scaleDims,
                                 int32_t blockSize,
                                 std::optional<int64_t> axis);
    static std::vector<int64_t> validateDequantize(const std::vector<int64_t>& xDims,
                                                   const std::vector<int64_t>& yDims,
                                                   const std::vector<int64_t>& scaleDims,
                                                   const std::vector<int32_t>& blockSize);
    static void launchQuantize(const void* x,
                               const std::vector<int64_t>& xDims,
                               const std::vector<int64_t>& xStrides,
                               void* y,
                               const std::vector<int64_t>& yStrides,
                               void* scale,
                               const std::vector<int64_t>& scaleDims,
                               const std::vector<int64_t>& scaleStrides,
                               int32_t blockSize,
                               int64_t axis,
                               double outputLowest,
                               double outputMax,
                               const std::vector<std::string>& defines);
    static void launchDequantize(const void* x,
                                 const std::vector<int64_t>& xDims,
                                 const std::vector<int64_t>& xStrides,
                                 const void* scale,
                                 const std::vector<int64_t>& scaleStrides,
                                 void* y,
                                 const std::vector<int64_t>& yStrides,
                                 const std::vector<int64_t>& effectiveBlockSize,
                                 bool isNegativeScale,
                                 const std::vector<std::string>& defines);
};

} // namespace hipdnn_gpu_ref
