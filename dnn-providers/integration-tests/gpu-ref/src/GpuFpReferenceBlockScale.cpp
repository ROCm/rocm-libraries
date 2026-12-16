// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn-gpu-ref/GpuFpReferenceBlockScale.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefHelpers.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>

#include <cstring>
#include <limits>
#include <utility>

namespace hipdnn_gpu_ref
{
namespace
{
#include <GpuRefBlockScaleArgs.h> // NOLINT(misc-include-cleaner)
}

// The range a quantize clamps to: the lowest and largest finite value of the output type, as the
// numeric_limits of the host type give them (the templated quantize passes the same).
namespace
{
template <typename T>
std::pair<double, double> limitsOf()
{
    return {static_cast<double>(std::numeric_limits<T>::lowest()),
            static_cast<double>(std::numeric_limits<T>::max())};
}

std::pair<double, double> outputRange(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    namespace types = hipdnn_data_sdk::types;
    switch(type)
    {
    case DataType::FLOAT:
        return limitsOf<float>();
    case DataType::HALF:
        return limitsOf<types::half>();
    case DataType::BFLOAT16:
        return limitsOf<types::bfloat16>();
    case DataType::FP8_E4M3:
        return limitsOf<types::fp8_e4m3>();
    case DataType::FP8_E4M3_FNUZ:
        return limitsOf<types::fp8_e4m3_fnuz>();
    case DataType::FP8_E5M2:
        return limitsOf<types::fp8_e5m2>();
    case DataType::FP8_E5M2_FNUZ:
        return limitsOf<types::fp8_e5m2_fnuz>();
    case DataType::FP4_E2M1:
        return limitsOf<types::fp4_e2m1>();
    case DataType::FP6_E2M3:
        return limitsOf<types::fp6_e2m3>();
    case DataType::FP6_E3M2:
        return limitsOf<types::fp6_e3m2>();
    case DataType::INT8:
        return limitsOf<int8_t>();
    case DataType::UINT8:
        return limitsOf<uint8_t>();
    case DataType::INT32:
        return limitsOf<int32_t>();
    default:
        throw std::invalid_argument(
            std::string("BlockScaleQuantize: no output range for data type ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}
} // namespace

std::optional<std::string>
    GpuFpReferenceBlockScale::checkQuantize(const std::vector<int64_t>& xDims,
                                            const std::vector<int64_t>& yDims,
                                            const std::vector<int64_t>& scaleDims,
                                            int32_t blockSize,
                                            std::optional<int64_t> axis)
{
    if(xDims.empty() || xDims.size() > MAX_TENSOR_RANK || xDims != yDims
       || scaleDims.size() != xDims.size())
    {
        return "BlockScaleQuantize requires matching non-empty IO dimensions of rank at most 5.";
    }
    if(blockSize <= 0)
    {
        return "BlockScaleQuantize requires a positive block size.";
    }
    const auto targetAxis = axis.value_or(static_cast<int64_t>(xDims.size()) - 1);
    if(targetAxis < 0 || targetAxis >= static_cast<int64_t>(xDims.size()))
    {
        return "BlockScaleQuantize axis is out of bounds.";
    }
    auto expectedScaleDims = xDims;
    expectedScaleDims[static_cast<size_t>(targetAxis)]
        = (xDims[static_cast<size_t>(targetAxis)] + blockSize - 1) / blockSize;
    if(scaleDims != expectedScaleDims)
    {
        return "BlockScaleQuantize scale dimensions do not match the input.";
    }
    return std::nullopt;
}

void GpuFpReferenceBlockScale::validateQuantize(const std::vector<int64_t>& xDims,
                                                const std::vector<int64_t>& yDims,
                                                const std::vector<int64_t>& scaleDims,
                                                int32_t blockSize,
                                                std::optional<int64_t> axis)
{
    if(const auto error = checkQuantize(xDims, yDims, scaleDims, blockSize, axis))
    {
        throw std::invalid_argument(*error);
    }
}

std::optional<std::string>
    GpuFpReferenceBlockScale::checkDequantize(const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& scaleDims,
                                              const std::vector<int32_t>& blockSize)
{
    if(xDims.empty() || xDims.size() > MAX_TENSOR_RANK || xDims != yDims
       || scaleDims.size() != xDims.size() || blockSize.size() > xDims.size())
    {
        return "BlockScaleDequantize requires matching non-empty IO dimensions of rank at most 5.";
    }
    std::vector<int64_t> effectiveBlockSize(xDims.size(), 1);
    const auto offset = xDims.size() - blockSize.size();
    for(size_t i = 0; i < blockSize.size(); ++i)
    {
        if(blockSize[i] <= 0)
        {
            return "BlockScaleDequantize requires positive block sizes.";
        }
        effectiveBlockSize[offset + i] = blockSize[i];
    }
    for(size_t dim = 0; dim < xDims.size(); ++dim)
    {
        if(scaleDims[dim] != (xDims[dim] + effectiveBlockSize[dim] - 1) / effectiveBlockSize[dim])
        {
            return "BlockScaleDequantize scale dimensions do not match the input.";
        }
    }
    return std::nullopt;
}

std::vector<int64_t>
    GpuFpReferenceBlockScale::validateDequantize(const std::vector<int64_t>& xDims,
                                                 const std::vector<int64_t>& yDims,
                                                 const std::vector<int64_t>& scaleDims,
                                                 const std::vector<int32_t>& blockSize)
{
    if(const auto error = checkDequantize(xDims, yDims, scaleDims, blockSize))
    {
        throw std::invalid_argument(*error);
    }
    std::vector<int64_t> effectiveBlockSize(xDims.size(), 1);
    const auto offset = xDims.size() - blockSize.size();
    for(size_t i = 0; i < blockSize.size(); ++i)
    {
        effectiveBlockSize[offset + i] = blockSize[i];
    }
    return effectiveBlockSize;
}

void GpuFpReferenceBlockScale::validateStrides(const std::vector<int64_t>& dims,
                                               const std::vector<int64_t>& strides,
                                               const char* tensorName)
{
    if(strides.size() != dims.size())
    {
        throw std::invalid_argument(std::string("BlockScale ") + tensorName
                                    + " strides must match its rank.");
    }
}

void GpuFpReferenceBlockScale::launchQuantize(const void* x,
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
                                              const std::vector<std::string>& defines)
{
    const auto& kernel = detail::GpuRefKernelCompiler::instance().getOrCompile(
        "GpuRefBlockScaleQuantize.cpp", defines, "BlockScaleQuantizeRef");
    BlockScaleQuantizeArgs args{};
    args.x = x;
    args.y = y;
    args.scale = scale;
    args.scaleElements = detail::elementCount(scaleDims);
    args.nDim = static_cast<int>(xDims.size());
    args.axis = static_cast<int>(axis);
    args.blockSize = blockSize;
    args.outputLowest = outputLowest;
    args.outputMax = outputMax;
    std::memcpy(args.xDims, xDims.data(), xDims.size() * sizeof(int64_t));
    std::memcpy(args.xStrides, xStrides.data(), xStrides.size() * sizeof(int64_t));
    std::memcpy(args.yStrides, yStrides.data(), yStrides.size() * sizeof(int64_t));
    std::memcpy(args.scaleDims, scaleDims.data(), scaleDims.size() * sizeof(int64_t));
    std::memcpy(args.scaleStrides, scaleStrides.data(), scaleStrides.size() * sizeof(int64_t));
    const auto invalidInput
        = detail::launchKernelWithZeroedResult(kernel.function(),
                                               args.scaleElements,
                                               args,
                                               &BlockScaleQuantizeArgs::invalidInput,
                                               detail::DEFAULT_BLOCK_SIZE);
    if(invalidInput != 0)
    {
        throw std::runtime_error("BlockScaleQuantize: input tensor contains a NaN or Inf value.");
    }
}

void GpuFpReferenceBlockScale::launchDequantize(const void* x,
                                                const std::vector<int64_t>& xDims,
                                                const std::vector<int64_t>& xStrides,
                                                const void* scale,
                                                const std::vector<int64_t>& scaleStrides,
                                                void* y,
                                                const std::vector<int64_t>& yStrides,
                                                const std::vector<int64_t>& effectiveBlockSize,
                                                bool isNegativeScale,
                                                const std::vector<std::string>& defines)
{
    const auto& kernel = detail::GpuRefKernelCompiler::instance().getOrCompile(
        "GpuRefBlockScaleDequantize.cpp", defines, "BlockScaleDequantizeRef");
    BlockScaleDequantizeArgs args{};
    args.x = x;
    args.scale = scale;
    args.y = y;
    args.elements = detail::elementCount(xDims);
    args.nDim = static_cast<int>(xDims.size());
    args.isNegativeScale = isNegativeScale ? 1 : 0;
    std::memcpy(args.xDims, xDims.data(), xDims.size() * sizeof(int64_t));
    std::memcpy(args.xStrides, xStrides.data(), xStrides.size() * sizeof(int64_t));
    std::memcpy(args.yStrides, yStrides.data(), yStrides.size() * sizeof(int64_t));
    std::memcpy(args.scaleStrides, scaleStrides.data(), scaleStrides.size() * sizeof(int64_t));
    std::memcpy(args.effectiveBlockSize,
                effectiveBlockSize.data(),
                effectiveBlockSize.size() * sizeof(int64_t));
    detail::launchKernelForElements(kernel.function(), args.elements, &args, sizeof(args));
}

std::vector<std::string> GpuFpReferenceBlockScale::buildDefines(
    hipdnn_flatbuffers_sdk::data_objects::DataType xType,
    hipdnn_flatbuffers_sdk::data_objects::DataType yType,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
    bool alwaysUseHipMx)
{
    std::vector<std::string> defines;
    if(alwaysUseHipMx || detail::isHipMxType(xType) || detail::isHipMxType(yType)
       || detail::isHipMxType(scaleType))
    {
        defines.emplace_back("-DGPU_REF_USE_HIP_MX");
    }
    defines.emplace_back(detail::typeDefine("X_TYPE", xType));
    defines.emplace_back(detail::typeDefine("Y_TYPE", yType));
    defines.emplace_back(detail::typeDefine("SCALE_TYPE", scaleType));
    defines.emplace_back(detail::typeDefine("COMPUTE_TYPE", computeType));
    return defines;
}

int64_t
    GpuFpReferenceBlockScale::validateQuantizeArguments(const std::vector<int64_t>& xDims,
                                                        const std::vector<int64_t>& yDims,
                                                        const std::vector<int64_t>& scaleDims,
                                                        const std::vector<int64_t>& xStrides,
                                                        const std::vector<int64_t>& yStrides,
                                                        const std::vector<int64_t>& scaleStrides,
                                                        int32_t blockSize,
                                                        std::optional<int64_t> axis)
{
    validateStrides(xDims, xStrides, "x");
    validateStrides(yDims, yStrides, "y");
    validateStrides(scaleDims, scaleStrides, "scale");
    validateQuantize(xDims, yDims, scaleDims, blockSize, axis);
    return axis.value_or(static_cast<int64_t>(xDims.size()) - 1);
}

std::vector<int64_t>
    GpuFpReferenceBlockScale::validateDequantizeArguments(const std::vector<int64_t>& xDims,
                                                          const std::vector<int64_t>& yDims,
                                                          const std::vector<int64_t>& scaleDims,
                                                          const std::vector<int64_t>& xStrides,
                                                          const std::vector<int64_t>& yStrides,
                                                          const std::vector<int64_t>& scaleStrides,
                                                          const std::vector<int32_t>& blockSize)
{
    validateStrides(xDims, xStrides, "x");
    validateStrides(yDims, yStrides, "y");
    validateStrides(scaleDims, scaleStrides, "scale");
    return validateDequantize(xDims, yDims, scaleDims, blockSize);
}

void GpuFpReferenceBlockScale::quantize(hipdnn_flatbuffers_sdk::data_objects::DataType xType,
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
                                        std::optional<int64_t> axis)
{
    const auto targetAxis = validateQuantizeArguments(
        xDims, yDims, scaleDims, xStrides, yStrides, scaleStrides, blockSize, axis);
    const auto [outputLowest, outputMax] = outputRange(yType);
    launchQuantize(x,
                   xDims,
                   xStrides,
                   y,
                   yStrides,
                   scale,
                   scaleDims,
                   scaleStrides,
                   blockSize,
                   targetAxis,
                   outputLowest,
                   outputMax,
                   buildDefines(xType, yType, scaleType, computeType));
}

void GpuFpReferenceBlockScale::dequantize(
    hipdnn_flatbuffers_sdk::data_objects::DataType xType,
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
    bool isNegativeScale)
{
    const auto effectiveBlockSize = validateDequantizeArguments(
        xDims, yDims, scaleDims, xStrides, yStrides, scaleStrides, blockSize);
    launchDequantize(x,
                     xDims,
                     xStrides,
                     scale,
                     scaleStrides,
                     y,
                     yStrides,
                     effectiveBlockSize,
                     isNegativeScale,
                     buildDefines(xType, yType, scaleType, computeType));
}

} // namespace hipdnn_gpu_ref
