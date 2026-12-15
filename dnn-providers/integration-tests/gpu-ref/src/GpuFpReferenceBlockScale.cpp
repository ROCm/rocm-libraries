// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn-gpu-ref/GpuFpReferenceBlockScale.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefHelpers.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_test_sdk/utilities/BlockScaleValidation.hpp>

#include <cstring>
#include <hip/hip_runtime_api.h>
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

int subByteBitWidth(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FP4_E2M1:
        return 4;
    case DataType::FP6_E2M3:
    case DataType::FP6_E3M2:
        return 6;
    default:
        return 0;
    }
}

int64_t computeElementSpace(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    int64_t space = 1;
    for(size_t axis = 0; axis < dims.size(); ++axis)
    {
        if(dims[axis] <= 0)
        {
            return 0;
        }
        space += (dims[axis] - 1) * strides[axis];
    }
    return space;
}
} // namespace

std::optional<std::string>
    GpuFpReferenceBlockScale::checkQuantize(const std::vector<int64_t>& xDims,
                                            const std::vector<int64_t>& yDims,
                                            const std::vector<int64_t>& scaleDims,
                                            int32_t blockSize,
                                            std::optional<int64_t> axis)
{
    std::string error;
    if(!hipdnn_test_sdk::utilities::checkBlockScaleQuantizeParams(
           xDims, yDims, scaleDims, blockSize, axis, &error))
    {
        return error;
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
    std::string error;
    if(!hipdnn_test_sdk::utilities::checkBlockScaleDequantizeParams(
           xDims, scaleDims, yDims, blockSize, &error))
    {
        return error;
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
        effectiveBlockSize[offset + i] = static_cast<int64_t>(blockSize[i]);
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
    const size_t numDims = xDims.size();
    args.nDim = static_cast<int>(numDims);
    args.axis = static_cast<int>(axis);
    args.blockSize = blockSize;
    args.outputLowest = outputLowest;
    args.outputMax = outputMax;
    hipdnn_data_sdk::utilities::MigratableMemory<int> invalidInput(1);
    invalidInput.hostData()[0] = 0;
    args.invalidInput = static_cast<int*>(invalidInput.deviceData());

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    long long* xDimsDst = args.xDims;
    long long* xStridesDst = args.xStrides;
    long long* yStridesDst = args.yStrides;
    long long* scaleDimsDst = args.scaleDims;
    long long* scaleStridesDst = args.scaleStrides;
    if(numDims > 8)
    {
        extMetadata.resize(5 * numDims);
        long long* hostBuf = extMetadata.hostData();
        xDimsDst = hostBuf + (0 * numDims);
        xStridesDst = hostBuf + (1 * numDims);
        yStridesDst = hostBuf + (2 * numDims);
        scaleDimsDst = hostBuf + (3 * numDims);
        scaleStridesDst = hostBuf + (4 * numDims);
    }
    for(size_t i = 0; i < numDims; ++i)
    {
        xDimsDst[i] = static_cast<long long>(xDims[i]);
        xStridesDst[i] = static_cast<long long>(xStrides[i]);
        yStridesDst[i] = static_cast<long long>(yStrides[i]);
        scaleDimsDst[i] = static_cast<long long>(scaleDims[i]);
        scaleStridesDst[i] = static_cast<long long>(scaleStrides[i]);
    }
    if(numDims > 8)
    {
        extMetadata.markHostModified();
        const auto* devPtr = static_cast<const long long*>(extMetadata.deviceData());
        args.extXDims = devPtr + (0 * numDims);
        args.extXStrides = devPtr + (1 * numDims);
        args.extYStrides = devPtr + (2 * numDims);
        args.extScaleDims = devPtr + (3 * numDims);
        args.extScaleStrides = devPtr + (4 * numDims);
    }

    detail::launchKernelForElements(kernel.function(), args.scaleElements, &args, sizeof(args));
    invalidInput.markDeviceModified();
    if(invalidInput.hostData()[0] != 0)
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
    const size_t numDims = xDims.size();
    args.nDim = static_cast<int>(numDims);
    args.isNegativeScale = isNegativeScale ? 1 : 0;

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    long long* xDimsDst = args.xDims;
    long long* xStridesDst = args.xStrides;
    long long* yStridesDst = args.yStrides;
    long long* scaleStridesDst = args.scaleStrides;
    long long* effBlockSizeDst = args.effectiveBlockSize;
    if(numDims > 8)
    {
        extMetadata.resize(5 * numDims);
        long long* hostBuf = extMetadata.hostData();
        xDimsDst = hostBuf + (0 * numDims);
        xStridesDst = hostBuf + (1 * numDims);
        yStridesDst = hostBuf + (2 * numDims);
        scaleStridesDst = hostBuf + (3 * numDims);
        effBlockSizeDst = hostBuf + (4 * numDims);
    }
    for(size_t i = 0; i < numDims; ++i)
    {
        xDimsDst[i] = static_cast<long long>(xDims[i]);
        xStridesDst[i] = static_cast<long long>(xStrides[i]);
        yStridesDst[i] = static_cast<long long>(yStrides[i]);
        scaleStridesDst[i] = static_cast<long long>(scaleStrides[i]);
        effBlockSizeDst[i] = static_cast<long long>(effectiveBlockSize[i]);
    }
    if(numDims > 8)
    {
        extMetadata.markHostModified();
        const auto* devPtr = static_cast<const long long*>(extMetadata.deviceData());
        args.extXDims = devPtr + (0 * numDims);
        args.extXStrides = devPtr + (1 * numDims);
        args.extYStrides = devPtr + (2 * numDims);
        args.extScaleStrides = devPtr + (3 * numDims);
        args.extEffectiveBlockSize = devPtr + (4 * numDims);
    }

    detail::launchKernelForElements(kernel.function(), args.elements, &args, sizeof(args));
}

std::vector<std::string> GpuFpReferenceBlockScale::buildDefines(
    hipdnn_flatbuffers_sdk::data_objects::DataType xType,
    hipdnn_flatbuffers_sdk::data_objects::DataType yType,
    hipdnn_flatbuffers_sdk::data_objects::DataType scaleType,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
    std::optional<bool> xPacked)
{
    std::vector<std::string> defines;
    defines.emplace_back(detail::typeDefine("X_TYPE", xType));
    defines.emplace_back(detail::typeDefine("Y_TYPE", yType));
    defines.emplace_back(detail::typeDefine("SCALE_TYPE", scaleType));
    defines.emplace_back(detail::typeDefine("COMPUTE_TYPE", computeType));
    if(xPacked.has_value())
    {
        defines.emplace_back(std::string("-DX_PACKED=") + (*xPacked ? "1" : "0"));
    }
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
                                        std::optional<int64_t> axis,
                                        bool packedSubByte)
{
    const auto targetAxis = validateQuantizeArguments(
        xDims, yDims, scaleDims, xStrides, yStrides, scaleStrides, blockSize, axis);
    const auto [outputLowest, outputMax] = outputRange(yType);
    const int bitsPerElement = packedSubByte ? subByteBitWidth(yType) : 0;
    const auto defines = buildDefines(xType, yType, scaleType, computeType);

    if(bitsPerElement == 0)
    {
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
                       defines);
        return;
    }

    const int64_t elementSlots = computeElementSpace(yDims, yStrides);
    const int64_t packedBytes = (elementSlots * static_cast<int64_t>(bitsPerElement) + 7) / 8;
    const hipdnn_data_sdk::utilities::Workspace<> unpackedY(static_cast<size_t>(elementSlots));
    detail::throwOnHipError(hipMemset(unpackedY.get(), 0, static_cast<size_t>(elementSlots)),
                            "hipMemset failed for BlockScaleQuantize unpacked sub-byte workspace");

    launchQuantize(x,
                   xDims,
                   xStrides,
                   unpackedY.get(),
                   yStrides,
                   scale,
                   scaleDims,
                   scaleStrides,
                   blockSize,
                   targetAxis,
                   outputLowest,
                   outputMax,
                   defines);

    const auto& packKernel = detail::GpuRefKernelCompiler::instance().getOrCompile(
        "GpuRefBlockScaleQuantize.cpp",
        {"-DX_TYPE=float",
         "-DY_TYPE=float",
         "-DSCALE_TYPE=float",
         "-DCOMPUTE_TYPE=float",
         std::string("-DPACK_BITS_PER_ELEMENT=") + std::to_string(bitsPerElement)},
        "BlockScalePackSubByteRef");
    BlockScalePackSubByteArgs packArgs{};
    packArgs.unpacked = static_cast<const unsigned char*>(unpackedY.get());
    packArgs.packed = static_cast<unsigned char*>(y);
    packArgs.elementSlots = static_cast<long long>(elementSlots);
    packArgs.packedBytes = static_cast<long long>(packedBytes);
    detail::launchKernelForElements(
        packKernel.function(), packedBytes, &packArgs, sizeof(packArgs));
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
    bool isNegativeScale,
    bool packedSubByte)
{
    const auto effectiveBlockSize = validateDequantizeArguments(
        xDims, yDims, scaleDims, xStrides, yStrides, scaleStrides, blockSize);
    const bool usePackedX = packedSubByte && (subByteBitWidth(xType) > 0);
    launchDequantize(x,
                     xDims,
                     xStrides,
                     scale,
                     scaleStrides,
                     y,
                     yStrides,
                     effectiveBlockSize,
                     isNegativeScale,
                     buildDefines(xType, yType, scaleType, computeType, usePackedX));
}

} // namespace hipdnn_gpu_ref
