// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace detail
{

// Shared argument structs — single definition used by both host and device (HipRTC).
#include <GpuRefPointwiseArgs.h> // NOLINT(misc-include-cleaner)

// The kernel defines from graph data types, for a unary, a binary, a ternary and a gen index kernel.
inline std::vector<std::string>
    buildUnaryDefines(hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType inputType,
                      hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                      unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    defines.emplace_back(typeDefine("INPUT_TYPE", inputType));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

inline std::vector<std::string>
    buildBinaryDefines(hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                       hipdnn_flatbuffers_sdk::data_objects::DataType input0Type,
                       hipdnn_flatbuffers_sdk::data_objects::DataType input1Type,
                       hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                       unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    defines.emplace_back(typeDefine("INPUT0_TYPE", input0Type));
    defines.emplace_back(typeDefine("INPUT1_TYPE", input1Type));
    defines.emplace_back(typeDefine("COMPUTE_TYPE", computeType));
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

inline std::vector<std::string>
    buildTernaryDefines(hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                        hipdnn_flatbuffers_sdk::data_objects::DataType input0Type,
                        hipdnn_flatbuffers_sdk::data_objects::DataType input1Type,
                        hipdnn_flatbuffers_sdk::data_objects::DataType maskType,
                        unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    defines.emplace_back(typeDefine("INPUT0_TYPE", input0Type));
    defines.emplace_back(typeDefine("INPUT1_TYPE", input1Type));
    defines.emplace_back(typeDefine("MASK_TYPE", maskType));
    // Required by GpuRefTypes.h; selection does not compute.
    defines.emplace_back("-DCOMPUTE_TYPE=float");
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

inline std::vector<std::string>
    buildGenIndexDefines(hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                         unsigned int localSize)
{
    std::vector<std::string> defines;
    defines.emplace_back(typeDefine("OUTPUT_TYPE", outputType));
    // Required by GpuRefTypes.h; selection does not compute.
    defines.emplace_back("-DCOMPUTE_TYPE=float");
    defines.emplace_back(std::string("-DLOCAL_SIZE=") + std::to_string(localSize));
    return defines;
}

template <typename OutputDataType,
          typename InputDataType,
          typename ComputeDataType,
          unsigned int localSize>
inline std::vector<std::string> buildUnaryDefines()
{
    return buildUnaryDefines(nativeTypeToDataType<OutputDataType>(),
                             nativeTypeToDataType<InputDataType>(),
                             nativeTypeToDataType<ComputeDataType>(),
                             localSize);
}

template <typename OutputDataType,
          typename Input0DataType,
          typename Input1DataType,
          typename ComputeDataType,
          unsigned int localSize>
inline std::vector<std::string> buildBinaryDefines()
{
    return buildBinaryDefines(nativeTypeToDataType<OutputDataType>(),
                              nativeTypeToDataType<Input0DataType>(),
                              nativeTypeToDataType<Input1DataType>(),
                              nativeTypeToDataType<ComputeDataType>(),
                              localSize);
}

template <typename OutputDataType,
          typename Input0DataType,
          typename Input1DataType,
          typename MaskDataType,
          unsigned int localSize>
inline std::vector<std::string> buildTernaryDefines()
{
    return buildTernaryDefines(nativeTypeToDataType<OutputDataType>(),
                               nativeTypeToDataType<Input0DataType>(),
                               nativeTypeToDataType<Input1DataType>(),
                               nativeTypeToDataType<MaskDataType>(),
                               localSize);
}

template <typename OutputDataType, unsigned int localSize>
inline std::vector<std::string> buildGenIndexDefines()
{
    return buildGenIndexDefines(nativeTypeToDataType<OutputDataType>(), localSize);
}

} // namespace detail

class GpuReferencePointwise
{
public:
    static constexpr unsigned int BLOCK_SIZE = 256;
    static constexpr size_t MAX_DIMS = detail::POINTWISE_MAX_DIMS;

    template <typename OutputType, typename InputType, typename ComputeType = double>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 hipdnn_data_sdk::utilities::TensorBase<InputType>& input)
    {
        executeUnaryOperation<OutputType, InputType, ComputeType>(operation, output, input);
    }

    template <typename OutputType, typename InputType, typename ComputeType = double>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 hipdnn_data_sdk::utilities::TensorBase<InputType>& input,
                                 const float lowerClip,
                                 const float upperClip,
                                 const float lowerSlope,
                                 const float swishBeta = float{1},
                                 const float eluAlpha = float{1},
                                 const float softplusBeta = float{1})
    {
        executeUnaryParamOperation<OutputType, InputType, ComputeType>(operation,
                                                                       output,
                                                                       input,
                                                                       lowerClip,
                                                                       upperClip,
                                                                       lowerSlope,
                                                                       swishBeta,
                                                                       eluAlpha,
                                                                       softplusBeta);
    }

    template <typename OutputType,
              typename Input0Type,
              typename Input1Type,
              typename ComputeType = double>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                 hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1)
    {
        executeBinaryOperation<OutputType, Input0Type, Input1Type, ComputeType>(
            operation, output, input0, input1);
    }

    template <typename OutputType,
              typename Input0Type,
              typename Input1Type,
              typename ComputeType = double>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                 hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1,
                                 const float lowerClip,
                                 const float upperClip,
                                 const float lowerSlope,
                                 const float swishBeta = float{1},
                                 const float eluAlpha = float{1},
                                 const float softplusBeta = float{1})
    {
        executeBinaryParamOperation<OutputType, Input0Type, Input1Type, ComputeType>(operation,
                                                                                     output,
                                                                                     input0,
                                                                                     input1,
                                                                                     lowerClip,
                                                                                     upperClip,
                                                                                     lowerSlope,
                                                                                     swishBeta,
                                                                                     eluAlpha,
                                                                                     softplusBeta);
    }

    // Ternary: only BINARY_SELECT, output = mask ? input0 : input1.
    template <typename OutputType, typename Input0Type, typename Input1Type, typename MaskType>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                 hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1,
                                 hipdnn_data_sdk::utilities::TensorBase<MaskType>& mask)
    {
        executeTernaryOperation<OutputType, Input0Type, Input1Type, MaskType>(
            operation, output, input0, input1, mask);
    }

    // Gen index: only GEN_INDEX
    template <typename OutputType>
    static void pointwiseCompute(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 const int64_t axis)
    {
        executeGenIndexOperation<OutputType>(operation, output, axis);
    }

    // Raw device pointers with run-time data types: the graph executor's path. The kernel for a
    // type combination is compiled by HipRTC the first time it is launched and cached after that;
    // a compile failure throws. The template overloads above are the same kernels with the types
    // fixed at compile time. Which type combinations a mode accepts is decided by the shared
    // pointwise rule (hipdnn_test_sdk reference_rules/PointwiseRules.hpp), not here.

    // Unary. The compute type is passed to the kernel as -DCOMPUTE_TYPE.
    static void computeUnary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                             hipdnn_flatbuffers_sdk::data_objects::DataType inputType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                             hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                             const void* inputPtr,
                             const std::vector<int64_t>& inputDims,
                             const std::vector<int64_t>& inputStrides,
                             void* outputPtr,
                             const std::vector<int64_t>& outputDims,
                             const std::vector<int64_t>& outputStrides,
                             float lowerClip = 0.f,
                             float upperClip = std::numeric_limits<float>::max(),
                             float lowerSlope = 0.f,
                             float swishBeta = 1.f,
                             float eluAlpha = 1.f,
                             float softplusBeta = 1.f);

    // Binary. The compute type is passed to the kernel as -DCOMPUTE_TYPE.
    static void computeBinary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                              hipdnn_flatbuffers_sdk::data_objects::DataType input0Type,
                              hipdnn_flatbuffers_sdk::data_objects::DataType input1Type,
                              hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                              hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
                              const void* input0Ptr,
                              const std::vector<int64_t>& input0Dims,
                              const std::vector<int64_t>& input0Strides,
                              const void* input1Ptr,
                              const std::vector<int64_t>& input1Dims,
                              const std::vector<int64_t>& input1Strides,
                              void* outputPtr,
                              const std::vector<int64_t>& outputDims,
                              const std::vector<int64_t>& outputStrides,
                              float lowerClip = 0.f,
                              float upperClip = std::numeric_limits<float>::max(),
                              float lowerSlope = 0.f,
                              float swishBeta = 1.f,
                              float eluAlpha = 1.f,
                              float softplusBeta = 1.f);

    // Ternary: only BINARY_SELECT, output = mask ? input0 : input1. Selection does not compute,
    // so the kernel gets a placeholder compute type.
    static void computeTernary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                               hipdnn_flatbuffers_sdk::data_objects::DataType input0Type,
                               hipdnn_flatbuffers_sdk::data_objects::DataType input1Type,
                               hipdnn_flatbuffers_sdk::data_objects::DataType maskType,
                               hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                               const void* input0Ptr,
                               const std::vector<int64_t>& input0Dims,
                               const std::vector<int64_t>& input0Strides,
                               const void* input1Ptr,
                               const std::vector<int64_t>& input1Dims,
                               const std::vector<int64_t>& input1Strides,
                               const void* maskPtr,
                               const std::vector<int64_t>& maskDims,
                               const std::vector<int64_t>& maskStrides,
                               void* outputPtr,
                               const std::vector<int64_t>& outputDims,
                               const std::vector<int64_t>& outputStrides);

    // Gen index: only GEN_INDEX. It does not compute, so the kernel gets a placeholder compute type.
    static void computeGenIndex(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                                void* outputPtr,
                                const std::vector<int64_t>& outputDims,
                                const std::vector<int64_t>& outputStrides,
                                int64_t axis);

private:
    template <typename OutputType, typename Input0Type, typename Input1Type, typename MaskType>
    static void
        executeTernaryOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1,
                                hipdnn_data_sdk::utilities::TensorBase<MaskType>& mask)
    {
        validateTernaryTensors<OutputType, Input0Type, Input1Type, MaskType>(
            output, input0, input1, mask);

        auto defines = detail::
            buildTernaryDefines<OutputType, Input0Type, Input1Type, MaskType, BLOCK_SIZE>();

        launchTernary(operation,
                      input0.memory().deviceData(),
                      input0.dims(),
                      input0.strides(),
                      input1.memory().deviceData(),
                      input1.dims(),
                      input1.strides(),
                      mask.memory().deviceData(),
                      mask.dims(),
                      mask.strides(),
                      output.memory().deviceData(),
                      output.dims(),
                      output.strides(),
                      defines);
        output.memory().markDeviceModified();
    }

    template <typename OutputType, typename InputType, typename ComputeType = double>
    static void executeUnaryOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                      hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                      hipdnn_data_sdk::utilities::TensorBase<InputType>& input)
    {
        validateTensors<OutputType, InputType, ComputeType>(output, input);

        auto defines = detail::buildUnaryDefines<OutputType, InputType, ComputeType, BLOCK_SIZE>();

        launchUnary(operation,
                    input.memory().deviceData(),
                    input.dims(),
                    input.strides(),
                    output.memory().deviceData(),
                    output.dims(),
                    output.strides(),

                    defines);
        output.memory().markDeviceModified();
    }

    template <typename OutputType, typename InputType, typename ComputeType = double>
    static void
        executeUnaryParamOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                   hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                   hipdnn_data_sdk::utilities::TensorBase<InputType>& input,
                                   const float lowerClip,
                                   const float upperClip,
                                   const float lowerSlope,
                                   const float swishBeta = float{1},
                                   const float eluAlpha = float{1},
                                   const float softplusBeta = float{1})
    {
        validateTensors<OutputType, InputType, ComputeType>(output, input);

        auto defines = detail::buildUnaryDefines<OutputType, InputType, ComputeType, BLOCK_SIZE>();

        launchUnary(operation,
                    input.memory().deviceData(),
                    input.dims(),
                    input.strides(),
                    output.memory().deviceData(),
                    output.dims(),
                    output.strides(),
                    defines,
                    lowerClip,
                    upperClip,
                    lowerSlope,
                    swishBeta,
                    eluAlpha,
                    softplusBeta);
        output.memory().markDeviceModified();
    }

    template <typename OutputType,
              typename Input0Type,
              typename Input1Type,
              typename ComputeType = double>
    static void
        executeBinaryOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                               hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                               hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                               hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1)

    {
        validateTensors<OutputType, Input0Type, Input1Type, ComputeType>(output, input0, input1);

        auto defines = detail::
            buildBinaryDefines<OutputType, Input0Type, Input1Type, ComputeType, BLOCK_SIZE>();

        launchBinary(operation,
                     input0.memory().deviceData(),
                     input0.dims(),
                     input0.strides(),
                     input1.memory().deviceData(),
                     input1.dims(),
                     input1.strides(),
                     output.memory().deviceData(),
                     output.dims(),
                     output.strides(),
                     defines);
        output.memory().markDeviceModified();
    }

    template <typename OutputType,
              typename Input0Type,
              typename Input1Type,
              typename ComputeType = double>
    static void
        executeBinaryParamOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                    hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                    hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                    hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1,
                                    const float lowerClip,
                                    const float upperClip,
                                    const float lowerSlope,
                                    const float swishBeta = float{1},
                                    const float eluAlpha = float{1},
                                    const float softplusBeta = float{1})
    {
        validateTensors<OutputType, Input0Type, Input1Type, ComputeType>(output, input0, input1);

        auto defines = detail::
            buildBinaryDefines<OutputType, Input0Type, Input1Type, ComputeType, BLOCK_SIZE>();

        launchBinary(operation,
                     input0.memory().deviceData(),
                     input0.dims(),
                     input0.strides(),
                     input1.memory().deviceData(),
                     input1.dims(),
                     input1.strides(),
                     output.memory().deviceData(),
                     output.dims(),
                     output.strides(),
                     defines,
                     lowerClip,
                     upperClip,
                     lowerSlope,
                     swishBeta,
                     eluAlpha,
                     softplusBeta);
        output.memory().markDeviceModified();
    }

    template <typename OutputType, typename ComputeType = double>
    static void
        executeGenIndexOperation(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                                 hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                 const int64_t axis)
    {
        validateTensors<OutputType, ComputeType>(output, axis);

        auto defines = detail::buildGenIndexDefines<OutputType, BLOCK_SIZE>();

        launchGenIndex(operation,
                       output.memory().deviceData(),
                       output.dims(),
                       output.strides(),
                       defines,
                       axis);
        output.memory().markDeviceModified();
    }

    // --- Validators ---

    template <class T>
    static constexpr bool IS_FP_DATA_TYPE = std::is_same_v<T, double> || std::is_same_v<T, float>
                                            || std::is_same_v<T, hipdnn_data_sdk::types::half>
                                            || std::is_same_v<T, hipdnn_data_sdk::types::bfloat16>
                                            || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
                                            || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>;

    // Binary operands and outputs may also be int32 or bool (CMP_GT takes int32 operands and
    // produces bool, as on the CPU). This only checks the types: which modes and type
    // combinations are accepted is decided by the shared pointwise rule and the plan builder.
    template <class T>
    static constexpr bool IS_SUPPORTED_DATA_TYPE
        = IS_FP_DATA_TYPE<T> || std::is_same_v<T, int32_t> || std::is_same_v<T, bool>;

    template <typename OutputType, typename Input0Type, typename Input1Type, typename MaskType>
    static void validateTernaryTensors(hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                       hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                       hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1,
                                       hipdnn_data_sdk::utilities::TensorBase<MaskType>& mask)
    {
        if(output.dims().size() > 5)
        {
            throw std::invalid_argument("Pointwise operations have a max dimension of 5");
        }

        const auto checkBroadcast = [&](const std::vector<int64_t>& dims, const char* name) {
            if(!hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(dims, output.dims()))
            {
                throw std::invalid_argument(
                    std::string("Pointwise operations require ") + name
                    + " tensor dimensions to be broadcastable to dimensions of output tensor.");
            }
        };
        checkBroadcast(input0.dims(), "input0");
        checkBroadcast(input1.dims(), "input1");
        checkBroadcast(mask.dims(), "mask");

        static_assert(IS_SUPPORTED_DATA_TYPE<Input0Type>,
                      "Ternary pointwise supports only double, float, half, bfloat16, fp8e4m3, "
                      "fp8e5m2, int32 and bool "
                      "input0 data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<Input1Type>,
                      "Ternary pointwise supports only double, float, half, bfloat16, fp8e4m3, "
                      "fp8e5m2, int32 and bool "
                      "input1 data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<OutputType>,
                      "Ternary pointwise supports only double, float, half, bfloat16, fp8e4m3, "
                      "fp8e5m2, int32 and bool "
                      "output data types.");
        static_assert(std::is_same_v<MaskType, bool>, "Ternary pointwise requires a bool mask.");
    }

    template <typename OutputType, typename InputType, typename ComputeType>
    static void validateTensors(hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                hipdnn_data_sdk::utilities::TensorBase<InputType>& input)
    {
        if(output.dims().size() > MAX_DIMS)
        {
            throw std::invalid_argument("Pointwise operations have a max dimension of "
                                        + std::to_string(MAX_DIMS));
        }

        if(!hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(input.dims(),
                                                                         output.dims()))
        {
            throw std::invalid_argument("Pointwise operations require input tensor dimensions "
                                        "to be broadcastable to dimensions of output tensor.");
        }

        static_assert(IS_SUPPORTED_DATA_TYPE<InputType>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool input data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<OutputType>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool output data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeType>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool compute data types.");
    }

    template <typename OutputType, typename Input0Type, typename Input1Type, typename ComputeType>
    static void validateTensors(hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                hipdnn_data_sdk::utilities::TensorBase<Input0Type>& input0,
                                hipdnn_data_sdk::utilities::TensorBase<Input1Type>& input1)
    {
        if(output.dims().size() > MAX_DIMS)
        {
            throw std::invalid_argument("Pointwise operations have a max dimension of "
                                        + std::to_string(MAX_DIMS));
        }

        if(!hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(input0.dims(),
                                                                         output.dims()))
        {
            throw std::invalid_argument("Pointwise operations require input0 tensor dimensions "
                                        "to be broadcastable to dimensions of output tensor.");
        }

        if(!hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(input1.dims(),
                                                                         output.dims()))
        {
            throw std::invalid_argument("Pointwise operations require input1 tensor dimensions "
                                        "to be broadcastable to dimensions of output tensor.");
        }
        static_assert(IS_SUPPORTED_DATA_TYPE<Input0Type>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool input0 data "
                      "types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<Input1Type>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool input1 data "
                      "types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<OutputType>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool output data "
                      "types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeType>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2, "
                      "int32 and bool "
                      "compute data types.");
    }

    template <typename OutputType, typename ComputeType>
    static void validateTensors(hipdnn_data_sdk::utilities::TensorBase<OutputType>& output,
                                const int64_t axis)
    {
        if(output.dims().size() > 5)
        {
            throw std::invalid_argument("Pointwise operations have a max dimension of 5");
        }

        if(axis < 0 || static_cast<size_t>(axis) >= output.dims().size())
        {
            throw std::runtime_error(
                "Pointwise GEN_INDEX axis is out of range for the output tensor");
        }

        static_assert(IS_SUPPORTED_DATA_TYPE<OutputType> && !std::is_same_v<OutputType, bool>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2 and "
                      "int32 output data types.");
        static_assert(IS_SUPPORTED_DATA_TYPE<ComputeType> && !std::is_same_v<ComputeType, bool>,
                      "Pointwise supports only double, float, half, bfloat16, fp8e4m3, fp8e5m2 and "
                      "int32 compute data types.");
    }

    // --- Kernel launchers (defined in GpuReferencePointwise.cpp) ---

    static void launchTernary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                              const void* input0Ptr,
                              const std::vector<int64_t>& input0Dims,
                              const std::vector<int64_t>& input0Strides,
                              const void* input1Ptr,
                              const std::vector<int64_t>& input1Dims,
                              const std::vector<int64_t>& input1Strides,
                              const void* maskPtr,
                              const std::vector<int64_t>& maskDims,
                              const std::vector<int64_t>& maskStrides,
                              void* outputPtr,
                              const std::vector<int64_t>& outputDims,
                              const std::vector<int64_t>& outputStrides,
                              std::vector<std::string>& defines);

    static void launchUnary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                            const void* inputPtr,
                            const std::vector<int64_t>& inputDims,
                            const std::vector<int64_t>& inputStrides,
                            void* outputPtr,
                            const std::vector<int64_t>& outputDims,
                            const std::vector<int64_t>& outputStrides,
                            std::vector<std::string>& defines,
                            float lowerClip = 0.f,
                            float upperClip = std::numeric_limits<float>::max(),
                            float lowerSlope = 0.f,
                            float swishBeta = 1.f,
                            float eluAlpha = 1.f,
                            float softplusBeta = 1.f);

    static void launchBinary(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                             const void* input0Ptr,
                             const std::vector<int64_t>& input0Dims,
                             const std::vector<int64_t>& input0Strides,
                             const void* input1Ptr,
                             const std::vector<int64_t>& input1Dims,
                             const std::vector<int64_t>& input1Strides,
                             void* outputPtr,
                             const std::vector<int64_t>& outputDims,
                             const std::vector<int64_t>& outputStrides,
                             std::vector<std::string>& defines,
                             float lowerClip = 0.f,
                             float upperClip = std::numeric_limits<float>::max(),
                             float lowerSlope = 0.f,
                             float swishBeta = 1.f,
                             float eluAlpha = 1.f,
                             float softplusBeta = 1.f);

    static void launchGenIndex(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
                               void* outputPtr,
                               const std::vector<int64_t>& outputDims,
                               const std::vector<int64_t>& outputStrides,
                               std::vector<std::string>& defines,
                               int64_t axis);
};

} // namespace hipdnn_gpu_ref
