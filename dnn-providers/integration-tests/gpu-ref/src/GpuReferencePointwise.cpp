// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#include <cstring>
#include <hipdnn-gpu-ref/GpuReferencePointwise.hpp>

#include <hipdnn-gpu-ref/detail/GpuRefHelpers.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>

#include <cstdint>
#include <hip/hip_runtime.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{
namespace
{

// For each input tensor, compute broadcast-aware strides to enable each thread in the HIP kernel
// execution grid can to load the correct input element.
// Broadcasting rules:
// 1. Dimensions are compared from right to left
// 2. Two dimensions are compatible if they are equal or input is 1 (output needs to be max size)
// 3. The input can have fewer dimensions than output (implicit leading 1s)
std::vector<int64_t> makeBroadcastStrides(const std::vector<int64_t>& inputDims,
                                          const std::vector<int64_t>& inputStrides,
                                          const std::vector<int64_t>& outputDims)
{
    std::vector<int64_t> bcastStrides(outputDims.size(), 0);
    const size_t offset = outputDims.size() - inputDims.size(); // right-align
    for(size_t i = 0; i < inputDims.size(); ++i)
    {
        bcastStrides[offset + i] = (inputDims[i] == 1) ? 0 : inputStrides[i];
    }
    return bcastStrides;
}

// The run-time typed entry points check what the template ones check at compile time: the output
// rank the kernels address, that every input broadcasts to the output, and that the compute type is
// one the kernels do arithmetic in.
void checkLaunch(const std::vector<int64_t>& outputDims,
                 std::initializer_list<const std::vector<int64_t>*> inputDims)
{
    if(outputDims.size() > GpuReferencePointwise::MAX_DIMS)
    {
        throw std::invalid_argument("Pointwise operations have a max dimension of "
                                    + std::to_string(GpuReferencePointwise::MAX_DIMS));
    }
    for(const auto* dims : inputDims)
    {
        if(!hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(*dims, outputDims))
        {
            throw std::invalid_argument("Pointwise operations require input tensor dimensions "
                                        "to be broadcastable to dimensions of output tensor.");
        }
    }
}

void checkComputeType(hipdnn_flatbuffers_sdk::data_objects::DataType computeType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(computeType != DataType::FLOAT && computeType != DataType::DOUBLE
       && computeType != DataType::HALF && computeType != DataType::BFLOAT16)
    {
        throw std::invalid_argument(
            std::string("Pointwise supports only double, float, half, and bfloat16 compute data "
                        "types, got ")
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(computeType));
    }
}

} // namespace

// --- Kernel launchers ---

void GpuReferencePointwise::launchUnary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
    const void* inputPtr,
    const std::vector<int64_t>& inputDims,
    const std::vector<int64_t>& inputStrides,
    void* outputPtr,
    const std::vector<int64_t>& outputDims,
    const std::vector<int64_t>& outputStrides,
    std::vector<std::string>& defines,
    const float lowerClip,
    const float upperClip,
    const float lowerSlope,
    const float swishBeta,
    const float eluAlpha,
    const float softplusBeta)
{
    int opCode;
    switch(operation)
    {
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::IDENTITY:
        opCode = detail::POINTWISE_UNARY_OP_IDENTITY;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ABS:
        opCode = detail::POINTWISE_UNARY_OP_ABS;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::NEG:
        opCode = detail::POINTWISE_UNARY_OP_NEG;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_FWD:
        opCode = detail::POINTWISE_UNARY_OP_RELU_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SIGMOID_FWD:
        opCode = detail::POINTWISE_UNARY_OP_SIGMOID_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::TANH_FWD:
        opCode = detail::POINTWISE_UNARY_OP_TANH_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_FWD:
        opCode = detail::POINTWISE_UNARY_OP_GELU_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_FWD:
        opCode = detail::POINTWISE_UNARY_OP_GELU_APPROX_TANH_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SWISH_FWD:
        opCode = detail::POINTWISE_UNARY_OP_SWISH_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::EXP:
        opCode = detail::POINTWISE_UNARY_OP_EXP;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::LOG:
        opCode = detail::POINTWISE_UNARY_OP_LOG;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SQRT:
        opCode = detail::POINTWISE_UNARY_OP_SQRT;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RSQRT:
        opCode = detail::POINTWISE_UNARY_OP_RSQRT;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RECIPROCAL:
        opCode = detail::POINTWISE_UNARY_OP_RECIPROCAL;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SIN:
        opCode = detail::POINTWISE_UNARY_OP_SIN;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::TAN:
        opCode = detail::POINTWISE_UNARY_OP_TAN;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ERF:
        opCode = detail::POINTWISE_UNARY_OP_ERF;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CEIL:
        opCode = detail::POINTWISE_UNARY_OP_CEIL;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::FLOOR:
        opCode = detail::POINTWISE_UNARY_OP_FLOOR;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ELU_FWD:
        opCode = detail::POINTWISE_UNARY_OP_ELU_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SOFTPLUS_FWD:
        opCode = detail::POINTWISE_UNARY_OP_SOFTPLUS_FWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::LOGICAL_NOT:
        opCode = detail::POINTWISE_UNARY_OP_LOGICAL_NOT;
        break;
    default:
        throw std::invalid_argument("Unsupported unary pointwise operation: "
                                    + std::to_string(static_cast<int>(operation)));
    }
    defines.emplace_back(std::string("-DOP=") + std::to_string(opCode));

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefPointwiseUnary.cpp", defines, "PointwiseUnaryRef");

    // Use output dims to calculate launch grid dimensions due to broadcasting rules
    const int64_t numElements = detail::elementCount(outputDims);
    int64_t numBlocks = numElements / GpuReferencePointwise::BLOCK_SIZE;
    numBlocks += (numElements % GpuReferencePointwise::BLOCK_SIZE == 0) ? 0 : 1;

    // Calculate the strides to access input elements at
    auto broadCastStrides = makeBroadcastStrides(inputDims, inputStrides, outputDims);

    detail::PointwiseUnaryArgs args{};
    args.input = inputPtr;
    args.output = outputPtr;
    args.size = numElements;
    args.nDim = static_cast<int>(outputDims.size());
    std::memcpy(args.outputDims, outputDims.data(), outputDims.size() * sizeof(int64_t));
    std::memcpy(
        args.inputStrides, broadCastStrides.data(), broadCastStrides.size() * sizeof(int64_t));
    std::memcpy(args.outputStrides, outputStrides.data(), outputStrides.size() * sizeof(int64_t));
    args.lowerClip = lowerClip;
    args.lowerSlope = lowerSlope;
    args.upperClip = upperClip;
    args.swishBeta = swishBeta;
    args.eluAlpha = eluAlpha;
    args.softplusBeta = softplusBeta;

    detail::launchKernel1d(kernel.function(), numBlocks, BLOCK_SIZE, &args, sizeof(args));
}

void GpuReferencePointwise::launchBinary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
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
    const float lowerClip,
    const float upperClip,
    const float lowerSlope,
    const float swishBeta,
    const float eluAlpha,
    const float softplusBeta)
{
    int opCode;
    switch(operation)
    {
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD:
        opCode = detail::POINTWISE_BINARY_OP_ADD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SUB:
        opCode = detail::POINTWISE_BINARY_OP_SUB;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::MUL:
        opCode = detail::POINTWISE_BINARY_OP_MUL;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SIGMOID_BWD:
        opCode = detail::POINTWISE_BINARY_OP_SIGMOID_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::TANH_BWD:
        opCode = detail::POINTWISE_BINARY_OP_TANH_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::RELU_BWD:
        opCode = detail::POINTWISE_BINARY_OP_RELU_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::MAX_OP:
        opCode = detail::POINTWISE_BINARY_OP_MAX;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::MIN_OP:
        opCode = detail::POINTWISE_BINARY_OP_MIN;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_GT:
        opCode = detail::POINTWISE_BINARY_OP_CMP_GT;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::DIV:
        opCode = detail::POINTWISE_BINARY_OP_DIV;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ADD_SQUARE:
        opCode = detail::POINTWISE_BINARY_OP_ADD_SQUARE;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_EQ:
        opCode = detail::POINTWISE_BINARY_OP_CMP_EQ;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_GE:
        opCode = detail::POINTWISE_BINARY_OP_CMP_GE;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_LE:
        opCode = detail::POINTWISE_BINARY_OP_CMP_LE;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_LT:
        opCode = detail::POINTWISE_BINARY_OP_CMP_LT;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::CMP_NEQ:
        opCode = detail::POINTWISE_BINARY_OP_CMP_NEQ;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::LOGICAL_AND:
        opCode = detail::POINTWISE_BINARY_OP_LOGICAL_AND;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::LOGICAL_OR:
        opCode = detail::POINTWISE_BINARY_OP_LOGICAL_OR;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_BWD:
        opCode = detail::POINTWISE_BINARY_OP_GELU_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GELU_APPROX_TANH_BWD:
        opCode = detail::POINTWISE_BINARY_OP_GELU_APPROX_TANH_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SWISH_BWD:
        opCode = detail::POINTWISE_BINARY_OP_SWISH_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ELU_BWD:
        opCode = detail::POINTWISE_BINARY_OP_ELU_BWD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::SOFTPLUS_BWD:
        opCode = detail::POINTWISE_BINARY_OP_SOFTPLUS_BWD;
        break;
    default:
        throw std::invalid_argument("Unsupported binary pointwise operation: "
                                    + std::to_string(static_cast<int>(operation)));
    }
    defines.emplace_back(std::string("-DOP=") + std::to_string(opCode));
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefPointwiseBinary.cpp", defines, "PointwiseBinaryRef");

    // Use output dims to calculate launch grid dimensions due to broadcasting rules
    const int64_t numElements = detail::elementCount(outputDims);
    int64_t numBlocks = numElements / GpuReferencePointwise::BLOCK_SIZE;
    numBlocks += (numElements % GpuReferencePointwise::BLOCK_SIZE == 0) ? 0 : 1;

    // Calculate the strides to access input elements at
    auto broadCast0Strides = makeBroadcastStrides(input0Dims, input0Strides, outputDims);
    auto broadCast1Strides = makeBroadcastStrides(input1Dims, input1Strides, outputDims);

    detail::PointwiseBinaryArgs args{};
    args.input0 = input0Ptr;
    args.input1 = input1Ptr;
    args.output = outputPtr;
    args.size = numElements;
    args.nDim = static_cast<int>(outputDims.size());
    std::memcpy(args.outputDims, outputDims.data(), outputDims.size() * sizeof(int64_t));
    std::memcpy(
        args.input0Strides, broadCast0Strides.data(), broadCast0Strides.size() * sizeof(int64_t));
    std::memcpy(
        args.input1Strides, broadCast1Strides.data(), broadCast1Strides.size() * sizeof(int64_t));
    std::memcpy(args.outputStrides, outputStrides.data(), outputStrides.size() * sizeof(int64_t));
    args.lowerClip = lowerClip;
    args.lowerSlope = lowerSlope;
    args.upperClip = upperClip;
    args.swishBeta = swishBeta;
    args.eluAlpha = eluAlpha;
    args.softplusBeta = softplusBeta;

    detail::launchKernel1d(kernel.function(), numBlocks, BLOCK_SIZE, &args, sizeof(args));
}

void GpuReferencePointwise::launchTernary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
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
    std::vector<std::string>& defines)
{
    int opCode;
    switch(operation)
    {
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::BINARY_SELECT:
        opCode = detail::POINTWISE_TERNARY_OP_BINARY_SELECT;
        break;
    default:
        throw std::invalid_argument("Unsupported ternary pointwise operation: "
                                    + std::to_string(static_cast<int>(operation)));
    }
    defines.emplace_back(std::string("-DOP=") + std::to_string(opCode));
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefPointwiseTernary.cpp", defines, "PointwiseTernaryRef");

    // Use output dims to calculate launch grid dimensions due to broadcasting rules
    const int64_t numElements
        = std::accumulate(outputDims.begin(), outputDims.end(), int64_t{1}, std::multiplies<>());
    int64_t numBlocks = numElements / GpuReferencePointwise::BLOCK_SIZE;
    numBlocks += (numElements % GpuReferencePointwise::BLOCK_SIZE == 0) ? 0 : 1;

    auto broadCast0Strides = makeBroadcastStrides(input0Dims, input0Strides, outputDims);
    auto broadCast1Strides = makeBroadcastStrides(input1Dims, input1Strides, outputDims);
    auto broadCastMaskStrides = makeBroadcastStrides(maskDims, maskStrides, outputDims);

    detail::PointwiseTernaryArgs args{};
    args.input0 = input0Ptr;
    args.input1 = input1Ptr;
    args.mask = maskPtr;
    args.output = outputPtr;
    args.size = numElements;
    args.nDim = static_cast<int>(outputDims.size());
    std::memcpy(args.outputDims, outputDims.data(), outputDims.size() * sizeof(int64_t));
    std::memcpy(
        args.input0Strides, broadCast0Strides.data(), broadCast0Strides.size() * sizeof(int64_t));
    std::memcpy(
        args.input1Strides, broadCast1Strides.data(), broadCast1Strides.size() * sizeof(int64_t));
    std::memcpy(args.maskStrides,
                broadCastMaskStrides.data(),
                broadCastMaskStrides.size() * sizeof(int64_t));
    std::memcpy(args.outputStrides, outputStrides.data(), outputStrides.size() * sizeof(int64_t));

    detail::launchKernel1d(kernel.function(), numBlocks, BLOCK_SIZE, &args, sizeof(args));
}

void GpuReferencePointwise::launchGenIndex(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
    void* outputPtr,
    const std::vector<int64_t>& outputDims,
    const std::vector<int64_t>& outputStrides,
    std::vector<std::string>& defines,
    const int64_t axis)
{
    int opCode;
    switch(operation)
    {
    case hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GEN_INDEX:
        opCode = detail::POINTWISE_GEN_INDEX_OP;
        break;
    default:
        throw std::invalid_argument("Unsupported gen index pointwise operation: "
                                    + std::to_string(static_cast<int>(operation)));
    }
    defines.emplace_back(std::string("-DOP=") + std::to_string(opCode));
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefPointwiseGenIndex.cpp", defines, "PointwiseGenIndexRef");

    const int64_t numElements = detail::elementCount(outputDims);
    int64_t numBlocks = numElements / GpuReferencePointwise::BLOCK_SIZE;
    numBlocks += (numElements % GpuReferencePointwise::BLOCK_SIZE == 0) ? 0 : 1;

    detail::PointwiseGenIndexArgs args{};
    args.output = outputPtr;
    args.size = numElements;
    args.nDim = static_cast<int>(outputDims.size());
    std::memcpy(args.outputDims, outputDims.data(), outputDims.size() * sizeof(int64_t));
    std::memcpy(args.outputStrides, outputStrides.data(), outputStrides.size() * sizeof(int64_t));
    args.axis = axis;

    detail::launchKernel1d(kernel.function(), numBlocks, BLOCK_SIZE, &args, sizeof(args));
}

// --- Run-time typed entry points ---

void GpuReferencePointwise::computeUnary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
    hipdnn_flatbuffers_sdk::data_objects::DataType inputType,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType,
    const void* inputPtr,
    const std::vector<int64_t>& inputDims,
    const std::vector<int64_t>& inputStrides,
    void* outputPtr,
    const std::vector<int64_t>& outputDims,
    const std::vector<int64_t>& outputStrides,
    const float lowerClip,
    const float upperClip,
    const float lowerSlope,
    const float swishBeta,
    const float eluAlpha,
    const float softplusBeta)
{
    checkLaunch(outputDims, {&inputDims});
    checkComputeType(computeType);

    auto defines = detail::buildUnaryDefines(outputType, inputType, computeType, BLOCK_SIZE);

    launchUnary(operation,
                inputPtr,
                inputDims,
                inputStrides,
                outputPtr,
                outputDims,
                outputStrides,
                defines,
                lowerClip,
                upperClip,
                lowerSlope,
                swishBeta,
                eluAlpha,
                softplusBeta);
}

void GpuReferencePointwise::computeBinary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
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
    const float lowerClip,
    const float upperClip,
    const float lowerSlope,
    const float swishBeta,
    const float eluAlpha,
    const float softplusBeta)
{
    checkLaunch(outputDims, {&input0Dims, &input1Dims});
    checkComputeType(computeType);

    auto defines
        = detail::buildBinaryDefines(outputType, input0Type, input1Type, computeType, BLOCK_SIZE);

    launchBinary(operation,
                 input0Ptr,
                 input0Dims,
                 input0Strides,
                 input1Ptr,
                 input1Dims,
                 input1Strides,
                 outputPtr,
                 outputDims,
                 outputStrides,
                 defines,
                 lowerClip,
                 upperClip,
                 lowerSlope,
                 swishBeta,
                 eluAlpha,
                 softplusBeta);
}

void GpuReferencePointwise::computeTernary(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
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
    const std::vector<int64_t>& outputStrides)
{
    checkLaunch(outputDims, {&input0Dims, &input1Dims, &maskDims});

    auto defines
        = detail::buildTernaryDefines(outputType, input0Type, input1Type, maskType, BLOCK_SIZE);

    launchTernary(operation,
                  input0Ptr,
                  input0Dims,
                  input0Strides,
                  input1Ptr,
                  input1Dims,
                  input1Strides,
                  maskPtr,
                  maskDims,
                  maskStrides,
                  outputPtr,
                  outputDims,
                  outputStrides,
                  defines);
}

void GpuReferencePointwise::computeGenIndex(
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode operation,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    void* outputPtr,
    const std::vector<int64_t>& outputDims,
    const std::vector<int64_t>& outputStrides,
    const int64_t axis)
{
    checkLaunch(outputDims, {});
    if(axis < 0 || static_cast<size_t>(axis) >= outputDims.size())
    {
        throw std::runtime_error("Pointwise GEN_INDEX axis is out of range for the output tensor");
    }

    auto defines = detail::buildGenIndexDefines(outputType, BLOCK_SIZE);

    launchGenIndex(operation, outputPtr, outputDims, outputStrides, defines, axis);
}

} // namespace hipdnn_gpu_ref
