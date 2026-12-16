// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn-gpu-ref/GpuFpReferenceReduction.hpp>

#include <hipdnn-gpu-ref/detail/GpuRefHelpers.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>

#include <cstdint>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace
{

// Shared argument and stride structs — single definition used by both host and device (HipRTC).
#include <GpuRefReductionArgs.h> // NOLINT(misc-include-cleaner)

} // namespace

// --- Kernel launchers ---

void GpuFpReferenceReduction::launchReduction(
    hipdnn_flatbuffers_sdk::data_objects::ReductionMode mode,
    const void* inputPtr,
    const std::vector<int64_t>& inputDims,
    const std::vector<int64_t>& inputStrides,
    void* outputPtr,
    const std::vector<int64_t>& outputDims,
    const std::vector<int64_t>& outputStrides,
    std::vector<std::string>& defines)
{
    ReductionMode reductionMode;
    switch(mode)
    {
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::ADD:
        reductionMode = ReductionMode::ADD;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::AVG:
        reductionMode = ReductionMode::AVG;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::AMAX:
        reductionMode = ReductionMode::AMAX;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::NORM1:
        reductionMode = ReductionMode::NORM1;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::NORM2:
        reductionMode = ReductionMode::NORM2;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MUL:
        reductionMode = ReductionMode::MUL;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MUL_NO_ZEROS:
        reductionMode = ReductionMode::MUL_NO_ZEROS;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MIN_OP:
        reductionMode = ReductionMode::MIN_OP;
        break;
    case hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MAX_OP:
        reductionMode = ReductionMode::MAX_OP;
        break;
    default:
        throw std::invalid_argument("Unsupported reduction mode: "
                                    + std::to_string(static_cast<int>(mode)));
    }
    defines.emplace_back(std::string("-DMODE=") + std::to_string(static_cast<int>(reductionMode)));

    const size_t numDims = inputDims.size();
    if(numDims == 0 || outputDims.size() != numDims || inputStrides.size() != numDims
       || outputStrides.size() != numDims)
    {
        throw std::invalid_argument(
            "Reduction requires matching non-empty dimension and stride ranks");
    }

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel = compiler.getOrCompile("GpuRefReduction.cpp", defines, "ReductionRef");

    ReductionArgs args{};
    args.input = inputPtr;
    args.output = outputPtr;
    args.numDims = static_cast<int>(numDims);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    long long* inStridesDst = args.inputStrides;
    long long* outStridesDst = args.outputStrides;
    long long* outLogicalStridesDst = args.outputLogicalStrides;
    long long* redAxesDst = args.reductionDomainAxes;
    long long* redStridesDst = args.reductionDomainStride;

    if(numDims > 8)
    {
        extMetadata.resize(5 * numDims);
        long long* hostBuf = extMetadata.hostData();
        inStridesDst = hostBuf + (0 * numDims);
        outStridesDst = hostBuf + (1 * numDims);
        outLogicalStridesDst = hostBuf + (2 * numDims);
        redAxesDst = hostBuf + (3 * numDims);
        redStridesDst = hostBuf + (4 * numDims);
    }

    for(size_t i = 0; i < numDims; ++i)
    {
        inStridesDst[i] = static_cast<long long>(inputStrides[i]);
        outStridesDst[i] = static_cast<long long>(outputStrides[i]);
    }

    // Compute the output logical strides for unflattening the output index in the kernel
    outLogicalStridesDst[numDims - 1] = 1;
    for(size_t i = numDims - 1; i > 0; --i)
    {
        outLogicalStridesDst[i - 1]
            = outLogicalStridesDst[i] * static_cast<long long>(outputDims[i]);
    }

    // Compute the reduction domain axes, strides and size based on the input and output dimensions
    std::vector<long long> reductionDomainShape;
    reductionDomainShape.reserve(numDims);
    long long reductionDomainSize = 1;
    long long reductionRank = 0;
    for(size_t i = 0; i < numDims; ++i)
    {
        if(outputDims[i] == 1 && inputDims[i] > 1)
        {
            redAxesDst[reductionRank] = static_cast<long long>(i);
            reductionDomainShape.push_back(static_cast<long long>(inputDims[i]));
            reductionDomainSize *= static_cast<long long>(inputDims[i]);
            ++reductionRank;
        }
    }
    args.reductionRank = reductionRank;
    args.reductionDomainSize = reductionDomainSize;

    if(reductionRank > 0)
    {
        redStridesDst[reductionRank - 1] = 1;
        for(long long i = reductionRank - 2; i >= 0; --i)
        {
            redStridesDst[i]
                = redStridesDst[i + 1] * reductionDomainShape[static_cast<size_t>(i) + 1];
        }
    }

    if(numDims > 8)
    {
        extMetadata.markHostModified();
        const auto* devPtr = static_cast<const long long*>(extMetadata.deviceData());
        args.extInputStrides = devPtr + (0 * numDims);

        args.extOutputStrides = devPtr + (1 * numDims);
        args.extOutputLogicalStrides = devPtr + (2 * numDims);
        args.extReductionDomainAxes = devPtr + (3 * numDims);
        args.extReductionDomainStride = devPtr + (4 * numDims);
    }

    const int64_t outputCount = detail::elementCount(outputDims);
    if(outputCount <= 0 || reductionDomainSize <= 0)
    {
        throw std::invalid_argument(
            "Reduction requires positive output and reduction domain sizes");
    }

    args.outputCount = static_cast<long long>(outputCount);
    detail::launchKernel1d(
        kernel.function(), detail::cappedGridBlocks(outputCount), BLOCK_SIZE, &args, sizeof(args));
}

} // namespace hipdnn_gpu_ref
