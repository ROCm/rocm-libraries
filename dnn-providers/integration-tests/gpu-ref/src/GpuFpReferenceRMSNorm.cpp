// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hipdnn-gpu-ref/GpuFpReferenceRMSNorm.hpp>

#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefLaunch.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>

#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>
#include <vector>

namespace hipdnn_gpu_ref
{

namespace
{

// Shared argument and stride structs — single definition used by both host and device (HipRTC).
#include <GpuRefRMSNormArgs.h> // NOLINT(misc-include-cleaner)

inline void copyToInline(long long* dst, const int64_t* src, size_t count)
{
    for(size_t i = 0; i < count; ++i)
    {
        dst[i] = static_cast<long long>(src[i]);
    }
}

inline size_t appendToBuffer(long long* hostBuf, size_t offset, const int64_t* src, size_t count)
{
    for(size_t i = 0; i < count; ++i)
    {
        hostBuf[offset + i] = static_cast<long long>(src[i]);
    }
    return offset;
}

inline void computeCounts(const std::vector<int64_t>& inputDims,
                          size_t reductionStart,
                          int64_t& leadCount,
                          int64_t& redCount)
{
    leadCount = 1;
    for(size_t i = 0; i < reductionStart; ++i)
    {
        leadCount *= inputDims[i];
    }
    redCount = 1;
    for(size_t i = reductionStart; i < inputDims.size(); ++i)
    {
        redCount *= inputDims[i];
    }
}

} // namespace

// --- Kernel launchers ---

void GpuFpReferenceRMSNorm::launchFprop(const void* inputPtr,
                                        const std::vector<int64_t>& inputDims,
                                        const std::vector<int64_t>& inputStrides,
                                        const void* scalePtr,
                                        const std::vector<int64_t>& scaleDims,
                                        const std::vector<int64_t>& scaleStrides,
                                        void* outputPtr,
                                        const std::vector<int64_t>& outputStrides,
                                        const std::vector<std::string>& defines,
                                        void* invRmsPtr,
                                        const std::vector<int64_t>& invRmsStrides,
                                        const void* biasPtr,
                                        const std::vector<int64_t>& biasStrides,
                                        double epsilon)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel = compiler.getOrCompile("GpuRefRMSNormFwd.cpp", defines, "RMSNormFwdRef");

    const size_t reductionStart = detail::computeRMSNormReductionStart(inputDims, scaleDims);
    const size_t leadRank = reductionStart;
    const size_t redRank = inputDims.size() - reductionStart;

    int64_t leadCount = 1;
    int64_t redCount = 1;
    computeCounts(inputDims, reductionStart, leadCount, redCount);

    RMSNormFwdArgs args{};
    args.input = inputPtr;
    args.scale = scalePtr;
    args.bias = biasPtr;
    args.output = outputPtr;
    args.invRms = invRmsPtr;
    args.eps = epsilon;
    args.leadRank = static_cast<int>(leadRank);
    args.redRank = static_cast<int>(redRank);
    args.leadCount = static_cast<long long>(leadCount);
    args.redCount = static_cast<long long>(redCount);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(leadRank <= 8 && redRank <= 8)
    {
        copyToInline(args.leadDims, inputDims.data(), leadRank);
        copyToInline(args.redDims, inputDims.data() + leadRank, redRank);
        copyToInline(args.inputLeadStrides, inputStrides.data(), leadRank);
        copyToInline(args.inputRedStrides, inputStrides.data() + leadRank, redRank);
        copyToInline(args.outputLeadStrides, outputStrides.data(), leadRank);
        copyToInline(args.outputRedStrides, outputStrides.data() + leadRank, redRank);
        copyToInline(args.scaleRedStrides, scaleStrides.data() + leadRank, redRank);
        if(biasPtr != nullptr)
        {
            copyToInline(args.biasRedStrides, biasStrides.data() + leadRank, redRank);
        }
        if(invRmsPtr != nullptr)
        {
            copyToInline(args.invRmsLeadStrides, invRmsStrides.data(), leadRank);
        }
    }
    else
    {
        const size_t totalLongs = (leadRank * 4) + (redRank * 5);
        extMetadata.resize(totalLongs);
        long long* hostBuf = extMetadata.hostData();
        size_t offset = 0;

        const size_t leadDimsOff = appendToBuffer(hostBuf, offset, inputDims.data(), leadRank);
        offset += leadRank;
        const size_t redDimsOff
            = appendToBuffer(hostBuf, offset, inputDims.data() + leadRank, redRank);
        offset += redRank;
        const size_t inLOff = appendToBuffer(hostBuf, offset, inputStrides.data(), leadRank);
        offset += leadRank;
        const size_t inROff
            = appendToBuffer(hostBuf, offset, inputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t outLOff = appendToBuffer(hostBuf, offset, outputStrides.data(), leadRank);
        offset += leadRank;
        const size_t outROff
            = appendToBuffer(hostBuf, offset, outputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t scaleROff
            = appendToBuffer(hostBuf, offset, scaleStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t biasROff
            = biasPtr != nullptr
                  ? appendToBuffer(hostBuf, offset, biasStrides.data() + leadRank, redRank)
                  : 0;
        offset += redRank;
        const size_t invRmsLOff
            = invRmsPtr != nullptr ? appendToBuffer(hostBuf, offset, invRmsStrides.data(), leadRank)
                                   : 0;

        extMetadata.markHostModified();
        const auto* devBase = static_cast<const long long*>(extMetadata.deviceData());
        args.extLeadDims = devBase + leadDimsOff;
        args.extRedDims = devBase + redDimsOff;
        args.extInputLeadStrides = devBase + inLOff;
        args.extInputRedStrides = devBase + inROff;
        args.extOutputLeadStrides = devBase + outLOff;
        args.extOutputRedStrides = devBase + outROff;
        args.extScaleRedStrides = devBase + scaleROff;
        args.extBiasRedStrides = biasPtr != nullptr ? (devBase + biasROff) : nullptr;
        args.extInvRmsLeadStrides = invRmsPtr != nullptr ? (devBase + invRmsLOff) : nullptr;
    }

    detail::launchKernel1d(kernel.function(), leadCount, BLOCK_SIZE, &args, sizeof(args));
}

void GpuFpReferenceRMSNorm::launchDgrad(const void* gradOutputPtr,
                                        const std::vector<int64_t>& gradOutputStrides,
                                        const void* inputPtr,
                                        const std::vector<int64_t>& inputDims,
                                        const std::vector<int64_t>& inputStrides,
                                        const void* scalePtr,
                                        const std::vector<int64_t>& scaleDims,
                                        const std::vector<int64_t>& scaleStrides,
                                        const void* invRmsPtr,
                                        const std::vector<int64_t>& invRmsStrides,
                                        void* gradInputPtr,
                                        const std::vector<int64_t>& gradInputStrides,
                                        const std::vector<std::string>& defines)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefRMSNormBwd.cpp", defines, "RMSNormBwdDataRef");

    const size_t reductionStart = detail::computeRMSNormReductionStart(inputDims, scaleDims);
    const size_t leadRank = reductionStart;
    const size_t redRank = inputDims.size() - reductionStart;

    int64_t leadCount = 1;
    int64_t redCount = 1;
    computeCounts(inputDims, reductionStart, leadCount, redCount);

    RMSNormBwdArgs args{};
    args.gradOutput = gradOutputPtr;
    args.input = inputPtr;
    args.scale = scalePtr;
    args.invRms = invRmsPtr;
    args.gradInput = gradInputPtr;
    args.leadRank = static_cast<int>(leadRank);
    args.redRank = static_cast<int>(redRank);
    args.leadCount = static_cast<long long>(leadCount);
    args.redCount = static_cast<long long>(redCount);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(leadRank <= 8 && redRank <= 8)
    {
        copyToInline(args.leadDims, inputDims.data(), leadRank);
        copyToInline(args.redDims, inputDims.data() + leadRank, redRank);
        copyToInline(args.gradOutputLeadStrides, gradOutputStrides.data(), leadRank);
        copyToInline(args.gradOutputRedStrides, gradOutputStrides.data() + leadRank, redRank);
        copyToInline(args.inputLeadStrides, inputStrides.data(), leadRank);
        copyToInline(args.inputRedStrides, inputStrides.data() + leadRank, redRank);
        copyToInline(args.gradInputLeadStrides, gradInputStrides.data(), leadRank);
        copyToInline(args.gradInputRedStrides, gradInputStrides.data() + leadRank, redRank);
        copyToInline(args.scaleRedStrides, scaleStrides.data() + leadRank, redRank);
        copyToInline(args.invRmsLeadStrides, invRmsStrides.data(), leadRank);
    }
    else
    {
        const size_t totalLongs = (leadRank * 5) + (redRank * 5);
        extMetadata.resize(totalLongs);
        long long* hostBuf = extMetadata.hostData();
        size_t offset = 0;

        const size_t leadDimsOff = appendToBuffer(hostBuf, offset, inputDims.data(), leadRank);
        offset += leadRank;
        const size_t redDimsOff
            = appendToBuffer(hostBuf, offset, inputDims.data() + leadRank, redRank);
        offset += redRank;
        const size_t dyLOff = appendToBuffer(hostBuf, offset, gradOutputStrides.data(), leadRank);
        offset += leadRank;
        const size_t dyROff
            = appendToBuffer(hostBuf, offset, gradOutputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t xLOff = appendToBuffer(hostBuf, offset, inputStrides.data(), leadRank);
        offset += leadRank;
        const size_t xROff
            = appendToBuffer(hostBuf, offset, inputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t dxLOff = appendToBuffer(hostBuf, offset, gradInputStrides.data(), leadRank);
        offset += leadRank;
        const size_t dxROff
            = appendToBuffer(hostBuf, offset, gradInputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t scaleROff
            = appendToBuffer(hostBuf, offset, scaleStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t invRmsLOff = appendToBuffer(hostBuf, offset, invRmsStrides.data(), leadRank);

        extMetadata.markHostModified();
        const auto* devBase = static_cast<const long long*>(extMetadata.deviceData());
        args.extLeadDims = devBase + leadDimsOff;
        args.extRedDims = devBase + redDimsOff;
        args.extGradOutputLeadStrides = devBase + dyLOff;
        args.extGradOutputRedStrides = devBase + dyROff;
        args.extInputLeadStrides = devBase + xLOff;
        args.extInputRedStrides = devBase + xROff;
        args.extGradInputLeadStrides = devBase + dxLOff;
        args.extGradInputRedStrides = devBase + dxROff;
        args.extScaleRedStrides = devBase + scaleROff;
        args.extInvRmsLeadStrides = devBase + invRmsLOff;
    }

    detail::launchKernel1d(kernel.function(), leadCount, BLOCK_SIZE, &args, sizeof(args));
}

void GpuFpReferenceRMSNorm::launchWgrad(const void* gradOutputPtr,
                                        const std::vector<int64_t>& gradOutputStrides,
                                        const void* inputPtr,
                                        const std::vector<int64_t>& inputDims,
                                        const std::vector<int64_t>& inputStrides,
                                        const std::vector<int64_t>& scaleDims,
                                        const void* invRmsPtr,
                                        const std::vector<int64_t>& invRmsStrides,
                                        void* gradScalePtr,
                                        const std::vector<int64_t>& gradScaleStrides,
                                        const std::vector<std::string>& defines,
                                        void* gradBiasPtr,
                                        const std::vector<int64_t>& gradBiasStrides)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    const auto& kernel
        = compiler.getOrCompile("GpuRefRMSNormBwd.cpp", defines, "RMSNormBwdWeightBiasRef");

    const size_t reductionStart = detail::computeRMSNormReductionStart(inputDims, scaleDims);
    const size_t leadRank = reductionStart;
    const size_t redRank = inputDims.size() - reductionStart;

    int64_t leadCount = 1;
    int64_t redCount = 1;
    computeCounts(inputDims, reductionStart, leadCount, redCount);

    RMSNormBwdArgs args{};
    args.gradOutput = gradOutputPtr;
    args.input = inputPtr;
    args.invRms = invRmsPtr;
    args.gradScale = gradScalePtr;
    args.gradBias = gradBiasPtr;
    args.leadRank = static_cast<int>(leadRank);
    args.redRank = static_cast<int>(redRank);
    args.leadCount = static_cast<long long>(leadCount);
    args.redCount = static_cast<long long>(redCount);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(leadRank <= 8 && redRank <= 8)
    {
        copyToInline(args.leadDims, inputDims.data(), leadRank);
        copyToInline(args.redDims, inputDims.data() + leadRank, redRank);
        copyToInline(args.gradOutputLeadStrides, gradOutputStrides.data(), leadRank);
        copyToInline(args.gradOutputRedStrides, gradOutputStrides.data() + leadRank, redRank);
        copyToInline(args.inputLeadStrides, inputStrides.data(), leadRank);
        copyToInline(args.inputRedStrides, inputStrides.data() + leadRank, redRank);
        copyToInline(args.gradScaleRedStrides, gradScaleStrides.data() + leadRank, redRank);
        if(gradBiasPtr != nullptr)
        {
            copyToInline(args.gradBiasRedStrides, gradBiasStrides.data() + leadRank, redRank);
        }
        copyToInline(args.invRmsLeadStrides, invRmsStrides.data(), leadRank);
    }
    else
    {
        const size_t totalLongs = (leadRank * 4) + (redRank * 5);
        extMetadata.resize(totalLongs);
        long long* hostBuf = extMetadata.hostData();
        size_t offset = 0;

        const size_t leadDimsOff = appendToBuffer(hostBuf, offset, inputDims.data(), leadRank);
        offset += leadRank;
        const size_t redDimsOff
            = appendToBuffer(hostBuf, offset, inputDims.data() + leadRank, redRank);
        offset += redRank;
        const size_t dyLOff = appendToBuffer(hostBuf, offset, gradOutputStrides.data(), leadRank);
        offset += leadRank;
        const size_t dyROff
            = appendToBuffer(hostBuf, offset, gradOutputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t xLOff = appendToBuffer(hostBuf, offset, inputStrides.data(), leadRank);
        offset += leadRank;
        const size_t xROff
            = appendToBuffer(hostBuf, offset, inputStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t dscaleROff
            = appendToBuffer(hostBuf, offset, gradScaleStrides.data() + leadRank, redRank);
        offset += redRank;
        const size_t dbiasROff
            = gradBiasPtr != nullptr
                  ? appendToBuffer(hostBuf, offset, gradBiasStrides.data() + leadRank, redRank)
                  : 0;
        offset += redRank;
        const size_t invRmsLOff = appendToBuffer(hostBuf, offset, invRmsStrides.data(), leadRank);

        extMetadata.markHostModified();
        const auto* devBase = static_cast<const long long*>(extMetadata.deviceData());
        args.extLeadDims = devBase + leadDimsOff;
        args.extRedDims = devBase + redDimsOff;
        args.extGradOutputLeadStrides = devBase + dyLOff;
        args.extGradOutputRedStrides = devBase + dyROff;
        args.extInputLeadStrides = devBase + xLOff;
        args.extInputRedStrides = devBase + xROff;
        args.extGradScaleRedStrides = devBase + dscaleROff;
        args.extGradBiasRedStrides = gradBiasPtr != nullptr ? (devBase + dbiasROff) : nullptr;
        args.extInvRmsLeadStrides = devBase + invRmsLOff;
    }

    detail::launchKernel1d(kernel.function(),
                           (redCount + BLOCK_SIZE - 1) / BLOCK_SIZE,
                           BLOCK_SIZE,
                           &args,
                           sizeof(args));
}

} // namespace hipdnn_gpu_ref
