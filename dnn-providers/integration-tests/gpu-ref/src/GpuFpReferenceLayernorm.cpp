// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuFpReferenceLayernorm.hpp>

#include "hipdnn-gpu-ref/detail/GpuRefHelpers.hpp"
#include "hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp"
#include "hipdnn-gpu-ref/detail/GpuRefLaunch.hpp"
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>

#include <algorithm>
#include <cstring>

namespace hipdnn_gpu_ref
{

namespace
{

// Shared argument and stride structs — single definition used by both host and device (HipRTC).
#include <GpuRefLayernormArgs.h> // NOLINT(misc-include-cleaner)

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

} // namespace

void GpuFpReferenceLayernorm::launchFprop(const void* xPtr,
                                          const std::vector<int64_t>& xDims,
                                          const std::vector<int64_t>& xStrides,
                                          const void* scalePtr,
                                          const std::vector<int64_t>& scaleStrides,
                                          const void* biasPtr,
                                          const std::vector<int64_t>& biasStrides,
                                          void* yPtr,
                                          const std::vector<int64_t>& yStrides,
                                          void* meanPtr,
                                          const std::vector<int64_t>& meanStrides,
                                          void* rstdPtr,
                                          const std::vector<int64_t>& rstdStrides,
                                          const int64_t normalizedDimCount,
                                          const std::vector<std::string>& defines,
                                          const int64_t localSize,
                                          const double epsilon)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefLayernormFwd.cpp", defines, "LayernormFwdRef");

    const size_t nDims = xDims.size();
    const auto normRank = static_cast<size_t>(normalizedDimCount);
    const size_t batchRank = nDims - normRank;

    int64_t batchCount = 1;
    for(size_t i = 0; i < batchRank; ++i)
    {
        batchCount *= xDims[i];
    }
    int64_t normCount = 1;
    for(size_t i = batchRank; i < nDims; ++i)
    {
        normCount *= xDims[i];
    }

    LayernormFwdArgs args{};
    args.x = xPtr;
    args.scale = scalePtr;
    args.bias = biasPtr;
    args.y = yPtr;
    args.mean = meanPtr;
    args.rstd = rstdPtr;
    args.epsilon = epsilon;
    args.batchRank = static_cast<int>(batchRank);
    args.normRank = static_cast<int>(normRank);
    args.batchCount = static_cast<long long>(batchCount);
    args.normCount = static_cast<long long>(normCount);

    const int64_t* scaleTrailStrides
        = scalePtr != nullptr ? (scaleStrides.data() + (scaleStrides.size() - normRank)) : nullptr;
    const int64_t* biasTrailStrides
        = biasPtr != nullptr ? (biasStrides.data() + (biasStrides.size() - normRank)) : nullptr;
    const int64_t* meanLeadStrides = meanPtr != nullptr ? meanStrides.data() : nullptr;
    const int64_t* rstdLeadStrides = rstdPtr != nullptr ? rstdStrides.data() : nullptr;

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(batchRank <= 8 && normRank <= 8)
    {
        copyToInline(args.batchDims, xDims.data(), batchRank);
        copyToInline(args.normDims, xDims.data() + batchRank, normRank);
        copyToInline(args.xBatchStrides, xStrides.data(), batchRank);
        copyToInline(args.xNormStrides, xStrides.data() + batchRank, normRank);
        copyToInline(args.yBatchStrides, yStrides.data(), batchRank);
        copyToInline(args.yNormStrides, yStrides.data() + batchRank, normRank);
        if(scaleTrailStrides != nullptr)
        {
            copyToInline(args.scaleNormStrides, scaleTrailStrides, normRank);
        }
        if(biasTrailStrides != nullptr)
        {
            copyToInline(args.biasNormStrides, biasTrailStrides, normRank);
        }
        if(meanLeadStrides != nullptr)
        {
            copyToInline(args.meanBatchStrides, meanLeadStrides, batchRank);
        }
        if(rstdLeadStrides != nullptr)
        {
            copyToInline(args.rstdBatchStrides, rstdLeadStrides, batchRank);
        }
    }
    else
    {
        const size_t totalLongs = (batchRank * 5) + (normRank * 5);
        extMetadata.resize(totalLongs);
        long long* hostBuf = extMetadata.hostData();
        size_t offset = 0;

        const size_t batchDimsOff = appendToBuffer(hostBuf, offset, xDims.data(), batchRank);
        offset += batchRank;
        const size_t normDimsOff
            = appendToBuffer(hostBuf, offset, xDims.data() + batchRank, normRank);
        offset += normRank;
        const size_t xBOff = appendToBuffer(hostBuf, offset, xStrides.data(), batchRank);
        offset += batchRank;
        const size_t xNOff = appendToBuffer(hostBuf, offset, xStrides.data() + batchRank, normRank);
        offset += normRank;
        const size_t yBOff = appendToBuffer(hostBuf, offset, yStrides.data(), batchRank);
        offset += batchRank;
        const size_t yNOff = appendToBuffer(hostBuf, offset, yStrides.data() + batchRank, normRank);
        offset += normRank;
        const size_t scaleNOff = scaleTrailStrides != nullptr
                                     ? appendToBuffer(hostBuf, offset, scaleTrailStrides, normRank)
                                     : 0;
        offset += normRank;
        const size_t biasNOff = biasTrailStrides != nullptr
                                    ? appendToBuffer(hostBuf, offset, biasTrailStrides, normRank)
                                    : 0;
        offset += normRank;
        const size_t meanBOff = meanLeadStrides != nullptr
                                    ? appendToBuffer(hostBuf, offset, meanLeadStrides, batchRank)
                                    : 0;
        offset += batchRank;
        const size_t rstdBOff = rstdLeadStrides != nullptr
                                    ? appendToBuffer(hostBuf, offset, rstdLeadStrides, batchRank)
                                    : 0;

        extMetadata.markHostModified();
        const auto* devBase = static_cast<const long long*>(extMetadata.deviceData());
        args.extBatchDims = devBase + batchDimsOff;
        args.extNormDims = devBase + normDimsOff;
        args.extXBatchStrides = devBase + xBOff;
        args.extXNormStrides = devBase + xNOff;
        args.extYBatchStrides = devBase + yBOff;
        args.extYNormStrides = devBase + yNOff;
        args.extScaleNormStrides = scaleTrailStrides != nullptr ? (devBase + scaleNOff) : nullptr;
        args.extBiasNormStrides = biasTrailStrides != nullptr ? (devBase + biasNOff) : nullptr;
        args.extMeanBatchStrides = meanLeadStrides != nullptr ? (devBase + meanBOff) : nullptr;
        args.extRstdBatchStrides = rstdLeadStrides != nullptr ? (devBase + rstdBOff) : nullptr;
    }

    detail::launchKernel1d(
        kernel.function(), detail::cappedGridBlocks(batchCount), localSize, &args, sizeof(args));
}

void GpuFpReferenceLayernorm::launchBprop(const void* dyPtr,
                                          const std::vector<int64_t>& dyDims,
                                          const std::vector<int64_t>& dyStrides,
                                          const void* xPtr,
                                          const std::vector<int64_t>& xStrides,
                                          const void* scalePtr,
                                          const std::vector<int64_t>& scaleStrides,
                                          void* dxPtr,
                                          const std::vector<int64_t>& dxStrides,
                                          void* dscalePtr,
                                          const std::vector<int64_t>& dscaleStrides,
                                          void* dbiasPtr,
                                          const std::vector<int64_t>& dbiasStrides,
                                          const void* meanPtr,
                                          const std::vector<int64_t>& meanStrides,
                                          const void* rstdPtr,
                                          const std::vector<int64_t>& rstdStrides,
                                          void* workspace,
                                          const int64_t normalizedDimCount,
                                          const std::vector<std::string>& defines,
                                          const int64_t localSize,
                                          const double epsilon)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefLayernormBwd.cpp", defines, "LayernormBwdRef");
    auto& kernelWeights
        = compiler.getOrCompile("GpuRefLayernormBwd.cpp", defines, "LayernormBwdWeightsRef");

    const size_t nDims = dyDims.size();
    const auto normRank = static_cast<size_t>(normalizedDimCount);
    const size_t batchRank = nDims - normRank;

    int64_t batchCount = 1;
    for(size_t i = 0; i < batchRank; ++i)
    {
        batchCount *= dyDims[i];
    }
    int64_t normCount = 1;
    for(size_t i = batchRank; i < nDims; ++i)
    {
        normCount *= dyDims[i];
    }

    LayernormBwdArgs args{};
    args.dy = dyPtr;
    args.x = xPtr;
    args.scale = scalePtr;
    args.dx = dxPtr;
    args.mean = meanPtr;
    args.rstd = rstdPtr;
    args.epsilon = epsilon;
    args.workspace = workspace;
    args.batchRank = static_cast<int>(batchRank);
    args.normRank = static_cast<int>(normRank);
    args.batchCount = static_cast<long long>(batchCount);
    args.normCount = static_cast<long long>(normCount);

    LayernormBwdWeightsArgs argsWeights{};
    argsWeights.dy = dyPtr;
    argsWeights.x = xPtr;
    argsWeights.dscale = dscalePtr;
    argsWeights.dbias = dbiasPtr;
    argsWeights.mean = meanPtr;
    argsWeights.rstd = rstdPtr;
    argsWeights.workspace = workspace;
    argsWeights.batchRank = static_cast<int>(batchRank);
    argsWeights.normRank = static_cast<int>(normRank);
    argsWeights.batchCount = static_cast<long long>(batchCount);
    argsWeights.normCount = static_cast<long long>(normCount);

    const int64_t* scaleTrailStrides = scaleStrides.data() + (scaleStrides.size() - normRank);
    const int64_t* dscaleTrailStrides = dscaleStrides.data() + (dscaleStrides.size() - normRank);
    const int64_t* dbiasTrailStrides = dbiasStrides.data() + (dbiasStrides.size() - normRank);
    const int64_t* meanLeadStrides = meanPtr != nullptr ? meanStrides.data() : nullptr;
    const int64_t* rstdLeadStrides = rstdPtr != nullptr ? rstdStrides.data() : nullptr;

    hipdnn_data_sdk::utilities::MigratableMemory<long long> extMetadata;
    if(batchRank <= 8 && normRank <= 8)
    {
        copyToInline(args.batchDims, dyDims.data(), batchRank);
        copyToInline(args.normDims, dyDims.data() + batchRank, normRank);
        copyToInline(args.dyBatchStrides, dyStrides.data(), batchRank);
        copyToInline(args.dyNormStrides, dyStrides.data() + batchRank, normRank);
        copyToInline(args.xBatchStrides, xStrides.data(), batchRank);
        copyToInline(args.xNormStrides, xStrides.data() + batchRank, normRank);
        copyToInline(args.dxBatchStrides, dxStrides.data(), batchRank);
        copyToInline(args.dxNormStrides, dxStrides.data() + batchRank, normRank);
        copyToInline(args.scaleNormStrides, scaleTrailStrides, normRank);
        if(meanLeadStrides != nullptr)
        {
            copyToInline(args.meanBatchStrides, meanLeadStrides, batchRank);
        }
        if(rstdLeadStrides != nullptr)
        {
            copyToInline(args.rstdBatchStrides, rstdLeadStrides, batchRank);
        }

        copyToInline(argsWeights.batchDims, dyDims.data(), batchRank);
        copyToInline(argsWeights.normDims, dyDims.data() + batchRank, normRank);
        copyToInline(argsWeights.dyBatchStrides, dyStrides.data(), batchRank);
        copyToInline(argsWeights.dyNormStrides, dyStrides.data() + batchRank, normRank);
        copyToInline(argsWeights.xBatchStrides, xStrides.data(), batchRank);
        copyToInline(argsWeights.xNormStrides, xStrides.data() + batchRank, normRank);
        copyToInline(argsWeights.dscaleNormStrides, dscaleTrailStrides, normRank);
        copyToInline(argsWeights.dbiasNormStrides, dbiasTrailStrides, normRank);
        if(meanLeadStrides != nullptr)
        {
            copyToInline(argsWeights.meanBatchStrides, meanLeadStrides, batchRank);
        }
        if(rstdLeadStrides != nullptr)
        {
            copyToInline(argsWeights.rstdBatchStrides, rstdLeadStrides, batchRank);
        }
    }
    else
    {
        const size_t totalLongs = (batchRank * 6) + (normRank * 7);
        extMetadata.resize(totalLongs);
        long long* hostBuf = extMetadata.hostData();
        size_t offset = 0;

        const size_t batchDimsOff = appendToBuffer(hostBuf, offset, dyDims.data(), batchRank);
        offset += batchRank;
        const size_t normDimsOff
            = appendToBuffer(hostBuf, offset, dyDims.data() + batchRank, normRank);
        offset += normRank;
        const size_t dyBOff = appendToBuffer(hostBuf, offset, dyStrides.data(), batchRank);
        offset += batchRank;
        const size_t dyNOff
            = appendToBuffer(hostBuf, offset, dyStrides.data() + batchRank, normRank);
        offset += normRank;
        const size_t xBOff = appendToBuffer(hostBuf, offset, xStrides.data(), batchRank);
        offset += batchRank;
        const size_t xNOff = appendToBuffer(hostBuf, offset, xStrides.data() + batchRank, normRank);
        offset += normRank;
        const size_t dxBOff = appendToBuffer(hostBuf, offset, dxStrides.data(), batchRank);
        offset += batchRank;
        const size_t dxNOff
            = appendToBuffer(hostBuf, offset, dxStrides.data() + batchRank, normRank);
        offset += normRank;
        const size_t scaleNOff = appendToBuffer(hostBuf, offset, scaleTrailStrides, normRank);
        offset += normRank;
        const size_t dscaleNOff = appendToBuffer(hostBuf, offset, dscaleTrailStrides, normRank);
        offset += normRank;
        const size_t dbiasNOff = appendToBuffer(hostBuf, offset, dbiasTrailStrides, normRank);
        offset += normRank;
        const size_t meanBOff = meanLeadStrides != nullptr
                                    ? appendToBuffer(hostBuf, offset, meanLeadStrides, batchRank)
                                    : 0;
        offset += batchRank;
        const size_t rstdBOff = rstdLeadStrides != nullptr
                                    ? appendToBuffer(hostBuf, offset, rstdLeadStrides, batchRank)
                                    : 0;

        extMetadata.markHostModified();
        const auto* devBase = static_cast<const long long*>(extMetadata.deviceData());

        args.extBatchDims = devBase + batchDimsOff;
        args.extNormDims = devBase + normDimsOff;
        args.extDyBatchStrides = devBase + dyBOff;
        args.extDyNormStrides = devBase + dyNOff;
        args.extXBatchStrides = devBase + xBOff;
        args.extXNormStrides = devBase + xNOff;
        args.extDxBatchStrides = devBase + dxBOff;
        args.extDxNormStrides = devBase + dxNOff;
        args.extScaleNormStrides = devBase + scaleNOff;
        args.extMeanBatchStrides = meanLeadStrides != nullptr ? (devBase + meanBOff) : nullptr;
        args.extRstdBatchStrides = rstdLeadStrides != nullptr ? (devBase + rstdBOff) : nullptr;

        argsWeights.extBatchDims = devBase + batchDimsOff;
        argsWeights.extNormDims = devBase + normDimsOff;
        argsWeights.extDyBatchStrides = devBase + dyBOff;
        argsWeights.extDyNormStrides = devBase + dyNOff;
        argsWeights.extXBatchStrides = devBase + xBOff;
        argsWeights.extXNormStrides = devBase + xNOff;
        argsWeights.extDscaleNormStrides = devBase + dscaleNOff;
        argsWeights.extDbiasNormStrides = devBase + dbiasNOff;
        argsWeights.extMeanBatchStrides
            = meanLeadStrides != nullptr ? (devBase + meanBOff) : nullptr;
        argsWeights.extRstdBatchStrides
            = rstdLeadStrides != nullptr ? (devBase + rstdBOff) : nullptr;
    }

    detail::launchKernel1d(
        kernel.function(), detail::cappedGridBlocks(batchCount), localSize, &args, sizeof(args));
    detail::launchGridStride1d(
        kernelWeights.function(), normCount, &argsWeights, sizeof(argsWeights), localSize);
}

} // namespace hipdnn_gpu_ref
