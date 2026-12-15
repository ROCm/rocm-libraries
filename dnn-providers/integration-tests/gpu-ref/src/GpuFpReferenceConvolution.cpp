// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuFpReferenceConvolution.hpp>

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
#include <GpuRefConvArgs.h> // NOLINT(misc-include-cleaner)

Strides3 toStrides3(const std::vector<int64_t>& strides)
{
    Strides3 result{};
    for(size_t i = 0; i < 3 && i < strides.size(); ++i)
    {
        result.s[i] = static_cast<long long>(strides[i]);
    }
    return result;
}

Strides4 toStrides4(const std::vector<int64_t>& strides)
{
    Strides4 result{};
    for(size_t i = 0; i < 4 && i < strides.size(); ++i)
    {
        result.s[i] = static_cast<long long>(strides[i]);
    }
    return result;
}

Strides5 toStrides5(const std::vector<int64_t>& strides)
{
    Strides5 result{};
    for(size_t i = 0; i < 5 && i < strides.size(); ++i)
    {
        result.s[i] = static_cast<long long>(strides[i]);
    }
    return result;
}

int64_t spatialProduct(const std::vector<int64_t>& dims)
{
    int64_t prod = 1;
    for(size_t i = 2; i < dims.size(); ++i)
    {
        prod *= dims[i];
    }
    return prod;
}

hipdnn_data_sdk::utilities::MigratableMemory<long long>
    packNdMeta(const std::vector<int64_t>& xDims,
               const std::vector<int64_t>& xStrides,
               const std::vector<int64_t>& wDims,
               const std::vector<int64_t>& wStrides,
               const std::vector<int64_t>& yDims,
               const std::vector<int64_t>& yStrides,
               const std::vector<int64_t>& convStrides,
               const std::vector<int64_t>& dilations,
               const std::vector<int64_t>& prePaddings)
{
    const size_t nSpatial = xDims.size() - 2;
    hipdnn_data_sdk::utilities::MigratableMemory<long long> meta(9 * nSpatial);
    long long* buf = meta.hostData();
    for(size_t d = 0; d < nSpatial; ++d)
    {
        buf[(0 * nSpatial) + d] = static_cast<long long>(xDims[d + 2]);
        buf[(1 * nSpatial) + d] = static_cast<long long>(xStrides[d + 2]);
        buf[(2 * nSpatial) + d] = static_cast<long long>(wDims[d + 2]);
        buf[(3 * nSpatial) + d] = static_cast<long long>(wStrides[d + 2]);
        buf[(4 * nSpatial) + d] = static_cast<long long>(yDims[d + 2]);
        buf[(5 * nSpatial) + d] = static_cast<long long>(yStrides[d + 2]);
        buf[(6 * nSpatial) + d] = static_cast<long long>(convStrides[d]);
        buf[(7 * nSpatial) + d] = static_cast<long long>(dilations[d]);
        buf[(8 * nSpatial) + d] = static_cast<long long>(prePaddings[d]);
    }
    meta.markHostModified();
    return meta;
}

ConvNdArgs initNdArgsBase(const void* in0,
                          const void* in1,
                          void* out,
                          const long long* metaDev,
                          const std::vector<int64_t>& xDims,
                          const std::vector<int64_t>& wDims,
                          const std::vector<int64_t>& xTensorStrides,
                          const std::vector<int64_t>& wTensorStrides,
                          const std::vector<int64_t>& yTensorStrides,
                          int64_t totalWorkItems,
                          int64_t outerSpatialCount,
                          int64_t innerSpatialCount,
                          double alpha,
                          double beta,
                          bool flipFilter)
{
    ConvNdArgs args{};
    args.in0 = in0;
    args.in1 = in1;
    args.out = out;
    args.meta = metaDev;
    args.n = static_cast<long long>(xDims[0]);
    args.cIn = static_cast<long long>(xDims[1]);
    args.cOut = static_cast<long long>(wDims[0]);
    args.nGroups = static_cast<long long>(xDims[1] / wDims[1]);
    args.xBatchStride = static_cast<long long>(xTensorStrides[0]);
    args.xChannelStride = static_cast<long long>(xTensorStrides[1]);
    args.wOutChannelStride = static_cast<long long>(wTensorStrides[0]);
    args.wInChannelStride = static_cast<long long>(wTensorStrides[1]);
    args.yBatchStride = static_cast<long long>(yTensorStrides[0]);
    args.yChannelStride = static_cast<long long>(yTensorStrides[1]);
    args.totalWorkItems = static_cast<long long>(totalWorkItems);
    args.outerSpatialCount = static_cast<long long>(outerSpatialCount);
    args.innerSpatialCount = static_cast<long long>(innerSpatialCount);
    args.alpha = alpha;
    args.beta = beta;
    args.nSpatialDims = static_cast<int>(xDims.size() - 2);
    args.flipFilter = flipFilter ? 1 : 0;
    return args;
}

} // namespace

// --- 1D kernel launcher ---

void GpuFpReferenceConvolution::launchFprop1d(const void* xPtr,
                                              const void* wPtr,
                                              void* yPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& yTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvFwd.cpp", defines, "convFwdRef1d");

    const auto nGroups = xDims[1] / wDims[1];

    ConvFwdArgs1d args{};
    args.x = xPtr;
    args.w = wPtr;
    args.y = yPtr;
    args.xStr = toStrides3(xTensorStrides);
    args.wStr = toStrides3(wTensorStrides);
    args.yStr = toStrides3(yTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Wi = static_cast<long long>(xDims[2]);
    args.K = static_cast<long long>(wDims[0]);
    args.Wo = static_cast<long long>(yDims[2]);
    args.Kw = static_cast<long long>(wDims[2]);
    args.strideW = static_cast<long long>(convStrides[0]);
    args.dilW = static_cast<long long>(dilations[0]);
    args.padW = static_cast<long long>(padding[0]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = xDims[0] * wDims[0] * yDims[2];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 2D kernel launcher ---

void GpuFpReferenceConvolution::launchFprop2d(const void* xPtr,
                                              const void* wPtr,
                                              void* yPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& yTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvFwd.cpp", defines, "convFwdRef2d");

    const auto nGroups = xDims[1] / wDims[1];

    ConvFwdArgs2d args{};
    args.x = xPtr;
    args.w = wPtr;
    args.y = yPtr;
    args.xStr = toStrides4(xTensorStrides);
    args.wStr = toStrides4(wTensorStrides);
    args.yStr = toStrides4(yTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Hi = static_cast<long long>(xDims[2]);
    args.Wi = static_cast<long long>(xDims[3]);
    args.K = static_cast<long long>(wDims[0]);
    args.Ho = static_cast<long long>(yDims[2]);
    args.Wo = static_cast<long long>(yDims[3]);
    args.Kh = static_cast<long long>(wDims[2]);
    args.Kw = static_cast<long long>(wDims[3]);
    args.strideH = static_cast<long long>(convStrides[0]);
    args.strideW = static_cast<long long>(convStrides[1]);
    args.dilH = static_cast<long long>(dilations[0]);
    args.dilW = static_cast<long long>(dilations[1]);
    args.padH = static_cast<long long>(padding[0]);
    args.padW = static_cast<long long>(padding[1]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = xDims[0] * wDims[0] * yDims[2] * yDims[3];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 3D kernel launcher ---

void GpuFpReferenceConvolution::launchFprop3d(const void* xPtr,
                                              const void* wPtr,
                                              void* yPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& yTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvFwd.cpp", defines, "convFwdRef3d");

    const auto nGroups = xDims[1] / wDims[1];

    ConvFwdArgs3d args{};
    args.x = xPtr;
    args.w = wPtr;
    args.y = yPtr;
    args.xStr = toStrides5(xTensorStrides);
    args.wStr = toStrides5(wTensorStrides);
    args.yStr = toStrides5(yTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Di = static_cast<long long>(xDims[2]);
    args.Hi = static_cast<long long>(xDims[3]);
    args.Wi = static_cast<long long>(xDims[4]);
    args.K = static_cast<long long>(wDims[0]);
    args.Do = static_cast<long long>(yDims[2]);
    args.Ho = static_cast<long long>(yDims[3]);
    args.Wo = static_cast<long long>(yDims[4]);
    args.Kd = static_cast<long long>(wDims[2]);
    args.Kh = static_cast<long long>(wDims[3]);
    args.Kw = static_cast<long long>(wDims[4]);
    args.strideD = static_cast<long long>(convStrides[0]);
    args.strideH = static_cast<long long>(convStrides[1]);
    args.strideW = static_cast<long long>(convStrides[2]);
    args.dilD = static_cast<long long>(dilations[0]);
    args.dilH = static_cast<long long>(dilations[1]);
    args.dilW = static_cast<long long>(dilations[2]);
    args.padD = static_cast<long long>(padding[0]);
    args.padH = static_cast<long long>(padding[1]);
    args.padW = static_cast<long long>(padding[2]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = xDims[0] * wDims[0] * yDims[2] * yDims[3] * yDims[4];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- Nd fprop kernel launcher ---

void GpuFpReferenceConvolution::launchFpropNd(const void* xPtr,
                                              const void* wPtr,
                                              void* yPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& yDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& yTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvFwd.cpp", defines, "convFwdRefNd");

    auto meta = packNdMeta(xDims,
                           xTensorStrides,
                           wDims,
                           wTensorStrides,
                           yDims,
                           yTensorStrides,
                           convStrides,
                           dilations,
                           padding);
    const int64_t outerSpatial = spatialProduct(yDims);
    const int64_t innerSpatial = spatialProduct(wDims);
    const int64_t totalElements = xDims[0] * wDims[0] * outerSpatial;

    auto args = initNdArgsBase(xPtr,
                               wPtr,
                               yPtr,
                               static_cast<const long long*>(meta.deviceData()),
                               xDims,
                               wDims,
                               xTensorStrides,
                               wTensorStrides,
                               yTensorStrides,
                               totalElements,
                               outerSpatial,
                               innerSpatial,
                               alpha,
                               beta,
                               flipFilter);

    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 1D dgrad kernel launcher ---

void GpuFpReferenceConvolution::launchDgrad1d(void* dxPtr,
                                              const void* wPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& dxDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& dxTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvBwd.cpp", defines, "convBwdRef1d");

    const auto nGroups = dxDims[1] / wDims[1];

    ConvBwdArgs1d args{};
    args.dx = dxPtr;
    args.w = wPtr;
    args.dy = dyPtr;
    args.dxStr = toStrides3(dxTensorStrides);
    args.wStr = toStrides3(wTensorStrides);
    args.dyStr = toStrides3(dyTensorStrides);
    args.N = static_cast<long long>(dxDims[0]);
    args.C = static_cast<long long>(dxDims[1]);
    args.Wi = static_cast<long long>(dxDims[2]);
    args.K = static_cast<long long>(wDims[0]);
    args.Wo = static_cast<long long>(dyDims[2]);
    args.Kw = static_cast<long long>(wDims[2]);
    args.strideW = static_cast<long long>(convStrides[0]);
    args.dilW = static_cast<long long>(dilations[0]);
    args.padW = static_cast<long long>(padding[0]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dxDims[0] * dxDims[1] * dxDims[2];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 2D dgrad kernel launcher ---

void GpuFpReferenceConvolution::launchDgrad2d(void* dxPtr,
                                              const void* wPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& dxDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& dxTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvBwd.cpp", defines, "convBwdRef2d");

    const auto nGroups = dxDims[1] / wDims[1];

    ConvBwdArgs2d args{};
    args.dx = dxPtr;
    args.w = wPtr;
    args.dy = dyPtr;
    args.dxStr = toStrides4(dxTensorStrides);
    args.wStr = toStrides4(wTensorStrides);
    args.dyStr = toStrides4(dyTensorStrides);
    args.N = static_cast<long long>(dxDims[0]);
    args.C = static_cast<long long>(dxDims[1]);
    args.Hi = static_cast<long long>(dxDims[2]);
    args.Wi = static_cast<long long>(dxDims[3]);
    args.K = static_cast<long long>(wDims[0]);
    args.Ho = static_cast<long long>(dyDims[2]);
    args.Wo = static_cast<long long>(dyDims[3]);
    args.Kh = static_cast<long long>(wDims[2]);
    args.Kw = static_cast<long long>(wDims[3]);
    args.strideH = static_cast<long long>(convStrides[0]);
    args.strideW = static_cast<long long>(convStrides[1]);
    args.dilH = static_cast<long long>(dilations[0]);
    args.dilW = static_cast<long long>(dilations[1]);
    args.padH = static_cast<long long>(padding[0]);
    args.padW = static_cast<long long>(padding[1]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dxDims[0] * dxDims[1] * dxDims[2] * dxDims[3];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 3D dgrad kernel launcher ---

void GpuFpReferenceConvolution::launchDgrad3d(void* dxPtr,
                                              const void* wPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& dxDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& dxTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvBwd.cpp", defines, "convBwdRef3d");

    const auto nGroups = dxDims[1] / wDims[1];

    ConvBwdArgs3d args{};
    args.dx = dxPtr;
    args.w = wPtr;
    args.dy = dyPtr;
    args.dxStr = toStrides5(dxTensorStrides);
    args.wStr = toStrides5(wTensorStrides);
    args.dyStr = toStrides5(dyTensorStrides);
    args.N = static_cast<long long>(dxDims[0]);
    args.C = static_cast<long long>(dxDims[1]);
    args.Di = static_cast<long long>(dxDims[2]);
    args.Hi = static_cast<long long>(dxDims[3]);
    args.Wi = static_cast<long long>(dxDims[4]);
    args.K = static_cast<long long>(wDims[0]);
    args.Do = static_cast<long long>(dyDims[2]);
    args.Ho = static_cast<long long>(dyDims[3]);
    args.Wo = static_cast<long long>(dyDims[4]);
    args.Kd = static_cast<long long>(wDims[2]);
    args.Kh = static_cast<long long>(wDims[3]);
    args.Kw = static_cast<long long>(wDims[4]);
    args.strideD = static_cast<long long>(convStrides[0]);
    args.strideH = static_cast<long long>(convStrides[1]);
    args.strideW = static_cast<long long>(convStrides[2]);
    args.dilD = static_cast<long long>(dilations[0]);
    args.dilH = static_cast<long long>(dilations[1]);
    args.dilW = static_cast<long long>(dilations[2]);
    args.padD = static_cast<long long>(padding[0]);
    args.padH = static_cast<long long>(padding[1]);
    args.padW = static_cast<long long>(padding[2]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dxDims[0] * dxDims[1] * dxDims[2] * dxDims[3] * dxDims[4];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- Nd dgrad kernel launcher ---

void GpuFpReferenceConvolution::launchDgradNd(void* dxPtr,
                                              const void* wPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& dxDims,
                                              const std::vector<int64_t>& wDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& dxTensorStrides,
                                              const std::vector<int64_t>& wTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvBwd.cpp", defines, "convBwdRefNd");

    auto meta = packNdMeta(dxDims,
                           dxTensorStrides,
                           wDims,
                           wTensorStrides,
                           dyDims,
                           dyTensorStrides,
                           convStrides,
                           dilations,
                           padding);
    const int64_t outerSpatial = spatialProduct(dxDims);
    const int64_t innerSpatial = spatialProduct(wDims);
    const int64_t totalElements = dxDims[0] * dxDims[1] * outerSpatial;

    auto args = initNdArgsBase(dyPtr,
                               wPtr,
                               dxPtr,
                               static_cast<const long long*>(meta.deviceData()),
                               dxDims,
                               wDims,
                               dxTensorStrides,
                               wTensorStrides,
                               dyTensorStrides,
                               totalElements,
                               outerSpatial,
                               innerSpatial,
                               alpha,
                               beta,
                               flipFilter);

    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 1D wgrad kernel launcher ---

void GpuFpReferenceConvolution::launchWgrad1d(const void* xPtr,
                                              void* dwPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& dwDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& dwTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvWrw.cpp", defines, "convWrwRef1d");

    const auto nGroups = xDims[1] / dwDims[1];

    ConvWrwArgs1d args{};
    args.x = xPtr;
    args.dw = dwPtr;
    args.dy = dyPtr;
    args.xStr = toStrides3(xTensorStrides);
    args.dwStr = toStrides3(dwTensorStrides);
    args.dyStr = toStrides3(dyTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Wi = static_cast<long long>(xDims[2]);
    args.K = static_cast<long long>(dwDims[0]);
    args.Wo = static_cast<long long>(dyDims[2]);
    args.Kw = static_cast<long long>(dwDims[2]);
    args.strideW = static_cast<long long>(convStrides[0]);
    args.dilW = static_cast<long long>(dilations[0]);
    args.padW = static_cast<long long>(padding[0]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dwDims[0] * dwDims[1] * dwDims[2];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 2D wgrad kernel launcher ---

void GpuFpReferenceConvolution::launchWgrad2d(const void* xPtr,
                                              void* dwPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& dwDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& dwTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvWrw.cpp", defines, "convWrwRef2d");

    const auto nGroups = xDims[1] / dwDims[1];

    ConvWrwArgs2d args{};
    args.x = xPtr;
    args.dw = dwPtr;
    args.dy = dyPtr;
    args.xStr = toStrides4(xTensorStrides);
    args.dwStr = toStrides4(dwTensorStrides);
    args.dyStr = toStrides4(dyTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Hi = static_cast<long long>(xDims[2]);
    args.Wi = static_cast<long long>(xDims[3]);
    args.K = static_cast<long long>(dwDims[0]);
    args.Ho = static_cast<long long>(dyDims[2]);
    args.Wo = static_cast<long long>(dyDims[3]);
    args.Kh = static_cast<long long>(dwDims[2]);
    args.Kw = static_cast<long long>(dwDims[3]);
    args.strideH = static_cast<long long>(convStrides[0]);
    args.strideW = static_cast<long long>(convStrides[1]);
    args.dilH = static_cast<long long>(dilations[0]);
    args.dilW = static_cast<long long>(dilations[1]);
    args.padH = static_cast<long long>(padding[0]);
    args.padW = static_cast<long long>(padding[1]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dwDims[0] * dwDims[1] * dwDims[2] * dwDims[3];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- 3D wgrad kernel launcher ---

void GpuFpReferenceConvolution::launchWgrad3d(const void* xPtr,
                                              void* dwPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& dwDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& dwTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvWrw.cpp", defines, "convWrwRef3d");

    const auto nGroups = xDims[1] / dwDims[1];

    ConvWrwArgs3d args{};
    args.x = xPtr;
    args.dw = dwPtr;
    args.dy = dyPtr;
    args.xStr = toStrides5(xTensorStrides);
    args.dwStr = toStrides5(dwTensorStrides);
    args.dyStr = toStrides5(dyTensorStrides);
    args.N = static_cast<long long>(xDims[0]);
    args.C = static_cast<long long>(xDims[1]);
    args.Di = static_cast<long long>(xDims[2]);
    args.Hi = static_cast<long long>(xDims[3]);
    args.Wi = static_cast<long long>(xDims[4]);
    args.K = static_cast<long long>(dwDims[0]);
    args.Do = static_cast<long long>(dyDims[2]);
    args.Ho = static_cast<long long>(dyDims[3]);
    args.Wo = static_cast<long long>(dyDims[4]);
    args.Kd = static_cast<long long>(dwDims[2]);
    args.Kh = static_cast<long long>(dwDims[3]);
    args.Kw = static_cast<long long>(dwDims[4]);
    args.strideD = static_cast<long long>(convStrides[0]);
    args.strideH = static_cast<long long>(convStrides[1]);
    args.strideW = static_cast<long long>(convStrides[2]);
    args.dilD = static_cast<long long>(dilations[0]);
    args.dilH = static_cast<long long>(dilations[1]);
    args.dilW = static_cast<long long>(dilations[2]);
    args.padD = static_cast<long long>(padding[0]);
    args.padH = static_cast<long long>(padding[1]);
    args.padW = static_cast<long long>(padding[2]);
    args.groups = static_cast<long long>(nGroups);
    args.alpha = alpha;
    args.beta = beta;
    args.flipFilter = flipFilter ? 1 : 0;

    const auto totalElements = dwDims[0] * dwDims[1] * dwDims[2] * dwDims[3] * dwDims[4];
    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

// --- Nd wgrad kernel launcher ---

void GpuFpReferenceConvolution::launchWgradNd(const void* xPtr,
                                              void* dwPtr,
                                              const void* dyPtr,
                                              const std::vector<int64_t>& xDims,
                                              const std::vector<int64_t>& dwDims,
                                              const std::vector<int64_t>& dyDims,
                                              const std::vector<int64_t>& xTensorStrides,
                                              const std::vector<int64_t>& dwTensorStrides,
                                              const std::vector<int64_t>& dyTensorStrides,
                                              const std::vector<int64_t>& convStrides,
                                              const std::vector<int64_t>& dilations,
                                              const std::vector<int64_t>& padding,
                                              const std::vector<std::string>& defines,
                                              double alpha,
                                              double beta,
                                              bool flipFilter)
{
    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefConvWrw.cpp", defines, "convWrwRefNd");

    auto meta = packNdMeta(xDims,
                           xTensorStrides,
                           dwDims,
                           dwTensorStrides,
                           dyDims,
                           dyTensorStrides,
                           convStrides,
                           dilations,
                           padding);
    const int64_t outerSpatial = spatialProduct(dwDims);
    const int64_t innerSpatial = spatialProduct(dyDims);
    const int64_t totalElements = dwDims[0] * dwDims[1] * outerSpatial;

    auto args = initNdArgsBase(xPtr,
                               dyPtr,
                               dwPtr,
                               static_cast<const long long*>(meta.deviceData()),
                               xDims,
                               dwDims,
                               xTensorStrides,
                               dwTensorStrides,
                               dyTensorStrides,
                               totalElements,
                               outerSpatial,
                               innerSpatial,
                               alpha,
                               beta,
                               flipFilter);

    detail::launchKernelForElements(kernel.function(), totalElements, &args, sizeof(args));
}

} // namespace hipdnn_gpu_ref
