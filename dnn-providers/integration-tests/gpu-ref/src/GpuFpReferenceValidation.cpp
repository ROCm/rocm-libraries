// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>

#include <cstdint>
#include <cstring>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <stdexcept>

namespace hipdnn_gpu_ref
{

template <class T>
GpuFpReferenceValidation<T>::GpuFpReferenceValidation(float absoluteTolerance,
                                                      float relativeTolerance)
    : _absoluteTolerance(absoluteTolerance)
    , _relativeTolerance(relativeTolerance)
{
    if(absoluteTolerance < 0.0f || relativeTolerance < 0.0f || std::isnan(absoluteTolerance)
       || std::isnan(relativeTolerance) || std::isinf(absoluteTolerance)
       || std::isinf(relativeTolerance))
    {
        throw std::invalid_argument("Tolerances must be finite and non-negative");
    }
}

template <class T>
bool GpuFpReferenceValidation<T>::allClose(
    hipdnn_data_sdk::utilities::ITensor& reference,
    hipdnn_data_sdk::utilities::ITensor& implementation) const
{
    detail::throwIfRagged(reference, implementation);

    if(reference.elementCount() != implementation.elementCount()
       || reference.dims() != implementation.dims())
    {
        return false;
    }

    if(reference.elementCount() == 0)
    {
        return true;
    }

    return gpuAllClose(reference, implementation);
}

template <class T>
bool GpuFpReferenceValidation<T>::gpuAllClose(
    hipdnn_data_sdk::utilities::ITensor& reference,
    hipdnn_data_sdk::utilities::ITensor& implementation) const
{
    const auto totalElements = static_cast<int64_t>(reference.elementCount());

    // Allocate single failure flag using MigratableMemory
    hipdnn_data_sdk::utilities::MigratableMemory<int> flagBuf(1);
    flagBuf.hostData()[0] = 0;

    // Get device pointers — triggers host→device migration if needed
    auto* refPtr = reference.rawDeviceData();
    auto* implPtr = implementation.rawDeviceData();

    // Build defines and compile kernel
    const auto defines = detail::buildValidatorDefines(detail::HipRtcTypeName<T>::VALUE, "double");

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefValidator.cpp", defines, "validateAllClose");

    // Build args
    detail::ValidatorArgs args{};
    args.reference = refPtr;
    args.implementation = implPtr;
    args.failureFlag = static_cast<int*>(flagBuf.deviceData());
    args.totalElements = totalElements;
    args.absoluteTolerance = static_cast<double>(_absoluteTolerance);
    args.relativeTolerance = static_cast<double>(_relativeTolerance);

    detail::setStridedLayout(args, reference, implementation);

    detail::launchValidatorKernel(kernel.function(), totalElements, args);

    // Read back single failure flag
    flagBuf.markDeviceModified();
    const auto hostFlag = flagBuf.hostData()[0];

    return hostFlag == 0;
}

namespace detail
{

template <class T>
double gpuMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor)
{
    throwIfRagged(tensor);

    const auto totalElements = static_cast<int64_t>(tensor.elementCount());
    if(totalElements == 0)
    {
        return 0.0;
    }

    hipdnn_data_sdk::utilities::MigratableMemory<unsigned long long> maxAbsBits(1);
    maxAbsBits.hostData()[0] = 0;

    MaxAbsArgs args{};
    args.reference = tensor.rawDeviceData();
    args.maxAbsBits = static_cast<unsigned long long*>(maxAbsBits.deviceData());
    args.totalElements = totalElements;
    setStridedLayout(args, tensor);

    const auto defines = buildValidatorDefines(HipRtcTypeName<T>::VALUE, "double");
    auto& kernel = GpuRefKernelCompiler::instance().getOrCompile(
        "GpuRefValidator.cpp", defines, "validateMaxAbs");

    launchValidatorKernel(kernel.function(), totalElements, args);

    maxAbsBits.markDeviceModified();
    const unsigned long long bits = maxAbsBits.hostData()[0];

    double result = 0.0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

template double gpuMaxAbs<float>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<hipdnn_data_sdk::types::half>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<hipdnn_data_sdk::types::bfloat16>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<double>(hipdnn_data_sdk::utilities::ITensor&);

} // namespace detail

// --- Explicit template instantiations ---

template class GpuFpReferenceValidation<float>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::half>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>;
template class GpuFpReferenceValidation<double>;

} // namespace hipdnn_gpu_ref
