// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>

#include <cstdint>
#include <cstring>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <limits>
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

template <class T>
double gpuMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor)
{
    if(tensor.raggedIterationInfo().has_value())
    {
        throw std::invalid_argument("ragged tensors are not supported by the device validator");
    }

    const auto totalElements = static_cast<int64_t>(tensor.elementCount());
    if(totalElements == 0)
    {
        return 0.0;
    }

    hipdnn_data_sdk::utilities::MigratableMemory<detail::MaxAbsAccumulators> accumulators(1);
    *accumulators.hostData() = detail::MaxAbsAccumulators{};

    detail::MaxAbsArgs args{};
    args.tensor = tensor.rawDeviceData();
    args.accumulators = static_cast<detail::MaxAbsAccumulators*>(accumulators.deviceData());
    args.totalElements = totalElements;
    detail::setSingleStridedLayout(args, tensor);

    const auto defines = detail::buildValidatorDefines(detail::HipRtcTypeName<T>::VALUE, "double");
    auto& kernel = detail::GpuRefKernelCompiler::instance().getOrCompile(
        "GpuRefValidator.cpp", defines, "validateMaxAbs");

    detail::launchMaxAbsKernel(kernel.function(), totalElements, args);

    accumulators.markDeviceModified();
    const auto& result = *accumulators.hostData();
    if(result.nanOrInf != 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double maxAbs = 0.0;
    std::memcpy(&maxAbs, &result.maxAbsBits, sizeof(maxAbs));
    return maxAbs;
}

// --- Explicit template instantiations ---

template class GpuFpReferenceValidation<float>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::half>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>;
template class GpuFpReferenceValidation<double>;

template double gpuMaxAbs<float>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<hipdnn_data_sdk::types::half>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<hipdnn_data_sdk::types::bfloat16>(hipdnn_data_sdk::utilities::ITensor&);
template double gpuMaxAbs<double>(hipdnn_data_sdk::utilities::ITensor&);

} // namespace hipdnn_gpu_ref
