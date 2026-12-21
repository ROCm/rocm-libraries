// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>

#include <cstdint>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>

namespace hipdnn_gpu_ref
{

template <class T>
bool GpuIntReferenceValidation<T>::allClose(
    hipdnn_data_sdk::utilities::ITensor& reference,
    hipdnn_data_sdk::utilities::ITensor& implementation) const
{
    const auto raggedLayout = reference.raggedIterationInfo();
    if(reference.elementCount() != implementation.elementCount()
       || reference.dims() != implementation.dims()
       || raggedLayout != implementation.raggedIterationInfo())
    {
        return false;
    }

    if(reference.elementCount() == 0)
    {
        return true;
    }

    return gpuExact(reference, implementation, raggedLayout);
}

template <class T>
bool GpuIntReferenceValidation<T>::gpuExact(
    hipdnn_data_sdk::utilities::ITensor& reference,
    hipdnn_data_sdk::utilities::ITensor& implementation,
    const std::optional<hipdnn_data_sdk::utilities::RaggedIterationInfo>& raggedLayout) const
{
    const auto totalElements = static_cast<int64_t>(reference.elementCount());

    // Allocate single failure flag using MigratableMemory
    hipdnn_data_sdk::utilities::MigratableMemory<int> flagBuf(1);
    flagBuf.hostData()[0] = 0;

    auto* refPtr = reference.rawDeviceData();
    auto* implPtr = implementation.rawDeviceData();

    const auto defines = detail::buildValidatorDefines(detail::HipRtcTypeName<T>::VALUE, "double");

    auto& compiler = detail::GpuRefKernelCompiler::instance();
    auto& kernel = compiler.getOrCompile("GpuRefValidator.cpp", defines, "validateExact");

    detail::ValidatorArgs args{};
    args.reference = refPtr;
    args.implementation = implPtr;
    args.failureFlag = static_cast<int*>(flagBuf.deviceData());
    args.totalElements = totalElements;
    args.absoluteTolerance = 0.0;
    args.relativeTolerance = 0.0;

    detail::setStridedLayout(args, reference, implementation);

    hipdnn_data_sdk::utilities::MigratableMemory<long long> batchTableBuf;
    if(raggedLayout.has_value())
    {
        detail::setRaggedLayout(args, *raggedLayout, reference.dims(), batchTableBuf);
    }

    detail::launchValidatorKernel(kernel.function(), args.totalElements, args);

    // Read back single failure flag
    flagBuf.markDeviceModified();
    const auto hostFlag = flagBuf.hostData()[0];

    return hostFlag == 0;
}

// --- Explicit template instantiations ---

template class GpuIntReferenceValidation<int8_t>;
template class GpuIntReferenceValidation<uint8_t>;
template class GpuIntReferenceValidation<int32_t>;

} // namespace hipdnn_gpu_ref
