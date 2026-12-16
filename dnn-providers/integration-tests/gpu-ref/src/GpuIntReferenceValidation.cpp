// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>

#include <algorithm>
#include <cstdint>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>
#include <memory>
#include <vector>

namespace hipdnn_gpu_ref
{

template <class T>
GpuIntReferenceValidation<T>::GpuIntReferenceValidation(size_t maxMismatchesToReport)
    : _maxMismatchesToReport(maxMismatchesToReport)
{
}

template <class T>
bool GpuIntReferenceValidation<T>::allClose(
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

    return gpuExact(reference, implementation);
}

template <class T>
bool GpuIntReferenceValidation<T>::gpuExact(
    hipdnn_data_sdk::utilities::ITensor& reference,
    hipdnn_data_sdk::utilities::ITensor& implementation) const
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

    std::unique_ptr<hipdnn_data_sdk::utilities::MigratableMemory<long long>> extBuf;
    detail::setStridedLayout(args, reference, implementation, extBuf);

    detail::launchValidatorKernel(kernel.function(), totalElements, args);

    // Read back single failure flag
    flagBuf.markDeviceModified();
    const auto hostFlag = flagBuf.hostData()[0];

    if(hostFlag == 0)
    {
        return true;
    }

    if(_maxMismatchesToReport > 0)
    {
        const size_t desiredCap
            = std::min<size_t>(std::max<size_t>(_maxMismatchesToReport * 4, 1024), 4096);
        const auto recordCapacity
            = static_cast<int>(std::min<int64_t>(totalElements, static_cast<int64_t>(desiredCap)));

        hipdnn_data_sdk::utilities::MigratableMemory<detail::MismatchRecord> recordsBuf(
            static_cast<size_t>(recordCapacity));
        hipdnn_data_sdk::utilities::MigratableMemory<unsigned long long> totalCountBuf(1);
        totalCountBuf.hostData()[0] = 0ULL;
        hipdnn_data_sdk::utilities::MigratableMemory<unsigned int> recordedCountBuf(2);
        recordedCountBuf.hostData()[0] = 0u;
        recordedCountBuf.hostData()[1] = 0u;

        args.mismatchRecords = static_cast<detail::MismatchRecord*>(recordsBuf.deviceData());
        args.totalMismatchCount = static_cast<unsigned long long*>(totalCountBuf.deviceData());
        args.recordedCount = static_cast<unsigned int*>(recordedCountBuf.deviceData());
        args.maxRecords = recordCapacity;

        auto& collectKernel
            = compiler.getOrCompile("GpuRefValidator.cpp", defines, "collectExactMismatches");
        detail::launchValidatorKernel(collectKernel.function(), totalElements, args);

        recordsBuf.markDeviceModified();
        totalCountBuf.markDeviceModified();
        recordedCountBuf.markDeviceModified();

        const unsigned long long totalMismatches = totalCountBuf.hostData()[0];
        const auto* rawRecords = recordsBuf.hostData();
        std::vector<detail::MismatchRecord> records;
        if(totalElements <= static_cast<int64_t>(recordCapacity))
        {
            const size_t count = std::min<size_t>(recordedCountBuf.hostData()[0],
                                                  static_cast<size_t>(recordCapacity));
            records.insert(records.end(), rawRecords, rawRecords + count);
        }
        else
        {
            const auto cap = static_cast<size_t>(recordCapacity);
            const size_t halfCap = cap / 2u;
            const size_t directCount = std::min<size_t>(recordedCountBuf.hostData()[0], halfCap);
            const size_t blockCount
                = std::min<size_t>(recordedCountBuf.hostData()[1], cap - halfCap);
            records.insert(records.end(), rawRecords, rawRecords + directCount);
            records.insert(records.end(), rawRecords + halfCap, rawRecords + halfCap + blockCount);
        }

        std::sort(records.begin(),
                  records.end(),
                  [](const detail::MismatchRecord& a, const detail::MismatchRecord& b) {
                      return a.linearIdx < b.linearIdx;
                  });
        records.erase(
            std::unique(records.begin(),
                        records.end(),
                        [](const detail::MismatchRecord& a, const detail::MismatchRecord& b) {
                            return a.linearIdx == b.linearIdx;
                        }),
            records.end());

        std::sort(records.begin(),
                  records.end(),
                  [](const detail::MismatchRecord& a, const detail::MismatchRecord& b) {
                      const bool aSentinel = (a.kind != 0);
                      const bool bSentinel = (b.kind != 0);
                      if(aSentinel != bSentinel)
                      {
                          return aSentinel;
                      }
                      if(a.intAbsDiff != b.intAbsDiff)
                      {
                          return a.intAbsDiff > b.intAbsDiff;
                      }
                      return a.linearIdx < b.linearIdx;
                  });

        const size_t shownCount = std::min(records.size(), _maxMismatchesToReport);
        for(size_t i = 0; i < shownCount; ++i)
        {
            const auto& rec = records[i];
            const auto indices = detail::decomposeLinearIndex(rec.linearIdx, reference.dims());
            if(rec.kind == 2)
            {
                HIPDNN_SDK_LOG_ERROR("Sentinel value detected at indices "
                                     << hipdnn_test_sdk::utilities::StreamVec(indices)
                                     << ": reference value = " << rec.refInt
                                     << ", implementation value = " << rec.implInt
                                     << ". This may indicate an output element was not written "
                                        "by the operation.");
            }
            else
            {
                HIPDNN_SDK_LOG_ERROR("Validation failed for integer values at indices "
                                     << hipdnn_test_sdk::utilities::StreamVec(indices)
                                     << ": reference value = " << rec.refInt
                                     << ", implementation value = " << rec.implInt
                                     << ", absolute difference = " << rec.intAbsDiff);
            }
        }

        if(totalMismatches > shownCount)
        {
            HIPDNN_SDK_LOG_ERROR("Showing top " << shownCount << " of " << totalMismatches
                                                << " total mismatches.");
        }
    }

    return false;
}

// --- Explicit template instantiations ---

template class GpuIntReferenceValidation<int8_t>;
template class GpuIntReferenceValidation<uint8_t>;
template class GpuIntReferenceValidation<int32_t>;
template class GpuIntReferenceValidation<int64_t>;
template class GpuIntReferenceValidation<bool>;

} // namespace hipdnn_gpu_ref
