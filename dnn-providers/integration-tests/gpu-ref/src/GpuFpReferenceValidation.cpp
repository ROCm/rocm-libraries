// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <hipdnn-gpu-ref/detail/GpuRefKernelCompiler.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefValidatorHelpers.hpp>
#include <hipdnn-gpu-ref/detail/HipRtcTypeName.hpp>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

namespace hipdnn_gpu_ref
{

template <class T>
GpuFpReferenceValidation<T>::GpuFpReferenceValidation(
    float absoluteTolerance,
    float relativeTolerance,
    hipdnn_test_sdk::utilities::MatchingInfinities matchingInfinities,
    size_t maxMismatchesToReport)
    : _absoluteTolerance(absoluteTolerance)
    , _relativeTolerance(relativeTolerance)
    , _matchingInfinities(matchingInfinities)
    , _maxMismatchesToReport(maxMismatchesToReport)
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

    const bool refPacked = detail::isPackedSubByteTensor<T>(reference);
    const bool implPacked = detail::isPackedSubByteTensor<T>(implementation);

    // Build defines and compile kernel
    const auto defines = detail::buildValidatorDefines(
        detail::HipRtcTypeName<T>::VALUE, "double", refPacked, implPacked);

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
    args.matchInfinities
        = (_matchingInfinities == hipdnn_test_sdk::utilities::MatchingInfinities::ACCEPTED) ? 1 : 0;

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
            = compiler.getOrCompile("GpuRefValidator.cpp", defines, "collectAllCloseMismatches");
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
                      const bool aSpecial = (a.kind != 0);
                      const bool bSpecial = (b.kind != 0);
                      if(aSpecial != bSpecial)
                      {
                          return aSpecial;
                      }
                      if(aSpecial)
                      {
                          return a.linearIdx < b.linearIdx;
                      }
                      const bool aNan = std::isnan(a.absDiff);
                      const bool bNan = std::isnan(b.absDiff);
                      if(aNan != bNan)
                      {
                          return aNan;
                      }
                      if(a.absDiff != b.absDiff)
                      {
                          return a.absDiff > b.absDiff;
                      }
                      return a.linearIdx < b.linearIdx;
                  });

        const size_t shownCount = std::min(records.size(), _maxMismatchesToReport);
        for(size_t i = 0; i < shownCount; ++i)
        {
            const auto& rec = records[i];
            const auto indices = detail::decomposeLinearIndex(rec.linearIdx, reference.dims());
            if(rec.kind == 1)
            {
                HIPDNN_SDK_LOG_ERROR(
                    "NaN or Inf detected at indices "
                    << hipdnn_test_sdk::utilities::StreamVec(indices) << ": reference value = "
                    << rec.refVal << ", implementation value = " << rec.implVal
                    << ". This may indicate an output element was not written by the operation.");
            }
            else
            {
                HIPDNN_SDK_LOG_ERROR(
                    "Validation failed at indices "
                    << hipdnn_test_sdk::utilities::StreamVec(indices) << ": reference value = "
                    << rec.refVal << ", implementation value = " << rec.implVal
                    << ", absolute difference = " << rec.absDiff
                    << ", threshold = " << rec.threshold
                    << ", difference - threshold = " << (rec.absDiff - rec.threshold)
                    << ", (atol=" << _absoluteTolerance << ", rtol=" << _relativeTolerance << ")");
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

template class GpuFpReferenceValidation<float>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::half>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>;
template class GpuFpReferenceValidation<double>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e8m0>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp4_e2m1>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e2m3>;
template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e3m2>;

} // namespace hipdnn_gpu_ref
