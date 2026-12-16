// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/TensorView.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

namespace hipdnn_test_sdk::utilities
{

namespace tensor_diff_detail
{

template <typename T>
struct TensorValueAccessor
{
    hipdnn_data_sdk::utilities::ITensor* tensor = nullptr;
    const uint8_t* packedBytes = nullptr;
    const std::vector<int64_t>* strides = nullptr;

    explicit TensorValueAccessor(hipdnn_data_sdk::utilities::ITensor& t)
        : tensor(&t)
    {
        if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::fp4_e2m1>)
        {
            if(t.packedBitsPerElement() == 4)
            {
                packedBytes = static_cast<const uint8_t*>(t.rawHostData());
                strides = &t.strides();
            }
        }
        else if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::fp6_e2m3>
                          || std::is_same_v<T, hipdnn_data_sdk::types::fp6_e3m2>)
        {
            if(t.packedBitsPerElement() == 6)
            {
                packedBytes = static_cast<const uint8_t*>(t.rawHostData());
                strides = &t.strides();
            }
        }
    }

    T getHostValue(const std::vector<int64_t>& indices) const
    {
        if(packedBytes != nullptr)
        {
            int64_t elemOffset = 0;
            for(size_t d = 0; d < indices.size(); ++d)
            {
                elemOffset += indices[d] * (*strides)[d];
            }
            if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::fp4_e2m1>)
            {
                const auto byteIdx = static_cast<size_t>(elemOffset) >> 1;
                const auto shift
                    = static_cast<unsigned>((static_cast<size_t>(elemOffset) & 1u) << 2);
                const auto code = static_cast<uint8_t>((packedBytes[byteIdx] >> shift) & 0x0Fu);
                return T::from_bits(code);
            }
            else if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::fp6_e2m3>
                              || std::is_same_v<T, hipdnn_data_sdk::types::fp6_e3m2>)
            {
                const auto bitOffset = static_cast<size_t>(elemOffset) * 6u;
                const size_t byteIdx = bitOffset >> 3;
                const auto bit = static_cast<unsigned>(bitOffset & 7u);
                const unsigned int low = static_cast<unsigned int>(packedBytes[byteIdx]) >> bit;
                const unsigned int high
                    = (bit > 2u)
                          ? (static_cast<unsigned int>(packedBytes[byteIdx + 1]) << (8u - bit))
                          : 0u;
                const auto code = static_cast<uint8_t>((low | high) & 0x3Fu);
                return T::from_bits(code);
            }
        }
        return *static_cast<const T*>(tensor->hostDataOffsetFromIndex(tensor->getIndex(indices)));
    }
};

template <typename T>
double toDouble(T value)
{
    if constexpr(std::is_same_v<T, double> || std::is_integral_v<T>)
    {
        return static_cast<double>(value);
    }
    else
    {
        return static_cast<double>(static_cast<float>(value));
    }
}

inline int severityRank(double value)
{
    if(std::isnan(value))
    {
        return 2;
    }
    if(std::isinf(value))
    {
        return 1;
    }
    return 0;
}

// Strict weak ordering for mismatch severity: NaN > Inf > larger finite absDiff.
inline bool isMoreSevere(double lhs, double rhs)
{
    const int lhsRank = severityRank(lhs);
    const int rhsRank = severityRank(rhs);
    if(lhsRank != rhsRank)
    {
        return lhsRank > rhsRank;
    }
    if(lhsRank == 0)
    {
        return lhs > rhs;
    }
    return false;
}

} // namespace tensor_diff_detail

struct TensorDiffEntry
{
    std::vector<int64_t> indices;
    double refValue;
    double implValue;
    double absDiff;
};

struct TensorDiffSummary
{
    size_t totalElements;
    size_t mismatchCount;
    double maxAbsDiff;
    double meanAbsDiff;
    std::vector<int64_t> maxDiffIndices;
    std::vector<TensorDiffEntry> worstMismatches;
};

template <class T>
TensorDiffSummary computeTensorDiff(hipdnn_data_sdk::utilities::ITensor& reference,
                                    hipdnn_data_sdk::utilities::ITensor& implementation,
                                    float absoluteTolerance,
                                    float relativeTolerance,
                                    size_t maxMismatches = 5,
                                    MatchingInfinities matchingInfinities
                                    = MatchingInfinities::REJECTED)
{
    TensorDiffSummary summary{};
    summary.totalElements = 0;
    summary.mismatchCount = 0;
    summary.maxAbsDiff = 0.0;
    summary.meanAbsDiff = 0.0;

    const auto raggedLayout = reference.raggedIterationInfo();
    if(reference.elementCount() != implementation.elementCount()
       || reference.dims() != implementation.dims()
       || raggedLayout != implementation.raggedIterationInfo())
    {
        return summary;
    }
    const bool isRagged = raggedLayout.has_value();

    const tensor_diff_detail::TensorValueAccessor<T> refAccessor(reference);
    const tensor_diff_detail::TensorValueAccessor<T> implAccessor(implementation);

    double sumAbsDiff = 0.0;
    size_t finiteMismatchCount = 0;
    std::mutex mtx;
    std::atomic<size_t> comparedCount(0);

    const auto diffFunc = [&](const std::vector<int64_t>& indices) {
        if(isRagged && raggedLayout->isOutOfBlock(indices))
        {
            return;
        }

        T refValue = refAccessor.getHostValue(indices);
        T implValue = implAccessor.getHostValue(indices);

        // A ragged reference marks the positions it leaves undefined with NaN (RFC 0014).
        if(isRagged)
        {
            if constexpr(!std::is_integral_v<T>)
            {
                using hipdnn_data_sdk::types::isnan;
                if(isnan(refValue))
                {
                    return;
                }
            }
            comparedCount.fetch_add(1, std::memory_order_relaxed);
        }

        const double refDouble = tensor_diff_detail::toDouble(refValue);
        const double implDouble = tensor_diff_detail::toDouble(implValue);
        bool isMismatch = false;
        bool isFiniteMismatch = false;
        double absDiff = 0.0;

        if constexpr(std::is_same_v<T, int64_t>)
        {
            const uint64_t exactAbsDiff
                = (implValue >= refValue)
                      ? (static_cast<uint64_t>(implValue) - static_cast<uint64_t>(refValue))
                      : (static_cast<uint64_t>(refValue) - static_cast<uint64_t>(implValue));
            absDiff = static_cast<double>(exactAbsDiff);
            const double threshold
                = static_cast<double>(absoluteTolerance)
                  + static_cast<double>(relativeTolerance) * std::fabs(refDouble);

            if(std::isnan(threshold) || threshold >= std::ldexp(1.0, 64))
            {
                isMismatch = false;
            }
            else if(threshold < 0.0)
            {
                isMismatch = true;
            }
            else
            {
                isMismatch = exactAbsDiff > static_cast<uint64_t>(std::floor(threshold));
            }
            isFiniteMismatch = isMismatch;
        }
        else if constexpr(std::is_integral_v<T>)
        {
            absDiff = std::fabs(implDouble - refDouble);
            const double threshold
                = static_cast<double>(absoluteTolerance)
                  + static_cast<double>(relativeTolerance) * std::fabs(refDouble);
            isMismatch = (absDiff > threshold);
            isFiniteMismatch = isMismatch;
        }
        else
        {
            const bool refNaN = std::isnan(refDouble);
            const bool implNaN = std::isnan(implDouble);
            const bool refInf = std::isinf(refDouble);
            const bool implInf = std::isinf(implDouble);

            if(refInf && implInf && (std::signbit(refDouble) == std::signbit(implDouble)))
            {
                if(matchingInfinities == MatchingInfinities::ACCEPTED)
                {
                    return;
                }
                isMismatch = true;
                absDiff = std::fabs(implDouble - refDouble);
            }
            else if(refNaN || implNaN || refInf || implInf)
            {
                isMismatch = true;
                absDiff = std::fabs(implDouble - refDouble);
            }
            else
            {
                absDiff = std::fabs(implDouble - refDouble);
                const double threshold
                    = static_cast<double>(absoluteTolerance)
                      + static_cast<double>(relativeTolerance) * std::fabs(refDouble);
                isMismatch = (absDiff > threshold);
                isFiniteMismatch = isMismatch;
            }
        }

        if(isMismatch)
        {
            const std::lock_guard<std::mutex> lock(mtx);
            if(summary.mismatchCount == 0
               || tensor_diff_detail::isMoreSevere(absDiff, summary.maxAbsDiff))
            {
                summary.maxAbsDiff = absDiff;
                summary.maxDiffIndices = indices;
            }

            ++summary.mismatchCount;
            if(isFiniteMismatch)
            {
                ++finiteMismatchCount;
                sumAbsDiff += absDiff;
            }

            if(maxMismatches > 0)
            {
                if(summary.worstMismatches.size() < maxMismatches)
                {
                    summary.worstMismatches.push_back({indices, refDouble, implDouble, absDiff});
                }
                else
                {
                    const auto minIt = std::min_element(
                        summary.worstMismatches.begin(),
                        summary.worstMismatches.end(),
                        [](const TensorDiffEntry& a, const TensorDiffEntry& b) {
                            return tensor_diff_detail::isMoreSevere(b.absDiff, a.absDiff);
                        });
                    if(tensor_diff_detail::isMoreSevere(absDiff, minIt->absDiff))
                    {
                        *minIt = {indices, refDouble, implDouble, absDiff};
                    }
                }
            }
        }
    };

    const auto parallelFunc
        = hipdnn_test_sdk::detail::makeParallelTensorFunctor(diffFunc, reference.dims());
    parallelFunc(std::thread::hardware_concurrency());

    summary.totalElements = isRagged ? comparedCount.load() : reference.elementCount();

    if(finiteMismatchCount > 0)
    {
        summary.meanAbsDiff = sumAbsDiff / static_cast<double>(finiteMismatchCount);
    }

    if(summary.mismatchCount > 0)
    {
        std::sort(summary.worstMismatches.begin(),
                  summary.worstMismatches.end(),
                  [](const TensorDiffEntry& a, const TensorDiffEntry& b) {
                      return tensor_diff_detail::isMoreSevere(a.absDiff, b.absDiff);
                  });
    }

    return summary;
}

inline void printTensorDiffSummary(std::ostream& os,
                                   const std::string& tensorName,
                                   const TensorDiffSummary& summary)
{
    os << "  Tensor diff for \"" << tensorName << "\":\n";
    os << "    Total elements: " << summary.totalElements << "\n";
    double mismatchPct = 0.0;
    if(summary.totalElements > 0)
    {
        mismatchPct = 100.0 * static_cast<double>(summary.mismatchCount)
                      / static_cast<double>(summary.totalElements);
    }
    os << "    Mismatched:     " << summary.mismatchCount << " (" << std::fixed
       << std::setprecision(2) << mismatchPct << "%)\n";
    os << "    Max abs diff:   " << std::scientific << std::setprecision(6) << summary.maxAbsDiff;
    if(!summary.maxDiffIndices.empty())
    {
        os << " at " << StreamVec(summary.maxDiffIndices);
    }
    os << "\n";
    os << "    Mean abs diff:  " << summary.meanAbsDiff << "\n";

    if(!summary.worstMismatches.empty())
    {
        os << "    Worst mismatches:\n";
        for(const auto& entry : summary.worstMismatches)
        {
            os << "      " << StreamVec(entry.indices) << ": ref=" << std::setprecision(6)
               << entry.refValue << ", impl=" << entry.implValue << ", diff=" << entry.absDiff
               << "\n";
        }
    }

    os << std::defaultfloat;
}

inline void printRaggedLayoutMismatch(std::ostream& os,
                                      const std::string& tensorName,
                                      const hipdnn_data_sdk::utilities::ITensor& reference,
                                      const hipdnn_data_sdk::utilities::ITensor& implementation)
{
    const auto describeLayout = [](const hipdnn_data_sdk::utilities::ITensor& tensor) {
        const auto layout = tensor.raggedIterationInfo();
        if(!layout.has_value())
        {
            return std::string("dense");
        }
        std::ostringstream description;
        description << "ragged origins " << StreamVec(layout->origins) << " lengths "
                    << StreamVec(layout->lengths) << " seq axis " << layout->seqAxis
                    << " seq stride " << layout->seqStride;
        return description.str();
    };

    os << "  Tensor diff for \"" << tensorName << "\": ragged layout mismatch - reference "
       << describeLayout(reference) << " vs implementation " << describeLayout(implementation)
       << "\n";
}

template <class T>
void printTensorDiff(std::ostream& os,
                     const std::string& tensorName,
                     hipdnn_data_sdk::utilities::ITensor& reference,
                     hipdnn_data_sdk::utilities::ITensor& implementation,
                     float absoluteTolerance,
                     float relativeTolerance,
                     size_t maxMismatches = 5,
                     MatchingInfinities matchingInfinities = MatchingInfinities::REJECTED)
{
    const auto summary = computeTensorDiff<T>(reference,
                                              implementation,
                                              absoluteTolerance,
                                              relativeTolerance,
                                              maxMismatches,
                                              matchingInfinities);
    printTensorDiffSummary(os, tensorName, summary);
}

template <class T>
bool validateAndReport(std::ostream& os,
                       const std::string& tensorName,
                       const IReferenceValidation& validator,
                       hipdnn_data_sdk::utilities::ITensor& reference,
                       hipdnn_data_sdk::utilities::ITensor& implementation,
                       float absoluteTolerance,
                       float relativeTolerance)
{
    const bool valid = validator.allClose(reference, implementation);
    os << "  " << tensorName << ": " << (valid ? "successful" : "failed") << "\n";
    if(!valid)
    {
        if(reference.raggedIterationInfo() != implementation.raggedIterationInfo())
        {
            printRaggedLayoutMismatch(os, tensorName, reference, implementation);
        }
        else if(reference.elementCount() != implementation.elementCount()
                || reference.dims() != implementation.dims())
        {
            os << "  Tensor diff for \"" << tensorName << "\": shape mismatch - reference "
               << StreamVec(reference.dims()) << " vs implementation "
               << StreamVec(implementation.dims()) << "\n";
        }
        else
        {
            printTensorDiff<T>(
                os, tensorName, reference, implementation, absoluteTolerance, relativeTolerance);
        }
    }
    return valid;
}

} // namespace hipdnn_test_sdk::utilities
