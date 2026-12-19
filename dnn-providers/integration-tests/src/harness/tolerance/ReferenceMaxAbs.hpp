// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <thread>
#include <vector>

#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/TensorView.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

#include "harness/ValidationSite.hpp"
#include "harness/bundle/LiveRows.hpp"
#include "harness/bundle/OutputComparison.hpp"

namespace hipdnn_integration_tests::tolerance
{

namespace ref_max_abs_detail
{

inline void atomicMaxDouble(std::atomic<uint64_t>& target, double candidate)
{
    uint64_t candBits = 0;
    std::memcpy(&candBits, &candidate, sizeof(candBits));
    uint64_t cur = target.load(std::memory_order_relaxed);
    while(candBits > cur
          && !target.compare_exchange_weak(
              cur, candBits, std::memory_order_relaxed, std::memory_order_relaxed))
    {
    }
}

template <typename T>
struct IeeeBitTraits;

template <>
struct IeeeBitTraits<float>
{
    using Bits = uint32_t;
    static constexpr Bits SIGN_MASK = 0x7FFFFFFFU;
    static constexpr Bits EXP_MASK = 0x7F800000U;

    static double toDouble(Bits magBits)
    {
        float value = 0.0f;
        std::memcpy(&value, &magBits, sizeof(value));
        return static_cast<double>(value);
    }
};

template <>
struct IeeeBitTraits<hipdnn_data_sdk::types::half>
{
    using Bits = uint16_t;
    static constexpr Bits SIGN_MASK = 0x7FFFU;
    static constexpr Bits EXP_MASK = 0x7C00U;

    static double toDouble(Bits magBits)
    {
        hipdnn_data_sdk::types::half value{};
        std::memcpy(&value, &magBits, sizeof(value));
        return static_cast<double>(value);
    }
};

template <>
struct IeeeBitTraits<hipdnn_data_sdk::types::bfloat16>
{
    using Bits = uint16_t;
    static constexpr Bits SIGN_MASK = 0x7FFFU;
    static constexpr Bits EXP_MASK = 0x7F80U;

    static double toDouble(Bits magBits)
    {
        const uint32_t f32Bits = static_cast<uint32_t>(magBits) << 16U;
        float value = 0.0f;
        std::memcpy(&value, &f32Bits, sizeof(value));
        return static_cast<double>(value);
    }
};

template <>
struct IeeeBitTraits<double>
{
    using Bits = uint64_t;
    static constexpr Bits SIGN_MASK = 0x7FFFFFFFFFFFFFFFULL;
    static constexpr Bits EXP_MASK = 0x7FF0000000000000ULL;

    static double toDouble(Bits magBits)
    {
        double value = 0.0;
        std::memcpy(&value, &magBits, sizeof(value));
        return value;
    }
};

template <typename T>
std::optional<double> packedDenseHostMaxAbs(const void* rawHost, size_t n)
{
    using Traits = IeeeBitTraits<T>;
    using Bits = typename Traits::Bits;
    static_assert(sizeof(T) == sizeof(Bits), "IEEE bit trait width must match element width");

    if(n == 0)
    {
        return 0.0;
    }

    const auto* rawBytes = static_cast<const unsigned char*>(rawHost);
    const auto scanRange = [&](size_t begin, size_t end, Bits& outMax, bool& outNonFinite) {
        Bits localMax = 0;
        for(size_t i = begin; i < end; ++i)
        {
            Bits bits = 0;
            std::memcpy(&bits, rawBytes + (i * sizeof(Bits)), sizeof(Bits));
            const auto mag = static_cast<Bits>(bits & Traits::SIGN_MASK);
            if((mag & Traits::EXP_MASK) == Traits::EXP_MASK)
            {
                outNonFinite = true;
                return;
            }
            if(mag > localMax)
            {
                localMax = mag;
            }
        }
        outMax = localMax;
    };

    constexpr size_t PARALLEL_THRESHOLD = 1048576;

    const unsigned int hwThreads = std::thread::hardware_concurrency();
    const unsigned int numThreads
        = (n >= PARALLEL_THRESHOLD && hwThreads > 1) ? std::min<unsigned int>(hwThreads, 16U) : 1U;

    if(numThreads <= 1U)
    {
        Bits maxBits = 0;
        bool nonFinite = false;
        scanRange(0, n, maxBits, nonFinite);
        if(nonFinite)
        {
            return std::nullopt;
        }
        return Traits::toDouble(maxBits);
    }

    std::vector<Bits> partialMax(numThreads, 0);
    std::vector<uint8_t> partialNonFinite(numThreads, 0);
    std::vector<std::thread> workers;
    workers.reserve(numThreads - 1U);

    const size_t chunk = (n + numThreads - 1U) / numThreads;
    for(unsigned int t = 0; t + 1U < numThreads; ++t)
    {
        const size_t begin = std::min(n, static_cast<size_t>(t) * chunk);
        const size_t end = std::min(n, begin + chunk);
        workers.emplace_back([&, t, begin, end]() {
            bool nf = false;
            scanRange(begin, end, partialMax[t], nf);
            partialNonFinite[t] = nf ? 1U : 0U;
        });
    }
    {
        const unsigned int last = numThreads - 1U;
        const size_t begin = std::min(n, static_cast<size_t>(last) * chunk);
        bool nf = false;
        scanRange(begin, n, partialMax[last], nf);
        partialNonFinite[last] = nf ? 1U : 0U;
    }
    for(auto& w : workers)
    {
        w.join();
    }

    Bits overallMax = 0;
    for(unsigned int t = 0; t < numThreads; ++t)
    {
        if(partialNonFinite[t] != 0U)
        {
            return std::nullopt;
        }
        overallMax = std::max(overallMax, partialMax[t]);
    }
    return Traits::toDouble(overallMax);
}

// Host max|x| over packed, strided, ragged, or LiveRowView tensors.
// Matches CpuFpReferenceValidation::allClose semantics for ragged layouts (RFC 0014):
//   - Positions where raggedLayout->isOutOfBlock(indices) is true are skipped.
//   - NaN in a ragged tensor marks an undefined/unwritten position and is skipped.
//   - Inf anywhere (or NaN in a dense tensor) returns std::nullopt so callers fall back to O(1).
//   - An empty tensor (or a ragged tensor with zero live elements) returns 0.0.
template <typename T>
std::optional<double> hostMaxAbsTyped(hipdnn_data_sdk::utilities::ITensor& tensor)
{
    const auto raggedLayout = tensor.raggedIterationInfo();
    const bool isRagged = raggedLayout.has_value();

    if(!isRagged && tensor.isPacked())
    {
        return packedDenseHostMaxAbs<T>(tensor.rawHostData(), tensor.elementCount());
    }

    if(tensor.elementCount() == 0)
    {
        return 0.0;
    }

    // Materialize host memory on one thread before parallel element reads.
    static_cast<void>(tensor.rawHostData());

    hipdnn_data_sdk::utilities::TensorView<T> view(tensor);
    std::atomic<uint64_t> maxBits{0};
    std::atomic<bool> hasNonFinite{false};

    const auto scanFunc = [&](const std::vector<int64_t>& indices) {
        using hipdnn_data_sdk::types::isinf;
        using hipdnn_data_sdk::types::isnan;
        if(hasNonFinite.load(std::memory_order_relaxed))
        {
            return false;
        }
        if(isRagged && raggedLayout->isOutOfBlock(indices))
        {
            return true;
        }

        const T val = view.getHostValue(indices);
        if(isRagged && isnan(val))
        {
            return true;
        }
        if(isnan(val) || isinf(val))
        {
            hasNonFinite.store(true, std::memory_order_relaxed);
            return false;
        }

        const double mag = std::abs(static_cast<double>(val));
        atomicMaxDouble(maxBits, mag);
        return true;
    };

    const auto parallelFunc
        = hipdnn_test_sdk::detail::makeParallelTensorFunctor(scanFunc, tensor.dims());
    parallelFunc(std::max(1U, std::thread::hardware_concurrency()));

    if(hasNonFinite.load(std::memory_order_relaxed))
    {
        return std::nullopt;
    }

    double result = 0.0;
    const uint64_t bits = maxBits.load(std::memory_order_relaxed);
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

} // namespace ref_max_abs_detail

/// Computes max|x| of `tensor` on the host, supporting packed, strided, ragged, and LiveRowView
/// layouts. Returns std::nullopt for unsupported types or non-finite live elements.
inline std::optional<double> hostMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor,
                                        hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(dataType)
    {
    case DataType::FLOAT:
        return ref_max_abs_detail::hostMaxAbsTyped<float>(tensor);
    case DataType::HALF:
        return ref_max_abs_detail::hostMaxAbsTyped<hipdnn_data_sdk::types::half>(tensor);
    case DataType::BFLOAT16:
        return ref_max_abs_detail::hostMaxAbsTyped<hipdnn_data_sdk::types::bfloat16>(tensor);
    case DataType::DOUBLE:
        return ref_max_abs_detail::hostMaxAbsTyped<double>(tensor);
    default:
        return std::nullopt;
    }
}

/// Computes max|x| of a reference output tensor on the appropriate site.
/// - Dense outputs with `liveRows` wrap `reference` in a LiveRowView and scan live rows on host.
/// - Ragged outputs (`reference.raggedIterationInfo().has_value()`) scan live elements on host
///   using RFC 0014 out-of-block and NaN-padding skip rules.
/// - Dense outputs at ValidationSite::DEVICE run the grid-stride GPU `validateMaxAbs` kernel.
/// Returns std::nullopt if the type is unsupported or any live element is non-finite.
inline std::optional<double>
    referenceMaxAbs(hipdnn_data_sdk::utilities::ITensor& reference,
                    hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                    ValidationSite site,
                    const bundle::LiveRows* liveRows = nullptr)
{
    if(liveRows != nullptr)
    {
        const auto view = bundle::detail::makeLiveRowView(reference, dataType, *liveRows);
        return hostMaxAbs(*view, dataType);
    }

    if(reference.raggedIterationInfo().has_value())
    {
        return hostMaxAbs(reference, dataType);
    }

    const auto frontendType = hipdnn_test_sdk::utilities::sdkToFrontendDataType(dataType);
    if(site == ValidationSite::DEVICE && hipdnn_gpu_ref::hasGpuMaxAbs(frontendType))
    {
        const double maxAbs = hipdnn_gpu_ref::computeGpuMaxAbs(frontendType, reference);
        if(!std::isfinite(maxAbs))
        {
            return std::nullopt;
        }
        return maxAbs;
    }

    return hostMaxAbs(reference, dataType);
}

} // namespace hipdnn_integration_tests::tolerance
