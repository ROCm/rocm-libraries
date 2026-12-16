// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedSubByteTensor.hpp>
#include <hipdnn_data_sdk/utilities/TensorView.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

namespace hipdnn_test_sdk::utilities
{

/// Whether a comparison treats same-signed infinities in the reference and the
/// implementation as equal.
///
/// REJECTED is the default: an unexpected infinity is normally a real defect, most often an
/// output element the operation never wrote. ACCEPTED is for outputs whose correct value is
/// infinite on both sides, such as an SDPA forward STATS (log-sum-exp) tensor holding -inf
/// for every fully masked causal row.
enum class MatchingInfinities
{
    REJECTED,
    ACCEPTED
};

namespace validation_detail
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
            if(auto* packed
               = dynamic_cast<hipdnn_data_sdk::utilities::PackedSubByteTensor<T, 4>*>(&t))
            {
                packedBytes = static_cast<const uint8_t*>(packed->rawHostData());
                strides = &packed->strides();
            }
        }
        else if constexpr(std::is_same_v<T, hipdnn_data_sdk::types::fp6_e2m3>
                          || std::is_same_v<T, hipdnn_data_sdk::types::fp6_e3m2>)
        {
            if(auto* packed
               = dynamic_cast<hipdnn_data_sdk::utilities::PackedSubByteTensor<T, 6>*>(&t))
            {
                packedBytes = static_cast<const uint8_t*>(packed->rawHostData());
                strides = &packed->strides();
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

} // namespace validation_detail

template <class T>
class CpuFpReferenceValidation : public IReferenceValidation
{
public:
    // NOLINTNEXTLINE(readability-redundant-casting) - cast needed for non-float T types
    CpuFpReferenceValidation(float absoluteTolerance = float(std::numeric_limits<T>::epsilon()),
                             // NOLINTNEXTLINE(readability-redundant-casting)
                             float relativeTolerance = float(std::numeric_limits<T>::epsilon()),
                             MatchingInfinities matchingInfinities = MatchingInfinities::REJECTED)
        : _absoluteTolerance(absoluteTolerance)
        , _relativeTolerance(relativeTolerance)
        , _matchingInfinities(matchingInfinities)
    {
        if(absoluteTolerance < 0.0f || relativeTolerance < 0.0f || std::isnan(absoluteTolerance)
           || std::isnan(relativeTolerance) || std::isinf(absoluteTolerance)
           || std::isinf(relativeTolerance))
        {
            throw std::invalid_argument("Tolerances must be finite and non-negative");
        }
    }

    ~CpuFpReferenceValidation() override = default;

    // NOLINTNEXTLINE(portability-template-virtual-member-function)
    bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const override
    {
        const auto raggedLayout = reference.raggedIterationInfo();
        if(reference.elementCount() != implementation.elementCount()
           || reference.dims() != implementation.dims()
           || raggedLayout != implementation.raggedIterationInfo())
        {
            return false;
        }
        const bool isRagged = raggedLayout.has_value();

        const validation_detail::TensorValueAccessor<T> refAccessor(reference);
        const validation_detail::TensorValueAccessor<T> implAccessor(implementation);

        std::atomic<bool> result(true);
        std::atomic<size_t> comparedCount(0);

        const auto validateFunc = [&](const std::vector<int64_t>& indices) {
            using hipdnn_data_sdk::types::isnan;
            using hipdnn_data_sdk::types::isinf;
            using hipdnn_data_sdk::types::signbit;
            if(isRagged && raggedLayout->isOutOfBlock(indices))
            {
                return result.load(std::memory_order_relaxed);
            }

            T refValue = refAccessor.getHostValue(indices);
            T implValue = implAccessor.getHostValue(indices);

            // A ragged reference marks the positions it leaves undefined with NaN (RFC 0014).
            if(isRagged)
            {
                if(isnan(refValue))
                {
                    return result.load(std::memory_order_relaxed);
                }
                comparedCount.fetch_add(1, std::memory_order_relaxed);
            }

            const bool refIsInf = isinf(refValue);
            const bool implIsInf = isinf(implValue);

            if(_matchingInfinities == MatchingInfinities::ACCEPTED && refIsInf && implIsInf
               && signbit(refValue) == signbit(implValue))
            {
                return result.load(std::memory_order_relaxed);
            }

            if(isnan(refValue) || refIsInf || isnan(implValue) || implIsInf)
            {
                HIPDNN_SDK_LOG_ERROR(
                    "NaN or Inf detected at indices "
                    << StreamVec(indices) << ": reference value = " << refValue
                    << ", implementation value = " << implValue
                    << ". This may indicate an output element was not written by the operation.");
                result.store(false, std::memory_order_relaxed);
                return result.load(std::memory_order_relaxed);
            }

            const double refDouble = validation_detail::toDouble(refValue);
            const double implDouble = validation_detail::toDouble(implValue);
            const double absDiff = std::fabs(implDouble - refDouble);
            const double threshold
                = static_cast<double>(_absoluteTolerance)
                  + static_cast<double>(_relativeTolerance) * std::fabs(refDouble);

            if(absDiff > threshold)
            {
                // Log error and mark as failed
                HIPDNN_SDK_LOG_ERROR(
                    "Validation failed at indices "
                    << StreamVec(indices) << ": reference value = " << refValue
                    << ", implementation value = " << implValue
                    << ", absolute difference = " << absDiff << ", threshold = " << threshold
                    << ", difference - threshold = " << (absDiff - threshold)
                    << ", (atol=" << _absoluteTolerance << ", rtol=" << _relativeTolerance << ")");
                result.store(false, std::memory_order_relaxed);
            }
            return result.load(std::memory_order_relaxed);
        };

        // Create and execute parallel functor
        const auto parallelFunc
            = hipdnn_test_sdk::detail::makeParallelTensorFunctor(validateFunc, reference.dims());
        parallelFunc(std::thread::hardware_concurrency());

        if(isRagged && reference.elementCount() > 0 && comparedCount.load() == 0)
        {
            HIPDNN_SDK_LOG_ERROR("No element of the ragged reference was compared: every "
                                 "in-block reference value is NaN.");
            return false;
        }

        return result.load();
    }

private:
    float _absoluteTolerance;
    float _relativeTolerance;
    MatchingInfinities _matchingInfinities;
};

template <class T>
class CpuIntReferenceValidation : public IReferenceValidation
{
public:
    CpuIntReferenceValidation() = default;
    ~CpuIntReferenceValidation() override = default;

    // NOLINTNEXTLINE(portability-template-virtual-member-function)
    bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const override
    {
        const auto raggedLayout = reference.raggedIterationInfo();
        if(reference.elementCount() != implementation.elementCount()
           || reference.dims() != implementation.dims()
           || raggedLayout != implementation.raggedIterationInfo())
        {
            return false;
        }

        hipdnn_data_sdk::utilities::TensorView<T> refView(reference);
        hipdnn_data_sdk::utilities::TensorView<T> implView(implementation);

        std::atomic<bool> result(true);

        const auto validateFunc = [&](const std::vector<int64_t>& indices) {
            if(raggedLayout.has_value() && raggedLayout->isOutOfBlock(indices))
            {
                return result.load(std::memory_order_relaxed);
            }

            T refValue = refView.getHostValue(indices);
            T implValue = implView.getHostValue(indices);

            if constexpr(!std::is_same_v<T, bool>)
            {
                if(refValue == std::numeric_limits<T>::max()
                   || implValue == std::numeric_limits<T>::max())
                {
                    HIPDNN_SDK_LOG_ERROR("Sentinel value detected at indices "
                                         << StreamVec(indices) << ": reference value = " << refValue
                                         << ", implementation value = " << implValue
                                         << ". This may indicate an output element was not written "
                                            "by the operation.");
                    result.store(false, std::memory_order_relaxed);
                    return result.load(std::memory_order_relaxed);
                }
            }

            // Integer values must be equal
            if(refValue != implValue)
            {
                const unsigned long long absDiff = [&]() -> unsigned long long {
                    if constexpr(std::is_same_v<T, bool>)
                    {
                        return 1;
                    }
                    else
                    {
                        using U = std::make_unsigned_t<T>;
                        const U high = static_cast<U>(refValue < implValue ? implValue : refValue);
                        const U low = static_cast<U>(refValue < implValue ? refValue : implValue);
                        return static_cast<U>(high - low);
                    }
                }();

                // Log error and mark as failed
                HIPDNN_SDK_LOG_ERROR("Validation failed for integer values at indices "
                                     << StreamVec(indices) << ": reference value = " << refValue
                                     << ", implementation value = " << implValue
                                     << ", absolute difference = " << absDiff);
                result.store(false, std::memory_order_relaxed);
            }
            return result.load(std::memory_order_relaxed);
        };

        // Create and execute parallel functor
        const auto parallelFunc
            = hipdnn_test_sdk::detail::makeParallelTensorFunctor(validateFunc, reference.dims());
        parallelFunc(std::thread::hardware_concurrency());

        return result.load();
    }
};

/// Named apart from hipdnn_test_sdk::detail, which headers in this namespace reach unqualified.
namespace validation_detail
{

/// Integer element types have no infinity, so the relaxation is reported rather than
/// silently ignored.
inline void rejectMatchingInfinitiesRequest(MatchingInfinities matchingInfinities)
{
    if(matchingInfinities == MatchingInfinities::ACCEPTED)
    {
        throw std::runtime_error(
            "Matching infinity allClose validator requires a floating point data type");
    }
}

/// Shared body of createAllCloseValidator and createAllCloseMatchingInfinitiesValidator.
inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    makeAllCloseValidator(hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                          float absoluteTolerance,
                          float relativeTolerance,
                          MatchingInfinities matchingInfinities)
{
    switch(dataType)
    {
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT:
        return std::make_unique<CpuFpReferenceValidation<float>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::HALF:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::half>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE:
        return std::make_unique<CpuFpReferenceValidation<double>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    // fp8 outputs (cuDNN sdpa_fp8 O) compare their decoded values.
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3_FNUZ:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2_FNUZ:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E8M0:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e8m0>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP4_E2M1:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp4_e2m1>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E2M3:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e2m3>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP6_E3M2:
        return std::make_unique<CpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e3m2>>(
            absoluteTolerance, relativeTolerance, matchingInfinities);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::INT8:
        rejectMatchingInfinitiesRequest(matchingInfinities);
        return std::make_unique<CpuIntReferenceValidation<int8_t>>();
    case hipdnn_flatbuffers_sdk::data_objects::DataType::UINT8:
        rejectMatchingInfinitiesRequest(matchingInfinities);
        return std::make_unique<CpuIntReferenceValidation<uint8_t>>();
    case hipdnn_flatbuffers_sdk::data_objects::DataType::INT32:
        rejectMatchingInfinitiesRequest(matchingInfinities);
        return std::make_unique<CpuIntReferenceValidation<int32_t>>();
    case hipdnn_flatbuffers_sdk::data_objects::DataType::INT64:
        rejectMatchingInfinitiesRequest(matchingInfinities);
        return std::make_unique<CpuIntReferenceValidation<int64_t>>();
    case hipdnn_flatbuffers_sdk::data_objects::DataType::BOOLEAN:
        rejectMatchingInfinitiesRequest(matchingInfinities);
        return std::make_unique<CpuIntReferenceValidation<bool>>();
    default:
        throw std::runtime_error("Unsupported data type for allClose validator");
    }
}

} // namespace validation_detail

inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createAllCloseValidator(hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                            float absoluteTolerance = std::numeric_limits<float>::epsilon(),
                            float relativeTolerance = std::numeric_limits<float>::epsilon())
{
    return validation_detail::makeAllCloseValidator(
        dataType, absoluteTolerance, relativeTolerance, MatchingInfinities::REJECTED);
}

/// Builds a validator for an output whose correct value is infinite in the reference and on
/// the device alike, such as the SDPA forward STATS (log-sum-exp) tensor. Same-signed
/// infinities compare equal; NaN, opposite-signed infinities and finite-versus-infinite
/// disagreements still fail, and finite elements compare as usual.
///
/// Throws for integer data types, which have no infinity to match.
inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createAllCloseMatchingInfinitiesValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
        float absoluteTolerance,
        float relativeTolerance)
{
    return validation_detail::makeAllCloseValidator(
        dataType, absoluteTolerance, relativeTolerance, MatchingInfinities::ACCEPTED);
}

template <typename T>
inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createAllCloseValidator(float absoluteTolerance = float(std::numeric_limits<T>::epsilon()),
                            float relativeTolerance = float(std::numeric_limits<T>::epsilon()))
{
    if constexpr(std::is_integral_v<T>)
    {
        return std::make_unique<CpuIntReferenceValidation<T>>();
    }
    else
    {
        return std::make_unique<CpuFpReferenceValidation<T>>(absoluteTolerance, relativeTolerance);
    }
}

} // namespace hipdnn_test_sdk::utilities
