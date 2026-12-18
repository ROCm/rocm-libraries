// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <type_traits>

#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/TensorView.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/CpuFpReferenceUtilities.hpp>

namespace hipdnn_test_sdk::utilities
{

namespace rms_validation_detail
{

template <typename T>
constexpr bool IS_FP8_V = std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3>
                          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e4m3_fnuz>
                          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2>
                          || std::is_same_v<T, hipdnn_data_sdk::types::fp8_e5m2_fnuz>;

} // namespace rms_validation_detail

// CPU validator that uses MIOpen RMS calculation for comparing tensor likes.
// Can be used to replicate MIOpen's RMS tolerance checks in unit tests.
// Note that this class does not use the absolute tolerance value, as MIOpen's
// RMS check is only relative tolerance based. We recommend using cpu_fp_reference_validation
// instead, but this class can be used to compare with MIOpen tolerance checks.
template <class T>
class CpuFpReferenceMiopenRmsValidation : public IReferenceValidation
{
public:
    CpuFpReferenceMiopenRmsValidation(T relativeTolerance = std::numeric_limits<T>::epsilon())
        : _relativeTolerance(static_cast<double>(relativeTolerance))
    {
        using hipdnn_data_sdk::types::isinf;
        using hipdnn_data_sdk::types::isnan;
        if(_relativeTolerance < 0.0 || isnan(relativeTolerance) || isinf(relativeTolerance))
        {
            throw std::invalid_argument("Tolerance must be finite and non-negative");
        }
    }

    template <typename U = T, std::enable_if_t<rms_validation_detail::IS_FP8_V<U>, int> = 0>
    explicit CpuFpReferenceMiopenRmsValidation(float relativeTolerance)
        : _relativeTolerance(static_cast<double>(relativeTolerance))
    {
        if(!std::isfinite(_relativeTolerance) || _relativeTolerance < 0.0)
        {
            throw std::invalid_argument("Tolerance must be finite and non-negative");
        }
    }

    ~CpuFpReferenceMiopenRmsValidation() override = default;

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

        if(reference.elementCount() == 0)
        {
            return true;
        }
        const bool isRagged = raggedLayout.has_value();

        std::atomic<double> squareDifference(0.0);
        std::atomic<double> maxRefMagnitude(0.0);
        std::atomic<double> maxImplMagnitude(0.0);
        std::atomic<bool> hasNanOrInf(false);
        std::atomic<size_t> comparedCount(0);

        hipdnn_data_sdk::utilities::TensorView<T> refView(reference);
        hipdnn_data_sdk::utilities::TensorView<T> implView(implementation);

        const auto validateFunc = [&](const std::vector<int64_t>& indices) {
            using hipdnn_data_sdk::types::fabs;
            using hipdnn_data_sdk::types::isnan;
            using hipdnn_data_sdk::types::isinf;
            if(isRagged && raggedLayout->isOutOfBlock(indices))
            {
                return;
            }

            T refValueT = refView.getHostValue(indices);
            T implValueT = implView.getHostValue(indices);

            // A ragged reference marks the positions it leaves undefined with NaN (RFC 0014).
            if(isRagged)
            {
                if(isnan(refValueT))
                {
                    return;
                }
                comparedCount.fetch_add(1, std::memory_order_relaxed);
            }

            if(isnan(refValueT) || isinf(refValueT) || isnan(implValueT) || isinf(implValueT))
            {
                HIPDNN_SDK_LOG_ERROR(
                    "NaN or Inf detected at indices "
                    << StreamVec(indices) << ": reference value = " << refValueT
                    << ", implementation value = " << implValueT
                    << ". This may indicate an output element was not written by the operation.");
                hasNanOrInf.store(true, std::memory_order_relaxed);
                return;
            }

            const double refValue = std::is_same_v<T, double>
                                        ? static_cast<double>(refValueT)
                                        : static_cast<double>(static_cast<float>(refValueT));
            const double implValue = std::is_same_v<T, double>
                                         ? static_cast<double>(implValueT)
                                         : static_cast<double>(static_cast<float>(implValueT));

            const auto diff = refValue - implValue;
            const double diffSquared = diff * diff;
            double currentSum = squareDifference.load(std::memory_order_relaxed);
            while(!squareDifference.compare_exchange_weak(
                currentSum, currentSum + diffSquared, std::memory_order_relaxed))
            {
            }

            // Track maximum magnitudes
            double currentMaxRef = maxRefMagnitude.load(std::memory_order_relaxed);
            const double absRefValue = fabs(refValue);
            while(absRefValue > currentMaxRef
                  && !maxRefMagnitude.compare_exchange_weak(
                      currentMaxRef, absRefValue, std::memory_order_relaxed))
            {
            }

            double currentMaxImpl = maxImplMagnitude.load(std::memory_order_relaxed);
            const double absImplValue = fabs(implValue);
            while(absImplValue > currentMaxImpl
                  && !maxImplMagnitude.compare_exchange_weak(
                      currentMaxImpl, absImplValue, std::memory_order_relaxed))
            {
            }
        };
        const auto parallelFunc
            = hipdnn_test_sdk::detail::makeParallelTensorFunctor(validateFunc, reference.dims());
        parallelFunc(std::thread::hardware_concurrency());

        if(hasNanOrInf.load())
        {
            return false;
        }

        if(!isRagged)
        {
            return checkRmsError(
                squareDifference, maxRefMagnitude, maxImplMagnitude, reference.elementCount());
        }

        if(comparedCount.load() == 0)
        {
            HIPDNN_SDK_LOG_ERROR("No element of the ragged reference was compared: every "
                                 "in-block reference value is NaN.");
            return false;
        }

        return checkRmsError(
            squareDifference, maxRefMagnitude, maxImplMagnitude, comparedCount.load());
    }

private:
    bool checkRmsError(double squareDifference,
                       double maxRefMagnitude,
                       double maxImplMagnitude,
                       size_t elementCount) const
    {
        using hipdnn_data_sdk::types::max;
        using hipdnn_data_sdk::types::sqrt;
        // Find the maximum magnitude between reference and implementation
        const double maxMagnitude
            = max(max(maxRefMagnitude, maxImplMagnitude), std::numeric_limits<double>::min());

        const double relativeRmsError
            = sqrt(squareDifference) / (sqrt(static_cast<double>(elementCount)) * maxMagnitude);

        if(relativeRmsError > _relativeTolerance)
        {
            HIPDNN_SDK_LOG_ERROR("Validation failed: relative rms error = "
                                 << relativeRmsError
                                 << ", relative tolerance = " << _relativeTolerance);
        }

        return relativeRmsError <= _relativeTolerance;
    }

    // Tolerance for comparison
    double _relativeTolerance;
};

inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createRmsValidator(hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                       float relativeTolerance)
{
    switch(dataType)
    {
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT:
        return std::make_unique<CpuFpReferenceMiopenRmsValidation<float>>(relativeTolerance);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::HALF:
        return std::make_unique<CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::half>>(
            hipdnn_data_sdk::types::half(relativeTolerance));
    case hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16:
        return std::make_unique<
            CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::bfloat16>>(
            hipdnn_data_sdk::types::bfloat16(relativeTolerance));
    case hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE:
        return std::make_unique<CpuFpReferenceMiopenRmsValidation<double>>(
            static_cast<double>(relativeTolerance));
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3:
        return std::make_unique<
            CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::fp8_e4m3>>(relativeTolerance);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E4M3_FNUZ:
        return std::make_unique<
            CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>>(
            relativeTolerance);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2:
        return std::make_unique<
            CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::fp8_e5m2>>(relativeTolerance);
    case hipdnn_flatbuffers_sdk::data_objects::DataType::FP8_E5M2_FNUZ:
        return std::make_unique<
            CpuFpReferenceMiopenRmsValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>>(
            relativeTolerance);
    default:
        throw std::runtime_error("Unsupported data type for RMS validator");
    }
}

} // namespace hipdnn_test_sdk::utilities
