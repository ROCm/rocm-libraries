// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hipdnn-gpu-ref/GpuReferenceValidationFactory.hpp>

#include <cstdint>
#include <stdexcept>

namespace hipdnn_gpu_ref
{

namespace
{

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    makeGpuAllCloseValidator(hipdnn_frontend::DataType dataType,
                             float absoluteTolerance,
                             float relativeTolerance,
                             hipdnn_test_sdk::utilities::MatchingInfinities matchingInfinities,
                             size_t maxMismatchesToReport)
{
    using hipdnn_test_sdk::utilities::MatchingInfinities;

    const auto rejectMatchingInfinities = [matchingInfinities]() {
        if(matchingInfinities == MatchingInfinities::ACCEPTED)
        {
            throw std::runtime_error(
                "Matching infinity allClose validator requires a floating point data type");
        }
    };

    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
        return std::make_unique<GpuFpReferenceValidation<float>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::HALF:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::half>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::BFLOAT16:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::DOUBLE:
        return std::make_unique<GpuFpReferenceValidation<double>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP8_E4M3:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP8_E4M3_FNUZ:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP8_E5M2:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP8_E5M2_FNUZ:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP8_E8M0:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e8m0>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP4_E2M1:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp4_e2m1>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP6_E2M3:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e2m3>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::FP6_E3M2:
        return std::make_unique<GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e3m2>>(
            absoluteTolerance, relativeTolerance, matchingInfinities, maxMismatchesToReport);
    case hipdnn_frontend::DataType::INT8:
        rejectMatchingInfinities();
        return std::make_unique<GpuIntReferenceValidation<int8_t>>(maxMismatchesToReport);
    case hipdnn_frontend::DataType::UINT8:
        rejectMatchingInfinities();
        return std::make_unique<GpuIntReferenceValidation<uint8_t>>(maxMismatchesToReport);
    case hipdnn_frontend::DataType::INT32:
        rejectMatchingInfinities();
        return std::make_unique<GpuIntReferenceValidation<int32_t>>(maxMismatchesToReport);
    case hipdnn_frontend::DataType::INT64:
        rejectMatchingInfinities();
        return std::make_unique<GpuIntReferenceValidation<int64_t>>(maxMismatchesToReport);
    case hipdnn_frontend::DataType::BOOLEAN:
        rejectMatchingInfinities();
        return std::make_unique<GpuIntReferenceValidation<bool>>(maxMismatchesToReport);
    default:
        throw std::runtime_error("Unsupported data type for GPU allClose validator");
    }
}

} // namespace

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuAllCloseValidator(hipdnn_frontend::DataType dataType,
                               float absoluteTolerance,
                               float relativeTolerance,
                               size_t maxMismatchesToReport)
{
    return makeGpuAllCloseValidator(dataType,
                                    absoluteTolerance,
                                    relativeTolerance,
                                    hipdnn_test_sdk::utilities::MatchingInfinities::REJECTED,
                                    maxMismatchesToReport);
}

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuAllCloseMatchingInfinitiesValidator(hipdnn_frontend::DataType dataType,
                                                 float absoluteTolerance,
                                                 float relativeTolerance,
                                                 size_t maxMismatchesToReport)
{
    return makeGpuAllCloseValidator(dataType,
                                    absoluteTolerance,
                                    relativeTolerance,
                                    hipdnn_test_sdk::utilities::MatchingInfinities::ACCEPTED,
                                    maxMismatchesToReport);
}

std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuRmsValidator(hipdnn_frontend::DataType dataType, float relativeTolerance)
{
    switch(dataType)
    {
    case hipdnn_frontend::DataType::FLOAT:
        return std::make_unique<GpuFpReferenceRmsValidation<float>>(relativeTolerance);
    case hipdnn_frontend::DataType::HALF:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::half>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::BFLOAT16:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::bfloat16>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::DOUBLE:
        return std::make_unique<GpuFpReferenceRmsValidation<double>>(relativeTolerance);
    case hipdnn_frontend::DataType::FP8_E4M3:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::fp8_e4m3>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::FP8_E4M3_FNUZ:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::FP8_E5M2:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::fp8_e5m2>>(
            relativeTolerance);
    case hipdnn_frontend::DataType::FP8_E5M2_FNUZ:
        return std::make_unique<GpuFpReferenceRmsValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>>(
            relativeTolerance);
    default:
        throw std::runtime_error("Unsupported data type for GPU RMS validator");
    }
}

} // namespace hipdnn_gpu_ref
