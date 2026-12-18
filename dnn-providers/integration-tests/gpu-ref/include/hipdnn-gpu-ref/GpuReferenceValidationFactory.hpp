// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceRmsValidation.hpp>
#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>
#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>

namespace hipdnn_gpu_ref
{

// Factory function to create a GPU allClose validator for the given data type.
// Mirrors the createAllCloseValidator() API from CpuFpReferenceValidation.hpp.
std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuAllCloseValidator(hipdnn_frontend::DataType dataType,
                               float absoluteTolerance = std::numeric_limits<float>::epsilon(),
                               float relativeTolerance = std::numeric_limits<float>::epsilon(),
                               size_t maxMismatchesToReport = 20);

// Factory function to create a GPU allClose validator that treats same-signed infinities
// as equal. Mirrors createAllCloseMatchingInfinitiesValidator() from
// CpuFpReferenceValidation.hpp; throws for integer/boolean types.
std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuAllCloseMatchingInfinitiesValidator(hipdnn_frontend::DataType dataType,
                                                 float absoluteTolerance,
                                                 float relativeTolerance,
                                                 size_t maxMismatchesToReport = 20);

// Factory function to create a GPU relative-RMS validator for the given data type.
// Mirrors createRmsValidator() from CpuFpReferenceMiopenRmsValidation.hpp, covering
// FLOAT, HALF, BFLOAT16, DOUBLE and the 4 FP8 types. Throws std::runtime_error otherwise.
std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuRmsValidator(hipdnn_frontend::DataType dataType, float relativeTolerance);

// Templated factory function to create a GPU allClose validator.
template <typename T>
inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    // NOLINTNEXTLINE(readability-redundant-casting) - cast needed for non-float T types
    createGpuAllCloseValidator(float absoluteTolerance = float(std::numeric_limits<T>::epsilon()),
                               // NOLINTNEXTLINE(readability-redundant-casting)
                               float relativeTolerance = float(std::numeric_limits<T>::epsilon()),
                               size_t maxMismatchesToReport = 20)
{
    if constexpr(std::is_integral_v<T>)
    {
        return std::make_unique<GpuIntReferenceValidation<T>>(maxMismatchesToReport);
    }
    else
    {
        return std::make_unique<GpuFpReferenceValidation<T>>(
            absoluteTolerance,
            relativeTolerance,
            hipdnn_test_sdk::utilities::MatchingInfinities::REJECTED,
            maxMismatchesToReport);
    }
}

} // namespace hipdnn_gpu_ref
