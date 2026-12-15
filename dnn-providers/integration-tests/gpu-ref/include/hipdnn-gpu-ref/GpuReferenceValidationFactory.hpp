// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceRmsValidation.hpp>
#include <hipdnn-gpu-ref/GpuFpReferenceValidation.hpp>
#include <hipdnn-gpu-ref/GpuIntReferenceValidation.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>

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
                               float relativeTolerance = std::numeric_limits<float>::epsilon());

// Factory function to create a GPU relative-RMS validator for the given data type.
// Mirrors createRmsValidator() from CpuFpReferenceMiopenRmsValidation.hpp, including
// its data types: FLOAT, HALF, BFLOAT16 and DOUBLE. Throws std::runtime_error otherwise.
std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    createGpuRmsValidator(hipdnn_frontend::DataType dataType, float relativeTolerance);

// True for the floating-point data types computeGpuMaxAbs() accepts: FLOAT, HALF, BFLOAT16, DOUBLE.
bool hasGpuMaxAbs(hipdnn_frontend::DataType dataType);

// Computes max|x| of a dense tensor on the device. Returns 0.0 for an empty tensor and
// quiet_NaN() if any element is NaN or Inf. Throws std::runtime_error for unsupported
// data types and std::invalid_argument for ragged tensors.
double computeGpuMaxAbs(hipdnn_frontend::DataType dataType,
                        hipdnn_data_sdk::utilities::ITensor& tensor);

// Templated factory function to create a GPU allClose validator.
template <typename T>
inline std::unique_ptr<hipdnn_test_sdk::utilities::IReferenceValidation>
    // NOLINTNEXTLINE(readability-redundant-casting) - cast needed for non-float T types
    createGpuAllCloseValidator(float absoluteTolerance = float(std::numeric_limits<T>::epsilon()),
                               // NOLINTNEXTLINE(readability-redundant-casting)
                               float relativeTolerance = float(std::numeric_limits<T>::epsilon()))
{
    if constexpr(std::is_integral_v<T>)
    {
        return std::make_unique<GpuIntReferenceValidation<T>>();
    }
    else
    {
        return std::make_unique<GpuFpReferenceValidation<T>>(absoluteTolerance, relativeTolerance);
    }
}

} // namespace hipdnn_gpu_ref
