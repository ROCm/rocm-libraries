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

// True for the data types createGpuAllCloseValidator() accepts.
bool hasGpuAllCloseValidator(hipdnn_frontend::DataType dataType);

// True for the data types whose failed device allClose comparison may be graded again on
// the host: every type with a device allClose validator.
bool mayRegradeOnHostAfterDeviceFailure(hipdnn_frontend::DataType dataType);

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

// True for the data types computeGpuMaxAbs() accepts: FLOAT, HALF, BFLOAT16 and DOUBLE.
bool hasGpuMaxAbs(hipdnn_frontend::DataType dataType);

// Largest |element| of the tensor, computed on the device. The tensor holds elements of
// the given data type. Returns NaN or Inf when the tensor holds a NaN or an Inf. Throws
// std::runtime_error for a data type hasGpuMaxAbs() refuses and std::invalid_argument
// for a ragged tensor.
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
