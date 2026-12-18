// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>

#include <limits>

namespace hipdnn_gpu_ref
{

// GPU-based floating-point tensor validator implementing IReferenceValidation.
// Launches a HipRTC kernel to perform element-wise tolerance comparison on the GPU
// using a single atomic failure flag. Supports both packed and strided tensors;
// allClose() throws std::invalid_argument for ragged tensors.
template <class T>
class GpuFpReferenceValidation : public hipdnn_test_sdk::utilities::IReferenceValidation
{
public:
    // NOLINTNEXTLINE(readability-redundant-casting) - cast needed for non-float T types
    explicit GpuFpReferenceValidation(float absoluteTolerance
                                      = float(std::numeric_limits<T>::epsilon()),
                                      // NOLINTNEXTLINE(readability-redundant-casting)
                                      float relativeTolerance
                                      = float(std::numeric_limits<T>::epsilon()));

    ~GpuFpReferenceValidation() override = default;

    // NOLINTNEXTLINE(portability-template-virtual-member-function) - explicit instantiation in .cpp
    bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const override;

private:
    bool gpuAllClose(hipdnn_data_sdk::utilities::ITensor& reference,
                     hipdnn_data_sdk::utilities::ITensor& implementation) const;

    float _absoluteTolerance;
    float _relativeTolerance;
};

// Suppress implicit instantiation — definitions are in GpuFpReferenceValidation.cpp
extern template class GpuFpReferenceValidation<float>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::half>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>;
extern template class GpuFpReferenceValidation<double>;

namespace detail
{

// Largest |element| of a tensor, computed on the device. Returns 0 for an empty tensor.
// The result is NaN or Inf when the tensor holds a NaN or an Inf. Throws
// std::invalid_argument for a ragged tensor.
template <class T>
double gpuMaxAbs(hipdnn_data_sdk::utilities::ITensor& tensor);

extern template double gpuMaxAbs<float>(hipdnn_data_sdk::utilities::ITensor&);
extern template double
    gpuMaxAbs<hipdnn_data_sdk::types::half>(hipdnn_data_sdk::utilities::ITensor&);
extern template double
    gpuMaxAbs<hipdnn_data_sdk::types::bfloat16>(hipdnn_data_sdk::utilities::ITensor&);
extern template double gpuMaxAbs<double>(hipdnn_data_sdk::utilities::ITensor&);

} // namespace detail

} // namespace hipdnn_gpu_ref
