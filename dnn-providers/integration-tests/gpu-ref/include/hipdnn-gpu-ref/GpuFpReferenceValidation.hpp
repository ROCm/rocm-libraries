// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>

#include <cstddef>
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
    explicit GpuFpReferenceValidation(
        float absoluteTolerance = float(std::numeric_limits<T>::epsilon()),
        // NOLINTNEXTLINE(readability-redundant-casting)
        float relativeTolerance = float(std::numeric_limits<T>::epsilon()),
        hipdnn_test_sdk::utilities::MatchingInfinities matchingInfinities
        = hipdnn_test_sdk::utilities::MatchingInfinities::REJECTED,
        size_t maxMismatchesToReport = 20);

    ~GpuFpReferenceValidation() override = default;

    // NOLINTNEXTLINE(portability-template-virtual-member-function) - explicit instantiation in .cpp
    bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const override;

private:
    bool gpuAllClose(hipdnn_data_sdk::utilities::ITensor& reference,
                     hipdnn_data_sdk::utilities::ITensor& implementation) const;

    float _absoluteTolerance;
    float _relativeTolerance;
    hipdnn_test_sdk::utilities::MatchingInfinities _matchingInfinities;
    size_t _maxMismatchesToReport;
};

// Suppress implicit instantiation — definitions are in GpuFpReferenceValidation.cpp
extern template class GpuFpReferenceValidation<float>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::half>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::bfloat16>;
extern template class GpuFpReferenceValidation<double>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e4m3_fnuz>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e5m2_fnuz>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp8_e8m0>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp4_e2m1>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e2m3>;
extern template class GpuFpReferenceValidation<hipdnn_data_sdk::types::fp6_e3m2>;

} // namespace hipdnn_gpu_ref
