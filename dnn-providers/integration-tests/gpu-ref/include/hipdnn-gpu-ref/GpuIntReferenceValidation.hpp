// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_test_sdk/utilities/ReferenceValidationInterface.hpp>

#include <cstddef>
#include <cstdint>

namespace hipdnn_gpu_ref
{

// GPU-based integer tensor validator implementing IReferenceValidation.
// Requires exact equality between reference and implementation tensors.
// Supports both packed and strided tensors; allClose() throws std::invalid_argument
// for ragged tensors.
template <class T>
class GpuIntReferenceValidation : public hipdnn_test_sdk::utilities::IReferenceValidation
{
public:
    explicit GpuIntReferenceValidation(size_t maxMismatchesToReport = 20);
    ~GpuIntReferenceValidation() override = default;

    // NOLINTNEXTLINE(portability-template-virtual-member-function) - explicit instantiation in .cpp
    bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const override;

private:
    bool gpuExact(hipdnn_data_sdk::utilities::ITensor& reference,
                  hipdnn_data_sdk::utilities::ITensor& implementation) const;

    size_t _maxMismatchesToReport;
};

extern template class GpuIntReferenceValidation<int8_t>;
extern template class GpuIntReferenceValidation<uint8_t>;
extern template class GpuIntReferenceValidation<int32_t>;
extern template class GpuIntReferenceValidation<int64_t>;
extern template class GpuIntReferenceValidation<bool>;

} // namespace hipdnn_gpu_ref
