// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include <roc/hostnumerics/axis_reduction.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
enum class ReductionOperation {
    Sum,              // Adds all values in each reduction slice.
    MaximumAbsolute,  // Ignores NaN magnitudes and returns the largest remaining magnitude.
};

// Reduce each slice in the given axis order, last axis fastest. Sum uses the
// requested accumulator precision at every addition. MaximumAbsolute ignores
// NaNs. Empty slices and all-NaN absolute maxima produce zero before storage.
// With no axes each slice contains just the corresponding input element.
// The allocated result is contiguous, with the reduced axes removed.
Tensor referenceReduce(Tensor input, std::vector<size_t> axes, ReductionOperation operation,
                       ScalarType outputType, ScalarType accumulatorType);

// Writes the reduction into caller-owned output storage. Exact same-layout
// input/output aliasing is allowed; differently mapped overlap is rejected.
void referenceReduceInto(Tensor input, Tensor output, std::vector<size_t> axes,
                         ReductionOperation operation, ScalarType accumulatorType);

Tensor referenceSum(Tensor input, std::vector<size_t> axes, ScalarType outputType,
                    ScalarType accumulatorType);
void referenceSumInto(Tensor input, Tensor output, std::vector<size_t> axes,
                      ScalarType accumulatorType);

Tensor referenceMaximumAbsolute(Tensor input, ScalarType outputType, ScalarType accumulatorType);
void referenceMaximumAbsoluteInto(Tensor input, Tensor output, ScalarType accumulatorType);
}  // namespace roc::hostnumerics
