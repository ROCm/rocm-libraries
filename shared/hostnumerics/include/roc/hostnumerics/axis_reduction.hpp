// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Reduce a Float32 or Float64 tensor along one axis, preserving its type.
// For shape [2, 3, 4] and axis 1 the result has shape [2, 4], or [2, 1, 4]
// with keepDims so that it broadcasts against the input. Sum of an empty
// slice is zero. Mean and maximum require a nonempty axis. All propagate NaNs.
// Sums and means accumulate in Float64 and round once to the input type. As in
// ordinary double arithmetic, cancellation can lose small terms and Float64
// partial sums can overflow.
Tensor sum(const Tensor& input, size_t axis, bool keepDims = false);
Tensor mean(const Tensor& input, size_t axis, bool keepDims = false);
Tensor maximum(const Tensor& input, size_t axis, bool keepDims = false);
}  // namespace roc::hostnumerics
