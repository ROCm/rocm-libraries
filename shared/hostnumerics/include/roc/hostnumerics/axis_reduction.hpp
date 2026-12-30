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
// Sums and means add the values in order along the axis in Float64, divide by
// the count and convert the result to the input type. Each addition and the
// conversion can round, so the error is that of plain Float64 summation:
// cancellation can lose small terms, Float64 partial sums can overflow, and a
// Float32 mean close to the largest finite value can round up to infinity.
Tensor sum(const Tensor& input, size_t axis, bool keepDims = false);
Tensor mean(const Tensor& input, size_t axis, bool keepDims = false);
Tensor maximum(const Tensor& input, size_t axis, bool keepDims = false);
}  // namespace roc::hostnumerics
