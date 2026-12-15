// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Normalize each slice along a nonempty axis using Float32 or Float64 arithmetic.
// Inputs must be real-valued. Subtract the slice maximum before exponentiation,
// then divide each exponential by their sum. For example, [1000, 1001] gives
// [1 / (1 + e), e / (1 + e)]. The contiguous result has the input shape.
Tensor referenceSoftmax(Tensor input, size_t axis, ScalarType outputType,
                        ScalarType accumulatorType);

// Writes every logical element of output. Exact same-layout input/output
// aliasing is allowed; differently mapped overlapping storage is rejected.
void referenceSoftmaxInto(Tensor input, Tensor output, size_t axis, ScalarType accumulatorType);
}  // namespace roc::hostnumerics
