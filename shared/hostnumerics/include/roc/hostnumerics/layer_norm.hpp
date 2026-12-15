// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <optional>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Numerical policy and optional affine inputs for population-variance LayerNorm.
// The input, gamma and beta must be real-valued. For each slice, compute
// (x - mean) / sqrt(variance + epsilon), then multiply by gamma and add beta
// where supplied. For [2, 2, 2, 6] with epsilon 1, the mean is 3 and variance
// is 3. Without affine inputs the result is [-0.5, -0.5, -0.5, 1.5].
struct LayerNormOptions {
    size_t axis;                  // Nonempty dimension normalized per slice.
    ScalarType accumulatorType;   // Float32 or Float64 arithmetic.
    std::optional<Tensor> gamma;  // Optional scale vector indexed by axis.
    std::optional<Tensor> beta;   // Optional bias vector indexed by axis.
    double epsilon;               // Finite nonnegative variance offset.
};

// Scalar types to allocate for an owning LayerNorm call. Optional statistic
// types request one value per normalization slice.
struct LayerNormOutputTypes {
    ScalarType output;
    std::optional<ScalarType> mean;
    std::optional<ScalarType> inverseVariance;
};

// Tensors produced by LayerNorm. The statistic tensors have the input shape
// with the normalized axis removed. For shape [2, 3, 4] and axis 1 this is
// [2, 4]. inverseVariance stores 1 / sqrt(variance + epsilon).
// Normalization uses centered differences, not the rounded mean stored here.
// A constant slice with zero epsilon gives an infinite reciprocal standard
// deviation and NaN normalized values before output conversion.
struct LayerNormOutputs {
    Tensor output;
    std::optional<Tensor> mean;
    std::optional<Tensor> inverseVariance;
};

LayerNormOutputs referenceLayerNorm(Tensor input, const LayerNormOutputTypes& outputTypes,
                                    const LayerNormOptions& options);

// Writes caller-owned output tensors. output may exactly alias input with the
// same mapping; every other overlapping input/output or output/output range is
// rejected. Each destination must have provably distinct element offsets.
void referenceLayerNormInto(Tensor input, LayerNormOutputs outputs,
                            const LayerNormOptions& options);
}  // namespace roc::hostnumerics
