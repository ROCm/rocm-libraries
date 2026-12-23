// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <set>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/arithmetic.hpp>
#include <roc/hostnumerics/operation_types.hpp>
#include <roc/hostnumerics/permutation.hpp>
#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
template <NativeScalar Number>
Tensor add(const Tensor& tensor, Number value) {
    return tensor + value;
}

template <NativeScalar Number>
Tensor add(Number value, const Tensor& tensor) {
    return value + tensor;
}

template <NativeScalar Number>
Tensor subtract(const Tensor& tensor, Number value) {
    return tensor - value;
}

template <NativeScalar Number>
Tensor subtract(Number value, const Tensor& tensor) {
    return value - tensor;
}

template <NativeScalar Number>
Tensor multiply(const Tensor& tensor, Number value) {
    return tensor * value;
}

template <NativeScalar Number>
Tensor multiply(Number value, const Tensor& tensor) {
    return value * tensor;
}

// Explicit add, subtract and multiply load both operands in the native computation
// type. Float16 and BFloat16 use Float32 arithmetic and round the result to the
// requested compute type before storing it. For example, 1 + 2^-11 with Float16
// computation and Float32 output stores 1. Float32 computation stores 1 + 2^-11.
// The Into forms write only the selected elements. A destination can alias an
// operand with the same storage mapping.
Tensor add(const Tensor& left, const Tensor& right, ScalarType outputType, ScalarType computeType,
           std::optional<Layout> outputLayout);
void addInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
             const IndexRange& range, const Permutation& order);
void addInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
             const std::set<size_t>& indices, const Permutation& order);

Tensor subtract(const Tensor& left, const Tensor& right, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout);
void subtractInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const IndexRange& range, const Permutation& order);
void subtractInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const std::set<size_t>& indices, const Permutation& order);

Tensor multiply(const Tensor& left, const Tensor& right, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout);
void multiplyInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const IndexRange& range, const Permutation& order);
void multiplyInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const std::set<size_t>& indices, const Permutation& order);

Tensor activate(const Tensor& input, ActivationFunction function);
Tensor activate(const Tensor& input, ActivationFunction function, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout);
void activateInto(const Tensor& input, Tensor output, ActivationFunction function,
                  ScalarType computeType, const IndexRange& range, const Permutation& order);
void activateInto(const Tensor& input, Tensor output, ActivationFunction function,
                  ScalarType computeType, const std::set<size_t>& indices,
                  const Permutation& order);

inline Tensor absolute(const Tensor& input) {
    return activate(input, AbsoluteActivation{});
}

inline Tensor relu(const Tensor& input) {
    return activate(input, ReluActivation{});
}

inline Tensor gelu(const Tensor& input) {
    return activate(input, GeluActivation{});
}

inline Tensor sigmoid(const Tensor& input) {
    return activate(input, SigmoidActivation{});
}

inline Tensor tanh(const Tensor& input, double inputScale, double outputScale) {
    return activate(input, TanhActivation{inputScale, outputScale});
}

inline Tensor silu(const Tensor& input) {
    return activate(input, SiluActivation{});
}

inline Tensor swish(const Tensor& input, double beta) {
    return activate(input, SwishActivation{beta});
}

inline Tensor clip(const Tensor& input, double minimum, double maximum) {
    return activate(input, ClampActivation{minimum, maximum});
}

template <typename Indices>
void addInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
             const Indices& indices, LastDimensionFastest) {
    addInto(left, right, output, computeType, indices,
            Permutation::identity(output.shape().rank()));
}

template <typename Indices>
void subtractInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const Indices& indices, LastDimensionFastest) {
    subtractInto(left, right, output, computeType, indices,
                 Permutation::identity(output.shape().rank()));
}

template <typename Indices>
void multiplyInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const Indices& indices, LastDimensionFastest) {
    multiplyInto(left, right, output, computeType, indices,
                 Permutation::identity(output.shape().rank()));
}

template <typename Indices>
void activateInto(const Tensor& input, Tensor output, ActivationFunction function,
                  ScalarType computeType, const Indices& indices, LastDimensionFastest) {
    activateInto(input, output, function, computeType, indices,
                 Permutation::identity(output.shape().rank()));
}

}  // namespace roc::hostnumerics
