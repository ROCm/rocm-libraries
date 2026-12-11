// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <roc/hostnumerics/softmax.hpp>

#include "index_iteration.hpp"
#include "reference_validation.hpp"
#include "runtime_tensor_io.hpp"

namespace roc::hostnumerics {
namespace detail {
struct SoftmaxInvocation {
    Tensor input;
    Tensor output;
    size_t axis;
    ScalarType accumulatorType;
};

inline const Shape& validateSoftmaxArguments(const Tensor& input, ScalarType outputType,
                                             size_t axis, ScalarType accumulatorType) {
    if (!isConcreteScalarType(outputType))
        throw std::runtime_error("Reference softmax output type is invalid.");
    if (axis >= input.shape().rank())
        throw std::runtime_error("Reference softmax axis exceeds input rank.");
    if (input.shape()[axis] == 0)
        throw std::runtime_error("Reference softmax axis must be nonempty.");
    if (accumulatorType != ScalarType::Float32 && accumulatorType != ScalarType::Float64)
        throw std::runtime_error("Reference softmax requires a Float32 or Float64 accumulator.");
    return input.shape();
}

inline void validateSoftmaxInvocation(const SoftmaxInvocation& invocation) {
    const Shape& outputShape = validateSoftmaxArguments(
        invocation.input, invocation.output.type(), invocation.axis, invocation.accumulatorType);
    if (invocation.output.shape() != outputShape)
        throw std::runtime_error("Reference softmax input/output shapes differ.");
    requireProvablyDistinctDestinationElementOffsets(invocation.output, "Reference softmax",
                                                     "output");
    rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        invocation.output, invocation.input,
        "Reference softmax output overlaps input with a different storage mapping.");
}

template <typename Accumulator>
void referenceSoftmaxTyped(const SoftmaxInvocation& invocation) {
    if (invocation.input.elementCount() == 0) return;
    const RuntimeTensorReader<Accumulator> input(invocation.input);
    const RuntimeTensorWriter<Accumulator> output(invocation.output);
    const size_t axisElements = invocation.input.shape()[invocation.axis];
    const Shape sliceShape = projectWithoutAxis(invocation.input.shape(), invocation.axis);
    std::vector<Accumulator> exponentials(axisElements);

    forEachAxisSlice(sliceShape, invocation.axis, [&](std::span<const size_t> origin, auto) {
        const auto load = input.alongAxis(origin, invocation.axis);
        const auto store = output.alongAxis(origin, invocation.axis);
        Accumulator maximum = load(0);
        for (size_t index = 1; index < axisElements; ++index)
            maximum = std::max(maximum, load(index));

        Accumulator sum = Accumulator(0);
        for (size_t index = 0; index < axisElements; ++index) {
            const Accumulator value = std::exp(load(index) - maximum);
            exponentials[index] = value;
            sum += value;
        }
        for (size_t index = 0; index < axisElements; ++index)
            store(index, exponentials[index] / sum);
    });
}
}  // namespace detail
}  // namespace roc::hostnumerics
