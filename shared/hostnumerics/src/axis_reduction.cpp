// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"

namespace roc::hostnumerics {
namespace {
enum class Operation { Sum, Mean, Maximum };

// Accumulate in double. Float32 values and counts below 2^53 convert exactly, so a
// Float32 sum or mean rounds only once, when it is converted back to Float32.
template <typename T>
Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                 IntegerOverflow::Identity};
    if (axis >= input.shape().rank())
        throw std::runtime_error("Reduction axis exceeds input rank.");
    const size_t count = input.shape()[axis];
    if (count == 0 && op != Operation::Sum)
        throw std::runtime_error("Mean and maximum require a nonempty axis.");
    const Shape outputShape = detail::projectWithoutAxis(input.shape(), axis);
    Tensor result = Tensor::allocateUninitialized(input.type(), outputShape);
    const auto storage = input.rawEncodedBackingStorage();
    detail::forEachAxisSlice(
        outputShape, axis,
        [&](std::span<const size_t> origin, std::span<const size_t> destination) {
            double value = op == Operation::Maximum ? -std::numeric_limits<double>::infinity() : 0;
            if (count != 0) {
                const auto offsets = detail::offsetsAlongAxis(input.layout(), origin, axis);
                for (size_t i = 0; i < count; ++i) {
                    const auto x =
                        detail::preparedDecodeScalarKnown<detail::ScalarTag<nativeScalarType<T>>,
                                                          double>(storage, offsets[i]);
                    if (op != Operation::Maximum)
                        value += x;
                    else if (x > value || std::isnan(x))
                        value = x;
                }
            }
            if (op == Operation::Mean) value /= static_cast<double>(count);
            result.storeFrom(destination, static_cast<T>(value), conversion);
        });
    return keepDims ? result.expandDims(axis) : result;
}

Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    if (input.type() == ScalarType::Float32) return reduce<float>(input, axis, keepDims, op);
    if (input.type() == ScalarType::Float64) return reduce<double>(input, axis, keepDims, op);
    throw std::runtime_error("Axis reductions require Float32 or Float64 input.");
}
}  // namespace

Tensor sum(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Sum);
}
Tensor mean(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Mean);
}
Tensor maximum(const Tensor& input, size_t axis, bool keepDims) {
    return reduce(input, axis, keepDims, Operation::Maximum);
}
}  // namespace roc::hostnumerics
