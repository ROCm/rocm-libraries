// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reduction_slices.hpp"

namespace roc::hostnumerics {
namespace {
enum class Operation { Sum, Mean, Maximum };

// Accumulate in double. Float32 values and counts below 2^53 convert exactly, so a
// Float32 sum or mean rounds only once, when it is converted back to Float32.
template <typename T>
Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                                 IntegerOverflow::Identity};
    const detail::ReductionPlan plan(input.shape(), std::array{axis});
    const size_t count = input.shape()[axis];
    if (count == 0 && op != Operation::Sum)
        throw std::runtime_error("Mean and maximum require a nonempty axis.");
    Tensor result = Tensor::allocateUninitialized(input.type(), plan.outputShape);
    plan.forEachSlice([&](auto destination, auto visit) {
        double value = op == Operation::Maximum ? -std::numeric_limits<double>::infinity() : 0;
        visit([&](auto index) {
            const auto x =
                detail::preparedDecodeScalarKnown<detail::ScalarTag<nativeScalarType<T>>, double>(
                    input.rawEncodedBackingStorage(),
                    detail::preparedElementOffset(input.layout(), index));
            if (op != Operation::Maximum)
                value += x;
            else if (x > value || std::isnan(x))
                value = x;
        });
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
