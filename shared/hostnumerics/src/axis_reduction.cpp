// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <roc/hostnumerics/axis_reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reduction_slices.hpp"

namespace roc::hostnumerics {
namespace {
enum class Operation { Sum, Mean, Maximum };

template <typename Visit>
double compensatedSum(Visit visit) {
    double sum = 0;
    double error = 0;
    visit([&](double value) {
        if (std::abs(sum) < std::abs(value)) std::swap(sum, value);
        const double next = sum + value;
        // FastTwoSum recovers small terms even when larger terms later cancel.
        // Do not form infinity minus infinity when an operand is nonfinite.
        if (!std::isfinite(next)) {
            sum = next;
            error = 0;
            return;
        }
        error += (sum - next) + value;
        sum = next + error;
        error -= sum - next;
    });
    return sum;
}

// Compute in double. Float32 values and counts below 2^53 convert exactly, so a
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
        const auto values = [&](auto consume) {
            visit([&](auto index) {
                consume(detail::preparedDecodeScalarKnown<detail::ScalarTag<nativeScalarType<T>>,
                                                          double>(
                    input.rawEncodedBackingStorage(),
                    detail::preparedElementOffset(input.layout(), index)));
            });
        };
        double value;
        if (op == Operation::Maximum) {
            value = -std::numeric_limits<double>::infinity();
            values([&](double x) {
                if (x > value || std::isnan(x)) value = x;
            });
        } else {
            value = compensatedSum(values);
            if (!std::isfinite(value)) {
                // An intermediate Float64 sum can overflow even when the result is finite.
                // Divide by a power of two so rounding x / count cannot itself
                // cause overflow (e.g. the mean of three copies of DBL_MAX).
                const double scale = std::ldexp(1.0, std::bit_width(count));
                value =
                    compensatedSum([&](auto add) { values([&](double x) { add(x / scale); }); });
                value = op == Operation::Mean ? value / (static_cast<double>(count) / scale)
                                              : value * scale;
            } else if (op == Operation::Mean) {
                value /= static_cast<double>(count);
            }
        }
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
