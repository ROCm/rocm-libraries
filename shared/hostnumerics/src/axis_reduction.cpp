// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <bit>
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

template <typename T, typename Visit>
T compensatedSum(Visit visit) {
    T sum = 0;
    T error = 0;
    visit([&](T value) {
        if (std::abs(sum) < std::abs(value)) std::swap(sum, value);
        const T next = sum + value;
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
                consume(
                    detail::preparedDecodeScalarKnown<detail::ScalarTag<nativeScalarType<T>>, T>(
                        input.rawEncodedBackingStorage(),
                        detail::preparedElementOffset(input.layout(), index)));
            });
        };
        T value;
        if (op == Operation::Maximum) {
            value = -std::numeric_limits<T>::infinity();
            values([&](T x) {
                if (x > value || std::isnan(x)) value = x;
            });
        } else {
            value = compensatedSum<T>(values);
            if (!std::isfinite(value)) {
                // An intermediate sum can overflow even when the result is finite.
                // Divide by a power of two so rounding x / count cannot itself
                // cause overflow (e.g. the mean of three copies of DBL_MAX).
                const T scale = std::ldexp(T{1}, std::bit_width(count));
                value = compensatedSum<T>([&](auto add) { values([&](T x) { add(x / scale); }); });
                value =
                    op == Operation::Mean ? value / (static_cast<T>(count) / scale) : value * scale;
            } else if (op == Operation::Mean) {
                value /= static_cast<T>(count);
            }
        }
        result.storeFrom(destination, value, conversion);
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
