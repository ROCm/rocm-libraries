// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

#include "index_iteration.hpp"
#include "tensor_access.hpp"

namespace roc::hostnumerics::detail {
// Decode one slice at a time. The transform works in accumulator precision,
// independent of strides and storage types, and can emit per-slice statistics.
template <typename T, typename Transform>
void transformAxisSlices(const Tensor& source, const Tensor& destination, size_t axis,
                         const Shape& projectedShape, Transform transform) {
    if (source.elementCount() == 0) return;
    const RuntimeTensorReader<T> input(source);
    const RuntimeTensorWriter<T> output(destination);
    std::vector<T> values(source.shape()[axis]);
    forEachAxisSlice(projectedShape, axis, [&](auto origin, auto projected) {
        const auto load = input.alongAxis(origin, axis);
        const auto store = output.alongAxis(origin, axis);
        for (size_t i = 0; i < values.size(); ++i) values[i] = load(i);
        transform(std::span(values), projected);
        for (size_t i = 0; i < values.size(); ++i) store(i, values[i]);
    });
}

// FastTwoSum recovers the rounding error when the larger magnitude is first.
// Fold the correction back each step so a long tail of small terms contributes
// to the sum, and keep its remainder even when large terms cancel.
template <typename T, typename Projection = std::identity>
T compensatedSum(std::span<T> values, Projection project = {}) {
    T sum = 0;
    T error = 0;
    for (T value : values) {
        T term = project(value);
        if (std::abs(sum) < std::abs(term)) std::swap(sum, term);
        const T next = sum + term;
        error += (sum - next) + term;
        sum = next + error;
        error -= sum - next;
    }
    return sum;
}

template <typename T>
struct SliceStatistics {
    T mean;
    T inverseStdDev;
};

// Standardize a nonempty slice using population variance. Work relative to
// the endpoint nearest zero for same-sign data: the mean may not be
// representable at the original offset. For mixed signs, subtracting zero
// avoids overflow even when the endpoints span the full floating-point range.
template <typename T>
SliceStatistics<T> standardize(std::span<T> values, T epsilon) {
    const auto [low, high] = std::ranges::minmax(values);
    const T origin = std::clamp(T(0), low, high);

    // Change units by an exact power of two before squaring. Include sqrt(epsilon)
    // so the variance offset stays in range even for a constant slice.
    const T scale = std::max({high - origin, origin - low, std::sqrt(epsilon)});
    int exponent = 0;
    if (std::isfinite(scale)) std::frexp(scale, &exponent);
    for (auto& value : values) value = std::ldexp(value - origin, -exponent);

    const auto count = static_cast<T>(values.size());
    const T mean = compensatedSum(values) / count;
    for (auto& value : values) value -= mean;
    const T variance = compensatedSum(values, [](T x) { return x * x; }) / count;
    const T divisor = std::sqrt(variance + std::ldexp(epsilon, -2 * exponent));
    for (auto& value : values) value /= divisor;
    return {origin + std::ldexp(mean, exponent), std::ldexp(T(1) / divisor, -exponent)};
}
}  // namespace roc::hostnumerics::detail
