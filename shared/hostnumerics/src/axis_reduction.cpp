// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>

#include "detail/index_iteration.hpp"
#include "detail/index_selection.hpp"
#include "detail/layout_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reduction_slices.hpp"

namespace roc::hostnumerics {
namespace {
enum class Operation { Sum, Mean, Maximum };

template <typename T>
Tensor reduce(const Tensor& input, size_t axis, bool keepDims, Operation op) {
    using Tag = detail::ScalarTag<nativeScalarType<T>>;
    if (axis >= input.shape().rank())
        throw std::runtime_error("Reduction axis exceeds input rank.");
    const size_t count = input.shape()[axis];
    if (count == 0 && op != Operation::Sum)
        throw std::runtime_error("Mean and maximum require a nonempty axis.");
    const auto origins =
        detail::reductionOrigins(input.layout(), [axis](size_t i) { return i == axis; });
    Tensor result = Tensor::allocateUninitialized(input.type(), origins.shape());
    const auto storage = input.rawEncodedBackingStorage();
    const auto output = result.rawEncodedBackingStorage();
    const ptrdiff_t stride = input.layout().strides()[axis];
    const auto reduceSlice = [&](size_t destination, ptrdiff_t base) {
        const detail::StridedOffsets offsets{base, stride};
        double value = op == Operation::Maximum ? -std::numeric_limits<double>::infinity() : 0;
        for (size_t i = 0; i < count; ++i) {
            const double x = detail::preparedReadCode<Tag>(storage, offsets[i]);
            if (op != Operation::Maximum)
                value += x;
            else if (x > value || std::isnan(x))
                value = x;
        }
        if (op == Operation::Mean) value /= static_cast<double>(count);
        detail::preparedWriteCode<Tag>(output, static_cast<ptrdiff_t>(destination),
                                       static_cast<T>(value));
    };
    // A fresh result is contiguous in traversal order. Its flat indices are storage offsets.
    if (result.elementCount() == 1) {
        reduceSlice(0, origins.offset());
    } else {
        detail::IndexSelection::all(origins.shape())
            .forEachRun(std::array{&origins},
                        [&](const detail::OffsetRun<1>& run) { run.forEach(reduceSlice); });
    }
    if (keepDims) return result.expandDims(axis);
    return result;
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
