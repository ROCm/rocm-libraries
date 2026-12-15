// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>

#include <roc/hostnumerics/arithmetic.hpp>

#include "detail/index_iteration.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics {
namespace {
constexpr ScalarConversionOptions conversion{IntegerRounding::TowardZero,
                                             IntegerOverflow::ModuloWrap};

template <NativeScalar T, ScalarType Type = nativeScalarType<T>, typename Function,
          typename... Inputs>
Tensor transform(const Shape& shape, Function function, const Inputs&... inputs) {
    using Tag = detail::ScalarTag<Type>;
    Tensor result = Tensor::allocateUninitialized(Type, shape);
    shape.forEachCoordinateLastDimensionFastest([&](size_t i, auto index) {
        const auto read = [&](const Tensor& x) {
            return detail::preparedDecodeScalarKnown<Tag, T>(
                x.rawEncodedBackingStorage(), detail::preparedElementOffset(x.layout(), index));
        };
        const auto value = function(read(inputs)...);
        detail::writeScalarCode<Tag>(result.rawEncodedBackingStorage(), i * Tag::storageBits,
                                     detail::encodeTensorScalarCode<Tag>(value, conversion));
    });
    return result;
}

template <typename Function, typename... Inputs>
Tensor floatingTransform(ScalarType type, const Shape& shape, Function function,
                         const Inputs&... inputs) {
    switch (type) {
        case ScalarType::Float16:
            return transform<float, ScalarType::Float16>(shape, function, inputs...);
        case ScalarType::BFloat16:
            return transform<float, ScalarType::BFloat16>(shape, function, inputs...);
        case ScalarType::Float32:
            return transform<float>(shape, function, inputs...);
        case ScalarType::Float64:
            return transform<double>(shape, function, inputs...);
        default:
            throw std::runtime_error("Expected a Float16, BFloat16, Float32 or Float64 tensor.");
    }
}

template <bool FloatingOnly = false, typename Function>
Tensor binary(const Tensor& a, const Tensor& b, Function function) {
    if (a.type() != b.type())
        throw std::runtime_error(
            "Implicit elementwise operations require operands with the same type.");
    const Shape shape = broadcastShapes(a.shape(), b.shape());
    const Tensor left = a.broadcastTo(shape);
    const Tensor right = b.broadcastTo(shape);
    if constexpr (!FloatingOnly) {
        switch (a.type()) {
            case ScalarType::Int32:
                return transform<int32_t>(shape, function, left, right);
            case ScalarType::ComplexFloat32:
                return transform<std::complex<float>>(shape, function, left, right);
            case ScalarType::ComplexFloat64:
                return transform<std::complex<double>>(shape, function, left, right);
            default:
                break;
        }
    }
    return floatingTransform(a.type(), shape, function, left, right);
}
}  // namespace

Tensor add(const Tensor& left, const Tensor& right) {
    return binary(left, right, [](auto a, auto b) { return detail::wrappingAdd(a, b); });
}

Tensor subtract(const Tensor& left, const Tensor& right) {
    return binary(left, right, [](auto a, auto b) { return detail::wrappingSubtract(a, b); });
}

Tensor multiply(const Tensor& left, const Tensor& right) {
    return binary(left, right, [](auto a, auto b) { return detail::wrappingMultiply(a, b); });
}

Tensor divide(const Tensor& left, const Tensor& right) {
    return binary<true>(left, right, [](auto a, auto b) { return a / b; });
}

Tensor exp(const Tensor& input) {
    return floatingTransform(
        input.type(), input.shape(), [](auto x) { return std::exp(x); }, input);
}

Tensor sqrt(const Tensor& input) {
    return floatingTransform(
        input.type(), input.shape(), [](auto x) { return std::sqrt(x); }, input);
}
}  // namespace roc::hostnumerics
