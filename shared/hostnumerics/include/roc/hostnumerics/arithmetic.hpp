// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Each operation returns a new contiguous tensor, preserving its input type.
// Tensor operands must have the same type and broadcast along trailing axes.
// Numbers convert to that type before arithmetic, rounding once as NumPy converts a
// Python scalar operand. Int32 arithmetic wraps.
// Supported types: Float16, BFloat16, Float32, Float64, Int32 and the complex types.
// Division, exp and sqrt require one of the four real floating-point types.
Tensor add(const Tensor& left, const Tensor& right);
Tensor subtract(const Tensor& left, const Tensor& right);
Tensor multiply(const Tensor& left, const Tensor& right);
Tensor divide(const Tensor& left, const Tensor& right);
Tensor exp(const Tensor& input);
Tensor sqrt(const Tensor& input);

namespace detail {
inline constexpr ScalarConversionOptions scalarOperandOptions{
    IntegerRounding::TowardZero, IntegerOverflow::ModuloWrap, FloatingRounding::NearestEven,
    FloatingSourcePrecision::Direct};

template <NativeScalar Number>
Tensor scalarOperand(ScalarType type, Number value) {
    return Tensor::scalar(type, value, scalarOperandOptions);
}
}  // namespace detail

inline Tensor operator+(const Tensor& left, const Tensor& right) {
    return add(left, right);
}

template <NativeScalar Number>
Tensor operator+(const Tensor& tensor, Number value) {
    return tensor + detail::scalarOperand(tensor.type(), value);
}

template <NativeScalar Number>
Tensor operator+(Number value, const Tensor& tensor) {
    return detail::scalarOperand(tensor.type(), value) + tensor;
}

inline Tensor operator-(const Tensor& left, const Tensor& right) {
    return subtract(left, right);
}

template <NativeScalar Number>
Tensor operator-(const Tensor& tensor, Number value) {
    return tensor - detail::scalarOperand(tensor.type(), value);
}

template <NativeScalar Number>
Tensor operator-(Number value, const Tensor& tensor) {
    return detail::scalarOperand(tensor.type(), value) - tensor;
}

inline Tensor operator*(const Tensor& left, const Tensor& right) {
    return multiply(left, right);
}

template <NativeScalar Number>
Tensor operator*(const Tensor& tensor, Number value) {
    return tensor * detail::scalarOperand(tensor.type(), value);
}

template <NativeScalar Number>
Tensor operator*(Number value, const Tensor& tensor) {
    return detail::scalarOperand(tensor.type(), value) * tensor;
}

inline Tensor operator/(const Tensor& left, const Tensor& right) {
    return divide(left, right);
}

template <NativeScalar Number>
Tensor operator/(const Tensor& tensor, Number value) {
    return tensor / detail::scalarOperand(tensor.type(), value);
}

template <NativeScalar Number>
Tensor operator/(Number value, const Tensor& tensor) {
    return detail::scalarOperand(tensor.type(), value) / tensor;
}

Tensor operator-(const Tensor& tensor);
}  // namespace roc::hostnumerics
