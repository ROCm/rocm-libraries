// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <roc/hostnumerics/tensor_operations.hpp>

#include "detail/index_selection.hpp"
#include "detail/reference_validation.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "detail/tensor_operations.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics {
namespace {
using detail::IndexSelection;

// Implicit operations preserve storage and use the corresponding native
// arithmetic type. Each low-precision component rounds once on the way out.
template <typename Function>
decltype(auto) visitFloatingType(ScalarType type, Function function) {
    switch (type) {
        case ScalarType::Float16:
            return function.template operator()<float, ScalarType::Float16>();
        case ScalarType::BFloat16:
            return function.template operator()<float, ScalarType::BFloat16>();
        case ScalarType::Float32:
            return function.template operator()<float, ScalarType::Float32>();
        case ScalarType::Float64:
            return function.template operator()<double, ScalarType::Float64>();
        default:
            throw std::runtime_error("Unsupported input type for this arithmetic operation.");
    }
}

template <typename Function>
decltype(auto) visitArithmeticType(ScalarType type, Function function) {
    switch (type) {
        case ScalarType::Int32:
            return function.template operator()<int32_t, ScalarType::Int32>();
        case ScalarType::ComplexFloat16:
            return function.template operator()<std::complex<float>, ScalarType::ComplexFloat16>();
        case ScalarType::ComplexBFloat16:
            return function.template operator()<std::complex<float>, ScalarType::ComplexBFloat16>();
        case ScalarType::ComplexFloat32:
            return function.template operator()<std::complex<float>, ScalarType::ComplexFloat32>();
        case ScalarType::ComplexFloat64:
            return function.template operator()<std::complex<double>, ScalarType::ComplexFloat64>();
        default:
            return visitFloatingType(type, function);
    }
}

enum class BinaryOperation { Add, Subtract, Multiply, Divide };

template <typename T>
T evaluate(BinaryOperation operation, T left, T right) {
    switch (operation) {
        case BinaryOperation::Add:
            return detail::wrappingAdd(left, right);
        case BinaryOperation::Subtract:
            return detail::wrappingSubtract(left, right);
        case BinaryOperation::Multiply:
            return detail::wrappingMultiply(left, right);
        case BinaryOperation::Divide:
            if constexpr (std::is_floating_point_v<T>) return left / right;
            break;
    }
    throw std::runtime_error("Unsupported elementwise binary operation.");
}

Tensor broadcast(const Tensor& input, const Shape& shape) {
    return input.shape() == shape ? input : input.broadcastTo(shape);
}

template <typename T>
void apply(BinaryOperation operation, const Tensor& left, const Tensor& right, const Tensor& output,
           ScalarType computeType, const IndexSelection& selection) {
    detail::transformElementwise<T>(
        selection, output, computeType, [operation](T x, T y) { return evaluate(operation, x, y); },
        broadcast(left, output.shape()), broadcast(right, output.shape()));
}

auto binaryKernel(const Tensor& left, const Tensor& right, ScalarType compute) {
    if (compute == ScalarType::ComplexFloat32) return &apply<std::complex<float>>;
    if (compute == ScalarType::ComplexFloat64) return &apply<std::complex<double>>;
    if (detail::isComplexScalarType(left.type()) || detail::isComplexScalarType(right.type()))
        throw std::runtime_error("Real elementwise computation cannot consume a complex operand.");
    return detail::visitRealComputeType(compute, []<typename T>() { return &apply<T>; });
}

Tensor binary(BinaryOperation operation, const Tensor& left, const Tensor& right,
              ScalarType outputType, ScalarType computeType, std::optional<Layout> outputLayout) {
    const auto kernel = binaryKernel(left, right, computeType);
    const Shape shape = broadcastShapes(left.shape(), right.shape());
    Tensor output =
        detail::elementwiseOutput(outputType, shape, std::move(outputLayout), "Elementwise");
    kernel(operation, left, right, output, computeType, IndexSelection::all(shape));
    return output;
}

void binaryInto(BinaryOperation operation, const Tensor& left, const Tensor& right,
                const Tensor& output, ScalarType computeType, const IndexSelection& selection) {
    if (output.shape() != broadcastShapes(left.shape(), right.shape()))
        throw std::runtime_error("Elementwise input/output shapes differ.");
    detail::requireProvablyDistinctDestinationElementOffsets(output, "Elementwise", "output");
    detail::rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        output, left,
        "Elementwise output overlaps the left operand with a different storage mapping.");
    detail::rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        output, right,
        "Elementwise output overlaps the right operand with a different storage mapping.");
    const auto kernel = binaryKernel(left, right, computeType);
    kernel(operation, left, right, output, computeType, selection);
}

Tensor implicitBinary(BinaryOperation operation, const Tensor& left, const Tensor& right) {
    const ScalarType type = left.type();
    if (type != right.type())
        throw std::runtime_error(
            "Implicit elementwise operations require operands with the same type.");
    const auto native = []<typename T, ScalarType>() { return nativeScalarType<T>; };
    const auto compute = operation == BinaryOperation::Divide ? visitFloatingType(type, native)
                                                              : visitArithmeticType(type, native);
    return binary(operation, left, right, type, compute, std::nullopt);
}

template <typename Function>
auto unary(const Tensor& input, Function function) {
    return [&input, function]<typename T, ScalarType Type>() {
        Tensor result = Tensor::allocateUninitialized(Type, input.shape());
        detail::transformKnown<T, Type>(IndexSelection::all(input.shape()), result,
                                        nativeScalarType<T>, function, input);
        return result;
    };
}
}  // namespace

Tensor operator-(const Tensor& tensor) {
    return visitArithmeticType(
        tensor.type(), unary(tensor, [](auto value) { return detail::wrappingNegate(value); }));
}

Tensor exp(const Tensor& input) {
    return visitFloatingType(input.type(), unary(input, [](auto x) { return std::exp(x); }));
}

Tensor sqrt(const Tensor& input) {
    return visitFloatingType(input.type(), unary(input, [](auto x) { return std::sqrt(x); }));
}

Tensor divide(const Tensor& left, const Tensor& right) {
    return implicitBinary(BinaryOperation::Divide, left, right);
}

Tensor add(const Tensor& left, const Tensor& right) {
    return implicitBinary(BinaryOperation::Add, left, right);
}

Tensor add(const Tensor& left, const Tensor& right, ScalarType outputType, ScalarType computeType,
           std::optional<Layout> outputLayout) {
    return binary(BinaryOperation::Add, left, right, outputType, computeType,
                  std::move(outputLayout));
}

void addInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
             const IndexRange& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Add, left, right, output, computeType,
               {output.shape(), indices, order});
}
void addInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
             const std::set<size_t>& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Add, left, right, output, computeType,
               {output.shape(), indices, order});
}

Tensor subtract(const Tensor& left, const Tensor& right) {
    return implicitBinary(BinaryOperation::Subtract, left, right);
}

Tensor subtract(const Tensor& left, const Tensor& right, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout) {
    return binary(BinaryOperation::Subtract, left, right, outputType, computeType,
                  std::move(outputLayout));
}

void subtractInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const IndexRange& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Subtract, left, right, output, computeType,
               {output.shape(), indices, order});
}
void subtractInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const std::set<size_t>& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Subtract, left, right, output, computeType,
               {output.shape(), indices, order});
}

Tensor multiply(const Tensor& left, const Tensor& right) {
    return implicitBinary(BinaryOperation::Multiply, left, right);
}

Tensor multiply(const Tensor& left, const Tensor& right, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout) {
    return binary(BinaryOperation::Multiply, left, right, outputType, computeType,
                  std::move(outputLayout));
}

void multiplyInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const IndexRange& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Multiply, left, right, output, computeType,
               {output.shape(), indices, order});
}
void multiplyInto(const Tensor& left, const Tensor& right, Tensor output, ScalarType computeType,
                  const std::set<size_t>& indices, const Permutation& order) {
    binaryInto(BinaryOperation::Multiply, left, right, output, computeType,
               {output.shape(), indices, order});
}

}  // namespace roc::hostnumerics
