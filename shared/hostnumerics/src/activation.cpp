// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include <roc/hostnumerics/tensor_operations.hpp>

#include "detail/index_selection.hpp"
#include "detail/reference_validation.hpp"
#include "detail/runtime_activation.hpp"
#include "detail/tensor_operations.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics::detail {
namespace {
template <typename T>
T geluValue(T x) {
    constexpr T coefficient0 = static_cast<T>(0.7978845608028654);
    constexpr T coefficient1 = static_cast<T>(0.044715);
    return T(0.5) * x * (T(1) + std::tanh(coefficient0 * x * (T(1) + coefficient1 * x * x)));
}

template <typename T>
T geluDerivative(T x) {
    constexpr T coefficient0 = static_cast<T>(0.0535161);
    constexpr T coefficient1 = static_cast<T>(0.398942);
    constexpr T coefficient2 = static_cast<T>(0.0356774);
    constexpr T coefficient3 = static_cast<T>(0.797885);
    const T cube = x * x * x;
    const T first = coefficient0 * cube + coefficient1 * x;
    const T second = coefficient2 * cube + coefficient3 * x;
    // The integer exponent selects the double-precision overload for the square.
    const auto square = std::pow(std::exp(-second) + std::exp(second), 2);
    return static_cast<T>(T(0.5) * std::tanh(second) + first * (T(4) / square) + T(0.5));
}

template <typename T>
T sigmoidValue(T x) {
    return T(1) / (T(1) + std::exp(-x));
}
}  // namespace

template <typename T>
std::function<T(T)> bindActivation(const ActivationFunction& function, bool gradient) {
    return std::visit(
        [gradient]<typename F>(const F& f) -> std::function<T(T)> {
            if constexpr (std::is_same_v<F, GeluDerivativeActivation> ||
                          std::is_same_v<F, ReluDerivativeActivation>) {
                if (gradient)
                    throw std::runtime_error(
                        "Gradient application does not accept an explicit derivative activation.");
            }

            if constexpr (std::is_same_v<F, IdentityActivation>) {
                if (gradient) return [](T) { return T(1); };
                return [](T x) { return x; };
            } else if constexpr (std::is_same_v<F, AbsoluteActivation>) {
                if (gradient) return [](T x) { return T((x > 0) - (x < 0)); };
                if constexpr (std::is_integral_v<T>)
                    return [](T x) { return x < 0 ? wrappingNegate(x) : x; };
                else
                    return [](T x) { return std::abs(x); };
            } else if constexpr (std::is_same_v<F, ClippedReluActivation>) {
                const T lower = checkedRuntimeScalar<T>(f.lower, "lower");
                const T upper = checkedRuntimeScalar<T>(f.upper, "upper");
                if (gradient) return [=](T x) { return T(x > lower && x < upper); };
                return [=](T x) { return std::min(x > lower ? x : T(0), upper); };
            } else if constexpr (std::is_same_v<F, ReluActivation> ||
                                 std::is_same_v<F, ReluDerivativeActivation>) {
                if (gradient || std::is_same_v<F, ReluDerivativeActivation>)
                    return [](T x) { return T(x > 0); };
                return [](T x) { return std::max(T(0), x); };
            } else if constexpr (std::is_same_v<F, LeakyReluActivation>) {
                const T slope = checkedRuntimeScalar<T>(f.negativeSlope, "negative slope");
                if (gradient) return [=](T x) { return x > 0 ? T(1) : slope; };
                return [=](T x) { return x > 0 ? x : wrappingMultiply(x, slope); };
            } else if constexpr (std::is_same_v<F, ClampActivation>) {
                const T minimum = checkedRuntimeScalar<T>(f.minimum, "minimum");
                const T maximum = checkedRuntimeScalar<T>(f.maximum, "maximum");
                if (gradient) return [=](T x) { return T(x > minimum && x < maximum); };
                return [=](T x) { return std::max(minimum, std::min(x, maximum)); };
            } else if constexpr (std::is_integral_v<T>) {
                throw std::runtime_error(
                    "Int32 activation does not support floating-point functions.");
            } else if constexpr (std::is_same_v<F, GeluActivation> ||
                                 std::is_same_v<F, GeluDerivativeActivation>) {
                if (gradient || std::is_same_v<F, GeluDerivativeActivation>)
                    return [](T x) { return geluDerivative(x); };
                return [](T x) { return geluValue(x); };
            } else if constexpr (std::is_same_v<F, GeluScalingActivation>) {
                const T scale = static_cast<T>(f.scale);
                if (gradient) return [=](T x) { return geluDerivative(x) * scale; };
                return [=](T x) { return geluValue(x) * scale; };
            } else if constexpr (std::is_same_v<F, SigmoidActivation>) {
                if (gradient)
                    return [](T x) {
                        const T s = sigmoidValue(x);
                        return s * (T(1) - s);
                    };
                return [](T x) { return sigmoidValue(x); };
            } else if constexpr (std::is_same_v<F, TanhActivation>) {
                const T inputScale = static_cast<T>(f.inputScale);
                const T outputScale = static_cast<T>(f.outputScale);
                if (gradient)
                    return [=](T x) {
                        const T y = std::tanh(x * inputScale);
                        return inputScale * outputScale * (T(1) - y * y);
                    };
                return [=](T x) { return std::tanh(x * inputScale) * outputScale; };
            } else if constexpr (std::is_same_v<F, SiluActivation> ||
                                 std::is_same_v<F, SwishActivation>) {
                T beta = T(1);
                if constexpr (std::is_same_v<F, SwishActivation>) beta = static_cast<T>(f.beta);
                if (gradient)
                    return [=](T x) {
                        const T s = sigmoidValue(beta * x);
                        return s + beta * x * s * (T(1) - s);
                    };
                return [=](T x) { return x / (T(1) + std::exp(-beta * x)); };
            }
        },
        function);
}

template std::function<float(float)> bindActivation(const ActivationFunction&, bool);
template std::function<double(double)> bindActivation(const ActivationFunction&, bool);
template std::function<int32_t(int32_t)> bindActivation(const ActivationFunction&, bool);
}  // namespace roc::hostnumerics::detail

namespace roc::hostnumerics {
namespace {
using detail::IndexSelection;

template <typename T>
void apply(const Tensor& input, const Tensor& output, const ActivationFunction& function,
           ScalarType computeType, const IndexSelection& selection) {
    const auto activation = detail::bindActivation<T>(function);
    detail::transformElementwise<T>(selection, output, computeType, std::cref(activation), input);
}

auto activationKernel(ScalarType input, ScalarType output, ScalarType compute) {
    if (!isConcreteScalarType(output) || detail::isComplexScalarType(input) ||
        detail::isComplexScalarType(output))
        throw std::runtime_error("Activation requires real tensor types.");
    return detail::visitRealComputeType(compute, []<typename T>() { return &apply<T>; });
}

void activateInto(const Tensor& input, const Tensor& output, const ActivationFunction& function,
                  ScalarType computeType, const IndexSelection& selection) {
    if (output.shape() != input.shape())
        throw std::runtime_error("Activation input/output shapes differ.");
    detail::requireProvablyDistinctDestinationElementOffsets(output, "Activation", "output");
    detail::rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        output, input, "Activation output overlaps the input with a different storage mapping.");
    const auto kernel = activationKernel(input.type(), output.type(), computeType);
    kernel(input, output, function, computeType, selection);
}
}  // namespace

Tensor activate(const Tensor& input, ActivationFunction function) {
    return activate(input, std::move(function), input.type(), input.type(), std::nullopt);
}

Tensor activate(const Tensor& input, ActivationFunction function, ScalarType outputType,
                ScalarType computeType, std::optional<Layout> outputLayout) {
    const auto kernel = activationKernel(input.type(), outputType, computeType);
    Tensor output =
        detail::elementwiseOutput(outputType, input.shape(), std::move(outputLayout), "Activation");
    kernel(input, output, function, computeType, IndexSelection::all(input.shape()));
    return output;
}

void activateInto(const Tensor& input, Tensor output, ActivationFunction function,
                  ScalarType computeType, const IndexRange& range, const Permutation& order) {
    activateInto(input, output, function, computeType, {output.shape(), range, order});
}

void activateInto(const Tensor& input, Tensor output, ActivationFunction function,
                  ScalarType computeType, const std::set<size_t>& indices,
                  const Permutation& order) {
    activateInto(input, output, function, computeType, {output.shape(), indices, order});
}

}  // namespace roc::hostnumerics
