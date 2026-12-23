// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <cstdint>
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

namespace roc::hostnumerics {
namespace {
using detail::IndexSelection;

template <typename T>
void apply(const Tensor& input, const Tensor& output, const ActivationFunction& function,
           ScalarType computeType, const IndexSelection& selection) {
    if constexpr (std::is_same_v<T, int32_t>) {
        const bool integerActivation = std::holds_alternative<AbsoluteActivation>(function) ||
                                       std::holds_alternative<ClippedReluActivation>(function) ||
                                       std::holds_alternative<ReluActivation>(function) ||
                                       std::holds_alternative<LeakyReluActivation>(function) ||
                                       std::holds_alternative<ReluDerivativeActivation>(function) ||
                                       std::holds_alternative<ClampActivation>(function);
        if (!integerActivation)
            throw std::runtime_error("Int32 activation does not support floating-point functions.");
    }
    const auto activation = detail::runtimeActivation<T>(function);
    detail::transformElementwise<T>(
        selection, output, computeType,
        [activation](T value) {
            return detail::applyActivation(activation.kind, value, activation.parameter0,
                                           activation.parameter1);
        },
        input);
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
