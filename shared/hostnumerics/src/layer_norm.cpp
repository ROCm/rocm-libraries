// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <utility>

#include "detail/reference_layer_norm.hpp"

namespace roc::hostnumerics {
namespace {
void runLayerNorm(const detail::LayerNormInvocation& invocation, const Shape& statisticsShape) {
    if (invocation.options.accumulatorType == ScalarType::Float32)
        return detail::referenceLayerNormTyped<float>(invocation, statisticsShape);
    return detail::referenceLayerNormTyped<double>(invocation, statisticsShape);
}
}  // namespace

void referenceLayerNormInto(Tensor input, LayerNormOutputs outputs,
                            const LayerNormOptions& options) {
    const detail::LayerNormInvocation invocation{
        .input = std::move(input), .outputs = std::move(outputs), .options = options};
    runLayerNorm(invocation, detail::validateLayerNormInvocation(invocation));
}

LayerNormOutputs referenceLayerNorm(Tensor input, const LayerNormOutputTypes& outputTypes,
                                    const LayerNormOptions& options) {
    const Shape statisticsShape = detail::validateLayerNormArguments(input, outputTypes, options);
    Tensor output(outputTypes.output, input.shape());
    std::optional<Tensor> mean;
    std::optional<Tensor> inverseVariance;
    if (outputTypes.mean) mean.emplace(*outputTypes.mean, statisticsShape);
    if (outputTypes.inverseVariance)
        inverseVariance.emplace(*outputTypes.inverseVariance, statisticsShape);
    LayerNormOutputs outputs{
        .output = std::move(output),
        .mean = std::move(mean),
        .inverseVariance = std::move(inverseVariance),
    };
    runLayerNorm({.input = std::move(input), .outputs = outputs, .options = options},
                 statisticsShape);
    return outputs;
}

}  // namespace roc::hostnumerics
