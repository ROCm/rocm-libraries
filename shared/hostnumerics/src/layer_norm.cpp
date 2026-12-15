// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/layer_norm.hpp>

#include "detail/index_iteration.hpp"
#include "detail/reference_validation.hpp"
#include "detail/tensor_access.hpp"

namespace roc::hostnumerics {
namespace {
Shape validateArguments(const Tensor& input, const LayerNormOutputTypes& outputTypes,
                        const LayerNormOptions& options) {
    detail::validateNormalization(input, options.axis, outputTypes.output, options.accumulatorType,
                                  "Reference LayerNorm");
    if (outputTypes.mean && !isConcreteScalarType(*outputTypes.mean))
        throw std::runtime_error("Reference LayerNorm mean type is invalid.");
    if (outputTypes.inverseVariance && !isConcreteScalarType(*outputTypes.inverseVariance))
        throw std::runtime_error("Reference LayerNorm inverse-variance type is invalid.");
    if (!std::isfinite(options.epsilon) || options.epsilon < 0)
        throw std::runtime_error("Reference LayerNorm epsilon must be finite and nonnegative.");

    const size_t axisElements = input.shape()[options.axis];
    if (options.gamma)
        detail::validateRuntimeVector(*options.gamma, axisElements, "LayerNorm", "gamma");
    if (options.beta)
        detail::validateRuntimeVector(*options.beta, axisElements, "LayerNorm", "beta");
    return detail::projectWithoutAxis(input.shape(), options.axis);
}

void validateOutputs(const Tensor& input, const LayerNormOutputs& outputs,
                     const LayerNormOptions& options, const Shape& statisticsShape) {
    detail::validateNormalizationOutput(input, outputs.output, "Reference LayerNorm");
    if (outputs.mean && outputs.mean->shape() != statisticsShape)
        throw std::runtime_error("Reference LayerNorm mean shape mismatch.");
    if (outputs.inverseVariance && outputs.inverseVariance->shape() != statisticsShape)
        throw std::runtime_error("Reference LayerNorm inverse-variance shape mismatch.");

    const auto rejectAffineOverlap = [&](const Tensor& destination) {
        if (options.gamma)
            detail::rejectOverlappingTensorStorage(destination, *options.gamma,
                                                   "Reference LayerNorm output overlaps gamma.");
        if (options.beta)
            detail::rejectOverlappingTensorStorage(destination, *options.beta,
                                                   "Reference LayerNorm output overlaps beta.");
    };
    rejectAffineOverlap(outputs.output);
    const std::array<const Tensor*, 2> statistics{
        outputs.mean ? &*outputs.mean : nullptr,
        outputs.inverseVariance ? &*outputs.inverseVariance : nullptr,
    };
    for (const Tensor* statistic : statistics) {
        if (!statistic) continue;
        detail::requireProvablyDistinctDestinationElementOffsets(*statistic, "Reference LayerNorm",
                                                                 "statistic output");
        rejectAffineOverlap(*statistic);
        detail::rejectOverlappingTensorStorage(
            *statistic, input, "Reference LayerNorm statistic output overlaps input.");
        detail::rejectOverlappingTensorStorage(
            *statistic, outputs.output, "Reference LayerNorm statistic output overlaps output.");
    }
    if (outputs.mean && outputs.inverseVariance)
        detail::rejectOverlappingTensorStorage(*outputs.mean, *outputs.inverseVariance,
                                               "Reference LayerNorm statistic outputs overlap.");
}

template <typename Accumulator>
void layerNorm(const Tensor& source, const LayerNormOutputs& outputs,
               const LayerNormOptions& options, const Shape& statisticsShape) {
    const detail::RuntimeTensorReader<Accumulator> input(source);
    const detail::RuntimeTensorWriter<Accumulator> output(outputs.output);
    std::optional<detail::RuntimeTensorWriter<Accumulator>> mean;
    std::optional<detail::RuntimeTensorWriter<Accumulator>> inverseVariance;
    std::optional<detail::RuntimeVectorReader<Accumulator>> gamma;
    std::optional<detail::RuntimeVectorReader<Accumulator>> beta;
    if (outputs.mean) mean.emplace(*outputs.mean);
    if (outputs.inverseVariance) inverseVariance.emplace(*outputs.inverseVariance);
    if (options.gamma) gamma.emplace(*options.gamma);
    if (options.beta) beta.emplace(*options.beta);

    const Accumulator epsilon = static_cast<Accumulator>(options.epsilon);
    const size_t axisElements = source.shape()[options.axis];
    detail::forEachAxisSlice(
        statisticsShape, options.axis,
        [&](std::span<const size_t> origin, std::span<const size_t> statisticsCoordinates) {
            const auto load = input.alongAxis(origin, options.axis);
            const auto store = output.alongAxis(origin, options.axis);
            Accumulator average = Accumulator(0);
            Accumulator secondMoment = Accumulator(0);
            for (size_t index = 0; index < axisElements; ++index) {
                const Accumulator value = load(index);
                const Accumulator delta = value - average;
                average += delta / static_cast<Accumulator>(index + 1);
                const Accumulator deltaAfterUpdate = value - average;
                secondMoment += delta * deltaAfterUpdate;
            }
            const Accumulator inverse =
                Accumulator(1) /
                std::sqrt(secondMoment / static_cast<Accumulator>(axisElements) + epsilon);

            if (mean) mean->store(statisticsCoordinates, average);
            if (inverseVariance) inverseVariance->store(statisticsCoordinates, inverse);

            for (size_t index = 0; index < axisElements; ++index) {
                Accumulator value = (load(index) - average) * inverse;
                if (gamma) value *= (*gamma)[index];
                if (beta) value += (*beta)[index];
                store(index, value);
            }
        });
}

void runLayerNorm(const Tensor& input, const LayerNormOutputs& outputs,
                  const LayerNormOptions& options, const Shape& statisticsShape) {
    if (options.accumulatorType == ScalarType::Float32)
        return layerNorm<float>(input, outputs, options, statisticsShape);
    return layerNorm<double>(input, outputs, options, statisticsShape);
}
}  // namespace

void referenceLayerNormInto(Tensor input, LayerNormOutputs outputs,
                            const LayerNormOptions& options) {
    const LayerNormOutputTypes types{
        .output = outputs.output.type(),
        .mean = outputs.mean ? std::optional(outputs.mean->type()) : std::nullopt,
        .inverseVariance =
            outputs.inverseVariance ? std::optional(outputs.inverseVariance->type()) : std::nullopt,
    };
    const Shape statisticsShape = validateArguments(input, types, options);
    validateOutputs(input, outputs, options, statisticsShape);
    runLayerNorm(input, outputs, options, statisticsShape);
}

LayerNormOutputs referenceLayerNorm(Tensor input, const LayerNormOutputTypes& outputTypes,
                                    const LayerNormOptions& options) {
    const Shape statisticsShape = validateArguments(input, outputTypes, options);
    LayerNormOutputs outputs{.output = Tensor(outputTypes.output, input.shape())};
    if (outputTypes.mean) outputs.mean.emplace(*outputTypes.mean, statisticsShape);
    if (outputTypes.inverseVariance)
        outputs.inverseVariance.emplace(*outputTypes.inverseVariance, statisticsShape);
    runLayerNorm(input, outputs, options, statisticsShape);
    return outputs;
}
}  // namespace roc::hostnumerics
