// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>

#include <roc/hostnumerics/layer_norm.hpp>

#include "index_iteration.hpp"
#include "reference_validation.hpp"
#include "runtime_tensor_io.hpp"

namespace roc::hostnumerics {
namespace detail {
struct LayerNormInvocation {
    Tensor input;
    LayerNormOutputs outputs;
    LayerNormOptions options;
};

inline Shape validateLayerNormArguments(const Tensor& input,
                                        const LayerNormOutputTypes& outputTypes,
                                        const LayerNormOptions& options) {
    if (!isConcreteScalarType(outputTypes.output))
        throw std::runtime_error("Reference LayerNorm output type is invalid.");
    if (outputTypes.mean && !isConcreteScalarType(*outputTypes.mean))
        throw std::runtime_error("Reference LayerNorm mean type is invalid.");
    if (outputTypes.inverseVariance && !isConcreteScalarType(*outputTypes.inverseVariance))
        throw std::runtime_error("Reference LayerNorm inverse-variance type is invalid.");
    if (options.axis >= input.shape().rank())
        throw std::runtime_error("Reference LayerNorm axis exceeds input rank.");
    if (input.shape()[options.axis] == 0)
        throw std::runtime_error("Reference LayerNorm axis must be nonempty.");
    if (!std::isfinite(options.epsilon) || options.epsilon < 0)
        throw std::runtime_error("Reference LayerNorm epsilon must be finite and nonnegative.");
    if (options.accumulatorType != ScalarType::Float32 &&
        options.accumulatorType != ScalarType::Float64)
        throw std::runtime_error("Reference LayerNorm requires a Float32 or Float64 accumulator.");

    const size_t axisElements = input.shape()[options.axis];
    if (options.gamma) validateRuntimeVector(*options.gamma, axisElements, "LayerNorm", "gamma");
    if (options.beta) validateRuntimeVector(*options.beta, axisElements, "LayerNorm", "beta");

    return projectWithoutAxis(input.shape(), options.axis);
}

inline Shape validateLayerNormInvocation(const LayerNormInvocation& invocation) {
    const LayerNormOutputTypes outputTypes{
        .output = invocation.outputs.output.type(),
        .mean =
            invocation.outputs.mean ? std::optional(invocation.outputs.mean->type()) : std::nullopt,
        .inverseVariance = invocation.outputs.inverseVariance
                               ? std::optional(invocation.outputs.inverseVariance->type())
                               : std::nullopt,
    };
    Shape statisticsShape =
        validateLayerNormArguments(invocation.input, outputTypes, invocation.options);
    if (invocation.outputs.output.shape() != invocation.input.shape())
        throw std::runtime_error("Reference LayerNorm input/output shapes differ.");
    if (invocation.outputs.mean && invocation.outputs.mean->shape() != statisticsShape)
        throw std::runtime_error("Reference LayerNorm mean shape mismatch.");
    if (invocation.outputs.inverseVariance &&
        invocation.outputs.inverseVariance->shape() != statisticsShape)
        throw std::runtime_error("Reference LayerNorm inverse-variance shape mismatch.");

    requireProvablyDistinctDestinationElementOffsets(invocation.outputs.output,
                                                     "Reference LayerNorm", "output");
    rejectOverlappingTensorStorageUnlessIdenticallyMapped(
        invocation.outputs.output, invocation.input,
        "Reference LayerNorm output overlaps input with a different storage mapping.");
    if (invocation.options.gamma)
        rejectOverlappingTensorStorage(invocation.outputs.output, *invocation.options.gamma,
                                       "Reference LayerNorm output overlaps gamma.");
    if (invocation.options.beta)
        rejectOverlappingTensorStorage(invocation.outputs.output, *invocation.options.beta,
                                       "Reference LayerNorm output overlaps beta.");

    const std::array<const Tensor*, 2> statistics{
        invocation.outputs.mean ? &*invocation.outputs.mean : nullptr,
        invocation.outputs.inverseVariance ? &*invocation.outputs.inverseVariance : nullptr,
    };
    for (const Tensor* statistic : statistics) {
        if (!statistic) continue;
        requireProvablyDistinctDestinationElementOffsets(*statistic, "Reference LayerNorm",
                                                         "statistic output");
        rejectOverlappingTensorStorage(*statistic, invocation.input,
                                       "Reference LayerNorm statistic output overlaps input.");
        if (invocation.options.gamma)
            rejectOverlappingTensorStorage(*statistic, *invocation.options.gamma,
                                           "Reference LayerNorm statistic output overlaps gamma.");
        if (invocation.options.beta)
            rejectOverlappingTensorStorage(*statistic, *invocation.options.beta,
                                           "Reference LayerNorm statistic output overlaps beta.");
        rejectOverlappingTensorStorage(*statistic, invocation.outputs.output,
                                       "Reference LayerNorm statistic output overlaps output.");
    }
    if (invocation.outputs.mean && invocation.outputs.inverseVariance)
        rejectOverlappingTensorStorage(*invocation.outputs.mean,
                                       *invocation.outputs.inverseVariance,
                                       "Reference LayerNorm statistic outputs overlap.");
    return statisticsShape;
}

template <typename Accumulator>
void referenceLayerNormTyped(const LayerNormInvocation& invocation, const Shape& statisticsShape) {
    const RuntimeTensorReader<Accumulator> input(invocation.input);
    const RuntimeTensorWriter<Accumulator> output(invocation.outputs.output);
    std::optional<RuntimeTensorWriter<Accumulator>> mean;
    std::optional<RuntimeTensorWriter<Accumulator>> inverseVariance;
    std::optional<RuntimeVectorReader<Accumulator>> gamma;
    std::optional<RuntimeVectorReader<Accumulator>> beta;
    if (invocation.outputs.mean) mean.emplace(*invocation.outputs.mean);
    if (invocation.outputs.inverseVariance)
        inverseVariance.emplace(*invocation.outputs.inverseVariance);
    if (invocation.options.gamma) gamma.emplace(*invocation.options.gamma);
    if (invocation.options.beta) beta.emplace(*invocation.options.beta);

    const Accumulator epsilon = static_cast<Accumulator>(invocation.options.epsilon);
    const size_t axisElements = invocation.input.shape()[invocation.options.axis];
    forEachAxisSlice(
        statisticsShape, invocation.options.axis,
        [&](std::span<const size_t> origin, std::span<const size_t> statisticsCoordinates) {
            const auto load = input.alongAxis(origin, invocation.options.axis);
            const auto store = output.alongAxis(origin, invocation.options.axis);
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
}  // namespace detail
}  // namespace roc::hostnumerics
