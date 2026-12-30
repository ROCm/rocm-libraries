// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <roc/hostnumerics/epilogue.hpp>

#include "index_selection.hpp"
#include "layout_analysis.hpp"
#include "operation_conversion.hpp"
#include "prepared_scalar_storage.hpp"
#include "reference_common.hpp"
#include "threading.hpp"

namespace roc::hostnumerics {
namespace detail {
template <typename Accumulator>
Accumulator activationGradientFactor(Activation activation, Accumulator value,
                                     Accumulator parameter0, Accumulator parameter1) {
    using Transcendental = std::conditional_t<std::is_same_v<Accumulator, double>, double, float>;
    switch (activation) {
        case Activation::None:
            return Accumulator(1);
        case Activation::Absolute:
            if (value > Accumulator(0)) return Accumulator(1);
            if (value < Accumulator(0)) return Accumulator(-1);
            return Accumulator(0);
        case Activation::ClippedRelu:
            return value > parameter0 && value < parameter1 ? Accumulator(1) : Accumulator(0);
        case Activation::Relu:
            return value > Accumulator(0) ? Accumulator(1) : Accumulator(0);
        case Activation::Gelu:
            return applyActivation(Activation::GeluDerivative, value, parameter0, parameter1);
        case Activation::GeluScaling:
            return applyActivation(Activation::GeluDerivative, value, parameter0, parameter1) *
                   parameter0;
        case Activation::LeakyRelu:
            return value > Accumulator(0) ? Accumulator(1) : parameter0;
        case Activation::Sigmoid: {
            const Accumulator sigmoid =
                applyActivation(Activation::Sigmoid, value, parameter0, parameter1);
            return sigmoid * (Accumulator(1) - sigmoid);
        }
        case Activation::Tanh: {
            const Transcendental hyperbolicTangent = std::tanh(
                static_cast<Transcendental>(value) * static_cast<Transcendental>(parameter0));
            return static_cast<Accumulator>(
                static_cast<Transcendental>(parameter0) * static_cast<Transcendental>(parameter1) *
                (Transcendental(1) - hyperbolicTangent * hyperbolicTangent));
        }
        case Activation::Silu: {
            const Accumulator sigmoid =
                applyActivation(Activation::Sigmoid, value, parameter0, parameter1);
            return sigmoid + value * sigmoid * (Accumulator(1) - sigmoid);
        }
        case Activation::Swish: {
            const Transcendental beta = static_cast<Transcendental>(parameter0);
            const Transcendental x = static_cast<Transcendental>(value);
            const Transcendental sigmoid =
                Transcendental(1) / (Transcendental(1) + std::exp(-beta * x));
            return static_cast<Accumulator>(sigmoid +
                                            beta * x * sigmoid * (Transcendental(1) - sigmoid));
        }
        case Activation::Clamp:
            return value > parameter0 && value < parameter1 ? Accumulator(1) : Accumulator(0);
        case Activation::GeluDerivative:
        case Activation::ReluDerivative:
            throw std::runtime_error(
                "Gradient application does not accept an explicit derivative activation.");
    }
    throw std::runtime_error("Unsupported epilogue activation.");
}

struct EpilogueInvocation : EpilogueOptions {
    EpilogueInvocation(Tensor inputTensor, EpilogueOutputs outputTensors,
                       const EpilogueOptions& options, IndexSelection indices)
        : EpilogueOptions(options),
          selection(std::move(indices)),
          input(std::move(inputTensor)),
          output(std::move(outputTensors.output)),
          rawOutput(std::move(outputTensors.rawOutput)),
          auxiliaryOutput(std::move(outputTensors.auxiliaryOutput)),
          amax(std::move(outputTensors.amax)) {}

    IndexSelection selection;
    Tensor input;
    Tensor output;
    std::optional<Tensor> rawOutput;
    std::optional<Tensor> auxiliaryOutput;
    std::optional<Tensor> amax;
};

inline void validateEpilogueValueType(ScalarType type, const char* name) {
    if (!isConcreteScalarType(type))
        throw std::runtime_error(std::string("Reference epilogue ") + name + " type is invalid.");
    if (type == ScalarType::E4M3 || type == ScalarType::E5M3 || type == ScalarType::E8M0 ||
        type == ScalarType::E8M0Zero)
        throw std::runtime_error(std::string("Reference epilogue ") + name +
                                 " has an unsupported scalar type.");
}

inline void validateEpilogueActivation(const EpilogueOptions& problem) {
    switch (problem.activationApplication) {
        case ActivationApplication::Forward:
        case ActivationApplication::Gradient:
        case ActivationApplication::MultiplyByActivatedAuxiliary:
            break;
        default:
            throw std::runtime_error("Reference epilogue activation application is invalid.");
    }
    if (problem.activationApplication == ActivationApplication::Gradient &&
        (std::holds_alternative<GeluDerivativeActivation>(problem.activation) ||
         std::holds_alternative<ReluDerivativeActivation>(problem.activation)))
        throw std::runtime_error(
            "Gradient application does not accept an explicit derivative activation.");
}

template <typename Accumulator>
inline void validateEpilogueScalars(const EpilogueOptions& problem) {
    if (problem.inputScale) (void)runtimeScalar<Accumulator>(*problem.inputScale, "input scale");
    if (problem.addendScale) (void)runtimeScalar<Accumulator>(*problem.addendScale, "addend scale");
    (void)runtimeScalar<Accumulator>(problem.outputScale, "output scale");
    (void)runtimeScalar<Accumulator>(problem.auxiliaryScale, "auxiliary scale");
    (void)runtimeActivation<Accumulator>(problem.activation);
}

inline void validateEpilogueInvocation(const EpilogueInvocation& problem) {
    requireRank(problem.input.shape(), 2, "Reference epilogue", "input");
    validateEpilogueValueType(problem.input.type(), "input");
    validateEpilogueValueType(problem.output.type(), "output");
    if (problem.rawOutput) validateEpilogueValueType(problem.rawOutput->type(), "raw output");
    if (problem.auxiliaryOutput)
        validateEpilogueValueType(problem.auxiliaryOutput->type(), "auxiliary output");
    if (problem.amax) validateEpilogueValueType(problem.amax->type(), "AMax output");

    if (problem.computeType != ScalarType::Float16 && problem.computeType != ScalarType::BFloat16 &&
        problem.computeType != ScalarType::Float32 && problem.computeType != ScalarType::Float64 &&
        problem.computeType != ScalarType::Int32 &&
        problem.computeType != ScalarType::ComplexFloat32 &&
        problem.computeType != ScalarType::ComplexFloat64)
        throw std::runtime_error(
            "Reference epilogue supports F16, BF16, F32, F64, I32, C64, and C128 compute types.");
    const bool complexCompute = isComplexScalarType(problem.computeType);
    if (complexCompute != isComplexScalarType(problem.input.type()) ||
        complexCompute != isComplexScalarType(problem.output.type()))
        throw std::runtime_error("Reference epilogue input/output complexity mismatch.");
    if (complexCompute && (!std::holds_alternative<IdentityActivation>(problem.activation) ||
                           problem.activationApplication != ActivationApplication::Forward))
        throw std::runtime_error("Complex reference epilogue does not support activation.");
    if (complexCompute && problem.amax)
        throw std::runtime_error("Complex reference epilogue does not support AMax.");
    validateEpilogueActivation(problem);
    if (problem.computeType == ScalarType::Int32) {
        const bool integerActivation =
            std::holds_alternative<IdentityActivation>(problem.activation) ||
            std::holds_alternative<AbsoluteActivation>(problem.activation) ||
            std::holds_alternative<ClippedReluActivation>(problem.activation) ||
            std::holds_alternative<ReluActivation>(problem.activation) ||
            std::holds_alternative<LeakyReluActivation>(problem.activation) ||
            std::holds_alternative<ReluDerivativeActivation>(problem.activation) ||
            std::holds_alternative<ClampActivation>(problem.activation);
        if (!integerActivation)
            throw std::runtime_error(
                "Int32 reference epilogue does not support floating-point activation.");
        validateEpilogueScalars<int32_t>(problem);
    } else if (problem.computeType == ScalarType::Float16 ||
               problem.computeType == ScalarType::BFloat16 ||
               problem.computeType == ScalarType::Float32) {
        validateEpilogueScalars<float>(problem);
    } else if (problem.computeType == ScalarType::ComplexFloat32) {
        validateEpilogueScalars<std::complex<float>>(problem);
    } else if (problem.computeType == ScalarType::ComplexFloat64) {
        validateEpilogueScalars<std::complex<double>>(problem);
    } else {
        validateEpilogueScalars<double>(problem);
    }

    auto validateMatrix = [&](const auto& view, const char* name) {
        requireRank(view.shape(), 2, "Reference epilogue", name);
        if (view.shape() != problem.input.shape())
            throw std::runtime_error(std::string("Reference epilogue ") + name +
                                     " shape mismatch.");
        validateEpilogueValueType(view.type(), name);
    };
    if (problem.addend) validateMatrix(*problem.addend, "addend");
    if (problem.auxiliaryInput) validateMatrix(*problem.auxiliaryInput, "auxiliary input");
    if (problem.gateResidual) validateMatrix(*problem.gateResidual, "gate residual");
    if (problem.activationApplication != ActivationApplication::Forward && !problem.auxiliaryInput)
        throw std::runtime_error("Activation on an auxiliary input requires that tensor.");
    if (problem.bias) {
        if (!detail::canBroadcastTo(problem.bias->shape().dimensions(),
                                    problem.input.shape().dimensions())) {
            throw std::runtime_error(
                "Reference epilogue bias is not broadcast-compatible with the input.");
        }
        validateEpilogueValueType(problem.bias->type(), "bias");
    }
    for (const Tensor& factor : problem.inputScaleFactors) {
        if (!detail::canBroadcastTo(factor.shape().dimensions(),
                                    problem.input.shape().dimensions())) {
            throw std::runtime_error(
                "Reference epilogue input scale factor is not broadcast-compatible with the "
                "input.");
        }
        validateEpilogueValueType(factor.type(), "input scale factor");
        if (complexCompute != isComplexScalarType(factor.type()))
            throw std::runtime_error("Reference epilogue input scale factor complexity mismatch.");
    }
}

inline void validateEpilogueInvocationStorage(const EpilogueInvocation& request);

inline void validateEpilogue(const EpilogueInvocation& request) {
    validateEpilogueInvocation(request);
    requireRank(request.output.shape(), 2, "Reference epilogue", "output");
    if (request.output.shape() != request.input.shape())
        throw std::runtime_error("Reference epilogue input/output shape mismatch.");

    auto validateOutputMatrix = [&](const std::optional<Tensor>& tensor, const char* name) {
        if (!tensor) return;
        requireRank(tensor->shape(), 2, "Reference epilogue", name);
        if (tensor->shape() != request.input.shape())
            throw std::runtime_error(std::string("Reference epilogue ") + name +
                                     " shape mismatch.");
    };
    validateOutputMatrix(request.rawOutput, "raw output");
    validateOutputMatrix(request.auxiliaryOutput, "auxiliary output");
    if (request.amax) {
        if (request.amax->shape().elementCount() != 1)
            throw std::runtime_error("Reference epilogue AMax output must contain one element.");
    } else if (request.accumulateAmax) {
        throw std::runtime_error("Reference epilogue cannot accumulate an absent AMax output.");
    }
    validateEpilogueInvocationStorage(request);
}

inline void validateEpilogueInvocationStorage(const EpilogueInvocation& request) {
    const std::array<const Tensor*, 4> outputs{
        &request.output,
        request.rawOutput ? &*request.rawOutput : nullptr,
        request.auxiliaryOutput ? &*request.auxiliaryOutput : nullptr,
        request.amax ? &*request.amax : nullptr,
    };
    const std::array<const Tensor*, 5> inputs{
        &request.input,
        request.addend ? &*request.addend : nullptr,
        request.auxiliaryInput ? &*request.auxiliaryInput : nullptr,
        request.gateResidual ? &*request.gateResidual : nullptr,
        request.bias ? &*request.bias : nullptr,
    };
    for (const Tensor* output : outputs) {
        if (!output) continue;
        requireProvablyDistinctDestinationElementOffsets(*output, "Reference epilogue", "output");
        for (const Tensor* input : inputs) {
            if (!input) continue;
            const bool allowIdenticalInputOutput =
                output == &request.output &&
                (input == &request.input || (request.addend && input == &*request.addend));
            if (allowIdenticalInputOutput)
                rejectOverlappingTensorStorageUnlessIdenticallyMapped(
                    *output, *input,
                    "Reference epilogue output overlaps an input with an unsafe storage mapping.");
            else
                rejectOverlappingTensorStorage(
                    *output, *input,
                    "Reference epilogue output overlaps an input with an unsafe storage mapping.");
        }
        for (const Tensor& factor : request.inputScaleFactors)
            rejectOverlappingTensorStorage(
                *output, factor, "Reference epilogue output overlaps an input scale factor.");
    }
    for (size_t left = 0; left < outputs.size(); ++left) {
        if (!outputs[left]) continue;
        for (size_t right = left + 1; right < outputs.size(); ++right) {
            if (outputs[right])
                rejectOverlappingTensorStorage(*outputs[left], *outputs[right],
                                               "Reference epilogue result tensors overlap.");
        }
    }
}

template <typename Tag, typename Accumulator>
void storeInfinityAsNaN(std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) {
    if constexpr (std::is_floating_point_v<Accumulator>) {
        if (std::isinf(value))
            value = std::copysign(std::numeric_limits<Accumulator>::quiet_NaN(), value);
    }
    storeOperationScalar<Tag>(storage, offset, value);
}

template <typename Accumulator>
RuntimeMatrixWriter<Accumulator> epilogueWriter(const Tensor& view, OutputConversion conversion) {
    switch (conversion) {
        case OutputConversion::Default:
            return RuntimeMatrixWriter<Accumulator>(view);
        case OutputConversion::SaturatingInt8:
            if (view.type() != ScalarType::Int8)
                throw std::runtime_error(
                    "Saturating output conversion requires an Int8 output tensor.");
            return {view, [](std::span<std::byte> storage, ptrdiff_t offset, Accumulator value) {
                        using Tag = ScalarTag<ScalarType::Int8>;
                        const auto code = encodeScalarCode<Tag>(
                            value, {IntegerRounding::NearestEven, IntegerOverflow::Saturate});
                        preparedWriteCode<Tag>(storage, offset, code);
                    }};
        case OutputConversion::InfinityToNaN:
            return visitScalarType(
                view.type(), [&]<typename Tag>() -> RuntimeMatrixWriter<Accumulator> {
                    constexpr auto info = scalarTypeInfo(Tag::type);
                    if constexpr (!info.supportsNaN || info.supportsInfinity) {
                        throw std::runtime_error(
                            "Infinity-to-NaN output conversion requires a format with NaN and no "
                            "infinity.");
                    } else {
                        return {view, storeInfinityAsNaN<Tag, Accumulator>};
                    }
                });
    }
    throw std::runtime_error("Invalid epilogue output conversion.");
}

template <typename Accumulator, bool QuantizeResult>
void referenceEpilogueTyped(const EpilogueInvocation& problem) {
    const RuntimeMatrixReader<Accumulator> input(problem.input);
    const auto output = epilogueWriter<Accumulator>(problem.output, problem.outputConversion);
    std::optional<RuntimeMatrixWriter<Accumulator>> rawOutput;
    std::optional<RuntimeMatrixWriter<Accumulator>> auxiliaryOutput;
    std::optional<RuntimeMatrixReader<Accumulator>> auxiliaryInput;
    std::optional<RuntimeMatrixReader<Accumulator>> gateResidual;
    std::optional<RuntimeMatrixReader<Accumulator>> bias;
    std::optional<RuntimeMatrixReader<Accumulator>> addend;
    std::vector<RuntimeMatrixReader<Accumulator>> inputScaleFactors;
    if (problem.rawOutput) rawOutput.emplace(*problem.rawOutput);
    if (problem.auxiliaryOutput)
        auxiliaryOutput = epilogueWriter<Accumulator>(*problem.auxiliaryOutput,
                                                      problem.auxiliaryOutputConversion);
    if (problem.auxiliaryInput) auxiliaryInput.emplace(*problem.auxiliaryInput);
    if (problem.gateResidual) gateResidual.emplace(*problem.gateResidual);
    if (problem.bias) bias.emplace(problem.bias->broadcastTo(problem.input.shape()));
    if (problem.addend) addend.emplace(*problem.addend);
    inputScaleFactors.reserve(problem.inputScaleFactors.size());
    for (const Tensor& factor : problem.inputScaleFactors)
        inputScaleFactors.emplace_back(factor.broadcastTo(problem.input.shape()));

    const Accumulator inputScale =
        problem.inputScale ? runtimeScalar<Accumulator>(*problem.inputScale, "input scale")
                           : Accumulator(1);
    const Accumulator addendScale =
        problem.addendScale ? runtimeScalar<Accumulator>(*problem.addendScale, "addend scale")
                            : Accumulator(1);
    const Accumulator outputScale = runtimeScalar<Accumulator>(problem.outputScale, "output scale");
    const Accumulator auxiliaryScale =
        runtimeScalar<Accumulator>(problem.auxiliaryScale, "auxiliary scale");
    const RuntimeActivation<Accumulator> activation =
        runtimeActivation<Accumulator>(problem.activation);
    const RuntimeQuantizer<Accumulator> quantize(
        QuantizeResult ? std::optional<ScalarType>(problem.computeType) : std::nullopt);
    // |INT32_MIN| is exactly representable in the wider reduction.
    using Magnitude =
        std::conditional_t<std::is_same_v<Accumulator, int32_t>, int64_t, Accumulator>;
    Magnitude maximum{};
    const std::vector<size_t> amaxIndex(problem.amax ? problem.amax->shape().rank() : 0, 0);
    if (problem.amax && problem.accumulateAmax)
        maximum = problem.amax->loadAs<Magnitude>(amaxIndex, detail::operationLoadOptions());

    const size_t rows = problem.output.shape()[0];
    const size_t columns = problem.output.shape()[1];
    auto computeOutput = [&](size_t row, size_t column) {
        Accumulator value = quantize(input(row, column));
        if (!inputScaleFactors.empty()) {
            Accumulator factor = Accumulator(1);
            for (const auto& scale : inputScaleFactors)
                factor = quantize(wrappingMultiply(factor, scale(row, column)));
            value = quantize(wrappingMultiply(value, factor));
        }
        if (problem.inputScale) value = quantize(wrappingMultiply(value, inputScale));
        if (addend) {
            const Accumulator addendValue =
                quantize(wrappingMultiply((*addend)(row, column), addendScale));
            value = quantize(wrappingAdd(value, addendValue));
        }
        if (bias) value = quantize(wrappingAdd(value, (*bias)(row, column)));

        if (auxiliaryOutput)
            auxiliaryOutput->store(row, column, quantize(wrappingMultiply(value, auxiliaryScale)));

        if constexpr (!IsComplex<Accumulator>::value) {
            if (problem.activationApplication == ActivationApplication::Gradient) {
                const Accumulator factor =
                    activationGradientFactor(activation.kind, (*auxiliaryInput)(row, column),
                                             activation.parameter0, activation.parameter1);
                value = quantize(wrappingMultiply(value, factor));
            } else if (problem.activationApplication ==
                       ActivationApplication::MultiplyByActivatedAuxiliary) {
                const Accumulator factor =
                    applyActivation(activation.kind, (*auxiliaryInput)(row, column),
                                    activation.parameter0, activation.parameter1);
                value = quantize(wrappingMultiply(value, factor));
            } else {
                value = quantize(applyActivation(activation.kind, value, activation.parameter0,
                                                 activation.parameter1));
            }
        }

        Magnitude magnitude{};
        if constexpr (!IsComplex<Accumulator>::value)
            if (problem.amax) magnitude = std::abs(static_cast<Magnitude>(value));

        value = quantize(wrappingMultiply(value, outputScale));
        if (rawOutput) rawOutput->store(row, column, value);
        if (gateResidual) {
            const Accumulator gate = (*gateResidual)(row, column);
            value = quantize(wrappingAdd(quantize(wrappingMultiply(gate, value)), gate));
        }
        output.store(row, column, value);
        return magnitude;
    };

    const bool firstDimensionFastest = strideMagnitude(problem.output.layout().stride(0)) <=
                                       strideMagnitude(problem.output.layout().stride(1));
    const auto computeLinearOutput = [&](size_t logicalIndex) {
        return firstDimensionFastest
                   ? computeOutput(logicalIndex % rows, logicalIndex / rows)
                   : computeOutput(logicalIndex / columns, logicalIndex % columns);
    };

    const size_t logicalElements = problem.output.shape().elementCount();
    const bool independentOutputs =
        hasProvablyIndependentElements(problem.output) &&
        (!problem.rawOutput || hasProvablyIndependentElements(*problem.rawOutput)) &&
        (!problem.auxiliaryOutput || hasProvablyIndependentElements(*problem.auxiliaryOutput));
    constexpr size_t minimumElementsPerThread = 16'384;
    if (problem.selection.size() == logicalElements) {
        if constexpr (!IsComplex<Accumulator>::value) {
            if (problem.amax) {
                maximum = transformReduceParallelIndices(
                    logicalElements, logicalElements, independentOutputs, minimumElementsPerThread,
                    maximum, computeLinearOutput,
                    [](Magnitude left, Magnitude right) { return std::max(left, right); });
            } else {
                forEachParallelIndex(
                    logicalElements, logicalElements, independentOutputs, minimumElementsPerThread,
                    [&](size_t logicalIndex) { (void)computeLinearOutput(logicalIndex); });
            }
        } else {
            forEachParallelIndex(
                logicalElements, logicalElements, independentOutputs, minimumElementsPerThread,
                [&](size_t logicalIndex) { (void)computeLinearOutput(logicalIndex); });
        }
    } else {
        const size_t selectedCount = problem.selection.size();
        const IndexIteration iteration(problem.output.shape(), problem.selection.order().entries());
        const auto computeSelectedOutput = [&](size_t selectedIndex) {
            std::array<size_t, 2> coordinates{};
            const size_t index = problem.selection[selectedIndex];
            iteration.coordinates(index, coordinates);
            return computeOutput(coordinates[0], coordinates[1]);
        };
        if constexpr (!IsComplex<Accumulator>::value) {
            if (problem.amax) {
                maximum = transformReduceParallelIndices(
                    selectedCount, selectedCount, independentOutputs, minimumElementsPerThread,
                    maximum, computeSelectedOutput,
                    [](Magnitude left, Magnitude right) { return std::max(left, right); });
            } else {
                forEachParallelIndex(
                    selectedCount, selectedCount, independentOutputs, minimumElementsPerThread,
                    [&](size_t selectedIndex) { (void)computeSelectedOutput(selectedIndex); });
            }
        } else {
            forEachParallelIndex(
                selectedCount, selectedCount, independentOutputs, minimumElementsPerThread,
                [&](size_t selectedIndex) { (void)computeSelectedOutput(selectedIndex); });
        }
    }

    if (problem.amax) {
        auto conversion = detail::operationStoreOptions(problem.amax->type());
        if constexpr (std::is_same_v<Accumulator, int32_t>)
            conversion.integerOverflow = IntegerOverflow::Saturate;
        problem.amax->storeFrom(amaxIndex, maximum, conversion);
    }
}
}  // namespace detail
}  // namespace roc::hostnumerics
