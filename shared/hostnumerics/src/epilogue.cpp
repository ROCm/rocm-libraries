// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <roc/hostnumerics/epilogue.hpp>

#include "detail/index_selection.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/operation_conversion.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reference_validation.hpp"
#include "detail/runtime_activation.hpp"
#include "detail/runtime_tensor_io.hpp"
#include "detail/threading.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics {
namespace detail {
namespace {
template <typename T>
T runtimeScalar(const Tensor& value, const char* name) {
    constexpr auto options = operationLoadOptions();
    const auto category = scalarTypeInfo(value.type()).category;
    if constexpr (!isComplexScalar<T>) {
        if (category == ScalarCategory::Complex) {
            const auto number = value.item<std::complex<double>>(options);
            if (number.imag() != 0)
                throw std::runtime_error(std::string("Real reference accumulator has complex ") +
                                         name + ".");
            return checkedRuntimeScalar<T>(number.real(), name);
        }
    }
    if constexpr (std::is_integral_v<T>) {
        if (category == ScalarCategory::FloatingPoint)
            return checkedRuntimeScalar<T>(value.item<double>(options), name);
        // Test integer ranges before narrowing or any floating-point conversion.
        const auto checked = [name](auto number) {
            if (!std::in_range<T>(number))
                throw std::runtime_error(std::string("Integer reference accumulator has invalid ") +
                                         name + ".");
            return static_cast<T>(number);
        };
        if (category == ScalarCategory::UnsignedInteger)
            return checked(value.item<uint64_t>(options));
        return checked(value.item<int64_t>(options));
    }
    return value.item<T>(options);
}

void validateEpilogueValueType(ScalarType type, const char* name) {
    if (!isConcreteScalarType(type))
        throw std::runtime_error(std::string("Reference epilogue ") + name + " type is invalid.");
    if (type == ScalarType::E4M3 || type == ScalarType::E5M3 || type == ScalarType::E8M0 ||
        type == ScalarType::E8M0Zero)
        throw std::runtime_error(std::string("Reference epilogue ") + name +
                                 " has an unsupported scalar type.");
}

void validateEpilogue(const Tensor& input, const EpilogueOutputs& outputs,
                      const EpilogueOptions& options) {
    requireRank(input.shape(), 2, "Reference epilogue", "input");
    validateEpilogueValueType(input.type(), "input");
    auto validateMatrix = [&](const Tensor& matrix, const char* name) {
        requireRank(matrix.shape(), 2, "Reference epilogue", name);
        if (matrix.shape() != input.shape())
            throw std::runtime_error(std::string("Reference epilogue ") + name +
                                     " shape mismatch.");
        validateEpilogueValueType(matrix.type(), name);
    };
    validateMatrix(outputs.output, "output");
    if (outputs.rawOutput) validateMatrix(*outputs.rawOutput, "raw output");
    if (outputs.auxiliaryOutput) validateMatrix(*outputs.auxiliaryOutput, "auxiliary output");
    if (options.addend) validateMatrix(*options.addend, "addend");
    if (options.auxiliaryInput) validateMatrix(*options.auxiliaryInput, "auxiliary input");
    if (options.gateResidual) validateMatrix(*options.gateResidual, "gate residual");
    if (outputs.amax) {
        validateEpilogueValueType(outputs.amax->type(), "AMax output");
        if (outputs.amax->elementCount() != 1)
            throw std::runtime_error("Reference epilogue AMax output must contain one element.");
    } else if (options.accumulateAmax) {
        throw std::runtime_error("Reference epilogue cannot accumulate an absent AMax output.");
    }

    switch (options.activationApplication) {
        case ActivationApplication::Forward:
            break;
        case ActivationApplication::Gradient:
        case ActivationApplication::MultiplyByActivatedAuxiliary:
            if (!options.auxiliaryInput)
                throw std::runtime_error("Activation on an auxiliary input requires that tensor.");
            break;
        default:
            throw std::runtime_error("Reference epilogue activation application is invalid.");
    }

    if (!isConcreteScalarType(options.computeType))
        throw std::runtime_error("Invalid reference epilogue compute type.");
    const bool complexCompute = isComplexScalarType(options.computeType);
    if (complexCompute != isComplexScalarType(input.type()) ||
        complexCompute != isComplexScalarType(outputs.output.type()))
        throw std::runtime_error("Reference epilogue input/output complexity mismatch.");
    if (complexCompute && (!std::holds_alternative<IdentityActivation>(options.activation) ||
                           options.activationApplication != ActivationApplication::Forward))
        throw std::runtime_error("Complex reference epilogue does not support activation.");
    if (complexCompute && outputs.amax)
        throw std::runtime_error("Complex reference epilogue does not support AMax.");

    auto validateBroadcast = [&](const Tensor& tensor, const char* name) {
        if (!canBroadcastTo(tensor.shape().dimensions(), input.shape().dimensions()))
            throw std::runtime_error(std::string("Reference epilogue ") + name +
                                     " is not broadcast-compatible with the input.");
        validateEpilogueValueType(tensor.type(), name);
    };
    if (options.bias) validateBroadcast(*options.bias, "bias");
    for (const Tensor& factor : options.inputScaleFactors) {
        validateBroadcast(factor, "input scale factor");
        if (complexCompute != isComplexScalarType(factor.type()))
            throw std::runtime_error("Reference epilogue input scale factor complexity mismatch.");
    }
}

void validateEpilogueStorage(const Tensor& source, const EpilogueOutputs& results,
                             const EpilogueOptions& options) {
    const std::array<const Tensor*, 4> outputs{
        &results.output,
        results.rawOutput ? &*results.rawOutput : nullptr,
        results.auxiliaryOutput ? &*results.auxiliaryOutput : nullptr,
        results.amax ? &*results.amax : nullptr,
    };
    const std::array<const Tensor*, 5> inputs{
        &source,
        options.addend ? &*options.addend : nullptr,
        options.auxiliaryInput ? &*options.auxiliaryInput : nullptr,
        options.gateResidual ? &*options.gateResidual : nullptr,
        options.bias ? &*options.bias : nullptr,
    };
    for (const Tensor* output : outputs) {
        if (!output) continue;
        requireProvablyDistinctDestinationElementOffsets(*output, "Reference epilogue", "output");
        for (const Tensor* input : inputs) {
            if (!input) continue;
            const bool allowIdenticalInputOutput =
                output == &results.output &&
                (input == &source || (options.addend && input == &*options.addend));
            if (allowIdenticalInputOutput)
                rejectOverlappingTensorStorageUnlessIdenticallyMapped(
                    *output, *input,
                    "Reference epilogue output overlaps an input with an unsafe storage mapping.");
            else
                rejectOverlappingTensorStorage(
                    *output, *input,
                    "Reference epilogue output overlaps an input with an unsafe storage mapping.");
        }
        for (const Tensor& factor : options.inputScaleFactors)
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
void referenceEpilogueTyped(const Tensor& source, const EpilogueOutputs& results,
                            const EpilogueOptions& options, const IndexSelection& selection) {
    const RuntimeMatrixReader<Accumulator> input(source);
    const auto output = epilogueWriter<Accumulator>(results.output, options.outputConversion);
    std::optional<RuntimeMatrixWriter<Accumulator>> rawOutput;
    std::optional<RuntimeMatrixWriter<Accumulator>> auxiliaryOutput;
    std::optional<RuntimeMatrixReader<Accumulator>> auxiliaryInput;
    std::optional<RuntimeMatrixReader<Accumulator>> gateResidual;
    std::optional<RuntimeMatrixReader<Accumulator>> bias;
    std::optional<RuntimeMatrixReader<Accumulator>> addend;
    std::vector<RuntimeMatrixReader<Accumulator>> inputScaleFactors;
    if (results.rawOutput) rawOutput.emplace(*results.rawOutput);
    if (results.auxiliaryOutput)
        auxiliaryOutput = epilogueWriter<Accumulator>(*results.auxiliaryOutput,
                                                      options.auxiliaryOutputConversion);
    if (options.auxiliaryInput) auxiliaryInput.emplace(*options.auxiliaryInput);
    if (options.gateResidual) gateResidual.emplace(*options.gateResidual);
    if (options.bias) bias.emplace(options.bias->broadcastTo(source.shape()));
    if (options.addend) addend.emplace(*options.addend);
    inputScaleFactors.reserve(options.inputScaleFactors.size());
    for (const Tensor& factor : options.inputScaleFactors)
        inputScaleFactors.emplace_back(factor.broadcastTo(source.shape()));

    const Accumulator inputScale =
        options.inputScale ? runtimeScalar<Accumulator>(*options.inputScale, "input scale")
                           : Accumulator(1);
    const Accumulator addendScale =
        options.addendScale ? runtimeScalar<Accumulator>(*options.addendScale, "addend scale")
                            : Accumulator(1);
    const Accumulator outputScale = runtimeScalar<Accumulator>(options.outputScale, "output scale");
    const Accumulator auxiliaryScale =
        runtimeScalar<Accumulator>(options.auxiliaryScale, "auxiliary scale");
    std::function<Accumulator(Accumulator)> activation;
    if constexpr (!isComplexScalar<Accumulator>)
        activation = bindActivation<Accumulator>(
            options.activation, options.activationApplication == ActivationApplication::Gradient);
    const RuntimeQuantizer<Accumulator> quantize(
        QuantizeResult ? std::optional<ScalarType>(options.computeType) : std::nullopt);
    // |INT32_MIN| is exactly representable in the wider reduction.
    using Magnitude =
        std::conditional_t<std::is_same_v<Accumulator, int32_t>, int64_t, Accumulator>;
    Magnitude maximum{};
    const std::vector<size_t> amaxIndex(results.amax ? results.amax->shape().rank() : 0, 0);
    if (results.amax && options.accumulateAmax)
        maximum = results.amax->loadAs<Magnitude>(amaxIndex, detail::operationLoadOptions());

    const size_t rows = results.output.shape()[0];
    const size_t columns = results.output.shape()[1];
    auto computeOutput = [&](size_t row, size_t column) {
        Accumulator value = quantize(input(row, column));
        if (!inputScaleFactors.empty()) {
            Accumulator factor = Accumulator(1);
            for (const auto& scale : inputScaleFactors)
                factor = quantize(wrappingMultiply(factor, scale(row, column)));
            value = quantize(wrappingMultiply(value, factor));
        }
        if (options.inputScale) value = quantize(wrappingMultiply(value, inputScale));
        if (addend) {
            const Accumulator addendValue =
                quantize(wrappingMultiply((*addend)(row, column), addendScale));
            value = quantize(wrappingAdd(value, addendValue));
        }
        if (bias) value = quantize(wrappingAdd(value, (*bias)(row, column)));

        if (auxiliaryOutput)
            auxiliaryOutput->store(row, column, quantize(wrappingMultiply(value, auxiliaryScale)));

        if constexpr (!isComplexScalar<Accumulator>) {
            if (options.activationApplication == ActivationApplication::Forward) {
                value = quantize(activation(value));
            } else {
                const Accumulator factor = activation((*auxiliaryInput)(row, column));
                value = quantize(wrappingMultiply(value, factor));
            }
        }

        Magnitude magnitude{};
        if constexpr (!isComplexScalar<Accumulator>)
            if (results.amax) magnitude = std::abs(static_cast<Magnitude>(value));

        value = quantize(wrappingMultiply(value, outputScale));
        if (rawOutput) rawOutput->store(row, column, value);
        if (gateResidual) {
            const Accumulator gate = (*gateResidual)(row, column);
            value = quantize(wrappingAdd(quantize(wrappingMultiply(gate, value)), gate));
        }
        output.store(row, column, value);
        return magnitude;
    };

    const bool firstDimensionFastest = strideMagnitude(results.output.layout().stride(0)) <=
                                       strideMagnitude(results.output.layout().stride(1));
    const auto computeLinearOutput = [&](size_t logicalIndex) {
        return firstDimensionFastest
                   ? computeOutput(logicalIndex % rows, logicalIndex / rows)
                   : computeOutput(logicalIndex / columns, logicalIndex % columns);
    };

    const size_t count = selection.size();
    // Validation already proved that each output has distinct element offsets.
    // Packed elements can still share a byte.
    const bool independentOutputs =
        !scalarTypeInfo(results.output.type()).isPacked() &&
        (!results.rawOutput || !scalarTypeInfo(results.rawOutput->type()).isPacked()) &&
        (!results.auxiliaryOutput || !scalarTypeInfo(results.auxiliaryOutput->type()).isPacked());
    auto evaluate = [&](const auto& compute) {
        constexpr size_t minimumElementsPerThread = 16'384;
        if constexpr (!isComplexScalar<Accumulator>) {
            if (results.amax) {
                maximum = transformReduceParallelIndices(
                    count, count, independentOutputs, minimumElementsPerThread, maximum, compute,
                    [](Magnitude left, Magnitude right) { return std::max(left, right); });
                return;
            }
        }
        forEachParallelIndex(count, count, independentOutputs, minimumElementsPerThread, compute);
    };
    if (count == results.output.elementCount()) {
        evaluate(computeLinearOutput);
    } else {
        const IndexIteration iteration(results.output.shape(), selection.order().entries());
        evaluate([&](size_t selectedIndex) {
            std::array<size_t, 2> coordinates{};
            iteration.coordinates(selection[selectedIndex], coordinates);
            return computeOutput(coordinates[0], coordinates[1]);
        });
    }

    if (results.amax) {
        auto conversion = detail::operationStoreOptions(results.amax->type());
        if constexpr (std::is_same_v<Accumulator, int32_t>)
            conversion.integerOverflow = IntegerOverflow::Saturate;
        results.amax->storeFrom(amaxIndex, maximum, conversion);
    }
}

void epilogueInto(const Tensor& input, const EpilogueOutputs& outputs,
                  const EpilogueOptions& options, const IndexSelection& selection) {
    validateEpilogue(input, outputs, options);
    validateEpilogueStorage(input, outputs, options);
    switch (options.computeType) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
            return referenceEpilogueTyped<float, true>(input, outputs, options, selection);
        case ScalarType::Float32:
            return referenceEpilogueTyped<float, false>(input, outputs, options, selection);
        case ScalarType::Float64:
            return referenceEpilogueTyped<double, false>(input, outputs, options, selection);
        case ScalarType::Int32:
            return referenceEpilogueTyped<int32_t, false>(input, outputs, options, selection);
        case ScalarType::ComplexFloat32:
            return referenceEpilogueTyped<std::complex<float>, false>(input, outputs, options,
                                                                      selection);
        case ScalarType::ComplexFloat64:
            return referenceEpilogueTyped<std::complex<double>, false>(input, outputs, options,
                                                                       selection);
        default:
            throw std::runtime_error("Unsupported reference epilogue compute type.");
    }
}

EpilogueOutputs epilogueOwned(const Tensor& input, const EpilogueOutputTypes& outputTypes,
                              const EpilogueOptions& options, const IndexSelection& selection) {
    EpilogueOutputs outputs{.output = Tensor(outputTypes.output, input.shape())};
    if (outputTypes.rawOutput) outputs.rawOutput.emplace(*outputTypes.rawOutput, input.shape());
    if (outputTypes.auxiliaryOutput)
        outputs.auxiliaryOutput.emplace(*outputTypes.auxiliaryOutput, input.shape());
    if (outputTypes.amax) outputs.amax.emplace(*outputTypes.amax, Shape{1});
    epilogueInto(input, outputs, options, selection);
    return outputs;
}

}  // namespace
}  // namespace detail

EpilogueOptions::EpilogueOptions(ScalarType compute)
    : computeType(compute),
      outputScale(Tensor::scalar(compute, 1, detail::operationStoreOptions(compute))),
      auxiliaryScale(Tensor::scalar(compute, 1, detail::operationStoreOptions(compute))) {}

void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options) {
    detail::epilogueInto(input, outputs, options, detail::IndexSelection::all(input.shape()));
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options) {
    return detail::epilogueOwned(input, types, options, detail::IndexSelection::all(input.shape()));
}
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const IndexRange& range,
                           const Permutation& order) {
    detail::epilogueInto(input, outputs, options, {input.shape(), range, order});
}
void referenceEpilogueInto(const Tensor& input, EpilogueOutputs outputs,
                           const EpilogueOptions& options, const std::set<size_t>& indices,
                           const Permutation& order) {
    detail::epilogueInto(input, outputs, options, {input.shape(), indices, order});
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options, const IndexRange& range,
                                  const Permutation& order) {
    return detail::epilogueOwned(input, types, options, {input.shape(), range, order});
}
EpilogueOutputs referenceEpilogue(const Tensor& input, const EpilogueOutputTypes& types,
                                  const EpilogueOptions& options, const std::set<size_t>& indices,
                                  const Permutation& order) {
    return detail::epilogueOwned(input, types, options, {input.shape(), indices, order});
}

}  // namespace roc::hostnumerics
