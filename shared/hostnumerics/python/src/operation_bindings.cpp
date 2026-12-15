// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/index_order.hpp>
#include <roc/hostnumerics/index_range.hpp>
#include <roc/hostnumerics/validation.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
Tensor scalarFromPython(nb::handle value) {
    if (nb::isinstance<Tensor>(value)) {
        Tensor tensor = nb::cast<Tensor>(value);
        (void)tensor.item<std::complex<double>>(detail::operationLoadOptions());
        return tensor.deepCopy();
    }
    nb::object array = nb::module_::import_("numpy").attr("asarray")(value);
    Tensor tensor = nb::cast<Tensor>(nb::module_::import_("hostnumerics")
                                         .attr("copy_from_numpy")(array, "layout"_a = "compact"));
    (void)tensor.item<std::complex<double>>(detail::operationLoadOptions());
    return tensor;
}

Tensor tensorOperand(nb::handle value, ScalarType scalarType) {
    if (nb::isinstance<Tensor>(value)) return nb::cast<Tensor>(value);
    // A Python number operand converts with the operation policy, as in C++.
    return scalarFromPython(value).copyConvertedTo(scalarType,
                                                   detail::operationStoreOptions(scalarType));
}

Tensor addOwned(const Tensor& left, nb::object right, std::optional<ScalarType> outputType,
                std::optional<ScalarType> computeType) {
    if (!outputType && !computeType) return add(left, tensorOperand(right, left.type()));
    const ScalarType resolvedCompute = computeType.value_or(outputType.value_or(left.type()));
    const ScalarType resolvedOutput = outputType.value_or(resolvedCompute);
    return add(left, tensorOperand(right, resolvedCompute), resolvedOutput, resolvedCompute,
               std::nullopt);
}

void addIntoBound(const Tensor& left, nb::object right, Tensor output, ScalarType computeType) {
    const auto indices = IndexRange::all(output.elementCount());
    addInto(left, tensorOperand(right, computeType), std::move(output), computeType, indices,
            LastDimensionFastest{});
}

Tensor subtractOwned(const Tensor& left, nb::object right, std::optional<ScalarType> outputType,
                     std::optional<ScalarType> computeType) {
    if (!outputType && !computeType) return subtract(left, tensorOperand(right, left.type()));
    const ScalarType resolvedCompute = computeType.value_or(outputType.value_or(left.type()));
    const ScalarType resolvedOutput = outputType.value_or(resolvedCompute);
    return subtract(left, tensorOperand(right, resolvedCompute), resolvedOutput, resolvedCompute,
                    std::nullopt);
}

void subtractIntoBound(const Tensor& left, nb::object right, Tensor output,
                       ScalarType computeType) {
    const auto indices = IndexRange::all(output.elementCount());
    subtractInto(left, tensorOperand(right, computeType), std::move(output), computeType, indices,
                 LastDimensionFastest{});
}

Tensor multiplyOwned(const Tensor& left, nb::object right, std::optional<ScalarType> outputType,
                     std::optional<ScalarType> computeType) {
    if (!outputType && !computeType) return multiply(left, tensorOperand(right, left.type()));
    const ScalarType resolvedCompute = computeType.value_or(outputType.value_or(left.type()));
    const ScalarType resolvedOutput = outputType.value_or(resolvedCompute);
    return multiply(left, tensorOperand(right, resolvedCompute), resolvedOutput, resolvedCompute,
                    std::nullopt);
}

void multiplyIntoBound(const Tensor& left, nb::object right, Tensor output,
                       ScalarType computeType) {
    const auto indices = IndexRange::all(output.elementCount());
    multiplyInto(left, tensorOperand(right, computeType), std::move(output), computeType, indices,
                 LastDimensionFastest{});
}

ActivationFunction activationFunction(Activation activation, double parameter0, double parameter1) {
    switch (activation) {
        case Activation::None:
            return IdentityActivation{};
        case Activation::Absolute:
            return AbsoluteActivation{};
        case Activation::ClippedRelu:
            return ClippedReluActivation{parameter0, parameter1};
        case Activation::Relu:
            return ReluActivation{};
        case Activation::Gelu:
            return GeluActivation{};
        case Activation::GeluDerivative:
            return GeluDerivativeActivation{};
        case Activation::GeluScaling:
            return GeluScalingActivation{parameter0};
        case Activation::LeakyRelu:
            return LeakyReluActivation{parameter0};
        case Activation::ReluDerivative:
            return ReluDerivativeActivation{};
        case Activation::Sigmoid:
            return SigmoidActivation{};
        case Activation::Tanh:
            return TanhActivation{parameter0, parameter1};
        case Activation::Silu:
            return SiluActivation{};
        case Activation::Swish:
            return SwishActivation{parameter0};
        case Activation::Clamp:
            return ClampActivation{parameter0, parameter1};
    }
    throw std::runtime_error("Unsupported Python activation.");
}

using EpilogueIndices = nb::typed<nb::iterable, size_t>;

template <typename Operation>
auto withEpilogueSelection(const Tensor& input, const EpilogueIndices& indices,
                           const IndexOrder& order, Operation operation) {
    const auto axes = order.forRank(input.shape().rank());
    if (nb::isinstance<IndexRange>(indices))
        return operation(nb::cast<const IndexRange&>(indices), axes);

    // A variant caster can retry a conversion after consuming part of an iterator.
    std::set<size_t> selected;
    if (!nb::try_cast(indices, selected))
        throw nb::type_error("Explicit indices must be nonnegative integers.");
    return operation(selected, axes);
}

EpilogueOptions epilogueOptions(ScalarType computeType, const std::optional<Tensor>& bias,
                                Activation activation, ActivationApplication activationApplication,
                                const std::optional<Tensor>& auxiliaryInput,
                                const std::optional<Tensor>& gateResidual, nb::handle outputScale,
                                nb::handle auxiliaryScale, nb::handle activationParameter0,
                                nb::handle activationParameter1, OutputConversion outputConversion,
                                OutputConversion auxiliaryOutputConversion,
                                std::vector<Tensor> inputScaleFactors, nb::handle inputScale,
                                const std::optional<Tensor>& addend, nb::handle addendScale) {
    EpilogueOptions options(computeType);
    options.inputScaleFactors = std::move(inputScaleFactors);
    if (!inputScale.is_none()) options.inputScale = scalarFromPython(inputScale);
    options.addend = addend;
    if (!addendScale.is_none()) options.addendScale = scalarFromPython(addendScale);
    options.auxiliaryInput = auxiliaryInput;
    options.gateResidual = gateResidual;
    options.bias = bias;
    options.outputScale = scalarFromPython(outputScale);
    options.auxiliaryScale = scalarFromPython(auxiliaryScale);
    options.outputConversion = outputConversion;
    options.auxiliaryOutputConversion = auxiliaryOutputConversion;
    options.activation = activationFunction(activation, nb::cast<double>(activationParameter0),
                                            nb::cast<double>(activationParameter1));
    options.activationApplication = activationApplication;
    return options;
}

EpilogueOutputs referenceEpilogueOwned(
    const Tensor& input, ScalarType outputType, ScalarType computeType,
    const std::optional<Tensor>& bias, Activation activation,
    ActivationApplication activationApplication, const std::optional<Tensor>& auxiliaryInput,
    std::optional<ScalarType> auxiliaryOutputType, const std::optional<Tensor>& gateResidual,
    nb::handle outputScale, nb::handle auxiliaryScale, nb::handle activationParameter0,
    nb::handle activationParameter1, OutputConversion outputConversion, bool includeRawOutput,
    bool includeAmax, const EpilogueIndices& indices, const IndexOrder& order,
    OutputConversion auxiliaryOutputConversion, std::vector<Tensor> inputScaleFactors,
    nb::handle inputScale, const std::optional<Tensor>& addend, nb::handle addendScale) {
    const auto options = epilogueOptions(
        computeType, bias, activation, activationApplication, auxiliaryInput, gateResidual,
        outputScale, auxiliaryScale, activationParameter0, activationParameter1, outputConversion,
        auxiliaryOutputConversion, std::move(inputScaleFactors), inputScale, addend, addendScale);
    const EpilogueOutputTypes types{
        .output = outputType,
        .rawOutput = includeRawOutput ? std::optional(computeType) : std::nullopt,
        .auxiliaryOutput = auxiliaryOutputType,
        .amax = includeAmax ? std::optional(computeType) : std::nullopt};
    return withEpilogueSelection(
        input, indices, order, [&](const auto& selected, const auto& axes) {
            return referenceEpilogue(input, types, options, selected, axes);
        });
}

void referenceEpilogueIntoBound(
    const Tensor& input, Tensor output, ScalarType computeType, const std::optional<Tensor>& bias,
    Activation activation, ActivationApplication activationApplication,
    const std::optional<Tensor>& auxiliaryInput, std::optional<Tensor> rawOutput,
    std::optional<Tensor> auxiliaryOutput, const std::optional<Tensor>& gateResidual,
    nb::handle outputScale, nb::handle auxiliaryScale, nb::handle activationParameter0,
    nb::handle activationParameter1, OutputConversion outputConversion, std::optional<Tensor> amax,
    bool accumulateAmax, const EpilogueIndices& indices, const IndexOrder& order,
    OutputConversion auxiliaryOutputConversion, std::vector<Tensor> inputScaleFactors,
    nb::handle inputScale, const std::optional<Tensor>& addend, nb::handle addendScale) {
    auto options = epilogueOptions(
        computeType, bias, activation, activationApplication, auxiliaryInput, gateResidual,
        outputScale, auxiliaryScale, activationParameter0, activationParameter1, outputConversion,
        auxiliaryOutputConversion, std::move(inputScaleFactors), inputScale, addend, addendScale);
    options.accumulateAmax = accumulateAmax;
    EpilogueOutputs outputs{.output = std::move(output),
                            .rawOutput = std::move(rawOutput),
                            .auxiliaryOutput = std::move(auxiliaryOutput),
                            .amax = std::move(amax)};
    withEpilogueSelection(input, indices, order, [&](const auto& selected, const auto& axes) {
        referenceEpilogueInto(input, std::move(outputs), options, selected, axes);
    });
}

constexpr char epilogueDoc[] = R"doc(
Select flat indices with an IndexRange or an iterable treated as a set.
Use LastDimensionFastest or a full-rank Permutation for index_order. Unselected
matrix elements are zero in returned tensors and unchanged in supplied tensors.

Before bias and activation, multiply the broadcast input_scale_factors together
in order, multiply the input by their product, then apply input_scale. Add the
matching entry of addend times addend_scale, if addend is present. Scalar scales
accept numbers or rank-zero tensors. Omit addend to avoid reading it: a zero
addend_scale still multiplies each selected value, including NaNs.
)doc";

Tensor referenceSumOwned(const Tensor& input, ScalarType outputType, ScalarType accumulatorType,
                         std::vector<size_t> axes) {
    return referenceSum(input, std::move(axes), outputType, accumulatorType);
}

Tensor referenceMaximumAbsoluteOwned(const Tensor& input, ScalarType outputType,
                                     ScalarType accumulatorType) {
    return referenceMaximumAbsolute(input, outputType, accumulatorType);
}

StructuredSparseTensor applyStructuredSparsityOwned(Tensor input, StructuredSparsityPattern pattern,
                                                    bool emitTwoOfFourMetadata) {
    return applyStructuredSparsity(
        std::move(input), std::move(pattern),
        {.retainedIndices = true, .twoOfFourMetadata = emitTwoOfFourMetadata});
}

}  // namespace

void registerOperationBindings(nb::module_& module) {
    nb::class_<EpilogueOutputs>(module, "EpilogueOutputs")
        .def_prop_ro(
            "output",
            [](const EpilogueOutputs& outputs) -> const Tensor& { return outputs.output; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "raw_output",
            [](const EpilogueOutputs& outputs) -> const std::optional<Tensor>& {
                return outputs.rawOutput;
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "auxiliary_output",
            [](const EpilogueOutputs& outputs) -> const std::optional<Tensor>& {
                return outputs.auxiliaryOutput;
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "amax",
            [](const EpilogueOutputs& outputs) -> const std::optional<Tensor>& {
                return outputs.amax;
            },
            nb::rv_policy::reference_internal);

    nb::class_<FixedStructuredSparsitySelection>(module, "FixedStructuredSparsitySelection")
        .def(nb::init<std::vector<size_t>>(), "positions"_a)
        .def_rw("positions", &FixedStructuredSparsitySelection::positions);
    nb::class_<RandomStructuredSparsitySelection>(module, "RandomStructuredSparsitySelection")
        .def(nb::init<uint64_t>(), "seed"_a)
        .def_rw("seed", &RandomStructuredSparsitySelection::seed);
    nb::class_<StructuredSparsityPattern>(module, "StructuredSparsityPattern")
        .def(nb::init<size_t, size_t, size_t, StructuredSparsitySelection, IndexOrder>(), "axis"_a,
             "group_size"_a, "retained_elements"_a, "selection"_a, "index_order"_a)
        .def_rw("axis", &StructuredSparsityPattern::axis)
        .def_rw("group_size", &StructuredSparsityPattern::groupSize)
        .def_rw("retained_elements", &StructuredSparsityPattern::retainedElements)
        .def_rw("selection", &StructuredSparsityPattern::selection)
        .def_rw("index_order", &StructuredSparsityPattern::indexOrder);
    nb::class_<StructuredSparsitySliceRange>(module, "StructuredSparsitySliceRange")
        .def(nb::init<>())
        .def_rw("first_slice", &StructuredSparsitySliceRange::firstSlice)
        .def_rw("slice_count", &StructuredSparsitySliceRange::sliceCount);
    nb::class_<StructuredSparseTensor>(module, "StructuredSparseTensor")
        .def_prop_ro(
            "pruned",
            [](const StructuredSparseTensor& outputs) -> const Tensor& { return outputs.pruned; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "compressed",
            [](const StructuredSparseTensor& outputs) -> const Tensor& {
                return outputs.compressed;
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "retained_indices",
            [](const StructuredSparseTensor& outputs) -> const std::optional<Tensor>& {
                return outputs.retainedIndices;
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "two_of_four_metadata",
            [](const StructuredSparseTensor& outputs) -> const std::optional<Tensor>& {
                return outputs.twoOfFourMetadata;
            },
            nb::rv_policy::reference_internal);

    module.def("add", &addOwned, "left"_a, "right"_a, "output_type"_a, "compute_type"_a);
    module.def("add_into", &addIntoBound, "left"_a, "right"_a, "output"_a, "compute_type"_a);
    module.def("subtract", &subtractOwned, "left"_a, "right"_a, "output_type"_a, "compute_type"_a);
    module.def("subtract_into", &subtractIntoBound, "left"_a, "right"_a, "output"_a,
               "compute_type"_a);
    module.def("multiply", &multiplyOwned, "left"_a, "right"_a, "output_type"_a, "compute_type"_a);
    module.def("multiply_into", &multiplyIntoBound, "left"_a, "right"_a, "output"_a,
               "compute_type"_a);
    module.def("absolute", [](const Tensor& input) { return absolute(input); }, "input"_a);
    module.def("relu", [](const Tensor& input) { return relu(input); }, "input"_a);
    module.def("gelu", [](const Tensor& input) { return gelu(input); }, "input"_a);
    module.def("sigmoid", [](const Tensor& input) { return sigmoid(input); }, "input"_a);
    module.def(
        "tanh",
        [](const Tensor& input, double inputScale, double outputScale) {
            return tanh(input, inputScale, outputScale);
        },
        "input"_a, "input_scale"_a, "output_scale"_a);
    module.def("silu", [](const Tensor& input) { return silu(input); }, "input"_a);
    module.def(
        "swish", [](const Tensor& input, double beta) { return swish(input, beta); }, "input"_a,
        "beta"_a);
    module.def(
        "clip",
        [](const Tensor& input, double minimum, double maximum) {
            return clip(input, minimum, maximum);
        },
        "input"_a, "minimum"_a, "maximum"_a);

    module.def("reference_reduce", &referenceReduce, "input"_a, "axes"_a, "operation"_a,
               "output_type"_a, "accumulator_type"_a);
    module.def("reference_reduce_into", &referenceReduceInto, "input"_a, "output"_a, "axes"_a,
               "operation"_a, "accumulator_type"_a);
    module.def("reference_sum", &referenceSumOwned, "input"_a, "output_type"_a,
               "accumulator_type"_a, "axes"_a);
    module.def("reference_sum_into", &referenceSumInto, "input"_a, "output"_a, "axes"_a,
               "accumulator_type"_a);
    module.def("reference_maximum_absolute", &referenceMaximumAbsoluteOwned, "input"_a,
               "output_type"_a, "accumulator_type"_a);
    module.def("reference_maximum_absolute_into", &referenceMaximumAbsoluteInto, "input"_a,
               "output"_a, "accumulator_type"_a);

    module.def("reference_epilogue", &referenceEpilogueOwned, "input"_a, "output_type"_a,
               "compute_type"_a, "bias"_a = std::optional<Tensor>{}, "activation"_a,
               "activation_application"_a, "auxiliary_input"_a = std::optional<Tensor>{},
               "auxiliary_output_type"_a = std::optional<ScalarType>{},
               "gate_residual"_a = std::optional<Tensor>{}, "output_scale"_a, "auxiliary_scale"_a,
               "activation_parameter0"_a, "activation_parameter1"_a, "output_conversion"_a,
               "include_raw_output"_a, "include_amax"_a, "indices"_a, "index_order"_a,
               "auxiliary_output_conversion"_a = OutputConversion::Default, nb::kw_only(),
               "input_scale_factors"_a = nb::tuple(), "input_scale"_a = nb::none(),
               "addend"_a = nb::none(), "addend_scale"_a = nb::none(), epilogueDoc);
    module.def("reference_epilogue_into", &referenceEpilogueIntoBound, "input"_a, "output"_a,
               "compute_type"_a, "bias"_a = std::optional<Tensor>{}, "activation"_a,
               "activation_application"_a, "auxiliary_input"_a = std::optional<Tensor>{},
               "raw_output"_a = std::optional<Tensor>{},
               "auxiliary_output"_a = std::optional<Tensor>{},
               "gate_residual"_a = std::optional<Tensor>{}, "output_scale"_a, "auxiliary_scale"_a,
               "activation_parameter0"_a, "activation_parameter1"_a, "output_conversion"_a,
               "amax"_a = std::optional<Tensor>{}, "accumulate_amax"_a, "indices"_a,
               "index_order"_a, "auxiliary_output_conversion"_a = OutputConversion::Default,
               nb::kw_only(), "input_scale_factors"_a = nb::tuple(), "input_scale"_a = nb::none(),
               "addend"_a = nb::none(), "addend_scale"_a = nb::none(), epilogueDoc);

    module.def("apply_structured_sparsity", &applyStructuredSparsityOwned, "input"_a, "pattern"_a,
               "emit_two_of_four_metadata"_a);
    module.def("encode_two_of_four_metadata", &encodeTwoOfFourMetadata, "retained_indices"_a,
               "axis"_a,
               R"doc(Pack consecutive increasing pairs of UInt8 positions in [0, 3].

Each pair (i, j) contributes i + 4*j, low nibble first. The UInt8 result
replaces the even axis extent n with ceil(n / 4). For example, the six
positions [0, 2, 1, 3, 0, 1] produce the two bytes [0xd8, 0x04].)doc");
}
}  // namespace roc::hostnumerics::python_bindings
