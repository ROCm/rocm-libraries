// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <roc/hostnumerics/epilogue.hpp>
#include <roc/hostnumerics/reduction.hpp>
#include <roc/hostnumerics/structured_sparsity.hpp>
#include <roc/hostnumerics/tensor_operations.hpp>
#include <roc/hostnumerics/two_of_four_metadata.hpp>

#include "bindings.hpp"
#include "selected_indices.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
EpilogueOptions epilogueOptions(ScalarType computeType, const std::optional<Tensor>& bias,
                                const EpilogueActivation& activation,
                                const std::optional<AffineTransform>& outputTransform,
                                nb::handle outputScale, nb::handle auxiliaryScale,
                                std::optional<ScalarConversionOptions> outputConversion,
                                std::optional<ScalarConversionOptions> auxiliaryOutputConversion,
                                std::vector<Tensor> inputScaleFactors, nb::handle inputScale,
                                const std::optional<Tensor>& addend, nb::handle addendScale) {
    EpilogueOptions options(computeType);
    options.inputScaleFactors = std::move(inputScaleFactors);
    if (!inputScale.is_none()) options.inputScale = scalarFromPython(inputScale);
    options.addend = addend;
    if (!addendScale.is_none()) options.addendScale = scalarFromPython(addendScale);
    options.outputTransform = outputTransform;
    options.bias = bias;
    if (!outputScale.is_none()) options.outputScale = scalarFromPython(outputScale);
    if (!auxiliaryScale.is_none()) options.auxiliaryScale = scalarFromPython(auxiliaryScale);
    options.outputConversion = outputConversion;
    options.auxiliaryOutputConversion = auxiliaryOutputConversion;
    options.activation = activation;
    return options;
}

EpilogueOutputs referenceEpilogueOwned(
    const Tensor& input, ScalarType outputType, ScalarType computeType,
    const std::optional<Tensor>& bias, const EpilogueActivation& activation,
    std::optional<ScalarType> auxiliaryOutputType,
    const std::optional<AffineTransform>& outputTransform, nb::handle outputScale,
    nb::handle auxiliaryScale, std::optional<ScalarConversionOptions> outputConversion,
    bool includeRawOutput, bool includeAmax, const std::optional<SelectedIndices>& indices,
    const std::optional<Permutation>& order,
    std::optional<ScalarConversionOptions> auxiliaryOutputConversion,
    std::vector<Tensor> inputScaleFactors, nb::handle inputScale,
    const std::optional<Tensor>& addend, nb::handle addendScale) {
    const auto options =
        epilogueOptions(computeType, bias, activation, outputTransform, outputScale, auxiliaryScale,
                        outputConversion, auxiliaryOutputConversion, std::move(inputScaleFactors),
                        inputScale, addend, addendScale);
    const EpilogueOutputTypes types{
        .output = outputType,
        .rawOutput = includeRawOutput ? std::optional(computeType) : std::nullopt,
        .auxiliaryOutput = auxiliaryOutputType,
        .amax = includeAmax ? std::optional(computeType) : std::nullopt};
    return withSelectedIndices(indices, order, [&](const auto&... selection) {
        return referenceEpilogue(input, types, options, selection...);
    });
}

void referenceEpilogueIntoBound(
    const Tensor& input, Tensor output, ScalarType computeType, const std::optional<Tensor>& bias,
    const EpilogueActivation& activation, std::optional<Tensor> rawOutput,
    std::optional<Tensor> auxiliaryOutput, const std::optional<AffineTransform>& outputTransform,
    nb::handle outputScale, nb::handle auxiliaryScale,
    std::optional<ScalarConversionOptions> outputConversion, std::optional<Tensor> amax,
    bool accumulateAmax, const std::optional<SelectedIndices>& indices,
    const std::optional<Permutation>& order,
    std::optional<ScalarConversionOptions> auxiliaryOutputConversion,
    std::vector<Tensor> inputScaleFactors, nb::handle inputScale,
    const std::optional<Tensor>& addend, nb::handle addendScale) {
    auto options = epilogueOptions(computeType, bias, activation, outputTransform, outputScale,
                                   auxiliaryScale, outputConversion, auxiliaryOutputConversion,
                                   std::move(inputScaleFactors), inputScale, addend, addendScale);
    options.accumulateAmax = accumulateAmax;
    EpilogueOutputs outputs{.output = std::move(output),
                            .rawOutput = std::move(rawOutput),
                            .auxiliaryOutput = std::move(auxiliaryOutput),
                            .amax = std::move(amax)};
    withSelectedIndices(indices, order, [&](const auto&... selection) {
        referenceEpilogueInto(input, std::move(outputs), options, selection...);
    });
}

constexpr char epilogueDoc[] = R"doc(
By default, process the whole matrix with identity activation and unit scales.
To select elements, supply both indices (an IndexRange or an iterable treated as
a set) and index_order (a full-rank Permutation). An empty selection writes no
matrix elements. Unselected elements are zero in returned matrices and keep
their previous values in supplied matrices.

Before bias and activation, multiply the broadcast input_scale_factors together
in order, multiply the input by their product, then apply input_scale. Add the
matching entry of addend times addend_scale, if addend is present. Scalar scales
accept numbers or rank-zero tensors. Omit addend to avoid reading it: a zero
addend_scale still multiplies each selected value, including NaNs.
An Activation computes f(value). ActivationFactor(f, x) broadcasts x and
multiplies each selected value by f(x), for example with f = Activation.relu().derivative().
The auxiliary output records the value before activation times auxiliary_scale.
AMax measures the activated value before output_scale. raw_output captures
the scaled value. An optional AffineTransform then applies scale * raw + offset
with independently broadcast coefficients and rounding after both operations.
output_conversion and auxiliary_output_conversion independently accept
ScalarConversionOptions. By default, integer stores truncate and wrap,
except packed integer stores which saturate.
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
                                                    const Permutation& order,
                                                    bool emitTwoOfFourMetadata) {
    return applyStructuredSparsity(
        std::move(input), std::move(pattern), order,
        {.retainedIndices = true, .twoOfFourMetadata = emitTwoOfFourMetadata});
}
}  // namespace

void registerOperationBindings(nb::module_& module) {
    nb::class_<ActivationFunction>(module, "Activation", "A scalar function with its parameters.")
        .def("derivative", &ActivationFunction::derivative,
             "Return the first derivative with the same parameters.")
        .def_static("identity", [] { return ActivationFunction{IdentityActivation{}}; })
        .def_static("absolute", [] { return ActivationFunction{AbsoluteActivation{}}; })
        .def_static("relu", [] { return ActivationFunction{ReluActivation{}}; })
        .def_static(
            "gelu", [](double scale) { return ActivationFunction{GeluActivation{scale}}; },
            "scale"_a = 1.0)
        .def_static("sigmoid", [] { return ActivationFunction{SigmoidActivation{}}; })
        .def_static(
            "clipped_relu",
            [](double lower, double upper) {
                return ActivationFunction{ClippedReluActivation{lower, upper}};
            },
            "lower"_a, "upper"_a)
        .def_static(
            "leaky_relu",
            [](double slope) { return ActivationFunction{LeakyReluActivation{slope}}; },
            "negative_slope"_a)
        .def_static(
            "tanh",
            [](double inputScale, double outputScale) {
                return ActivationFunction{TanhActivation{inputScale, outputScale}};
            },
            "input_scale"_a = 1.0, "output_scale"_a = 1.0)
        .def_static(
            "swish", [](double beta) { return ActivationFunction{SwishActivation{beta}}; },
            "beta"_a = 1.0, "Swish with beta = 1 is SiLU.")
        .def_static(
            "clamp",
            [](double minimum, double maximum) {
                return ActivationFunction{ClampActivation{minimum, maximum}};
            },
            "minimum"_a, "maximum"_a);

    nb::class_<ActivationFactor>(module, "ActivationFactor",
                                 "Multiply each epilogue value by function(input).")
        .def(nb::init<ActivationFunction, Tensor>(), "function"_a, "input"_a);

    nb::class_<AffineTransform>(module, "AffineTransform",
                                "Compute scale * value + offset with broadcast coefficients.")
        .def(nb::init<Tensor, Tensor>(), "scale"_a, "offset"_a);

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
        .def(nb::init<size_t, size_t, size_t, StructuredSparsitySelection>(), "axis"_a,
             "group_size"_a, "retained_elements"_a, "selection"_a)
        .def_rw("axis", &StructuredSparsityPattern::axis)
        .def_rw("group_size", &StructuredSparsityPattern::groupSize)
        .def_rw("retained_elements", &StructuredSparsityPattern::retainedElements)
        .def_rw("selection", &StructuredSparsityPattern::selection);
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

    module.def("activate", nb::overload_cast<const Tensor&, ActivationFunction>(&activate),
               "input"_a, "activation"_a);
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
               "compute_type"_a, nb::kw_only(), "bias"_a = nb::none(),
               "activation"_a.sig("Activation.identity()") = ActivationFunction{},
               "auxiliary_output_type"_a = nb::none(), "output_transform"_a = nb::none(),
               "output_scale"_a = nb::none(), "auxiliary_scale"_a = nb::none(),
               "output_conversion"_a = nb::none(), "include_raw_output"_a = false,
               "include_amax"_a = false, "indices"_a = nb::none(), "index_order"_a = nb::none(),
               "auxiliary_output_conversion"_a = nb::none(), "input_scale_factors"_a = nb::tuple(),
               "input_scale"_a = nb::none(), "addend"_a = nb::none(), "addend_scale"_a = nb::none(),
               epilogueDoc);
    module.def("reference_epilogue_into", &referenceEpilogueIntoBound, "input"_a, "output"_a,
               "compute_type"_a, nb::kw_only(), "bias"_a = nb::none(),
               "activation"_a.sig("Activation.identity()") = ActivationFunction{},
               "raw_output"_a = nb::none(), "auxiliary_output"_a = nb::none(),
               "output_transform"_a = nb::none(), "output_scale"_a = nb::none(),
               "auxiliary_scale"_a = nb::none(), "output_conversion"_a = nb::none(),
               "amax"_a = nb::none(), "accumulate_amax"_a = false, "indices"_a = nb::none(),
               "index_order"_a = nb::none(), "auxiliary_output_conversion"_a = nb::none(),
               "input_scale_factors"_a = nb::tuple(), "input_scale"_a = nb::none(),
               "addend"_a = nb::none(), "addend_scale"_a = nb::none(), epilogueDoc);

    module.def("apply_structured_sparsity", &applyStructuredSparsityOwned, "input"_a, "pattern"_a,
               "index_order"_a, "emit_two_of_four_metadata"_a);
    module.def("encode_two_of_four_metadata", &encodeTwoOfFourMetadata, "retained_indices"_a,
               "axis"_a,
               R"doc(Pack consecutive increasing pairs of UInt8 positions in [0, 3].

Each pair (i, j) contributes i + 4*j, low nibble first. The UInt8 result
replaces the even axis extent n with ceil(n / 4). For example, the six
positions [0, 2, 1, 3, 0, 1] produce the two bytes [0xd8, 0x04].)doc");
}
}  // namespace roc::hostnumerics::python_bindings
