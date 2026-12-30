// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <roc/hostnumerics/generation.hpp>
#include <roc/hostnumerics/permutation.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
GenerationRecipe::Value generationValue(nb::handle value) {
    nb::object scalar;
    if (!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr())) {
        scalar = numpyScalarValue(value);
        if (!scalar.is_valid()) throw nb::type_error("Expected a real Python or NumPy number.");
        value = scalar;
    }
    return std::visit([](auto number) { return GenerationRecipe::Value(number); },
                      pythonRealNumber(value));
}
}  // namespace

void registerGenerationBindings(nb::module_& module) {
    using Component = GenerationRecipe::Component;
    auto recipe = nb::class_<GenerationRecipe>(
        module, "GenerationRecipe",
        "Immutable typed recipe. Construct it with real_only, replicated, or cartesian.");

    nb::class_<Component>(recipe, "Component",
                          "An immutable scalar generator. Transforms run in call order.")
        .def("abs", &Component::abs)
        .def("sin", &Component::sin)
        .def("cos", &Component::cos)
        .def("exp2", &Component::exp2)
        .def(
            "affine",
            [](const Component& self, double scale, double offset) {
                return self.affine({scale, offset});
            },
            "scale"_a = 1.0, "offset"_a = 0.0)
        .def(
            "with_alternating_sign",
            [](const Component& self, std::vector<size_t> dimensions, bool negativeWhenOdd) {
                return self.withAlternatingSign({std::move(dimensions), negativeWhenOdd});
            },
            "dimensions"_a, "negative_when_odd"_a)
        .def("on_diagonal", &Component::onDiagonal, "first_axis"_a, "second_axis"_a);

    recipe
        .def_static(
            "constant",
            [](nb::handle value) { return GenerationRecipe::constant(generationValue(value)); },
            "value"_a)
        .def_static(
            "choice",
            [](nb::iterable values) {
                std::vector<GenerationRecipe::Value> candidates;
                for (nb::handle value : values) candidates.push_back(generationValue(value));
                return GenerationRecipe::choice(std::move(candidates));
            },
            "values"_a, "Sample from the given values. Repeated entries increase their weight.")
        .def_static(
            "uniform_integer",
            [](int lower, int upper) { return GenerationRecipe::uniformInteger({lower, upper}); },
            "lower"_a, "upper"_a)
        .def_static(
            "uniform_real",
            [](double lower, double upper) {
                return GenerationRecipe::uniformReal({lower, upper});
            },
            "lower"_a, "upper"_a)
        .def_static(
            "normal",
            [](double mean, double standardDeviation) {
                return GenerationRecipe::normal({mean, standardDeviation});
            },
            "mean"_a, "standard_deviation"_a)
        .def_static("binomial_half", &GenerationRecipe::binomialHalf, "trials"_a)
        .def_static("serial_index", &GenerationRecipe::serialIndex)
        .def_static("serial_dimension", &GenerationRecipe::serialDimension, "dimension"_a)
        .def_static(
            "affine_index_remainder",
            [](std::vector<int64_t> coefficients, int64_t offset, int64_t divisor) {
                return GenerationRecipe::affineIndexRemainder(
                    {std::move(coefficients), offset, divisor});
            },
            "dimension_coefficients"_a, "offset"_a, "positive_divisor"_a)
        .def_static("type_maximum", &GenerationRecipe::typeMaximum)
        .def_static("type_lowest", &GenerationRecipe::typeLowest)
        .def_static("type_denormal_minimum", &GenerationRecipe::typeDenormalMinimum)
        .def_static("type_denormal_maximum", &GenerationRecipe::typeDenormalMaximum)
        .def_static("type_nan", &GenerationRecipe::typeNaN)
        .def_static("type_infinity", &GenerationRecipe::typeInfinity)
        .def_static("type_negative_infinity", &GenerationRecipe::typeNegativeInfinity)
        .def_static("uniform_type_range", &GenerationRecipe::uniformTypeRange)
        .def_static(
            "random_encoded_exponent",
            [](int lower, int upper, std::optional<ScalarType> source) {
                return GenerationRecipe::randomEncodedExponent({lower, upper, source});
            },
            "lower_unbiased_exponent"_a, "upper_unbiased_exponent"_a, "source_type"_a = nb::none())
        .def_static("raw_constant", &GenerationRecipe::rawConstant, "bits"_a)
        .def_static(
            "uniform_raw_integer",
            [](int lower, int upper) {
                return GenerationRecipe::uniformRawInteger({lower, upper});
            },
            "lower"_a, "upper"_a)
        .def_static("uniform_finite_encoded_value", &GenerationRecipe::uniformFiniteEncodedValue)
        .def_static("random_raw_bits", &GenerationRecipe::randomRawBits)
        .def_static("raw_serial_dimension", &GenerationRecipe::rawSerialDimension, "dimension"_a)
        .def_static("real_only", &GenerationRecipe::realOnly, "component"_a, "seed"_a)
        .def_static("replicated", &GenerationRecipe::replicated, "component"_a, "seed"_a)
        .def_static("cartesian", &GenerationRecipe::cartesian, "real"_a, "imaginary"_a, "seed"_a)
        .def_prop_ro("is_raw", &GenerationRecipe::isRaw)
        .def_prop_ro("seed", &GenerationRecipe::seed)
        .def_prop_ro("index_offset", &GenerationRecipe::indexOffset)
        .def("with_index_offset", &GenerationRecipe::withIndexOffset, "offset"_a)
        .def("with_seed", &GenerationRecipe::withSeed, "seed"_a);

    module.def(
        "generate_tensor",
        [](ScalarType type, Shape shape, const GenerationRecipe& recipe, const Permutation& order,
           std::optional<ScalarConversionOptions> options) {
            return generate(type, std::move(shape), recipe, order, options);
        },
        "type"_a, "shape"_a, "recipe"_a, "index_order"_a, "options"_a = nb::none(),
        "Allocate and fill a contiguous tensor from a typed recipe.");
    module.def(
        "generate_tensor",
        [](ScalarType type, Layout layout, const GenerationRecipe& recipe, const Permutation& order,
           std::optional<ScalarConversionOptions> options) {
            return generate(type, std::move(layout), recipe, order, options);
        },
        "type"_a, "layout"_a, "recipe"_a, "index_order"_a, "options"_a = nb::none(),
        "Allocate and fill a tensor with the requested layout.");
    module.def(
        "generate_tensor",
        [](ScalarType type, std::vector<size_t> shape, const GenerationRecipe& recipe,
           const Permutation& order, std::optional<ScalarConversionOptions> options) {
            return generate(type, Shape(std::move(shape)), recipe, order, options);
        },
        "type"_a, "shape"_a, "recipe"_a, "index_order"_a, "options"_a = nb::none(),
        "Allocate and fill a contiguous tensor from Python dimensions.");
    module.def(
        "generate_tensor",
        [](Tensor& tensor, const GenerationRecipe& recipe, const Permutation& order,
           std::optional<ScalarConversionOptions> options) -> Tensor& {
            generate(tensor, recipe, order, options);
            return tensor;
        },
        "tensor"_a, "recipe"_a, "index_order"_a, "options"_a = nb::none(),
        nb::rv_policy::reference);
    module.def(
        "generate_at",
        [](Tensor& tensor, size_t index, const GenerationRecipe& recipe, const Permutation& order,
           std::optional<ScalarConversionOptions> options) -> Tensor& {
            generateAt(tensor, index, recipe, order, options);
            return tensor;
        },
        "tensor"_a, "logical_index"_a, "recipe"_a, "index_order"_a, "options"_a = nb::none(),
        nb::rv_policy::reference, "Fill one logical tensor element from a typed recipe.");
}
}  // namespace roc::hostnumerics::python_bindings
