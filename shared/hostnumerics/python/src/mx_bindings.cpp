// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <utility>
#include <vector>

#include <roc/hostnumerics/mx.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
template <typename Order>
void bindGenerateMx(nb::module_& module) {
    module.def(
        "generate_mx",
        [](std::vector<size_t> shape, MxDataGeneration generation, const Order& order,
           const MxGenerationOptions& options) {
            return generateMx(Shape(std::move(shape)), std::move(generation), order, options);
        },
        "shape"_a, "generation"_a, "index_order"_a, "options"_a);
    module.def(
        "generate_mx",
        [](Shape shape, MxDataGeneration generation, const Order& order,
           const MxGenerationOptions& options) {
            return generateMx(std::move(shape), std::move(generation), order, options);
        },
        "shape"_a, "generation"_a, "index_order"_a, "options"_a);
}
}  // namespace

void registerMxBindings(nb::module_& module) {
    nb::enum_<MxDataQuantization>(module, "MxDataQuantization")
        .value("Nearest", MxDataQuantization::Nearest)
        .value("PreserveRange", MxDataQuantization::PreserveRange)
        .value("PreserveGeneratedEncoding", MxDataQuantization::PreserveGeneratedEncoding);

    nb::class_<MxRepresentedValueRange>(module, "MxRepresentedValueRange")
        .def(nb::init<double, double>(), "lower"_a, "upper"_a)
        .def_rw("lower", &MxRepresentedValueRange::lower)
        .def_rw("upper", &MxRepresentedValueRange::upper);

    nb::class_<MxDataGeneration>(module, "MxDataGeneration")
        .def_static("quantize", &MxDataGeneration::quantize, "recipe"_a)
        .def_static("preserve_range", &MxDataGeneration::preserveRange, "recipe"_a,
                    "represented_value_range"_a)
        .def_static("preserve_generated_encoding", &MxDataGeneration::preserveGeneratedEncoding,
                    "recipe"_a)
        .def_prop_ro("recipe", &MxDataGeneration::recipe, nb::rv_policy::reference_internal)
        .def_prop_ro("quantization", &MxDataGeneration::quantization)
        .def_prop_ro("represented_value_range", &MxDataGeneration::representedValueRange)
        .def("with_seed", &MxDataGeneration::withSeed, "seed"_a);

    nb::enum_<MxScaleGenerationMode>(module, "MxScaleGenerationMode")
        .value("Derived", MxScaleGenerationMode::Derived)
        .value("RandomFinite", MxScaleGenerationMode::RandomFinite)
        .value("Minimum", MxScaleGenerationMode::Minimum)
        .value("One", MxScaleGenerationMode::One)
        .value("Two", MxScaleGenerationMode::Two)
        .value("Maximum", MxScaleGenerationMode::Maximum)
        .value("NaN", MxScaleGenerationMode::NaN);

    nb::class_<MxGenerationOptions>(module, "MxGenerationOptions")
        .def(nb::init<ScalarType, ScalarType, std::optional<ptrdiff_t>, size_t, size_t,
                      MxScaleGenerationMode>(),
             "data_type"_a, "scale_type"_a, "leading_dimension"_a, "block_axis"_a, "block_size"_a,
             "scale"_a)
        .def_rw("data_type", &MxGenerationOptions::dataType)
        .def_rw("scale_type", &MxGenerationOptions::scaleType)
        .def_rw("leading_dimension", &MxGenerationOptions::leadingDimension)
        .def_rw("block_axis", &MxGenerationOptions::blockAxis)
        .def_rw("block_size", &MxGenerationOptions::blockSize)
        .def_rw("scale", &MxGenerationOptions::scale);

    nb::class_<MxTensor>(module, "MxTensor", R"doc(
A rank-two block-scaled operand: packed data, its natural block scales, and the
block axis and size that associate them.

For a data coordinate (row, column), the scale coordinate is
(column, row // block_size) when block_axis is 0, or
(column // block_size, row) when block_axis is 1. A partial final block has
its own scale. test_mx_storage.py fills an allocation independently.
)doc")
        .def_static("allocate", &MxTensor::allocate, "shape"_a, "data_type"_a, "scale_type"_a,
                    "leading_dimension"_a, "block_axis"_a, "block_size"_a,
                    R"doc(
Allocate data with strides [1, leading_dimension], including padding through
its final column, and scales. Both start as zero bits. Data and E4M3, E5M3 and
E8M0Zero scales decode them as zero; E8M0 decodes a zero byte as 2^-127, its
smallest scale. A leading_dimension of None uses the row count. Data types
Float4E2M1, Float6E2M3, Float6E3M2, Float8E4M3 and Float8E5M2 accept E8M0 or
E8M0Zero scales; Float4E2M1 also accepts E4M3 or E5M3. Invalid ranks, axes,
block sizes, leading dimensions, type pairs and storage-size overflow raise
RuntimeError.
)doc")
        .def_ro("data", &MxTensor::data)
        .def_ro("scales", &MxTensor::scales)
        .def_ro("block_axis", &MxTensor::blockAxis)
        .def_ro("block_size", &MxTensor::blockSize)
        .def("dequantize", &MxTensor::dequantize);

    bindGenerateMx<Permutation>(module);
    bindGenerateMx<LastDimensionFastest>(module);
}
}  // namespace roc::hostnumerics::python_bindings
