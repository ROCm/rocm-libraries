// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <utility>
#include <vector>

#include <roc/hostnumerics/mx.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
MxScaleGeneration scaleInput(nb::handle value) {
    if (nb::isinstance<MxScaleGenerationMode>(value)) return nb::cast<MxScaleGenerationMode>(value);
    if (nb::isinstance<Tensor>(value)) return nb::cast<Tensor>(value);
    return scalarFromPython(value);
}
}  // namespace

void registerMxBindings(nb::module_& module) {
    nb::class_<MxRepresentedValueRange>(module, "MxRepresentedValueRange")
        .def(nb::init<double, double>(), "lower"_a, "upper"_a)
        .def_rw("lower", &MxRepresentedValueRange::lower)
        .def_rw("upper", &MxRepresentedValueRange::upper);

    nb::enum_<MxScaleGenerationMode>(module, "MxScaleGenerationMode")
        .value("Derived", MxScaleGenerationMode::Derived)
        .value("RandomFinite", MxScaleGenerationMode::RandomFinite);

    nb::class_<MxGenerationOptions>(module, "MxGenerationOptions",
                                    "Supply a scale selection mode, a scalar, or a tensor "
                                    "broadcastable to the natural scale shape.")
        .def(nb::new_([](ScalarType dataType, ScalarType scaleType,
                         std::optional<ptrdiff_t> leadingDimension, size_t blockAxis,
                         size_t blockSize, nb::handle scale,
                         std::optional<MxRepresentedValueRange> representedValueRange) {
                 return MxGenerationOptions{
                     dataType,  scaleType,         leadingDimension,     blockAxis,
                     blockSize, scaleInput(scale), representedValueRange};
             }),
             "data_type"_a, "scale_type"_a, "leading_dimension"_a, "block_axis"_a, "block_size"_a,
             "scale"_a, "represented_value_range"_a = nb::none())
        .def_rw("data_type", &MxGenerationOptions::dataType)
        .def_rw("scale_type", &MxGenerationOptions::scaleType)
        .def_rw("leading_dimension", &MxGenerationOptions::leadingDimension)
        .def_rw("block_axis", &MxGenerationOptions::blockAxis)
        .def_rw("block_size", &MxGenerationOptions::blockSize)
        .def_rw("represented_value_range", &MxGenerationOptions::representedValueRange)
        .def_prop_rw(
            "scale", [](const MxGenerationOptions& self) { return self.scale; },
            [](MxGenerationOptions& self, nb::handle value) { self.scale = scaleInput(value); });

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

    module.def(
        "generate_mx",
        [](std::vector<size_t> shape, const GenerationRecipe& recipe, const Permutation& order,
           const MxGenerationOptions& options) {
            return generateMx(Shape(std::move(shape)), recipe, order, options);
        },
        "shape"_a, "recipe"_a, "index_order"_a, "options"_a);
    module.def("generate_mx", &generateMx, "shape"_a, "recipe"_a, "index_order"_a, "options"_a);
}
}  // namespace roc::hostnumerics::python_bindings
