// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <roc/hostnumerics/mx.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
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

    nb::class_<MxTensor>(module, "MxTensor")
        .def_static("allocate", &MxTensor::allocate, "shape"_a, "data_type"_a, "scale_type"_a,
                    "leading_dimension"_a, "block_axis"_a, "block_size"_a)
        .def_ro("data", &MxTensor::data)
        .def_ro("scales", &MxTensor::scales)
        .def_ro("block_axis", &MxTensor::blockAxis)
        .def_ro("block_size", &MxTensor::blockSize)
        .def("dequantize", &MxTensor::dequantize);

    module.def(
        "generate_mx",
        [](std::vector<size_t> shape, MxDataGeneration generation,
           const MxGenerationOptions& options) {
            return generateMx(Shape(std::move(shape)), std::move(generation), options);
        },
        "shape"_a, "generation"_a, "options"_a);
    module.def("generate_mx", &generateMx, "shape"_a, "generation"_a, "options"_a);
}
}  // namespace roc::hostnumerics::python_bindings
