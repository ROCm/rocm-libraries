// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "bindings.hpp"

#include <nanobind/nanobind.h>

#include <roc/hostnumerics/axis_reduction.hpp>
#include <roc/hostnumerics/two_of_four_metadata.hpp>
#include <roc/hostnumerics/version.hpp>

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_hostnumerics, module) {
    module.attr("__version__") = roc::hostnumerics::version().data();
    roc::hostnumerics::python_bindings::registerCoreBindings(module);
    roc::hostnumerics::python_bindings::registerPermutationBindings(module);
    roc::hostnumerics::python_bindings::registerShapeBindings(module);
    roc::hostnumerics::python_bindings::registerLayoutBindings(module);
    roc::hostnumerics::python_bindings::registerIndexRangeBindings(module);
    roc::hostnumerics::python_bindings::registerTensorBindings(module);
    roc::hostnumerics::python_bindings::registerMxBindings(module);
    roc::hostnumerics::python_bindings::registerBlockDequantizationBindings(module);
    module.def("encode_two_of_four_metadata", &roc::hostnumerics::encodeTwoOfFourMetadata,
               "retained_indices"_a, "axis"_a,
               R"doc(Pack consecutive increasing pairs of UInt8 positions in [0, 3].

Each pair (i, j) contributes i + 4*j, low nibble first. The UInt8 result
replaces the even axis extent n with ceil(n / 4). For example, the six
positions [0, 2, 1, 3, 0, 1] produce the two bytes [0xd8, 0x04].)doc");
    module.def("sum", &roc::hostnumerics::sum, "input"_a, "axis"_a, "keepdims"_a = false,
               "Sum a Float32 or Float64 tensor along an axis, propagating NaNs. Empty "
               "slices sum to zero.");
    module.def("mean", &roc::hostnumerics::mean, "input"_a, "axis"_a, "keepdims"_a = false,
               "Average a Float32 or Float64 tensor along a nonempty axis, propagating NaNs.");
    module.def("max", &roc::hostnumerics::maximum, "input"_a, "axis"_a, "keepdims"_a = false,
               "Signed maximum of a Float32 or Float64 tensor along a nonempty axis, "
               "propagating NaNs.");
}
