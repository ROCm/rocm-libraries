// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "bindings.hpp"

#include <nanobind/nanobind.h>

#include <roc/hostnumerics/axis_reduction.hpp>
#include <roc/hostnumerics/version.hpp>

NB_MODULE(_hostnumerics, module) {
    module.attr("__version__") = roc::hostnumerics::version().data();
    roc::hostnumerics::python_bindings::registerCoreBindings(module);
    roc::hostnumerics::python_bindings::registerOperationEnumBindings(module);
    roc::hostnumerics::python_bindings::registerPermutationBindings(module);
    roc::hostnumerics::python_bindings::registerShapeBindings(module);
    roc::hostnumerics::python_bindings::registerLayoutBindings(module);
    roc::hostnumerics::python_bindings::registerGenerationBindings(module);
    roc::hostnumerics::python_bindings::registerMxBindings(module);
    roc::hostnumerics::python_bindings::registerBlockDequantizationBindings(module);
    roc::hostnumerics::python_bindings::registerIndexRangeBindings(module);
    auto tensorClass = roc::hostnumerics::python_bindings::registerTensorBindings(module);
    roc::hostnumerics::python_bindings::registerGemmBindings(module);
    roc::hostnumerics::python_bindings::registerComparisonBindings(module);
    roc::hostnumerics::python_bindings::registerArithmeticBindings(module, tensorClass);
    roc::hostnumerics::python_bindings::registerOperationBindings(module);
    using namespace nanobind::literals;
    module.def("sum", &roc::hostnumerics::sum, "input"_a, "axis"_a, "keepdims"_a = false);
    module.def("mean", &roc::hostnumerics::mean, "input"_a, "axis"_a, "keepdims"_a = false);
    module.def("max", &roc::hostnumerics::maximum, "input"_a, "axis"_a, "keepdims"_a = false);
}
