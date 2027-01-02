// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "bindings.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <stdexcept>

#include <roc/hostnumerics/axis_reduction.hpp>
#include <roc/hostnumerics/version.hpp>

namespace {
using roc::hostnumerics::Tensor;

// As in NumPy, a negative axis counts back from the last one.
auto withNegativeAxes(Tensor (*reduce)(const Tensor&, size_t, bool)) {
    return [reduce](const Tensor& input, Py_ssize_t axis, bool keepDims) {
        const auto rank = static_cast<Py_ssize_t>(input.shape().rank());
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank)
            throw std::runtime_error("Reduction axis is outside the input rank.");
        return reduce(input, static_cast<size_t>(axis), keepDims);
    };
}
}  // namespace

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
    module.def("sum", withNegativeAxes(&roc::hostnumerics::sum), "input"_a, "axis"_a,
               "keepdims"_a = false,
               "Sum a Float32 or Float64 tensor along an axis, propagating NaNs. Empty "
               "slices sum to zero. Adds in order along the axis in Float64, then converts "
               "to the input type.");
    module.def("mean", withNegativeAxes(&roc::hostnumerics::mean), "input"_a, "axis"_a,
               "keepdims"_a = false,
               "Average a Float32 or Float64 tensor along a nonempty axis, propagating NaNs. "
               "Adds in order along the axis in Float64, divides by the count, then "
               "converts to the input type.");
    module.def("max", withNegativeAxes(&roc::hostnumerics::maximum), "input"_a, "axis"_a,
               "keepdims"_a = false,
               "Signed maximum of a Float32 or Float64 tensor along a nonempty axis, "
               "propagating NaNs.");
}
