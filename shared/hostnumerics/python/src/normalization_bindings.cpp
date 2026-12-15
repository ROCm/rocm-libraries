// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>

#include <optional>
#include <utility>

#include <roc/hostnumerics/layer_norm.hpp>
#include <roc/hostnumerics/softmax.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
Tensor referenceSoftmaxOwned(Tensor input, ScalarType outputType, ScalarType accumulatorType,
                             size_t axis) {
    return referenceSoftmax(std::move(input), axis, outputType, accumulatorType);
}

LayerNormOutputs referenceLayerNormOwned(Tensor input, ScalarType outputType,
                                         ScalarType statisticsType, ScalarType accumulatorType,
                                         size_t axis, double epsilon, std::optional<Tensor> gamma,
                                         std::optional<Tensor> beta) {
    LayerNormOptions options{
        .axis = axis,
        .accumulatorType = accumulatorType,
        .gamma = std::move(gamma),
        .beta = std::move(beta),
        .epsilon = epsilon,
    };
    return referenceLayerNorm(
        std::move(input),
        {.output = outputType, .mean = statisticsType, .inverseVariance = statisticsType}, options);
}
}  // namespace

void registerNormalizationBindings(nb::module_& module) {
    nb::class_<LayerNormOutputs>(module, "LayerNormOutputs")
        .def_ro("output", &LayerNormOutputs::output)
        .def_ro("mean", &LayerNormOutputs::mean)
        .def_ro("inverse_variance", &LayerNormOutputs::inverseVariance,
                "Reciprocal standard deviation, 1 / sqrt(variance + epsilon).");

    module.def("reference_softmax", &referenceSoftmaxOwned, "input"_a, "output_type"_a,
               "accumulator_type"_a, "axis"_a,
               "Normalize each real-valued slice along a nonempty axis by softmax. "
               "Subtract the maximum before exponentiation and use compensated summation "
               "in Float32 or Float64.");
    module.def("reference_softmax_into", &referenceSoftmaxInto, "input"_a, "output"_a, "axis"_a,
               "accumulator_type"_a,
               "Write softmax to an output of the same shape. Exact in-place use is allowed.");

    module.def("reference_layer_norm", &referenceLayerNormOwned, "input"_a, "output_type"_a,
               "statistics_type"_a, "accumulator_type"_a, "axis"_a, "epsilon"_a,
               "gamma"_a = std::optional<Tensor>{}, "beta"_a = std::optional<Tensor>{},
               R"doc(Normalize each real-valued slice along a nonempty axis in Float32 or Float64.

Use population variance and a finite, nonnegative epsilon. Optional gamma and
beta are real vectors along axis. The mean and reciprocal standard deviation
omit that axis, so shape [2, 3, 4] with axis 1 gives statistics of shape [2, 4].
Normalization does not use the rounded mean returned in the statistics.)doc");
}
}  // namespace roc::hostnumerics::python_bindings
