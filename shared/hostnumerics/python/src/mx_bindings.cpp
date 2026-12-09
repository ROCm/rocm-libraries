// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>

#include <roc/hostnumerics/mx.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
void registerMxBindings(nb::module_& module) {
    nb::class_<MxTensor>(module, "MxTensor")
        .def_static("allocate", &MxTensor::allocate, "shape"_a, "data_type"_a, "scale_type"_a,
                    "leading_dimension"_a, "block_axis"_a, "block_size"_a)
        .def_ro("data", &MxTensor::data)
        .def_ro("scales", &MxTensor::scales)
        .def_ro("block_axis", &MxTensor::blockAxis)
        .def_ro("block_size", &MxTensor::blockSize);
}
}  // namespace roc::hostnumerics::python_bindings
