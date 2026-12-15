// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::python_bindings {

void registerPermutationBindings(nanobind::module_& module);
void registerShapeBindings(nanobind::module_& module);
void registerLayoutBindings(nanobind::module_& module);
void registerArithmeticBindings(nanobind::module_& module, nanobind::class_<Tensor>& tensorClass);
void registerCoreBindings(nanobind::module_& module);
void registerIndexRangeBindings(nanobind::module_& module);
nanobind::class_<Tensor> registerTensorBindings(nanobind::module_& module);
void registerMxBindings(nanobind::module_& module);
void registerBlockDequantizationBindings(nanobind::module_& module);
}  // namespace roc::hostnumerics::python_bindings
