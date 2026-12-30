// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>

#include <cstdint>
#include <span>
#include <variant>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics::python_bindings {
nanobind::object numpyScalarValue(nanobind::handle value);
std::variant<int64_t, uint64_t, double> pythonRealNumber(nanobind::handle value);
void storePythonNumber(const Tensor& tensor, std::span<const size_t> indices,
                       nanobind::handle value, const ScalarConversionOptions& options);
Tensor scalarFromPython(nanobind::handle value);

void registerPermutationBindings(nanobind::module_& module);
void registerShapeBindings(nanobind::module_& module);
void registerLayoutBindings(nanobind::module_& module);
void registerCoreBindings(nanobind::module_& module);
void registerOperationEnumBindings(nanobind::module_& module);
void registerIndexRangeBindings(nanobind::module_& module);
void registerComparisonBindings(nanobind::module_& module);
void registerGenerationBindings(nanobind::module_& module);
void registerGemmBindings(nanobind::module_& module);
void registerMxBindings(nanobind::module_& module);
void registerOperationBindings(nanobind::module_& module);
void registerArithmeticBindings(nanobind::module_& module, nanobind::class_<Tensor>& tensorClass);
nanobind::class_<Tensor> registerTensorBindings(nanobind::module_& module);
void registerMxBindings(nanobind::module_& module);
void registerBlockDequantizationBindings(nanobind::module_& module);
}  // namespace roc::hostnumerics::python_bindings
