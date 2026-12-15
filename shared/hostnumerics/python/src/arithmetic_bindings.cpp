// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/complex.h>

#include <roc/hostnumerics/arithmetic.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
Tensor operand(const Tensor& input, nb::handle value) {
    if (nb::isinstance<Tensor>(value)) return nb::cast<Tensor>(value);
    if (PyLong_Check(value.ptr())) {
        int overflow = 0;
        const auto number = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if (overflow == 0) return detail::scalarOperand(input.type(), static_cast<int64_t>(number));
        return detail::scalarOperand(input.type(), nb::cast<uint64_t>(value));
    }
    if (PyComplex_Check(value.ptr()))
        return detail::scalarOperand(input.type(), nb::cast<std::complex<double>>(value));
    return detail::scalarOperand(input.type(), nb::cast<double>(value));
}
}  // namespace

void registerArithmeticBindings(nb::module_& module, nb::class_<Tensor>& tensorClass) {
    const auto binary = [&](const char* name, const char* op, const char* reverse, auto fn) {
        const auto forward = [fn](const Tensor& x, nb::handle y) { return fn(x, operand(x, y)); };
        module.def(name, forward, "left"_a, "right"_a);
        tensorClass.def(op, forward, nb::is_operator());
        tensorClass.def(
            reverse, [fn](const Tensor& x, nb::handle y) { return fn(operand(x, y), x); },
            nb::is_operator());
    };
    binary("add", "__add__", "__radd__", &add);
    binary("subtract", "__sub__", "__rsub__", &subtract);
    binary("multiply", "__mul__", "__rmul__", &multiply);
    binary("divide", "__truediv__", "__rtruediv__", &divide);
    tensorClass.def("__neg__", [](const Tensor& x) { return -x; }, nb::is_operator());
    module.def("exp", &exp, "input"_a);
    module.def("sqrt", &sqrt, "input"_a);
}
}  // namespace roc::hostnumerics::python_bindings
