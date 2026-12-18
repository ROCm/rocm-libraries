// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/complex.h>

#include <complex>
#include <cstdint>
#include <string_view>

#include <roc/hostnumerics/arithmetic.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
namespace {
nb::object numpyScalarValue(nb::handle value) {
    const nb::handle numpy(PyDict_GetItemString(PyImport_GetModuleDict(), "numpy"));
    if (!numpy.is_valid() || !nb::isinstance(value, numpy.attr("generic"))) return {};
    const auto kind = nb::cast<nb::str>(value.attr("dtype").attr("kind"));
    if (std::string_view{"biufc"}.find(kind.c_str()) == std::string_view::npos) return {};
    return value.attr("item")();
}

Tensor operand(const Tensor& input, nb::handle value) {
    if (nb::isinstance<Tensor>(value)) return nb::cast<Tensor>(value);
    nb::object scalar;
    if (!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr()) &&
        !PyComplex_Check(value.ptr())) {
        scalar = numpyScalarValue(value);
        if (scalar.is_valid()) value = scalar;
    }
    if (PyLong_Check(value.ptr())) {
        int overflow = 0;
        const auto number = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if (overflow == 0) return detail::scalarOperand(input.type(), static_cast<int64_t>(number));
        const auto positive = PyLong_AsUnsignedLongLong(value.ptr());
        if (PyErr_Occurred()) throw nb::python_error();
        return detail::scalarOperand(input.type(), static_cast<uint64_t>(positive));
    }
    if (PyFloat_Check(value.ptr()))
        return detail::scalarOperand(input.type(), PyFloat_AsDouble(value.ptr()));
    if (PyComplex_Check(value.ptr()))
        return detail::scalarOperand(input.type(), nb::cast<std::complex<double>>(value));
    throw nb::type_error(
        "Expected a Tensor, a Python number, or a NumPy scalar with a Python "
        "bool, int, float or complex value.");
}
}  // namespace

void registerArithmeticBindings(nb::module_& module, nb::class_<Tensor>& tensorClass) {
    // NumPy must defer to the reflected operator before unboxing its operand.
    tensorClass.attr("__array_priority__") = nb::int_(1000);
    const auto binary = [&](const char* name, const char* op, const char* reverse, auto fn) {
        const auto forward = [fn](const Tensor& x, nb::handle y) { return fn(x, operand(x, y)); };
        module.def(name, forward, "left"_a, "right"_a,
                   "Apply broadcast arithmetic. The right operand can be a Tensor, a Python "
                   "bool, int, float or complex, or a NumPy numeric scalar whose item() returns "
                   "one of those Python types.");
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
