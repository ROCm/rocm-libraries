// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>

#include <optional>
#include <string_view>
#include <utility>

#include <roc/hostnumerics/tensor_operations.hpp>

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

Tensor operand(ScalarType type, nb::handle value, bool allowArray = false) {
    if (nb::isinstance<Tensor>(value)) return nb::cast<Tensor>(value);
    nb::object scalar;
    if (!PyLong_Check(value.ptr()) && !PyFloat_Check(value.ptr()) &&
        !PyComplex_Check(value.ptr())) {
        scalar = numpyScalarValue(value);
        if (!scalar.is_valid()) {
            // The overloads with explicit types also accept rank-zero arrays.
            if (allowArray)
                return scalarFromPython(value).copyConvertedTo(type, detail::scalarOperandOptions);
            throw nb::type_error(
                "Expected a Tensor, a Python number, or a NumPy scalar with a Python "
                "bool, int, float or complex value.");
        }
        value = scalar;
    }
    Tensor result(type, Shape{});
    storePythonNumber(result, {}, value, detail::scalarOperandOptions);
    return result;
}

using Binary = Tensor (*)(const Tensor&, const Tensor&);
using TypedBinary = Tensor (*)(const Tensor&, const Tensor&, ScalarType, ScalarType,
                               std::optional<Layout>);
using BinaryInto = void (*)(const Tensor&, const Tensor&, Tensor, ScalarType, const IndexRange&,
                            const Permutation&);
}  // namespace

void registerArithmeticBindings(nb::module_& module, nb::class_<Tensor>& tensorClass) {
    // NumPy must defer to the reflected operator before unboxing its operand.
    tensorClass.attr("__array_priority__") = nb::int_(1000);
    const auto binary = [&](const char* name, const char* op, const char* reverse, Binary fn) {
        const auto forward = [fn](const Tensor& x, nb::handle y) {
            return fn(x, operand(x.type(), y));
        };
        module.def(name, forward, "left"_a, "right"_a,
                   "Apply broadcast arithmetic. The right operand can be a Tensor, a Python "
                   "bool, int, float or complex, or a NumPy numeric scalar whose item() returns "
                   "one of those Python types.");
        tensorClass.def(op, forward, nb::is_operator());
        tensorClass.def(
            reverse, [fn](const Tensor& x, nb::handle y) { return fn(operand(x.type(), y), x); },
            nb::is_operator());
    };
    const auto arithmetic = [&](const char* name, const char* op, const char* reverse,
                                const char* intoName, Binary fn, TypedBinary typed,
                                BinaryInto into) {
        binary(name, op, reverse, fn);
        module.def(
            name,
            [fn, typed](const Tensor& left, nb::handle right, std::optional<ScalarType> outputType,
                        std::optional<ScalarType> computeType) {
                const auto compute = computeType.value_or(outputType.value_or(left.type()));
                const Tensor rhs = operand(compute, right, true);
                if (!outputType && !computeType) return fn(left, rhs);
                return typed(left, rhs, outputType.value_or(compute), compute, std::nullopt);
            },
            "left"_a, "right"_a, "output_type"_a, "compute_type"_a);
        module.def(
            intoName,
            [into](const Tensor& left, nb::handle right, Tensor output, ScalarType compute) {
                const auto indices = IndexRange::all(output.elementCount());
                const auto order = Permutation::identity(output.shape().rank());
                into(left, operand(compute, right, true), std::move(output), compute, indices,
                     order);
            },
            "left"_a, "right"_a, "output"_a, "compute_type"_a);
    };
    arithmetic("add", "__add__", "__radd__", "add_into", add, add, addInto);
    arithmetic("subtract", "__sub__", "__rsub__", "subtract_into", subtract, subtract,
               subtractInto);
    arithmetic("multiply", "__mul__", "__rmul__", "multiply_into", multiply, multiply,
               multiplyInto);
    binary("divide", "__truediv__", "__rtruediv__", &divide);
    tensorClass.def("__neg__", [](const Tensor& x) { return -x; }, nb::is_operator());
    module.def("exp", &exp, "input"_a);
    module.def("sqrt", &sqrt, "input"_a);
}
}  // namespace roc::hostnumerics::python_bindings
