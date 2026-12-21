// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/transpose_binding_glue.hpp -- what the two transpose bindings share
 * (rocke_engine_batched_transpose.cpp, rocke_engine_transpose_bc.cpp): the
 * readers of a spec dict's fields and the texts of Python's refusals.
 *
 * The transposes' Python specs are plain dataclasses that nothing validates at
 * construction, and their validators (rocke.helpers.spec.validate_io and
 * is_valid_spec) only test membership, comparison and arithmetic: a str or int
 * SUBCLASS of the right value is valid, and so is a value of another type
 * that happens to compare and compute alike. The C structs hold a C int or a
 * char*, so each reader fixes what it takes (the per-field table is in
 * test_<kernel>_cpp_bridge.py):
 *
 *   int field   an int that is not a bool and fits a C int, subclasses read
 *               by value; anything else is a TypeError, never a quiet
 *               conversion;
 *   str field   a str, subclasses read by value; a str a C string cannot carry
 *               (a NUL, a lone surrogate) is NotImplementedError for a name, and for the
 *               dtype and the arch a value no valid one equals (the
 *               validator refuses it, with Python's text).
 *
 * Python's refusal texts quote a str with repr(): an unsupported dtype, and an
 * unknown arch inside the KeyError's own repr. The C reasons quote them raw,
 * so a reason that quotes one is rebuilt here from the Python object by
 * Python's repr, which keeps a quote, a backslash, a control character and a
 * non-ASCII character exactly as Python prints them.
 */
#ifndef ROCKE_BINDINGS_TRANSPOSE_BINDING_GLUE_HPP
#define ROCKE_BINDINGS_TRANSPOSE_BINDING_GLUE_HPP

#include <pybind11/pybind11.h>

#include <cstdint>
#include <string>

namespace rocke_transpose_bind
{

namespace py = pybind11;

/* A C int from a Python int that is not a bool (a subclass is read by value). */
inline int read_int(const char* key, py::handle v)
{
    const std::string expected = std::string(key) + " must be an int that fits a 32-bit C int";
    if(!PyLong_Check(v.ptr()) || PyBool_Check(v.ptr()))
        throw py::type_error(expected);
    int overflow = 0;
    const long long n = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if(n == -1 && PyErr_Occurred())
        throw py::error_already_set();
    if(overflow != 0 || n < INT32_MIN || n > INT32_MAX)
        throw py::type_error(expected);
    return static_cast<int>(n);
}

/* The UTF-8 bytes of a str (a subclass is read by value). A non-str is a
 * TypeError. Returns false for a str a C string cannot carry: one holding a NUL
 * or a lone surrogate (which has no UTF-8 form). */
inline bool read_str(const char* key, py::handle v, const char* expected, std::string& out)
{
    if(!PyUnicode_Check(v.ptr()))
        throw py::type_error(std::string(key) + " must be " + expected);
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(!p)
    {
        PyErr_Clear();
        return false;
    }
    out.assign(p, static_cast<size_t>(n));
    return out.find('\0') == std::string::npos;
}

/* Python's repr() of an object, as UTF-8. */
inline std::string py_repr(py::handle v)
{
    return py::repr(v).cast<std::string>();
}

/* The arch argument: any str. A str a C string cannot carry is no known arch;
 * "?" stands in for it (it is none either) and the refusal text is rebuilt from
 * the object (exact_reason). */
struct ArchArg
{
    py::object object;
    std::string text;
    bool carried; /* false: the arch is not a C string; `text` is "?" */

    explicit ArchArg(py::handle h)
        : object(py::reinterpret_borrow<py::object>(h))
        , carried(true)
    {
        if(!read_str("arch", h, "a str", text))
        {
            text = "?";
            carried = false;
        }
    }
};

/* A str the C struct cannot carry although Python builds with it (a NUL, or a
 * lone surrogate with no UTF-8 form): a NotImplementedError, never a quiet
 * change of the name. */
[[noreturn]] inline void throw_uncarriable(const char* key)
{
    PyErr_SetString(PyExc_NotImplementedError,
                    (std::string(key)
                     + " holds a NUL or a character with no UTF-8 form, which the C++ engine's "
                       "C string cannot carry; use the python backend")
                        .c_str());
    throw py::error_already_set();
}

/* `reason`, a C validator reason, as Python's text for the same refusal:
 *   unsupported dtype '<raw>'      -> unsupported dtype {dtype!r}
 *   unknown-arch KeyError text     -> as it is when the arch is a C string (the C
 *                                     text is Python's exactly); for a str a C
 *                                     string cannot carry (a NUL, a lone
 *                                     surrogate), the text of the "?" stand-in is
 *                                     rebuilt around the arch's real repr
 * Any other reason is returned as it is. `dtype` is the Python object of the
 * dtype field, or null when the reason cannot quote it. */
inline std::string exact_reason(const std::string& reason, py::handle dtype, const ArchArg& arch)
{
    static const std::string dtype_prefix = "unsupported dtype '";
    if(dtype && reason.compare(0, dtype_prefix.size(), dtype_prefix) == 0)
        return "unsupported dtype " + py_repr(dtype);

    if(arch.carried)
        return reason;
    const std::string head = "\"unknown gfx target '" + arch.text + "'; known: ";
    static const std::string tail = ". Add a row to arch_specs.json.\"";
    if(reason.size() >= head.size() + tail.size() && reason.compare(0, head.size(), head) == 0
       && reason.compare(reason.size() - tail.size(), tail.size(), tail) == 0)
    {
        const std::string known
            = reason.substr(head.size(), reason.size() - head.size() - tail.size());
        const std::string message = "unknown gfx target " + py_repr(arch.object)
                                    + "; known: " + known + ". Add a row to arch_specs.json.";
        return py_repr(py::str(message));
    }
    return reason;
}

/* Raise `message` as the Python exception `type` (a refusal the engine throws
 * through pybind11 as the same type, with the same text). */
[[noreturn]] inline void raise(PyObject* type, const std::string& message)
{
    PyErr_SetString(type, message.c_str());
    throw py::error_already_set();
}

/* Python's str(ZeroDivisionError) for an int // 0. */
inline const char* zero_division_text()
{
    return "integer division or modulo by zero";
}

} // namespace rocke_transpose_bind

#endif // ROCKE_BINDINGS_TRANSPOSE_BINDING_GLUE_HPP
