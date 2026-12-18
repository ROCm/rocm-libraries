// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/spec_dict_readers.hpp -- the strict spec-dict readers and the
 * build-and-consume driver that the library bridges for the gfx942 KDA, gfx950
 * KDA and gfx950 GDN/KDA decode families share (namespace rocke_bind).
 *
 * What the families agree on lives here: an absent-key-tolerant dict lookup,
 * a required-key lookup, the exact-int to C int conversion, the str reader
 * (str subclasses, or exactly str), the arch checks and builder lifetime of
 * with_kernel, and the lower / serialize / verify tails.
 *
 * What the families disagree on ON PURPOSE stays in the family's bridge and
 * reaches these helpers as an argument:
 *   - the refusal of an int beyond the C int range: the KDA bridges raise
 *     NotImplementedError ("... use the python backend", read_int); the
 *     gdn_decode bridge raises ValueError "<field> out of 32-bit int range" (it
 *     reads with as_c_int and words the refusal itself);
 *   - which ints a family accepts (KDA: exactly int; gdn_decode: any
 *     numbers.Integral that is not a bool);
 *   - the text of a flag / real refusal (KDA: spec_flag's "<owner> failed - ..."; gdn_decode:
 *     "invalid gdn_decode spec for <arch>: ...");
 *   - how a builder ValueError is worded (the RefuseValue argument of with_kernel);
 *   - the error for an unknown or missing spec key.
 * The attention bridge keeps its own readers (it takes exactly str on purpose).
 */
#ifndef ROCKE_BINDINGS_SPEC_DICT_READERS_HPP
#define ROCKE_BINDINGS_SPEC_DICT_READERS_HPP

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

namespace rocke_bind
{

/* `d[key]`, counting it in `recognized`; a null object when absent. A caller
 * compares `recognized` with d.size() to refuse a key the spec does not have. */
inline pybind11::object dict_get(const pybind11::dict& d, const char* key, size_t& recognized)
{
    auto* v = PyDict_GetItemWithError(d.ptr(), pybind11::str(key).ptr());
    if(!v && PyErr_Occurred())
        throw pybind11::error_already_set();
    if(v)
        ++recognized;
    return pybind11::reinterpret_borrow<pybind11::object>(v);
}

/* `d[key]` of a spec whose every field is required: an absent key would keep
 * the C default and build a kernel the Python spec does not describe, so it is
 * a TypeError naming the key and the spec `owner`. */
inline pybind11::object dict_get_required(const pybind11::dict& d,
                                          const char* key,
                                          size_t& recognized,
                                          const char* owner)
{
    auto v = dict_get(d, key, recognized);
    if(!v)
        throw pybind11::type_error(std::string("missing field '") + key + "' in " + owner);
    return v;
}

/* The C int held by the Python int `v` (an int object: the caller has checked
 * its type). False when it is beyond the C int range, for the caller to word. */
inline bool as_c_int(PyObject* v, int& out)
{
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(v, &overflow);
    if(value == -1 && PyErr_Occurred())
        throw pybind11::error_already_set();
    if(overflow != 0 || value < INT_MIN || value > INT_MAX)
        return false;
    out = static_cast<int>(value);
    return true;
}

/* The KDA bridges' int field: exactly an int (bools and subclasses are refused,
 * TypeError "<key> must be an int"); beyond the C int range is a
 * NotImplementedError, since Python's spec accepts the value but the C struct
 * cannot carry it. */
inline int read_int(const char* key, pybind11::handle v)
{
    if(!PyLong_CheckExact(v.ptr()))
        throw pybind11::type_error(std::string(key) + " must be an int");
    int out = 0;
    if(!as_c_int(v.ptr(), out))
    {
        // Python's spec refuses these cleanly; the C struct holds an int, so the
        // engine says so rather than leaking pybind's opaque cast failure.
        refuse_not_implemented(std::string(key)
                               + " is outside the C int range [-2147483648, 2147483647], which the "
                                 "C++ engine's C struct cannot carry; use the python backend");
    }
    return out;
}

/* A str field: its UTF-8 bytes in `out` (owned by the returned object, which the
 * caller keeps alive), TypeError "<key> must be a str" for anything else, and
 * ValueError for an embedded NUL. A str subclass is valid unless `require_exact`:
 * the Python specs never check the exact type of dtype / name (they only
 * compare and format them); a family whose spec does (row_loads) says so. */
inline pybind11::object
    read_str(const char* key, pybind11::handle v, const char*& out, bool require_exact = false)
{
    const bool ok = require_exact ? PyUnicode_CheckExact(v.ptr()) : PyUnicode_Check(v.ptr());
    if(!ok)
        throw pybind11::type_error(std::string(key) + " must be a str");
    Py_ssize_t n = 0;
    out = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(!out)
        throw pybind11::error_already_set();
    if(std::memchr(out, '\0', static_cast<size_t>(n)))
        throw pybind11::value_error(std::string(key) + " contains an embedded NUL");
    return pybind11::reinterpret_borrow<pybind11::object>(v);
}

/* How a builder ValueError reaches Python when the family has nothing to add:
 * the builder's own message. */
struct RefuseBuilderValue
{
    template <typename Holder>
    std::string operator()(Holder&, const char*, const char* err) const
    {
        return err ? err : "invalid spec";
    }
};

/* Build the kernel of the spec `make_holder()` returns (a holder with a `.spec`
 * member, made after the arch checks) and hand it to `consume`. A builder
 * ValueError becomes a ValueError worded by `refuse_value(holder, target, err)`;
 * any other failure is a RuntimeError. The builder is freed on every path. */
template <typename MakeHolder, typename BuildFn, typename RefuseValue, typename Consume>
auto with_kernel(const std::string& arch,
                 const char* fn,
                 MakeHolder make_holder,
                 BuildFn build_fn,
                 RefuseValue refuse_value,
                 Consume consume)
{
    const char* target = require_arch(arch);
    if(arch.find('\0') != std::string::npos)
        throw pybind11::value_error("arch contains an embedded NUL");
    auto s = make_holder();
    rocke_ir_builder_t b;
    auto* k = build_fn(&b, &s.spec, target);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw pybind11::value_error(refuse_value(s, target, err));
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k);
}

/* The lower-to-LLVM, serialize-IR and verify entries over with_kernel. */
template <typename MakeHolder, typename BuildFn, typename RefuseValue>
std::string lower_llvm_kernel(const std::string& arch,
                              const char* fn,
                              MakeHolder make_holder,
                              BuildFn build_fn,
                              RefuseValue refuse_value)
{
    return with_kernel(arch, fn, make_holder, build_fn, refuse_value, [&](rocke_kernel_def_t* k) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
        return take_lowered(status, ll, err, fn);
    });
}

template <typename MakeHolder, typename BuildFn, typename RefuseValue>
std::string serialize_ir_kernel(const std::string& arch,
                                const char* fn,
                                MakeHolder make_holder,
                                BuildFn build_fn,
                                RefuseValue refuse_value)
{
    return with_kernel(arch, fn, make_holder, build_fn, refuse_value, [&](rocke_kernel_def_t* k) {
        return serialize_kernel(k, fn);
    });
}

template <typename MakeHolder, typename BuildFn, typename RefuseValue>
std::vector<std::string> verify_kernel_of(const std::string& arch,
                                          const char* fn,
                                          MakeHolder make_holder,
                                          BuildFn build_fn,
                                          RefuseValue refuse_value)
{
    return with_kernel(arch, fn, make_holder, build_fn, refuse_value, verify_kernel);
}

/* The KDA bridges' entries: a holder built from the dict alone, and the
 * builder's own ValueError message. */
template <typename SpecHolder, typename BuildFn>
std::string lower_llvm_impl(const pybind11::dict& d,
                            const std::string& arch,
                            const char* fn,
                            BuildFn build_fn)
{
    return lower_llvm_kernel(
        arch, fn, [&] { return SpecHolder(d); }, build_fn, RefuseBuilderValue{});
}

template <typename SpecHolder, typename BuildFn>
std::string serialize_ir_impl(const pybind11::dict& d,
                              const std::string& arch,
                              const char* fn,
                              BuildFn build_fn)
{
    return serialize_ir_kernel(
        arch, fn, [&] { return SpecHolder(d); }, build_fn, RefuseBuilderValue{});
}

template <typename SpecHolder, typename BuildFn>
std::vector<std::string>
    verify_impl(const pybind11::dict& d, const std::string& arch, const char* fn, BuildFn build_fn)
{
    return verify_kernel_of(
        arch, fn, [&] { return SpecHolder(d); }, build_fn, RefuseBuilderValue{});
}

} // namespace rocke_bind

#endif /* ROCKE_BINDINGS_SPEC_DICT_READERS_HPP */
