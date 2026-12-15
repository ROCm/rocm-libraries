// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Shared pybind11 dict reader and kernel-consumption glue for the gfx942 and
// gfx950 dense attention library bindings.
#ifndef ROCKE_LIBRARY_ATTENTION_DENSE_BINDING_COMMON_HPP
#define ROCKE_LIBRARY_ATTENTION_DENSE_BINDING_COMMON_HPP

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"
#include "rocke/instance_attention_dense_spec.h"

namespace rocke_dense_bind
{
namespace py = pybind11;

// A native reason as text: the native reason buffer can cut a long reason
// mid-codepoint, so undecodable bytes survive as surrogate escapes.
inline py::str reason_text(const char* reason)
{
    PyObject* text = PyUnicode_DecodeUTF8(
        reason, static_cast<Py_ssize_t>(std::strlen(reason)), "surrogateescape");
    if(!text)
        throw py::error_already_set();
    return py::reinterpret_steal<py::str>(text);
}

// Raise ValueError carrying the native reason. py::value_error would re-decode
// the std::string strictly and fail on a cut codepoint; the str object keeps
// the surrogate-escaped bytes.
[[noreturn]] inline void raise_reason(const char* reason)
{
    PyErr_SetObject(PyExc_ValueError, reason_text(reason).ptr());
    throw py::error_already_set();
}

// Strict scalar conversion: 1, True and 1.0 must not be coerced to one another.
// A bool flag (`nullable`: a `bool | None` field whose None was handled by the
// caller) is refused with the Python spec's ValueError and text. Every int field
// must fit in int32, whether or not the spec uses it (e.g. block_size with
// paged=False): a wider Python int is refused with a field-named ValueError.
template <typename T>
T scalar(const char* owner, const char* key, py::handle value, bool nullable = false)
{
    if constexpr(std::is_same_v<T, bool>)
    {
        if(!PyBool_Check(value.ptr()))
            rocke_bind::refuse_spec_value(
                owner, key, value, nullable ? "a bool or None" : "a bool");
    }
    else if constexpr(std::is_same_v<T, int>)
    {
        if(!PyLong_CheckExact(value.ptr()))
            throw py::type_error(std::string(key) + " must be an int");
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if(v == -1 && !overflow && PyErr_Occurred())
            throw py::error_already_set();
        if(overflow || v < std::numeric_limits<int32_t>::min()
           || v > std::numeric_limits<int32_t>::max())
            throw py::value_error(std::string(key) + " must fit in int32, got "
                                  + py::str(value).cast<std::string>());
        return static_cast<int>(v);
    }
    else
    {
        static_assert(std::is_same_v<T, double>);
        if(!PyFloat_CheckExact(value.ptr()))
            throw py::type_error(std::string(key) + " must be a float");
    }
    return value.cast<T>();
}

struct SpecReader
{
    const py::dict& d;
    const char* owner;
    size_t recognized = 0;

    py::object get(const char* key)
    {
        auto* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
        if(!v && PyErr_Occurred())
            throw py::error_already_set();
        recognized += v != nullptr;
        return py::reinterpret_borrow<py::object>(v);
    }

    int required(const char* key)
    {
        auto v = get(key);
        if(!v)
            throw py::value_error(std::string(owner) + " requires " + key);
        return scalar<int>(owner, key, v);
    }

    template <typename T>
    void field(const char* key, T& out, bool* has = nullptr)
    {
        auto v = get(key);
        if(!v)
            return; // absent: retain the native dataclass default
        if(has)
        {
            *has = !v.is_none();
            if(!*has)
                return;
        }
        out = scalar<T>(owner, key, v, has != nullptr);
    }

    py::object text(const char* key, const char*& out, bool nullable = false)
    {
        auto v = get(key);
        if(!v)
            return {};
        if(nullable && v.is_none())
        {
            out = nullptr;
            return {};
        }
        if(!PyUnicode_CheckExact(v.ptr()))
            throw py::type_error(std::string(key) + " must be a str");
        Py_ssize_t n;
        out = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
        if(!out)
            throw py::error_already_set();
        if(std::memchr(out, '\0', static_cast<size_t>(n)))
            throw py::value_error(std::string(key) + " contains an embedded NUL");
        return v;
    }

    void read_base(rocke_attention_dense_spec_t& b, std::array<py::object, 3>& base_strings)
    {
        b.batch = required("batch");
        b.seqlen_q = required("seqlen_q");
        b.seqlen_kv = required("seqlen_kv");
        b.num_query_heads = required("num_query_heads");
        b.num_kv_heads = required("num_kv_heads");
        b.head_size = required("head_size");
        base_strings = {text("dtype", b.dtype),
                        text("persist_decode", b.persist_decode),
                        text("nonpersist_decode", b.nonpersist_decode)};
        field("causal", b.causal);
        field("sliding_window", b.sliding_window);
        field("ragged", b.ragged);
        field("varlen", b.varlen);
        field("block_m", b.block_m);
        field("block_n", b.block_n);
        field("waves_per_eu", b.waves_per_eu);
        field("lds_k_group_pad", b.lds_k_group_pad);
        field("persistent", b.persistent);
        field("num_persistent", b.num_persistent);
        field("interleave", b.interleave);
        field("lazy_rescale", b.lazy_rescale);
        field("paged", b.paged);
        field("block_size", b.block_size);
        field("num_kv_blocks", b.num_kv_blocks);
        field("use_sinks", b.use_sinks);
        field("causal_bottom_right", b.causal_bottom_right);
        field("chiplet_num_xcds", b.chiplet_num_xcds);
    }

    void finish() const
    {
        if(recognized != d.size())
            throw py::type_error(std::string("unexpected field in ") + owner);
    }
};

template <typename DenseSpec, auto BuildFn, auto SupportsFn, typename Consume>
auto with_kernel(const py::dict& d, const std::string& arch, const char* fn, Consume consume)
{
    const char* target = require_arch(arch);
    if(arch.find('\0') != std::string::npos)
        throw py::value_error("arch contains an embedded NUL");
    DenseSpec s(d);
    // The builder's error is capped at ROCKE_ERR_MSG_CAP; the supports reason is
    // not, so refuse here to hand the caller the complete text.
    char reason[ROCKE_ATTENTION_DENSE_REASON_CAP];
    if(!SupportsFn(&s.spec, target, reason, sizeof(reason)))
        raise_reason(reason);
    rocke_ir_builder_t b;
    auto* k = BuildFn(&b, &s.spec, target);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
        throw std::runtime_error(std::string(fn) + " build failed: " + rocke_ir_builder_error(&b));
    return consume(k);
}

// Convert array metadata through the launcher's public protocol; the C++ host
// validator owns refusal precedence and contents checking.
template <typename DenseSpec, auto SupportsFn>
void validate_paged_launch(const py::dict& fields,
                           const std::string& arch,
                           py::object k,
                           py::object v,
                           py::object tables,
                           py::object lengths,
                           bool contents)
{
    DenseSpec s(fields);
    char reason[ROCKE_ATTENTION_DENSE_REASON_CAP] = {};
    if(arch.find('\0') != std::string::npos
       || !SupportsFn(&s.spec, require_arch(arch), reason, sizeof(reason)))
        raise_reason(reason[0] ? reason : "invalid arch");
    const auto& base = s.spec.base;
    rocke_attention_dense_paged_launch_t launch{};
    auto validate = [&](bool read_contents) {
        if(!rocke_attention_dense_validate_paged_launch(
               &base, &launch, read_contents, reason, sizeof(reason)))
            raise_reason(reason);
    };
    if(!base.paged || tables.is_none() || lengths.is_none())
    {
        if(!base.paged && tables.is_none() && lengths.is_none())
            return;
        throw py::value_error(base.paged ? "paged=True requires block_tables and kv_lens"
                                         : "block_tables/kv_lens provided but spec.paged is False");
    }
    auto arrays = py::module_::import("rocke.runtime.device_array");
    auto info = arrays.attr("array_info");
    auto ki = info(k), vi = info(v), ti = info(tables), li = info(lengths);
    const auto device = [](const py::object& a) {
        py::object d = a.attr("device");
        return d.is_none() ? -1 : d.cast<int>();
    };
    launch.k_device = device(ki);
    launch.v_device = device(vi);
    launch.block_tables_device = device(ti);
    launch.kv_lens_device = device(li);
    if(py::len(ki.attr("shape")) != 4 || py::len(vi.attr("shape")) != 4
       || py::len(ti.attr("shape")) != 2 || py::len(li.attr("shape")) != 1)
        throw py::value_error("paged K/V, block_tables and kv_lens must have ranks 4, 2 and 1");
    const auto ks = ki.attr("shape").cast<std::array<int, 4>>();
    const auto vs = vi.attr("shape").cast<std::array<int, 4>>();
    std::copy(ks.begin(), ks.end(), launch.k_shape);
    std::copy(vs.begin(), vs.end(), launch.v_shape);
    launch.k_contiguous = ki.attr("is_contiguous")().cast<bool>();
    launch.v_contiguous = vi.attr("is_contiguous")().cast<bool>();
    const auto table_shape = ti.attr("shape").cast<std::array<int, 2>>();
    const auto table_strides = ti.attr("strides").cast<std::array<int64_t, 2>>();
    launch.block_tables_rows = table_shape[0];
    launch.block_tables_cols = table_shape[1];
    launch.block_table_stride = table_strides[0];
    launch.block_tables_inner_stride = table_strides[1] == 1 ? 1 : 0;
    launch.kv_lens_len = li.attr("shape").cast<std::array<int, 1>>()[0];
    launch.kv_lens_inner_stride = li.attr("strides").cast<std::array<int64_t, 1>>()[0] == 1 ? 1 : 0;
    const auto kd = ki.attr("dtype").cast<std::string>(), vd = vi.attr("dtype").cast<std::string>();
    const auto td = ti.attr("dtype").cast<std::string>(), ld = li.attr("dtype").cast<std::string>();
    launch.k_dtype = kd.c_str();
    launch.v_dtype = vd.c_str();
    launch.block_tables_dtype = td.c_str();
    launch.kv_lens_dtype = ld.c_str();
    validate(false);
    if(!contents)
        return;
    // host_values returns logical arrays; the copy can have a different pitch.
    auto host = arrays.attr("host_values");
    using Copy = py::array_t<int32_t, py::array::c_style>;
    const auto pages = Copy::ensure(host(tables)), lens = Copy::ensure(host(lengths));
    if(!pages || !lens || pages.ndim() != 2 || lens.ndim() != 1 || pages.shape(0) != base.batch
       || pages.shape(1) != launch.block_tables_cols || lens.shape(0) != base.batch)
        throw py::value_error("paged host copies must match the validated metadata");
    launch.block_table_stride = pages.shape(1);
    launch.block_tables_host = pages.data();
    launch.kv_lens_host = lens.data();
    validate(true);
}

template <typename DenseSpec, auto BuildFn, auto SupportsFn>
void register_family(py::module_& m, const char* prefix)
{
    const std::string p(prefix);
    const std::string lower_name = p + "_lower_llvm";
    const std::string ir_name = p + "_serialize_ir";
    const std::string verify_name = p + "_verify";
    const std::string lower_fn = "rocke_library_engine." + lower_name;
    const std::string ir_fn = "rocke_library_engine." + ir_name;
    const std::string verify_fn = "rocke_library_engine." + verify_name;

    m.def((p + "_check_additive_bias_reach").c_str(),
          [](const py::dict& fields, const std::array<int32_t, 3>& strides, uint64_t available) {
              DenseSpec s(fields);
              char reason[ROCKE_ATTENTION_DENSE_REASON_CAP] = {};
              bool ok = rocke_attention_dense_check_additive_bias_reach(&s.spec.base,
                                                                        strides[0],
                                                                        strides[1],
                                                                        strides[2],
                                                                        available,
                                                                        reason,
                                                                        sizeof(reason));
              return py::make_tuple(ok, reason_text(reason));
          },
          py::arg("spec"),
          py::arg("strides"),
          py::arg("backed_elements"));
    m.def((p + "_validate_paged_launch").c_str(),
          &validate_paged_launch<DenseSpec, SupportsFn>,
          py::arg("spec"),
          py::arg("arch"),
          py::arg("k"),
          py::arg("v"),
          py::arg("block_tables"),
          py::arg("kv_lens"),
          py::arg("validate_contents").noconvert() = true);
    m.def(
        lower_name.c_str(),
        [lower_fn](const py::dict& d, const std::string& arch) {
            return with_kernel<DenseSpec, BuildFn, SupportsFn>(
                d, arch, lower_fn.c_str(), [&](rocke_kernel_def_t* k) {
                    char* ll = nullptr;
                    char err[ROCKE_ERR_MSG_CAP] = {};
                    auto status = rocke_lower_kernel_to_llvm_ex(
                        k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
                    return rocke_bind::take_lowered(status, ll, err, lower_fn.c_str());
                });
        },
        py::arg("spec"),
        py::arg("arch"));
    m.def(
        ir_name.c_str(),
        [ir_fn](const py::dict& d, const std::string& arch) {
            return with_kernel<DenseSpec, BuildFn, SupportsFn>(
                d, arch, ir_fn.c_str(), [&](rocke_kernel_def_t* k) {
                    return rocke_bind::serialize_kernel(k, ir_fn.c_str());
                });
        },
        py::arg("spec"),
        py::arg("arch"));
    m.def(
        verify_name.c_str(),
        [verify_fn](const py::dict& d, const std::string& arch) {
            return with_kernel<DenseSpec, BuildFn, SupportsFn>(
                d, arch, verify_fn.c_str(), rocke_bind::verify_kernel);
        },
        py::arg("spec"),
        py::arg("arch"));
}
} // namespace rocke_dense_bind
#endif
