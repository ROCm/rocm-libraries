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

    void read_base(rocke_attention_dense_spec_t& b, std::array<py::object, 4>& base_strings)
    {
        b.batch = required("batch");
        b.seqlen_q = required("seqlen_q");
        b.seqlen_kv = required("seqlen_kv");
        b.num_query_heads = required("num_query_heads");
        b.num_kv_heads = required("num_kv_heads");
        b.head_size = required("head_size");
        base_strings = {text("dtype", b.dtype),
                        text("persist_decode", b.persist_decode),
                        text("nonpersist_decode", b.nonpersist_decode),
                        text("alibi_mode", b.alibi_mode)};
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
        field("use_alibi", b.use_alibi);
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

// Read a Python integer into int32, returning false if it overflows int32
// (never throws pybind's RuntimeError on oversized Python ints).
inline bool read_i32_extent(const py::handle& obj, int* out)
{
    if(!PyLong_Check(obj.ptr()))
        return false;
    int overflow = 0;
    long long value = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
    if(overflow != 0 || PyErr_Occurred() || value < std::numeric_limits<int>::min()
       || value > std::numeric_limits<int>::max())
    {
        PyErr_Clear();
        return false;
    }
    *out = static_cast<int>(value);
    return true;
}

// Substitute the synthetic "(...)" tuple after `prefix` in a C validator shape
// refusal with Python's exact shape string when an array had wrong rank or an
// extent outside int32. Preserves C's check order and exact Python error text.
inline bool rewrite_shape_tuple(std::string& msg, const char* prefix, const py::object& shape_obj)
{
    const size_t n = std::strlen(prefix);
    if(msg.compare(0, n, prefix) != 0 || n >= msg.size() || msg[n] != '(')
        return false;
    const size_t close = msg.find(')', n);
    if(close == std::string::npos)
        return false;
    msg.replace(n, close - n + 1, py::str(shape_obj).cast<std::string>());
    return true;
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
    const char* target = require_arch(arch);
    if(arch.find('\0') != std::string::npos)
        throw py::value_error("arch contains an embedded NUL");
    if(!SupportsFn(&s.spec, target, reason, sizeof(reason)))
        raise_reason(reason);
    const auto& base = s.spec.base;
    rocke_attention_dense_paged_launch_t launch{};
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
        if(d.is_none())
            return -1;
        int dev = -1;
        return read_i32_extent(d, &dev) ? dev : std::numeric_limits<int>::max();
    };
    launch.k_device = device(ki);
    launch.v_device = device(vi);
    launch.block_tables_device = device(ti);
    launch.kv_lens_device = device(li);

    const py::object k_shape_obj = ki.attr("shape"), v_shape_obj = vi.attr("shape");
    const py::object t_shape_obj = ti.attr("shape"), l_shape_obj = li.attr("shape");
    const py::tuple k_shape = py::tuple(k_shape_obj), v_shape = py::tuple(v_shape_obj);
    const py::tuple t_shape = py::tuple(t_shape_obj), l_shape = py::tuple(l_shape_obj);
    const py::tuple t_strides = py::tuple(ti.attr("strides"));
    const py::tuple l_strides = py::tuple(li.attr("strides"));
    const int64_t n_pages
        = (static_cast<int64_t>(base.seqlen_kv) + base.block_size - 1) / base.block_size;
    const py::int_ i32_max_py(std::numeric_limits<int>::max());

    bool k_synthetic = (k_shape.size() != 4);
    for(int i = 0; i < 4; ++i)
    {
        int dim = -1;
        if(k_shape.size() == 4 && read_i32_extent(k_shape[i], &dim))
            launch.k_shape[i] = dim;
        else
        {
            launch.k_shape[i] = -1;
            k_synthetic = true;
        }
    }
    bool v_synthetic = (v_shape.size() != 4);
    for(int i = 0; i < 4; ++i)
    {
        int dim = -1;
        if(v_shape.size() == 4 && read_i32_extent(v_shape[i], &dim))
            launch.v_shape[i] = dim;
        else
        {
            launch.v_shape[i] = -1;
            v_synthetic = true;
        }
    }
    launch.k_contiguous = ki.attr("is_contiguous")().cast<bool>();
    launch.v_contiguous = vi.attr("is_contiguous")().cast<bool>();

    bool t_synthetic = (t_shape.size() != 2);
    if(t_shape.size() == 2)
    {
        int rows = -1, cols = -1;
        if(read_i32_extent(t_shape[0], &rows))
            launch.block_tables_rows = rows;
        else
        {
            launch.block_tables_rows = -1;
            t_synthetic = true;
        }
        if(read_i32_extent(t_shape[1], &cols))
            launch.block_tables_cols = cols;
        else
        {
            // An extent > INT32_MAX still satisfies cols >= n_pages so the C
            // validator proceeds to dtype/device/stride checks in Python order.
            launch.block_tables_cols = (py::object(t_shape[1]) >= py::object(py::int_(n_pages)))
                                           ? std::numeric_limits<int>::max()
                                           : -1;
            t_synthetic = true;
        }
    }
    else
    {
        launch.block_tables_rows = -1;
        launch.block_tables_cols = -1;
    }
    if(t_strides.size() == 2)
    {
        launch.block_tables_inner_stride
            = py::object(t_strides[1]).equal(py::object(py::int_(1))) ? 1 : 0;
        // Evaluate Python's exact `shape[1] <= strides[0] <= 0x7FFF_FFFF` in
        // arbitrary precision; an out-of-range row stride becomes -1 so C
        // emits its exact row-stride refusal at the right step.
        if(t_shape.size() == 2 && (py::object(t_shape[1]) <= py::object(t_strides[0]))
           && (py::object(t_strides[0]) <= py::object(i32_max_py)))
            launch.block_table_stride = t_strides[0].cast<int64_t>();
        else
            launch.block_table_stride = -1;
    }
    else
    {
        launch.block_tables_inner_stride = 0;
        launch.block_table_stride = -1;
    }

    bool l_synthetic = (l_shape.size() != 1);
    if(l_shape.size() == 1)
    {
        int len = -1;
        if(read_i32_extent(l_shape[0], &len))
            launch.kv_lens_len = len;
        else
        {
            launch.kv_lens_len = -1;
            l_synthetic = true;
        }
    }
    else
        launch.kv_lens_len = -1;
    launch.kv_lens_inner_stride
        = (!l_strides.empty()
           && py::object(l_strides[l_strides.size() - 1]).equal(py::object(py::int_(1))))
              ? 1
              : 0;

    const auto kd = ki.attr("dtype").cast<std::string>(), vd = vi.attr("dtype").cast<std::string>();
    const auto td = ti.attr("dtype").cast<std::string>(), ld = li.attr("dtype").cast<std::string>();
    launch.k_dtype = kd.c_str();
    launch.v_dtype = vd.c_str();
    launch.block_tables_dtype = td.c_str();
    launch.kv_lens_dtype = ld.c_str();

    auto validate = [&](bool read_contents) {
        if(!rocke_attention_dense_validate_paged_launch(
               &base, &launch, read_contents, reason, sizeof(reason)))
        {
            if(t_synthetic || l_synthetic || k_synthetic || v_synthetic)
            {
                std::string msg(reason);
                bool rewritten = false;
                if(t_synthetic)
                    rewritten = rewrite_shape_tuple(msg, "paged block_tables shape ", t_shape_obj);
                if(!rewritten && l_synthetic)
                    rewritten = rewrite_shape_tuple(msg, "paged kv_lens shape ", l_shape_obj);
                if(!rewritten && k_synthetic)
                    rewritten = rewrite_shape_tuple(msg, "paged k cache shape ", k_shape_obj);
                if(!rewritten && v_synthetic)
                    rewritten = rewrite_shape_tuple(msg, "paged v cache shape ", v_shape_obj);
                if(rewritten)
                    raise_reason(msg.c_str());
            }
            raise_reason(reason);
        }
    };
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
