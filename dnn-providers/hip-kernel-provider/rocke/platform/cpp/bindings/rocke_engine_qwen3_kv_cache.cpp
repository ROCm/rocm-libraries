// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_kv_cache.cpp -- pybind11 binding of the gfx1250
 * Qwen3 KV-cache twin (instances/gfx1250/qwen3_kv_cache.cpp): the dequant smoke
 * kernel and the append + RoPE kernel. Mirrors
 * rocke/instances/gfx1250/qwen3_kv_cache.py and is routed to by
 * rocke/instances/gfx1250/qwen3_kv_cache_bridge.py.
 *
 * register_qwen3_kv_cache(m) adds, for each builder,
 *   qwen3_kv_dequant_{lower_llvm,serialize_ir,verify}(spec: dict, arch)
 *   qwen3_kv_append_rope_{lower_llvm,serialize_ir,verify}(spec: dict, arch)
 *
 * The spec dict carries the fields of Qwen3KvDequantSpec / Qwen3KvAppendRopeSpec
 * by name, as the Python objects the dataclass holds (kv_storage_dtype of the
 * dequant spec is required, as in the dataclass; an absent other field keeps the
 * Python default; an unknown key is a TypeError).
 *
 * The binding does not narrow a value to a C type up front. It performs, with
 * the same CPython operations and in the same order, what Python does with each
 * value, so a value Python accepts or refuses is accepted or refused with the
 * same exception type and text:
 *
 *   Qwen3KvDequantSpec.__post_init__    membership (`in` a tuple) of the two
 *                                       dtypes; `head_dim != 64`        ValueError
 *   Qwen3KvAppendRopeSpec.__post_init__ membership of the two dtypes;
 *                                       `head_dim != 64 or block_size != 16`
 *                                                                       ValueError
 *   build: _require_gfx1250(arch)       ArchTarget.from_gfx             NotImplementedError
 *   build: _dtype_ir                    `==` against the dtype names
 *   build: spec.kernel_name()           format() of the head_dim / block_size /
 *                                       num_kv_heads / kv dtype, the truth of
 *                                       use_rope, the truth of every part,
 *                                       str.join (a truthy non-str is a
 *                                       TypeError), "/" -> "_"
 *   append build: const_i32(...)        int() of block_size, num_kv_heads,
 *                                       head_dim, head_dim // 2 and of the two
 *                                       strides block_size * num_kv_heads *
 *                                       head_dim and num_kv_heads * head_dim
 *                                       (Python arithmetic on the objects)
 *   append build: _quantize_for_kv_store `== "bf16"`, then the quantizer's own
 *                                       _canon lookup for the other two dtypes
 *   dequant build: the fp8 / bf8 branch `== "fp8e4m3"`
 *
 * Only then are the converted values handed to the twin. When every field is an
 * exact int / str / bool the twin's own derivation runs (the generated entries
 * rocke_build_qwen3_kv_*_new) and its kernel name is compared with Python's;
 * otherwise the hand-added `_planned_new` entries take, in a plan, everything
 * Python derived from the field objects: the kernel name, the integers
 * (append) and the outcome of each dtype test (the IR type names `_dtype_ir`
 * resolved, the fp8 branch of the dequant, `== "bf16"`, the quantizer's
 * canonical name and `!= "bf16"` of the append). The twin therefore builds
 * what Python builds even for a dtype object whose equality tests disagree.
 *
 * The twin builds exactly what Python would, with these exceptions, each a
 * NotImplementedError and only for a build Python completes (an earlier Python
 * error always wins):
 *   * an integer the build derives (block_size, num_kv_heads, head_dim,
 *     head_dim // 2, either stride), once converted, is outside a C int;
 *   * the kernel name holds a NUL or is not UTF-8 encodable (a C string).
 *
 * A str that is the arch but holds a NUL, and a non-str arch, go through
 * ArchTarget.from_gfx itself for Python's own error.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_kv_cache.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

/* ---- thin CPython helpers: a failed call re-raises its own exception ---- */

py::object steal(PyObject* p)
{
    if(!p)
        throw py::error_already_set();
    return py::reinterpret_steal<py::object>(p);
}

bool truth(const py::object& o)
{
    const int r = PyObject_IsTrue(o.ptr());
    if(r < 0)
        throw py::error_already_set();
    return r != 0;
}

/* `a <op> b` as a Python expression, then its truth. */
bool compare(const py::object& a, const py::object& b, int op)
{
    py::object r = steal(PyObject_RichCompare(a.ptr(), b.ptr(), op));
    return truth(r);
}

/* `value == name` (value on the left, as the builders write it). */
bool eq_name(const py::object& value, const char* name)
{
    return compare(value, py::str(name), Py_EQ);
}

/* `value in (names...)`: the tuple's own membership test. */
bool member_of(const py::object& value, std::initializer_list<const char*> names)
{
    PyObject* tuple = PyTuple_New(static_cast<Py_ssize_t>(names.size()));
    if(!tuple)
        throw py::error_already_set();
    py::object owner = py::reinterpret_steal<py::object>(tuple);
    Py_ssize_t i = 0;
    for(const char* n : names)
        PyTuple_SET_ITEM(tuple, i++, py::str(n).release().ptr());
    const int r = PySequence_Contains(tuple, value.ptr());
    if(r < 0)
        throw py::error_already_set();
    return r != 0;
}

/* Python `int(v)`. */
py::object to_int(const py::object& v)
{
    return steal(PyNumber_Long(v.ptr()));
}

/* The C int a Python int holds, or false when it is outside a C int. */
bool fits_c_int(const py::object& v, int& out)
{
    int overflow = 0;
    const long long n = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if(n == -1 && PyErr_Occurred())
        throw py::error_already_set();
    if(overflow != 0 || n < INT32_MIN || n > INT32_MAX)
        return false;
    out = static_cast<int>(n);
    return true;
}

[[noreturn]] void not_implemented(const std::string& message)
{
    rocke_bind::refuse_not_implemented(message);
}

/* A converted integer as a C int, or the documented carry limit. */
int carried_int(const char* what, const py::object& v)
{
    int n = 0;
    if(!fits_c_int(v, n))
        not_implemented(std::string(what) + " " + py::str(v).cast<std::string>()
                        + " does not fit a C int");
    return n;
}

py::object binary(PyObject* (*op)(PyObject*, PyObject*), const py::object& a, const py::object& b)
{
    return steal(op(a.ptr(), b.ptr()));
}

/* The fields of a spec dict, by name, as the objects it holds. */
struct FieldReader
{
    const py::dict& d;
    const char* owner;
    size_t recognized = 0;

    bool take(const char* key, py::object& slot)
    {
        PyObject* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
        if(!v && PyErr_Occurred())
            throw py::error_already_set();
        if(v)
        {
            ++recognized;
            slot = py::reinterpret_borrow<py::object>(v);
        }
        return v != nullptr;
    }
    void require(const char* key, py::object& slot)
    {
        if(!take(key, slot))
            throw py::type_error(std::string("missing required field ") + key + " of " + owner);
    }
    void done() const
    {
        if(recognized != d.size())
            throw py::type_error(std::string("unexpected field in ") + owner);
    }
};

/* build's `_require_gfx1250(arch)`. */
void require_arch(const py::object& arch)
{
    if(PyUnicode_Check(arch.ptr()))
    {
        Py_ssize_t n = 0;
        const char* p = PyUnicode_AsUTF8AndSize(arch.ptr(), &n);
        if(p && std::strlen(p) == static_cast<size_t>(n))
        {
            /* The reason embeds the arch (twice, escaped): size it from the arch. */
            std::vector<char> reason(rocke_unknown_arch_reason_cap(p), '\0');
            if(!rocke_qwen3_kv_cache_arch_supported(p, reason.data(), reason.size()))
                not_implemented(reason.data());
            return;
        }
        PyErr_Clear();
    }
    /* A non-str arch, or a str a C string cannot hold: Python's own lookup. */
    py::object target = py::module_::import("rocke.core.arch").attr("ArchTarget");
    try
    {
        target.attr("from_gfx")(arch);
    }
    catch(py::error_already_set& e)
    {
        if(e.matches(PyExc_KeyError))
            not_implemented(py::str(e.value()).cast<std::string>());
        throw;
    }
    not_implemented("arch must be a str");
}

/* `_dtype_ir(dtype)`: the first of the four names `dtype == name` holds for. */
const char* dtype_ir_name(const py::object& dtype)
{
    static const char* const names[] = {"fp16", "bf16", "fp8e4m3", "bf8e5m2"};
    for(const char* n : names)
        if(eq_name(dtype, n))
            return n;
    throw py::value_error("unsupported dtype " + py::repr(dtype).cast<std::string>());
}

/* f"{prefix}{value}": format() of the value, as an f-string does. */
py::object fmt_prefixed(const char* prefix, const py::object& v)
{
    py::str empty("");
    py::object s = steal(PyObject_Format(v.ptr(), empty.ptr()));
    return steal(PyUnicode_Concat(py::str(prefix).ptr(), s.ptr()));
}

/* kernel_name_join(prefix, *parts): the truthy items joined by "_", then "/"
 * becomes "_". `items` is (prefix, *parts). */
py::object join_kernel_name(const std::vector<py::object>& items)
{
    py::list parts;
    for(const py::object& p : items)
        if(truth(p))
            parts.append(p);
    py::object joined = steal(PyUnicode_Join(py::str("_").ptr(), parts.ptr()));
    return steal(PyUnicode_Replace(joined.ptr(), py::str("/").ptr(), py::str("_").ptr(), -1));
}

/* The kernel name as UTF-8 bytes, or the carry limit. */
std::string kernel_name_bytes(const py::object& kname)
{
    Py_ssize_t len = 0;
    const char* kn = PyUnicode_AsUTF8AndSize(kname.ptr(), &len);
    if(!kn)
    {
        PyErr_Clear();
        not_implemented("the kernel name is not UTF-8 encodable; a C string cannot carry it");
    }
    if(std::strlen(kn) != static_cast<size_t>(len))
        not_implemented("the kernel name holds a NUL; a C string cannot carry it");
    return std::string(kn, static_cast<size_t>(len));
}

bool exact_str_or_none(const py::object& o)
{
    return o.is_none() || PyUnicode_CheckExact(o.ptr());
}

/* What a prepared build is handed to the twin with. The pointers into the
 * strings are set by bind(), once the object is where it stays. */
template <typename Spec, typename Plan>
struct Prepared
{
    Spec spec{};
    Plan plan{};
    std::string name; /* spec.name, when faithful */
    bool has_name = false;
    std::string kernel_name; /* Python's kernel name (UTF-8) */
    bool faithful = false;

    void bind()
    {
        plan.kernel_name = kernel_name.c_str();
        spec.name = has_name ? name.c_str() : nullptr;
    }
};

/* ------------------------------ dequant ------------------------------- */

using DequantPrep
    = Prepared<rocke_qwen3_kv_cache_dequant_spec_t, rocke_qwen3_kv_cache_dequant_plan_t>;

struct DequantFields
{
    py::object kv_storage_dtype;
    py::object output_dtype = py::str("bf16");
    py::object head_dim = py::int_(64);
    py::object name = py::str("rocke_gfx1250_qwen3_kv_dequant");

    explicit DequantFields(const py::dict& d)
    {
        FieldReader r{d, "Qwen3KvDequantSpec"};
        r.require("kv_storage_dtype", kv_storage_dtype);
        r.take("output_dtype", output_dtype);
        r.take("head_dim", head_dim);
        r.take("name", name);
        r.done();
    }
};

/* Qwen3KvDequantSpec.__post_init__ */
void dequant_post_init(const DequantFields& f)
{
    if(!member_of(f.kv_storage_dtype, {"fp8e4m3", "bf8e5m2"}))
        throw py::value_error("kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'");
    if(!member_of(f.output_dtype, {"fp16", "bf16"}))
        throw py::value_error("output_dtype must be 'fp16' or 'bf16'");
    if(compare(f.head_dim, py::int_(64), Py_NE))
        throw py::value_error("Qwen3-30B-A3B head_dim must be 64");
}

DequantPrep prepare_dequant(const py::dict& d, const py::object& arch)
{
    DequantFields f(d);
    dequant_post_init(f);
    require_arch(arch);

    /* build: _dtype_ir of the storage and the output dtype */
    const char* storage = dtype_ir_name(f.kv_storage_dtype);
    const char* output = dtype_ir_name(f.output_dtype);

    /* build: spec.kernel_name() */
    py::object head = fmt_prefixed("d", f.head_dim);
    py::object kname = join_kernel_name({f.name, head, f.kv_storage_dtype, f.output_dtype});

    /* build: the fp8 / bf8 branch */
    const bool fp8_branch = eq_name(f.kv_storage_dtype, "fp8e4m3");

    DequantPrep p;
    p.kernel_name = kernel_name_bytes(kname);
    p.spec = rocke_qwen3_kv_cache_dequant_spec_default();
    p.spec.kv_storage_dtype = storage;
    p.spec.output_dtype = output;
    p.spec.head_dim = 64; /* validated */
    p.plan.fp8_branch = fp8_branch;

    /* The twin names the kernel itself when every field is an exact int / str:
     * its own naming then runs and is checked against Python's. */
    if(PyUnicode_CheckExact(f.kv_storage_dtype.ptr()) && PyUnicode_CheckExact(f.output_dtype.ptr())
       && PyLong_CheckExact(f.head_dim.ptr()) && exact_str_or_none(f.name))
    {
        if(!f.name.is_none())
        {
            p.name = f.name.cast<std::string>();
            p.has_name = true;
        }
        p.faithful = true;
    }
    return p;
}

/* ------------------------------ append -------------------------------- */

using AppendPrep
    = Prepared<rocke_qwen3_kv_cache_append_rope_spec_t, rocke_qwen3_kv_cache_append_rope_plan_t>;

struct AppendFields
{
    py::object input_dtype = py::str("bf16");
    py::object kv_storage_dtype = py::str("bf16");
    py::object head_dim = py::int_(64);
    py::object block_size = py::int_(16);
    py::object num_kv_heads = py::int_(4);
    py::object use_rope = py::bool_(true);
    py::object name = py::str("rocke_gfx1250_qwen3_kv_append_rope");

    explicit AppendFields(const py::dict& d)
    {
        FieldReader r{d, "Qwen3KvAppendRopeSpec"};
        r.take("input_dtype", input_dtype);
        r.take("kv_storage_dtype", kv_storage_dtype);
        r.take("head_dim", head_dim);
        r.take("block_size", block_size);
        r.take("num_kv_heads", num_kv_heads);
        r.take("use_rope", use_rope);
        r.take("name", name);
        r.done();
    }
};

/* Qwen3KvAppendRopeSpec.__post_init__ */
void append_post_init(const AppendFields& f)
{
    if(!member_of(f.input_dtype, {"fp16", "bf16"}))
        throw py::value_error("input_dtype must be 'fp16' or 'bf16'");
    if(!member_of(f.kv_storage_dtype, {"bf16", "fp8e4m3", "bf8e5m2"}))
        throw py::value_error("kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2");
    if(compare(f.head_dim, py::int_(64), Py_NE) || compare(f.block_size, py::int_(16), Py_NE))
        throw py::value_error("Qwen3-30B-A3B KV scaffold is fixed at d64 block16");
}

/* The quantizer's canonical dtype names are the values of its alias table. */
const char* canonical_quant_name(const std::string& canon)
{
    for(const char* n : {"i8", "fp8e4m3", "bf8e5m2"})
        if(canon == n)
            return n;
    throw std::runtime_error("the quantizer returned the dtype name '" + canon + "'");
}

AppendPrep prepare_append(const py::dict& d, const py::object& arch)
{
    AppendFields f(d);
    append_post_init(f);
    require_arch(arch);

    /* build: _dtype_ir of the input and the storage dtype */
    const char* input = dtype_ir_name(f.input_dtype);
    const char* storage = dtype_ir_name(f.kv_storage_dtype);

    /* build: spec.kernel_name(): the arguments, then the join. */
    py::object head = fmt_prefixed("d", f.head_dim);
    py::object block = fmt_prefixed("b", f.block_size);
    py::object heads = fmt_prefixed("kvh", f.num_kv_heads);
    py::object kv = fmt_prefixed("kv", f.kv_storage_dtype);
    py::str rope_part(truth(f.use_rope) ? "rope" : "");
    py::object kname = join_kernel_name({f.name, head, block, heads, f.input_dtype, kv, rope_part});

    /* build: the integers, in the order the build converts them. */
    py::object block_a = to_int(f.block_size); /* logical_block */
    py::object block_b = to_int(f.block_size); /* token_in_block */
    py::object heads_a = to_int(f.num_kv_heads); /* in_base */
    py::object head_a = to_int(f.head_dim);
    const bool rope = truth(f.use_rope);
    py::object half_i;
    if(rope)
    {
        to_int(f.num_kv_heads); /* even_idx */
        to_int(f.head_dim);
        py::object half = binary(PyNumber_FloorDivide, f.head_dim, py::int_(2));
        half_i = to_int(half); /* trig_idx */
    }
    /* PagedKvDescriptor(stride_0=block_size * num_kv_heads * head_dim, ...) */
    py::object stride_0 = binary(
        PyNumber_Multiply, binary(PyNumber_Multiply, f.block_size, f.num_kv_heads), f.head_dim);
    py::object stride_1 = binary(PyNumber_Multiply, f.num_kv_heads, f.head_dim);
    py::object stride_0_i = to_int(stride_0); /* offset(): const_i32(stride_0..2) */
    py::object stride_1_i = to_int(stride_1);
    to_int(f.head_dim);

    /* build: _quantize_for_kv_store, for the key and then the value: `== "bf16"`,
     * then the quantizer's _canon of the other dtypes; and the store's `!=`. */
    const bool bf16_branch = eq_name(f.kv_storage_dtype, "bf16");
    const char* quant = "bf16";
    if(!bf16_branch)
    {
        const std::string canon = py::module_::import("rocke.helpers.quant")
                                      .attr("_canon")(f.kv_storage_dtype)
                                      .cast<std::string>();
        quant = canonical_quant_name(canon);
    }
    const bool not_bf16 = compare(f.kv_storage_dtype, py::str("bf16"), Py_NE); /* store_align */

    /* The twin carries C ints. */
    AppendPrep p;
    p.plan.block_size = carried_int("block_size", block_a);
    (void)block_b;
    p.plan.num_kv_heads = carried_int("num_kv_heads", heads_a);
    p.plan.head_dim = carried_int("head_dim", head_a);
    p.plan.half_head_dim = rope ? carried_int("head_dim // 2", half_i) : 0;
    p.plan.stride_0 = carried_int("the stride block_size * num_kv_heads * head_dim", stride_0_i);
    p.plan.stride_1 = carried_int("the stride num_kv_heads * head_dim", stride_1_i);
    p.plan.bf16_branch = bf16_branch;
    p.plan.quant_dtype = quant;
    p.plan.not_bf16 = not_bf16;

    p.kernel_name = kernel_name_bytes(kname);
    p.spec = rocke_qwen3_kv_cache_append_rope_spec_default();
    p.spec.input_dtype = input;
    p.spec.kv_storage_dtype = storage;
    p.spec.head_dim = 64; /* validated */
    p.spec.block_size = 16; /* validated */
    p.spec.num_kv_heads = p.plan.num_kv_heads;
    p.spec.use_rope = rope;

    /* The twin names the kernel and derives the integers itself when every field
     * is an exact int / str / bool: its own derivation then runs and its name is
     * checked against Python's. */
    if(PyUnicode_CheckExact(f.input_dtype.ptr()) && PyUnicode_CheckExact(f.kv_storage_dtype.ptr())
       && PyLong_CheckExact(f.head_dim.ptr()) && PyLong_CheckExact(f.block_size.ptr())
       && PyLong_CheckExact(f.num_kv_heads.ptr()) && PyBool_Check(f.use_rope.ptr())
       && exact_str_or_none(f.name))
    {
        if(!f.name.is_none())
        {
            p.name = f.name.cast<std::string>();
            p.has_name = true;
        }
        p.faithful = true;
    }
    return p;
}

/* ------------------------------ plumbing ------------------------------ */

[[noreturn]] void builder_failed(rocke_ir_builder_t* b, const char* fn)
{
    const char* err = rocke_ir_builder_error(b);
    if(rocke_ir_builder_status(b) == ROCKE_ERR_VALUE)
        throw py::value_error(err ? err : "invalid spec");
    throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
}

/* Build the kernel of `prep` and hand it to `consume`. */
template <typename Consume>
auto with_dequant(const py::dict& d, const py::object& arch_obj, const char* fn, Consume consume)
{
    DequantPrep p = prepare_dequant(d, arch_obj);
    p.bind();
    const std::string arch = py::str(arch_obj).cast<std::string>();
    if(p.faithful)
    {
        std::vector<char> own(p.kernel_name.size() + 64, '\0');
        if(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&p.spec, own.data(), own.size())
               != ROCKE_OK
           || p.kernel_name != own.data())
            throw std::runtime_error(std::string(fn)
                                     + ": the twin's kernel name differs from Python's");
    }
    rocke_ir_builder_t b;
    std::memset(&b, 0, sizeof b);
    rocke_kernel_def_t* k
        = p.faithful
              ? rocke_build_qwen3_kv_dequant_smoke_new(&b, &p.spec, arch.c_str())
              : rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &p.spec, arch.c_str(), &p.plan);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
        builder_failed(&b, fn);
    return consume(k, arch);
}

template <typename Consume>
auto with_append(const py::dict& d, const py::object& arch_obj, const char* fn, Consume consume)
{
    AppendPrep p = prepare_append(d, arch_obj);
    p.bind();
    const std::string arch = py::str(arch_obj).cast<std::string>();
    if(p.faithful)
    {
        std::vector<char> own(p.kernel_name.size() + 64, '\0');
        if(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&p.spec, own.data(), own.size())
               != ROCKE_OK
           || p.kernel_name != own.data())
            throw std::runtime_error(std::string(fn)
                                     + ": the twin's kernel name differs from Python's");
    }
    rocke_ir_builder_t b;
    std::memset(&b, 0, sizeof b);
    rocke_kernel_def_t* k
        = p.faithful
              ? rocke_build_qwen3_kv_append_rope_new(&b, &p.spec, arch.c_str())
              : rocke_build_qwen3_kv_append_rope_planned_new(&b, &p.spec, arch.c_str(), &p.plan);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
        builder_failed(&b, fn);
    return consume(k, arch);
}

std::string lower(rocke_kernel_def_t* k, const std::string& arch, const char* fn)
{
    char* ll = nullptr;
    char err[ROCKE_ERR_MSG_CAP] = {};
    const auto status = rocke_lower_kernel_to_llvm_ex(
        k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
    return rocke_bind::take_lowered(status, ll, err, fn);
}

std::string dequant_lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_kv_dequant_lower_llvm";
    return with_dequant(
        d, arch, fn, [&](rocke_kernel_def_t* k, const std::string& a) { return lower(k, a, fn); });
}

std::string dequant_serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_kv_dequant_serialize_ir";
    return with_dequant(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> dequant_verify(const py::dict& d, const py::object& arch)
{
    return with_dequant(
        d,
        arch,
        "rocke_engine.qwen3_kv_dequant_verify",
        [](rocke_kernel_def_t* k, const std::string&) { return rocke_bind::verify_kernel(k); });
}

std::string append_lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_kv_append_rope_lower_llvm";
    return with_append(
        d, arch, fn, [&](rocke_kernel_def_t* k, const std::string& a) { return lower(k, a, fn); });
}

std::string append_serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_kv_append_rope_serialize_ir";
    return with_append(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> append_verify(const py::dict& d, const py::object& arch)
{
    return with_append(
        d,
        arch,
        "rocke_engine.qwen3_kv_append_rope_verify",
        [](rocke_kernel_def_t* k, const std::string&) { return rocke_bind::verify_kernel(k); });
}

} // namespace

void register_qwen3_kv_cache(py::module_& m)
{
    m.def("qwen3_kv_dequant_lower_llvm", &dequant_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_kv_dequant_serialize_ir", &dequant_serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_kv_dequant_verify", &dequant_verify, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_kv_append_rope_lower_llvm", &append_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_kv_append_rope_serialize_ir",
          &append_serialize_ir,
          py::arg("spec"),
          py::arg("arch"));
    m.def("qwen3_kv_append_rope_verify", &append_verify, py::arg("spec"), py::arg("arch"));
}
