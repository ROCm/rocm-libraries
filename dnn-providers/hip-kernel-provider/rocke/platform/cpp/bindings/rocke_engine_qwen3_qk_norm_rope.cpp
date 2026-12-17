// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_qk_norm_rope.cpp -- pybind11 binding of the
 * gfx1250 fused QK-norm + RoPE twin (instances/gfx1250/qwen3_qk_norm_rope.cpp).
 * Mirrors rocke/instances/gfx1250/qwen3_qk_norm_rope.py and is routed to by
 * rocke/instances/gfx1250/qwen3_qk_norm_rope_bridge.py.
 *
 * register_qwen3_qk_norm_rope(m) adds
 *   qwen3_qk_norm_rope_{lower_llvm,serialize_ir,verify}(spec: dict, arch)
 *
 * The spec dict carries Qwen3QkNormRopeSpec's fields by name, as the Python
 * objects the dataclass holds (num_heads is required, as in the dataclass; an
 * absent other field keeps the Python default; an unknown key is a TypeError).
 *
 * The binding does not narrow a value to a C type up front. It performs, with
 * the same CPython operations and in the same order, what Python does with each
 * value, so a value Python accepts or refuses is accepted or refused with the
 * same exception type and text:
 *
 *   Qwen3QkNormRopeSpec.__post_init__   membership (==) of dtype; <= and % of
 *                                       head_dim; <= of num_heads; membership
 *                                       of rope_layout           ValueError
 *   build: _require_supported(arch)     ArchTarget.from_gfx      NotImplementedError
 *   build: _dtype_ir                    == against the dtype names
 *   build: head_dim // 2
 *   build: spec.kernel_name()           format() of the counts, str.join of the
 *                                       parts (empty parts dropped), "/" -> "_"
 *   build: const_i32(int(num_heads)), const_i32(int(head_dim)),
 *          const_f32(1.0 / head_dim), const_f32(float(eps)),
 *          const_i32(int(head_dim // 2)), const_i32(int(block_size))
 *   build: range(head_dim)              __index__
 *
 * Only then are the converted values handed to the twin. The twin builds
 * exactly what Python would, with these exceptions, each a NotImplementedError
 * and only for a build Python completes (an earlier Python error always wins):
 *   * num_heads, head_dim or block_size, once converted, is outside a C int;
 *   * the kernel name holds a NUL or is not UTF-8 encodable (a C string).
 * The kernel name Python builds from the values' str() is handed to the twin
 * (rocke_build_qwen3_qk_norm_rope_named_new) unless every field is an exact
 * int / str, where the twin's own naming is used and compared with Python's.
 * block_size is also what Python stores, unchanged, as the kernel attribute
 * max_workgroup_size, and Python's serializer encodes it by type (b:true, f:4.0,
 * s:"4", i:64). serialize_ir sets that attribute on the twin's kernel as a typed
 * attribute before it is serialized (no text is edited); an object the
 * serializer cannot encode is its own ValueError; one it encodes in a way a
 * typed attribute does not print (an int subclass whose format() is not its
 * value, a float whose repr is not the plain one) is a NotImplementedError.
 *
 * A str that is the arch but holds a NUL, and a non-str arch, go through
 * ArchTarget.from_gfx itself for Python's own error.
 *
 * Python's lowering packs the epsilon constant with struct.pack("f"), which
 * raises OverflowError for a value that rounds to infinity; the build, the IR
 * and the verifier are fine. lower_llvm raises the same OverflowError.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_qk_norm_rope.h"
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

bool truth(PyObject* o)
{
    const int r = PyObject_IsTrue(o);
    if(r < 0)
        throw py::error_already_set();
    return r != 0;
}

bool compare(PyObject* a, PyObject* b, int op)
{
    const int r = PyObject_RichCompareBool(a, b, op);
    if(r < 0)
        throw py::error_already_set();
    return r != 0;
}

/* `value in (names...)`: each name == value, as a tuple's `in` does. */
bool member_of(const py::object& value, std::initializer_list<const char*> names)
{
    for(const char* n : names)
    {
        py::str cand(n);
        if(compare(cand.ptr(), value.ptr(), Py_EQ))
            return true;
    }
    return false;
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

/* The Python field defaults. */
struct Fields
{
    py::object num_heads;
    py::object head_dim = py::int_(64);
    py::object dtype = py::str("bf16");
    py::object eps = py::float_(1e-6);
    py::object rope_layout = py::str("half");
    py::object block_size = py::int_(64);
    py::object name = py::str("rocke_gfx1250_qwen3_qk_norm_rope");

    explicit Fields(const py::dict& d)
    {
        size_t recognized = 0;
        auto take = [&](const char* key, py::object& slot) {
            PyObject* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
            if(!v && PyErr_Occurred())
                throw py::error_already_set();
            if(v)
            {
                ++recognized;
                slot = py::reinterpret_borrow<py::object>(v);
            }
            return v != nullptr;
        };
        if(!take("num_heads", num_heads))
            throw py::type_error("missing required field num_heads of Qwen3QkNormRopeSpec");
        take("head_dim", head_dim);
        take("dtype", dtype);
        take("eps", eps);
        take("rope_layout", rope_layout);
        take("block_size", block_size);
        take("name", name);
        if(recognized != d.size())
            throw py::type_error("unexpected field in Qwen3QkNormRopeSpec");
    }
};

/* Qwen3QkNormRopeSpec.__post_init__ */
void post_init(const Fields& f)
{
    if(!member_of(f.dtype, {"fp16", "f16", "bf16"}))
        throw py::value_error("dtype must be fp16/bf16");
    py::int_ zero(0), two(2);
    if(compare(f.head_dim.ptr(), zero.ptr(), Py_LE)
       || compare(steal(PyNumber_Remainder(f.head_dim.ptr(), two.ptr())).ptr(), zero.ptr(), Py_NE))
        throw py::value_error("head_dim must be positive and even");
    if(compare(f.num_heads.ptr(), zero.ptr(), Py_LE))
        throw py::value_error("num_heads must be positive");
    if(!member_of(f.rope_layout, {"half", "interleaved"}))
        throw py::value_error("rope_layout must be 'half' or 'interleaved'");
}

/* build_qwen3_qk_norm_rope's `_require_supported(arch)`. */
void require_arch(const py::object& arch)
{
    if(PyUnicode_Check(arch.ptr()))
    {
        Py_ssize_t n = 0;
        const char* p = PyUnicode_AsUTF8AndSize(arch.ptr(), &n);
        if(p && std::strlen(p) == static_cast<size_t>(n))
        {
            /* sized from the arch: the unknown-arch text repr-escapes it twice */
            std::vector<char> reason(rocke_unknown_arch_reason_cap(p), '\0');
            if(!rocke_qwen3_qk_norm_rope_arch_supported(p, reason.data(), reason.size()))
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

/* The kernel name Python builds: kernel_name_join(name, f"h{num_heads}",
 * f"d{head_dim}", dtype, rope_layout). */
py::object python_kernel_name(const Fields& f)
{
    py::str empty("");
    auto fmt = [&](const char* prefix, const py::object& v) {
        py::object s = steal(PyObject_Format(v.ptr(), empty.ptr()));
        return steal(PyUnicode_Concat(py::str(prefix).ptr(), s.ptr()));
    };
    py::object h = fmt("h", f.num_heads);
    py::object d = fmt("d", f.head_dim);
    py::list parts;
    for(const py::object& p : {f.name, h, d, f.dtype, f.rope_layout})
        if(truth(p.ptr()))
            parts.append(p);
    py::object joined = steal(PyUnicode_Join(py::str("_").ptr(), parts.ptr()));
    return steal(PyUnicode_Replace(joined.ptr(), py::str("/").ptr(), py::str("_").ptr(), -1));
}

/* Everything one build needs, after Python's own conversions. */
struct Prepared
{
    rocke_qwen3_qk_norm_rope_spec_t spec = rocke_qwen3_qk_norm_rope_spec_default();
    std::string dtype;
    std::string rope_layout;
    std::string name; /* spec.name, when faithful */
    std::string kernel_name; /* Python's kernel name (UTF-8) */
    bool faithful = false;
    bool eps_overflows = false;
    py::object block_size; /* the object Python stores as the kernel attribute */
    /* How Python's serializer encodes that object: a typed attribute for the
     * twin (attr_typed), a refusal when the encoding is not one a typed
     * attribute prints (attr_refusal), or an object it cannot encode at all
     * (attr_unencodable: its ValueError, raised when serializing). */
    bool attr_typed = false;
    bool attr_unencodable = false;
    std::string attr_refusal;
    std::string attr_s;
    rocke_qwen3_qk_norm_rope_block_attr_t attr{};
};

/* Python's `_encode_attr_value` of block_size, as a typed attribute. */
void describe_block_attr(const py::object& v, Prepared& p)
{
    PyObject* o = v.ptr();
    p.block_size = v;
    if(PyLong_CheckExact(o))
        return; /* an int attribute, the default */
    py::str empty("");
    if(PyBool_Check(o))
    {
        p.attr_typed = true;
        p.attr.kind = ROCKE_QWEN3_QK_NORM_ROPE_ATTR_BOOL;
        p.attr.i = (o == Py_True) ? 1 : 0;
    }
    else if(PyLong_Check(o))
    {
        /* f"i:{v}" prints format(v): an int that formats as itself is an int. */
        const std::string shown = steal(PyObject_Format(o, empty.ptr())).cast<std::string>();
        const std::string plain = std::to_string(p.spec.block_size);
        if(shown != plain)
            p.attr_refusal = "block_size is serialized as i:" + shown + ", not as an int";
        p.attr_typed = true;
        p.attr.kind = ROCKE_QWEN3_QK_NORM_ROPE_ATTR_INT;
        p.attr.i = p.spec.block_size;
    }
    else if(PyFloat_Check(o))
    {
        /* f:{repr(v)}: a float whose repr is the plain float's repr. */
        const double x = PyFloat_AsDouble(o);
        const std::string shown = steal(PyObject_Repr(o)).cast<std::string>();
        const std::string plain = steal(PyObject_Repr(py::float_(x).ptr())).cast<std::string>();
        if(shown != plain)
            p.attr_refusal = "block_size is serialized as f:" + shown + ", not as a float";
        p.attr_typed = true;
        p.attr.kind = ROCKE_QWEN3_QK_NORM_ROPE_ATTR_FLOAT;
        p.attr.f = x;
    }
    else if(PyUnicode_Check(o))
    {
        Py_ssize_t n = 0;
        const char* u = PyUnicode_AsUTF8AndSize(o, &n);
        if(!u)
        {
            PyErr_Clear();
            p.attr_refusal = "block_size is not UTF-8 encodable; a C string cannot carry it";
        }
        else if(std::strlen(u) != static_cast<size_t>(n))
            p.attr_refusal = "block_size holds a NUL; a C string cannot carry it";
        else
            p.attr_s.assign(u, static_cast<size_t>(n));
        p.attr_typed = true;
        p.attr.kind = ROCKE_QWEN3_QK_NORM_ROPE_ATTR_STR;
    }
    else
        p.attr_unencodable = true;
}

Prepared prepare(const py::dict& d, const py::object& arch)
{
    Fields f(d);
    post_init(f);
    require_arch(arch);

    /* _dtype_ir */
    const char* dtype_c = nullptr;
    if(member_of(f.dtype, {"fp16"}) || member_of(f.dtype, {"f16"}))
        dtype_c = "fp16";
    else if(member_of(f.dtype, {"bf16"}))
        dtype_c = "bf16";
    else
        throw py::value_error("unsupported dtype " + py::repr(f.dtype).cast<std::string>()
                              + " (expected fp16/bf16)");

    py::object half = steal(PyNumber_FloorDivide(f.head_dim.ptr(), py::int_(2).ptr()));
    py::object kname = python_kernel_name(f);

    py::object nh = to_int(f.num_heads);
    py::object hd = to_int(f.head_dim);
    py::float_ one(1.0);
    py::object inv
        = steal(PyNumber_Float(steal(PyNumber_TrueDivide(one.ptr(), f.head_dim.ptr())).ptr()));
    (void)inv;
    (void)hd;
    py::object eps = steal(PyNumber_Float(f.eps.ptr()));
    py::object half_i = to_int(half);
    (void)half_i;
    py::object bs = to_int(f.block_size);
    py::object hd_idx = steal(PyNumber_Index(f.head_dim.ptr())); /* range(head_dim) */

    Prepared p;
    int n = 0;
    if(!fits_c_int(nh, n))
        not_implemented("num_heads " + py::str(nh).cast<std::string>() + " does not fit a C int");
    p.spec.num_heads = n;
    if(!fits_c_int(hd_idx, n))
        not_implemented("head_dim " + py::str(hd_idx).cast<std::string>()
                        + " does not fit a C int");
    p.spec.head_dim = n;
    if(!fits_c_int(bs, n))
        not_implemented("block_size " + py::str(bs).cast<std::string>() + " does not fit a C int");
    p.spec.block_size = n;
    describe_block_attr(f.block_size, p);
    p.attr.s = p.attr_s.c_str();
    p.spec.eps = PyFloat_AsDouble(eps.ptr());
    {
        const double x = p.spec.eps;
        p.eps_overflows = std::isinf(static_cast<float>(x)) && !std::isinf(x);
    }
    p.spec.dtype = dtype_c;
    p.rope_layout = member_of(f.rope_layout, {"interleaved"}) ? "interleaved" : "half";
    p.spec.rope_layout = p.rope_layout.c_str();

    Py_ssize_t len = 0;
    const char* kn = PyUnicode_AsUTF8AndSize(kname.ptr(), &len);
    if(!kn)
    {
        PyErr_Clear();
        not_implemented("the kernel name is not UTF-8 encodable; a C string cannot carry it");
    }
    if(std::strlen(kn) != static_cast<size_t>(len))
        not_implemented("the kernel name holds a NUL; a C string cannot carry it");
    p.kernel_name.assign(kn, static_cast<size_t>(len));

    /* The twin names the kernel itself when every field is an exact int / str:
     * its own naming then runs and is checked against Python's. */
    const bool exact = PyLong_CheckExact(f.num_heads.ptr()) && PyLong_CheckExact(f.head_dim.ptr())
                       && PyUnicode_CheckExact(f.dtype.ptr())
                       && PyUnicode_CheckExact(f.rope_layout.ptr())
                       && (f.name.is_none() || PyUnicode_CheckExact(f.name.ptr()));
    if(exact)
    {
        if(f.name.is_none())
            p.spec.name = nullptr;
        else
        {
            p.name = f.name.cast<std::string>();
            p.spec.name = p.name.c_str();
        }
        p.dtype = f.dtype.cast<std::string>();
        p.spec.dtype = p.dtype.c_str();
        p.rope_layout = f.rope_layout.cast<std::string>();
        p.spec.rope_layout = p.rope_layout.c_str();
        p.faithful = true;
    }
    else
        p.spec.name = nullptr; /* the named entry never reads it */
    return p;
}

/* Build the kernel and hand it to `consume`. */
template <typename Consume>
auto with_kernel(const py::dict& d,
                 const py::object& arch_obj,
                 const char* fn,
                 bool serializing,
                 Consume consume)
{
    Prepared p = prepare(d, arch_obj);
    /* Only Python's serializer reads the attribute's type: it raises ValueError
     * for an object it cannot encode, after the build succeeded. */
    if(serializing && p.attr_unencodable)
    {
        py::module_::import("rocke.core.ir_serialize").attr("_encode_attr_value")(p.block_size);
        not_implemented("block_size is an object the serializer encodes");
    }
    if(serializing && !p.attr_refusal.empty())
        not_implemented(p.attr_refusal);
    const bool typed = serializing && p.attr_typed;
    std::string arch = py::str(arch_obj).cast<std::string>();
    if(p.faithful)
    {
        std::vector<char> own(p.kernel_name.size() + 64, '\0');
        if(rocke_qwen3_qk_norm_rope_spec_kernel_name(&p.spec, own.data(), own.size()) != ROCKE_OK
           || p.kernel_name != own.data())
            throw std::runtime_error(std::string(fn)
                                     + ": the twin's kernel name differs from Python's");
    }
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k
        = (p.faithful && !typed)
              ? rocke_build_qwen3_qk_norm_rope_new(&b, &p.spec, arch.c_str())
              : rocke_build_qwen3_qk_norm_rope_named_new(
                    &b, &p.spec, arch.c_str(), p.kernel_name.c_str(), typed ? &p.attr : nullptr);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, p, arch);
}

std::string lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_qk_norm_rope_lower_llvm";
    return with_kernel(
        d, arch, fn, false, [&](rocke_kernel_def_t* k, const Prepared& p, const std::string& a) {
            if(p.eps_overflows)
            {
                /* Python lowers the f32 constant with struct.pack("f", eps). */
                PyErr_SetString(PyExc_OverflowError, "float too large to pack with f format");
                throw py::error_already_set();
            }
            char* ll = nullptr;
            char err[ROCKE_ERR_MSG_CAP] = {};
            const auto status = rocke_lower_kernel_to_llvm_ex(
                k, resolve_python_llvm_flavor(), a.c_str(), &ll, err, sizeof(err));
            return rocke_bind::take_lowered(status, ll, err, fn);
        });
}

std::string serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.qwen3_qk_norm_rope_serialize_ir";
    return with_kernel(
        d, arch, fn, true, [&](rocke_kernel_def_t* k, const Prepared&, const std::string&) {
            /* The typed block_size attribute was set at the build. */
            return rocke_bind::serialize_kernel(k, fn);
        });
}

std::vector<std::string> verify(const py::dict& d, const py::object& arch)
{
    return with_kernel(d,
                       arch,
                       "rocke_engine.qwen3_qk_norm_rope_verify",
                       false,
                       [](rocke_kernel_def_t* k, const Prepared&, const std::string&) {
                           return rocke_bind::verify_kernel(k);
                       });
}

} // namespace

void register_qwen3_qk_norm_rope(py::module_& m)
{
    m.def("qwen3_qk_norm_rope_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_qk_norm_rope_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_qk_norm_rope_verify", &verify, py::arg("spec"), py::arg("arch"));
}
