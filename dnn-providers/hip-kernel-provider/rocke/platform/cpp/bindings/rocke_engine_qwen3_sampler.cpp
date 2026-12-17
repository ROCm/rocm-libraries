// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_qwen3_sampler.cpp -- pybind11 bindings for the gfx1250
 * greedy sampler (rocke/instances/gfx1250/qwen3_sampler.py). Bound from its own
 * translation unit (registered by register_qwen3_sampler()).
 *
 *   qwen3_greedy_sampler_lower_llvm(spec, arch)    -> str (.ll)
 *   qwen3_greedy_sampler_serialize_ir(spec, arch)  -> str (ck.dsl.ir/v1)
 *   qwen3_greedy_sampler_verify(spec, arch)        -> list[str]
 *
 * `spec` is a dict of the Qwen3GreedySamplerSpec fields (logits_dtype,
 * block_size, name).
 *
 * The argument domain is the Python's, not a stricter one: Qwen3GreedySamplerSpec
 * checks only `logits_dtype in (...)` and `block_size & (block_size - 1)`, so a
 * str subclass or an int subclass is a valid spec and a float, str or None
 * block_size raises the TypeError of the `-` / `&` operator. The spec's fields
 * are read in the order Python meets them (logits_dtype, block_size, then the
 * arch, then the name at kernel_name()) and every refusal carries the text
 * Python raises:
 *
 *   logits_dtype  Python's own `in` test (== on each member), so a str
 *                 subclass passes and anything else, NUL and non-str included,
 *                 is ValueError "logits_dtype must be f32/bf16/fp16". A non-str
 *                 that compares equal to a member fails later in kernel_name()
 *                 with join's TypeError, as in Python.
 *   block_size    an int (subclasses too) in (INT_MIN, INT_MAX] that Python's
 *                 `bs & (bs - 1)` leaves zero (0 and the powers of two, the
 *                 negative ones excepted: -8 & -9 != 0). Not an int: the
 *                 TypeError of Python's `-` / `&`. A nonzero result:
 *                 ValueError "block_size must be a power of two".
 *   name, dtype, block_size together: kernel_name() is evaluated on the objects
 *                 (f"bs{block_size}", then "_".join of the truthy parts), so
 *                 formatting and join errors are Python's. A falsy name is
 *                 dropped.
 *   Not carriable: a value the Python constructor accepts that the C struct
 *                 cannot hold (an int block_size outside the C int range, a
 *                 bool, a str name with NUL or a lone surrogate). The Python
 *                 builder is asked first; whatever it raises (a numpy integer's
 *                 missing bit_length, an object that int() refuses, ...) is the
 *                 outcome. When it builds, the value is a NotImplementedError:
 *                 never narrowed.
 *   arch          str. Unknown: NotImplementedError carrying
 *                 str(KeyError(...)) of ArchTarget.from_gfx, written into a
 *                 caller-owned buffer (the builder's 256-byte error record
 *                 would cut the 289-character unknown-arch text). A non-str,
 *                 a str holding NUL, or a str whose repr differs from
 *                 '<arch>' takes its refusal text from ArchTarget.from_gfx
 *                 itself.
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <climits>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/arch_target.h"
#include "rocke/instance_qwen3_sampler.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

void register_qwen3_sampler(py::module_& m);

namespace
{

using rocke_bind::refuse_not_implemented;

constexpr size_t kReasonCap = 8192;

/* The C struct plus the storage its strings point into, and the Python objects
 * the dict held (Python's kernel_name() formats and joins them as they are). */
struct SamplerSpec
{
    rocke_qwen3_sampler_spec_t spec = rocke_qwen3_sampler_spec_default();
    std::string logits_dtype;
    std::string name;
    py::object dtype_obj;
    py::object bs_obj;
    py::object name_obj;
    bool dtype_carried = true; /* the object is a str the C struct can hold */
    bool bs_carried = true; /* the object is an int in (INT_MIN, INT_MAX] */
};

/* The UTF-8 bytes of `v` when it is a str that a C string can carry (no NUL, no
 * lone surrogate); false otherwise. */
bool c_string_of(py::handle v, std::string& out)
{
    if(!PyUnicode_Check(v.ptr()))
        return false;
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(p == nullptr)
    {
        PyErr_Clear(); /* a lone surrogate has no UTF-8 form */
        return false;
    }
    if(std::memchr(p, '\0', static_cast<size_t>(n)) != nullptr)
        return false;
    out.assign(p, static_cast<size_t>(n));
    return true;
}

/* The refusal of the C twin's validator for `spec`, as the ValueError Python's
 * __post_init__ raises. */
void validate_or_raise(const rocke_qwen3_sampler_spec_t& spec)
{
    char reason[kReasonCap];
    reason[0] = '\0';
    if(!rocke_qwen3_sampler_spec_validate(&spec, reason, sizeof reason))
        throw py::value_error(reason);
}

/* Python's `bs & (bs - 1)` on the object itself, so a non-int raises the TypeError
 * of the operator Python meets first. Returns whether the result is nonzero. */
bool power_of_two_residue(py::handle v)
{
    py::object one = py::reinterpret_steal<py::object>(PyLong_FromLong(1));
    PyObject* below = PyNumber_Subtract(v.ptr(), one.ptr());
    if(below == nullptr)
        throw py::error_already_set();
    py::object below_obj = py::reinterpret_steal<py::object>(below);
    PyObject* bits = PyNumber_And(v.ptr(), below_obj.ptr());
    if(bits == nullptr)
        throw py::error_already_set();
    py::object bits_obj = py::reinterpret_steal<py::object>(bits);
    const int truthy = PyObject_IsTrue(bits_obj.ptr());
    if(truthy < 0)
        throw py::error_already_set();
    return truthy != 0;
}

/* block_size into the C int. The C validator then judges every value that fits;
 * a value that does not fit is judged here the way Python judges it. INT_MIN is
 * outside the range handed to C: its `bs - 1` overflows a C int, where Python's
 * `bs & (bs - 1)` is nonzero (a reject). Returns false for a value the Python
 * constructor accepts and the C int cannot carry (`out` is then a placeholder
 * power of two). */
bool read_block_size(py::handle v, int& out)
{
    if(PyLong_Check(v.ptr()) && !PyBool_Check(v.ptr()))
    {
        int overflow = 0;
        const long long x = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
        if(x == -1 && PyErr_Occurred())
            throw py::error_already_set();
        if(overflow == 0 && x > INT_MIN && x <= INT_MAX)
        {
            out = static_cast<int>(x);
            return true;
        }
    }
    if(power_of_two_residue(v))
    {
        out = 3; /* not a power of two: the C validator words the ValueError */
        return true;
    }
    out = 1;
    return false;
}

/* Python's `logits_dtype in ("f32", "fp32", "bf16", "fp16", "f16")` (== on each). */
bool dtype_is_member(py::handle v)
{
    py::tuple members = py::make_tuple("f32", "fp32", "bf16", "fp16", "f16");
    const int r = PySequence_Contains(members.ptr(), v.ptr());
    if(r < 0)
        throw py::error_already_set();
    return r != 0;
}

SamplerSpec read_spec(const py::dict& d)
{
    for(auto item : d)
    {
        const std::string key = py::str(item.first).cast<std::string>();
        if(key != "logits_dtype" && key != "block_size" && key != "name")
            throw py::type_error("unexpected field in Qwen3GreedySamplerSpec: " + key);
    }
    SamplerSpec s;
    const rocke_qwen3_sampler_spec_t defaults = rocke_qwen3_sampler_spec_default();
    s.dtype_obj = d.contains("logits_dtype") ? d["logits_dtype"] : py::object(py::str("f32"));
    s.bs_obj = d.contains("block_size") ? d["block_size"] : py::object(py::int_(256));
    s.name_obj = d.contains("name") ? d["name"] : py::object(py::str(defaults.name));
    /* Python's __post_init__: logits_dtype first, then block_size. */
    if(!dtype_is_member(s.dtype_obj))
    {
        s.logits_dtype = ""; /* the C validator words the dtype ValueError */
    }
    else if(!c_string_of(s.dtype_obj, s.logits_dtype) || !dtype_is_member(py::str(s.logits_dtype)))
    {
        /* equal to a member without being a str of that text */
        s.logits_dtype = "f32";
        s.dtype_carried = false;
    }
    s.spec.logits_dtype = s.logits_dtype.c_str();
    rocke_qwen3_sampler_spec_t probe = s.spec;
    probe.block_size = 1;
    validate_or_raise(probe);
    s.bs_carried = read_block_size(s.bs_obj, s.spec.block_size);
    validate_or_raise(s.spec);
    return s;
}

/* kernel_name(): f"bs{block_size}", then "_".join of the truthy parts. Run on
 * the objects themselves so a bool formats as "True", an unformattable object
 * raises its own error, and a truthy non-str name or dtype raises join's
 * TypeError, as Python does at this point of the build. The name then goes to
 * the C struct. */
void read_name(SamplerSpec& s)
{
    PyObject* fmt = PyObject_Format(s.bs_obj.ptr(), py::str("").ptr());
    if(fmt == nullptr)
        throw py::error_already_set();
    py::object fmt_obj = py::reinterpret_steal<py::object>(fmt);
    PyObject* bs_part = PyUnicode_Concat(py::str("bs").ptr(), fmt_obj.ptr());
    if(bs_part == nullptr)
        throw py::error_already_set();
    py::object bs_part_obj = py::reinterpret_steal<py::object>(bs_part);
    py::list parts;
    for(py::handle p : {py::handle(s.name_obj), py::handle(s.dtype_obj), py::handle(bs_part_obj)})
    {
        const int truthy = PyObject_IsTrue(p.ptr());
        if(truthy < 0)
            throw py::error_already_set();
        if(truthy != 0)
            parts.append(p);
    }
    PyObject* joined = PyUnicode_Join(py::str("_").ptr(), parts.ptr());
    if(joined == nullptr)
        throw py::error_already_set();
    Py_DECREF(joined);
    const int name_truthy = PyObject_IsTrue(s.name_obj.ptr());
    if(name_truthy == 0)
    {
        s.name.clear(); /* dropped by kernel_name_join */
    }
    else if(!c_string_of(s.name_obj, s.name))
    {
        refuse_not_implemented(
            "name holds a NUL or a lone surrogate, which a C string cannot carry");
    }
    s.spec.name = s.name.c_str();
}

/* The Python builder accepts a spec the C struct cannot carry: take its outcome.
 * Whatever it raises is the outcome (so an object whose later use fails, such as
 * a numpy integer's missing bit_length, fails as in Python); when it builds, the
 * value is refused as not carriable, never narrowed. */
[[noreturn]] void
    outcome_of_python_builder(const py::dict& d, py::handle arch, const SamplerSpec& s)
{
    py::module_ mod = py::module_::import("rocke.instances.gfx1250.qwen3_sampler");
    py::object spec = mod.attr("Qwen3GreedySamplerSpec")(**d);
    py::dict kwargs;
    kwargs["arch"] = arch;
    mod.attr("build_qwen3_greedy_sampler")(spec, **kwargs);
    std::string why = "the Python builder accepts this spec but the C++ twin cannot carry it: ";
    if(!s.bs_carried)
        why += "block_size " + py::repr(s.bs_obj).cast<std::string>()
               + " must be an int in (INT_MIN, INT_MAX] (Python builds it; a bool even names "
                 "the kernel '..._bsTrue')";
    else
        why += "logits_dtype " + py::repr(s.dtype_obj).cast<std::string>() + " must be a str";
    refuse_not_implemented(why);
}

/* ArchTarget.from_gfx(arch): Python's own refusal text. */
[[noreturn]] void refuse_arch_like_python(py::handle arch)
{
    py::object from_gfx
        = py::module_::import("rocke.core.arch").attr("ArchTarget").attr("from_gfx");
    try
    {
        from_gfx(arch);
    }
    catch(py::error_already_set& e)
    {
        if(!e.matches(PyExc_KeyError))
            throw;
        const std::string text = py::str(e.value()).cast<std::string>();
        refuse_not_implemented(text);
    }
    throw std::runtime_error("the C++ arch table refuses an arch the Python ArchTarget accepts");
}

/* A str whose text sits in Python's repr unchanged (printable ASCII with no
 * quote or backslash: a `"` would make repr(message) switch its outer quotes),
 * so the C message `unknown gfx target '%s'` is Python's. */
bool plain_arch(const std::string& a)
{
    if(a.size() > 256)
        return false;
    for(unsigned char c : a)
    {
        if(c < 0x20 || c > 0x7e || c == '\'' || c == '"' || c == '\\')
            return false;
    }
    return true;
}

/* The arch as a C string, or the NotImplementedError build_qwen3_greedy_sampler's
 * `_require_supported` raises. */
std::string read_arch(py::handle arch)
{
    std::string a;
    if(!c_string_of(arch, a) || !plain_arch(a))
        refuse_arch_like_python(arch);
    if(rocke_arch_target_from_gfx(a.c_str()) == nullptr)
    {
        std::vector<char> reason(rocke_unknown_arch_reason_cap(a.c_str()), '\0');
        rocke_set_unknown_arch_reason(reason.data(), reason.size(), a.c_str());
        refuse_not_implemented(reason.data());
    }
    return a;
}

template <typename Consume>
auto with_kernel(const py::dict& d, py::handle arch_obj, const char* fn, Consume consume)
{
    SamplerSpec s = read_spec(d);
    const std::string arch = read_arch(arch_obj);
    read_name(s);
    if(!s.bs_carried || !s.dtype_carried)
        outcome_of_python_builder(d, arch_obj, s);
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_qwen3_greedy_sampler_new(&b, &s.spec, arch.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, arch);
}

std::string lower_llvm(const py::dict& d, py::handle arch)
{
    constexpr const char* fn = "rocke_engine.qwen3_greedy_sampler_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string& a) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), a.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, py::handle arch)
{
    constexpr const char* fn = "rocke_engine.qwen3_greedy_sampler_serialize_ir";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const std::string&) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, py::handle arch)
{
    return with_kernel(
        d,
        arch,
        "rocke_engine.qwen3_greedy_sampler_verify",
        [&](rocke_kernel_def_t* k, const std::string&) { return rocke_bind::verify_kernel(k); });
}

} // namespace

void register_qwen3_sampler(py::module_& m)
{
    m.def("qwen3_greedy_sampler_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_greedy_sampler_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("qwen3_greedy_sampler_verify", &verify, py::arg("spec"), py::arg("arch"));
}
