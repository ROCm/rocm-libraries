// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * bindings/rocke_engine_batched_contraction.cpp -- pybind11 binding of the
 * batched N-D contraction twin (instances/common/batched_contraction.cpp).
 * Mirrors rocke/instances/common/batched_contraction.py and is routed to by
 * rocke/instances/common/batched_contraction_bridge.py.
 *
 * register_batched_contraction(m) adds
 *   batched_contraction_{lower_llvm,serialize_ir,verify}(spec: dict, arch: str)
 *   batched_contraction_is_valid(spec: dict, arch: str)  -> (ok, reason)
 *   batched_contraction_kernel_name(spec: dict)          -> str
 *   batched_contraction_grid(spec: dict, m: int, n: int) -> (x, y, z)
 *   batched_contraction_flatten_batch_strides(batch_shape: list, inner_size: int) -> int
 *
 * The spec dict carries BatchedContractionSpec by field name: tile (a dict of
 * the nine TileSpec ints), batch_shape (a list of ints), trait (a dict of the
 * TraitSpec fields), wave_size, block_size and name. An absent key keeps the
 * Python default. Each value is read EXACTLY, never converted: the bridge
 * (batched_contraction_bridge.py) performs Python's own conversions before it
 * calls in, so this contract holds for a raw dict as follows (the per-field
 * table is in test_batched_contraction_cpp_bridge.py):
 *
 *   int field   an int that is not a bool and fits a C int (a subclass is read
 *               by value); anything else is a TypeError;
 *   bool field  a bool; anything else is a TypeError;
 *   Optional    None or the int / bool above;
 *   str field   a str (a subclass is read by value); a str a C string cannot
 *               carry (a NUL, a lone surrogate) is a NotImplementedError for a
 *               field and, for the arch, a value no gfx target equals (the
 *               validity gate refuses it);
 *   unknown key a TypeError.
 *
 * Refusals carry Python's type and text:
 *   the validity gate  ValueError "invalid batched_contraction spec for
 *                      <arch>: <reason>"; the reason is written into a
 *                      caller-owned buffer sized from the inputs, so a long one
 *                      (the unknown-arch list, a long arch) arrives whole. The
 *                      builder's own error record is a fixed ROCKE_ERR_MSG_CAP
 *                      field and would cut it.
 *   the build          ValueError (the builder's refusal).
 * Exceptions never cross the C boundary: the twin's entries guard every call.
 */
#include <climits>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/checked_arith.h"
#include "rocke/instance_batched_contraction.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

void register_batched_contraction(py::module_& m);

namespace
{

[[noreturn]] void raise(PyObject* type, const std::string& message)
{
    PyErr_SetString(type, message.c_str());
    throw py::error_already_set();
}

/* A C int from a Python int that is not a bool (a subclass is read by value).
 * The whole C int domain is carried: what the twin does with a value is the
 * twin's (guarded) business, never a range this reader refuses. */
int read_int(const std::string& key, py::handle v)
{
    if(!PyLong_Check(v.ptr()) || PyBool_Check(v.ptr()))
        throw py::type_error(key + " must be an int, not "
                             + std::string(Py_TYPE(v.ptr())->tp_name));
    int overflow = 0;
    const long long n = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if(n == -1 && PyErr_Occurred())
        throw py::error_already_set();
    if(overflow != 0 || n < INT32_MIN || n > INT32_MAX)
        throw py::type_error(key + " does not fit a C int");
    return static_cast<int>(n);
}

bool read_bool(const std::string& key, py::handle v)
{
    if(!PyBool_Check(v.ptr()))
        throw py::type_error(key + " must be a bool, not "
                             + std::string(Py_TYPE(v.ptr())->tp_name));
    return v.ptr() == Py_True;
}

/* The UTF-8 bytes of a str (a subclass is read by value). A non-str is a
 * TypeError. Returns false for a str a C string cannot carry: one holding a NUL
 * or a lone surrogate (which has no UTF-8 form). */
bool read_str(const std::string& key, py::handle v, std::string& out)
{
    if(!PyUnicode_Check(v.ptr()))
        throw py::type_error(key + " must be a str, not " + std::string(Py_TYPE(v.ptr())->tp_name));
    Py_ssize_t n = 0;
    const char* p = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(p == nullptr)
    {
        PyErr_Clear(); // a lone surrogate: no UTF-8 form
        return false;
    }
    if(std::memchr(p, '\0', static_cast<size_t>(n)) != nullptr)
        return false;
    out.assign(p, static_cast<size_t>(n));
    return true;
}

[[noreturn]] void throw_uncarriable(const std::string& key)
{
    raise(PyExc_NotImplementedError,
          key
              + " holds a NUL or a character with no UTF-8 form, which the C++ engine's C "
                "string cannot carry; use the python backend");
}

/* The arch argument: a str. A str a C string cannot carry is no gfx target, so
 * "?" stands in for it (the validity gate refuses it). */
struct ArchArg
{
    std::string text;
    explicit ArchArg(const py::object& v)
    {
        if(!PyUnicode_Check(v.ptr()))
            throw py::type_error(std::string("arch must be a str, not ")
                                 + Py_TYPE(v.ptr())->tp_name);
        if(!read_str("arch", v, text))
            text = "?";
    }
};

/* One spec dict decoded into the twin's struct; it owns the strings and the
 * batch_shape list the struct points at. */
struct Spec
{
    rocke_batched_contraction_spec_t spec = rocke_batched_contraction_spec_default();
    std::string name;
    std::string block_exact; /* the exact text of a block_size past a C int */
    std::string pipeline;
    std::string scheduler;
    std::string epilogue;

    Spec() = default;
    Spec(const Spec&) = delete;
    Spec& operator=(const Spec&) = delete;
    ~Spec()
    {
        rocke_batched_contraction_spec_free(&spec);
    }

    static py::object get(const py::dict& d, const char* key)
    {
        PyObject* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
        if(!v && PyErr_Occurred())
            throw py::error_already_set();
        return py::reinterpret_borrow<py::object>(v);
    }

    static void
        check_keys(const py::dict& d, std::initializer_list<const char*> known, const char* what)
    {
        size_t recognized = 0;
        for(const char* k : known)
            if(PyDict_Contains(d.ptr(), py::str(k).ptr()) == 1)
                ++recognized;
        if(recognized != d.size())
            throw py::type_error(std::string("unexpected field in ") + what);
    }

    void read_tile(const py::object& v)
    {
        if(!py::isinstance<py::dict>(v))
            throw py::type_error("tile must be a dict");
        const py::dict d = py::reinterpret_borrow<py::dict>(v);
        check_keys(d,
                   {"tile_m",
                    "tile_n",
                    "tile_k",
                    "warp_m",
                    "warp_n",
                    "warp_k",
                    "warp_tile_m",
                    "warp_tile_n",
                    "warp_tile_k"},
                   "TileSpec");
        rocke_gemm_tile_spec_t& t = spec.tile;
        int* const slots[] = {&t.tile_m,
                              &t.tile_n,
                              &t.tile_k,
                              &t.warp_m,
                              &t.warp_n,
                              &t.warp_k,
                              &t.warp_tile_m,
                              &t.warp_tile_n,
                              &t.warp_tile_k};
        const char* const keys[] = {"tile_m",
                                    "tile_n",
                                    "tile_k",
                                    "warp_m",
                                    "warp_n",
                                    "warp_k",
                                    "warp_tile_m",
                                    "warp_tile_n",
                                    "warp_tile_k"};
        for(size_t i = 0; i < 9; ++i)
            if(auto x = get(d, keys[i]))
                *slots[i] = read_int(std::string("tile.") + keys[i], x);
    }

    void read_trait(const py::object& v)
    {
        if(!py::isinstance<py::dict>(v))
            throw py::type_error("trait must be a dict");
        const py::dict d = py::reinterpret_borrow<py::dict>(v);
        rocke_gemm_trait_spec_t& t = spec.trait;
        struct StrField
        {
            const char* key;
            std::string* store;
            const char** slot;
        };
        const StrField strs[] = {{"pipeline", &pipeline, &t.pipeline},
                                 {"scheduler", &scheduler, &t.scheduler},
                                 {"epilogue", &epilogue, &t.epilogue}};
        struct BoolField
        {
            const char* key;
            bool* slot;
        };
        const BoolField bools[] = {{"pad_m", &t.pad_m},
                                   {"pad_n", &t.pad_n},
                                   {"pad_k", &t.pad_k},
                                   {"persistent", &t.persistent},
                                   {"chiplet_swizzle", &t.chiplet_swizzle},
                                   {"preshuffle_b", &t.preshuffle_b},
                                   {"direct_to_lds", &t.direct_to_lds},
                                   {"dtl_prefetch", &t.dtl_prefetch},
                                   {"active_tile_skip", &t.active_tile_skip},
                                   {"tdm", &t.tdm},
                                   {"lds_swizzle", &t.lds_swizzle},
                                   {"cshuffle_no_alias", &t.cshuffle_no_alias},
                                   {"split_barrier", &t.split_barrier},
                                   {"tdm_alternate_issuers", &t.tdm_alternate_issuers},
                                   {"tdm_early_refill", &t.tdm_early_refill}};
        struct IntField
        {
            const char* key;
            int* slot;
        };
        const IntField ints[] = {{"chiplet_wgm", &t.chiplet_wgm},
                                 {"chiplet_num_xcds", &t.chiplet_num_xcds},
                                 {"chiplet_chunk_size", &t.chiplet_chunk_size},
                                 {"dtl_cache_a", &t.dtl_cache_a},
                                 {"dtl_cache_b", &t.dtl_cache_b},
                                 {"lds_k_pad", &t.lds_k_pad},
                                 {"tdm_depth", &t.tdm_depth},
                                 {"split_k", &t.split_k}};
        size_t recognized = 0;
        for(const auto& f : strs)
            if(auto x = get(d, f.key))
            {
                ++recognized;
                if(!read_str(std::string("trait.") + f.key, x, *f.store))
                    throw_uncarriable(std::string("trait.") + f.key);
                *f.slot = f.store->c_str();
            }
        for(const auto& f : bools)
            if(auto x = get(d, f.key))
            {
                ++recognized;
                *f.slot = read_bool(std::string("trait.") + f.key, x);
            }
        for(const auto& f : ints)
            if(auto x = get(d, f.key))
            {
                ++recognized;
                *f.slot = read_int(std::string("trait.") + f.key, x);
            }
        /* Optional fields: absent or None leaves the Python None. */
        if(auto x = get(d, "waves_per_eu"))
        {
            ++recognized;
            t.waves_per_eu_set = !x.is_none();
            t.waves_per_eu = x.is_none() ? 0 : read_int("trait.waves_per_eu", x);
        }
        if(auto x = get(d, "emit_sched_hints"))
        {
            ++recognized;
            t.emit_sched_hints_set = !x.is_none();
            t.emit_sched_hints = x.is_none() ? false : read_bool("trait.emit_sched_hints", x);
        }
        if(auto x = get(d, "ab_load_elem_bytes"))
        {
            ++recognized;
            t.ab_load_elem_bytes_set = !x.is_none();
            t.ab_load_elem_bytes = x.is_none() ? 0 : read_int("trait.ab_load_elem_bytes", x);
        }
        if(recognized != d.size())
            throw py::type_error("unexpected field in TraitSpec");
    }

    void read_batch_shape(const py::object& v)
    {
        if(!py::isinstance<py::list>(v) && !py::isinstance<py::tuple>(v))
            throw py::type_error("batch_shape must be a list or tuple of ints");
        const py::sequence seq = py::reinterpret_borrow<py::sequence>(v);
        std::vector<int> dims;
        dims.reserve(seq.size());
        for(size_t i = 0; i < seq.size(); ++i)
            dims.push_back(read_int("batch_shape[" + std::to_string(i) + "]", seq[i]));
        if(dims.empty())
            return;
        int* p = static_cast<int*>(std::malloc(dims.size() * sizeof(int)));
        if(p == nullptr)
            throw std::bad_alloc();
        std::memcpy(p, dims.data(), dims.size() * sizeof(int));
        spec.batch_shape = p;
        spec.n_batch_shape = static_cast<int>(dims.size());
        spec.cap_batch_shape = static_cast<int>(dims.size());
    }

    /* An int block_size no C int holds (up to 38 digits) is carried as its clamp
     * and exact text; anything else is read as the other int fields are. */
    void read_block_size(py::handle v)
    {
        if(PyLong_Check(v.ptr()) && !PyBool_Check(v.ptr()))
        {
            int overflow = 0;
            const long long x = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
            if(overflow == 0 && x >= INT_MIN && x <= INT_MAX)
            {
                spec.block_size = static_cast<int>(x);
                return;
            }
            PyObject* exact = PyNumber_Long(v.ptr());
            if(exact == nullptr)
                throw py::error_already_set();
            PyObject* text_obj = PyObject_Str(exact);
            Py_DECREF(exact);
            if(text_obj == nullptr)
                throw py::error_already_set();
            const std::string text = py::reinterpret_steal<py::str>(text_obj).cast<std::string>();
            const size_t digits = text.size() - (text[0] == '-' ? 1 : 0);
            if(digits > 38)
                raise(PyExc_NotImplementedError,
                      "block_size has more than 38 digits, which the C++ engine's exact "
                      "arithmetic cannot hold; use the python backend");
            const bool negative = overflow != 0 ? overflow < 0 : x < 0;
            spec.block_size = negative ? INT_MIN : INT_MAX;
            block_exact = text;
            spec.block_size_exact = block_exact.c_str();
            return;
        }
        spec.block_size = read_int("block_size", v);
    }

    explicit Spec(const py::dict& d)
    {
        check_keys(d,
                   {"tile", "batch_shape", "trait", "wave_size", "block_size", "name"},
                   "BatchedContractionSpec");
        if(auto v = get(d, "tile"))
            read_tile(v);
        if(auto v = get(d, "batch_shape"))
            read_batch_shape(v);
        if(auto v = get(d, "trait"))
            read_trait(v);
        if(auto v = get(d, "wave_size"))
            spec.wave_size = read_int("wave_size", v);
        if(auto v = get(d, "block_size"))
            read_block_size(v);
        if(auto v = get(d, "name"))
        {
            if(!read_str("name", v, name))
                throw_uncarriable("name");
            spec.name = name.c_str();
        }
        /* BatchedContractionSpec.__post_init__: block_size 0 derives
         * warp_m * warp_n * warp_k * wave_size, an unbounded Python int; one
         * past a C int travels as its clamp plus its exact text
         * (spec.block_size_exact), which the validity gate prints and compares. */
        rocke_batched_contraction_spec_validate(&spec);
    }
};

/* The validity gate's reason, whole: the buffer grows until the twin's text
 * fits (it truncates at the capacity it is given). */
bool valid_with_reason(const Spec& s, const std::string& arch, std::string& reason)
{
    size_t cap = 1024 + arch.size();
    for(;;)
    {
        reason.assign(cap, '\0');
        const bool ok = rocke_batched_contraction_is_valid_spec(
            &s.spec, arch.c_str(), &reason[0], reason.size());
        const size_t len = std::strlen(reason.c_str());
        if(len + 1 < cap || cap > (static_cast<size_t>(1) << 28))
        {
            reason.resize(len);
            return ok;
        }
        cap *= 2;
    }
}

/* Build the kernel the way the Python builder does (the validity gate, then the
 * build, each refusing with Python's type and text) and hand it to `consume`. */
template <typename Consume>
auto with_kernel(const py::dict& d, const py::object& arch_arg, const char* fn, Consume consume)
{
    const ArchArg arch(arch_arg);
    Spec s(d);
    std::string reason;
    if(!valid_with_reason(s, arch.text, reason))
    {
        /* Python's ZeroDivisionError escapes the validator unwrapped. */
        if(reason == "integer modulo by zero")
            raise(PyExc_ZeroDivisionError, reason);
        throw py::value_error("invalid batched_contraction spec for " + arch.text + ": " + reason);
    }
    rocke_ir_builder_t b;
    std::memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* k = rocke_build_batched_contraction_new(&b, &s.spec, arch.text.c_str());
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_OOM)
            throw std::bad_alloc();
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
        {
            /* A configuration Python builds that the twin's bounded tables cannot
             * hold is refused with this prefix: not Python's ValueError. */
            constexpr char kUnsupported[] = "unsupported by the C++ engine:";
            if(err != nullptr && std::strncmp(err, kUnsupported, sizeof(kUnsupported) - 1) == 0)
                raise(PyExc_NotImplementedError, std::string(err) + "; use the python backend");
            throw py::value_error(err ? err : "invalid spec");
        }
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_TYPE)
            raise(PyExc_TypeError, err ? err : "invalid type");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k, arch.text.c_str());
}

std::string lower_llvm(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.batched_contraction_lower_llvm";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const char* arch_c) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        const auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch_c, &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

std::string serialize_ir(const py::dict& d, const py::object& arch)
{
    const char* fn = "rocke_engine.batched_contraction_serialize_ir";
    return with_kernel(d, arch, fn, [&](rocke_kernel_def_t* k, const char*) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

std::vector<std::string> verify(const py::dict& d, const py::object& arch)
{
    return with_kernel(
        d,
        arch,
        "rocke_engine.batched_contraction_verify",
        [&](rocke_kernel_def_t* k, const char*) { return rocke_bind::verify_kernel(k); });
}

py::tuple is_valid(const py::dict& d, const py::object& arch_arg)
{
    const ArchArg arch(arch_arg);
    Spec s(d);
    std::string reason;
    const bool ok = valid_with_reason(s, arch.text, reason);
    if(!ok && reason == "integer modulo by zero")
        raise(PyExc_ZeroDivisionError, reason);
    return py::make_tuple(ok, reason);
}

std::string kernel_name(const py::dict& d)
{
    Spec s(d);
    std::string out(1024 + std::strlen(s.spec.name) + s.spec.n_batch_shape * 12, '\0');
    for(;;)
    {
        const rocke_status_t st
            = rocke_batched_contraction_spec_kernel_name(&s.spec, &out[0], out.size());
        if(st == ROCKE_OK)
        {
            out.resize(std::strlen(out.c_str()));
            return out;
        }
        if(st == ROCKE_ERR_OOM)
            throw std::bad_alloc();
        if(out.size() > (static_cast<size_t>(1) << 28))
            throw std::runtime_error("rocke_engine.batched_contraction_kernel_name failed");
        out.assign(out.size() * 2, '\0');
    }
}

py::tuple grid(const py::dict& d, const py::object& m, const py::object& n)
{
    Spec s(d);
    const int mm = read_int("m", m);
    const int nn = read_int("n", n);
    int out[3] = {0, 0, 0};
    std::string reason(1024, '\0');
    if(!rocke_batched_contraction_grid(&s.spec, mm, nn, out, &reason[0], reason.size()))
    {
        reason.resize(std::strlen(reason.c_str()));
        throw py::value_error(reason);
    }
    return py::make_tuple(out[0], out[1], out[2]);
}
/* flatten_batch_strides(batch_shape, inner_size): the twin returns -1 where
 * Python raises, which no list of C ints and C int can make it do, so -1 is the
 * value of inner_size == -1 here. */
int flatten_batch_strides(const py::object& shape, const py::object& inner)
{
    if(!py::isinstance<py::list>(shape) && !py::isinstance<py::tuple>(shape))
        throw py::type_error("batch_shape must be a list or tuple of ints");
    const py::sequence seq = py::reinterpret_borrow<py::sequence>(shape);
    std::vector<int> dims;
    dims.reserve(seq.size());
    for(size_t i = 0; i < seq.size(); ++i)
        dims.push_back(read_int("batch_shape[" + std::to_string(i) + "]", seq[i]));
    const int inner_size = read_int("inner_size", inner);
    return rocke_batched_contraction_flatten_batch_strides(
        dims.empty() ? nullptr : dims.data(), static_cast<int>(dims.size()), inner_size);
}

} // namespace

void register_batched_contraction(py::module_& m)
{
    m.def("batched_contraction_lower_llvm", &lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("batched_contraction_serialize_ir", &serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("batched_contraction_verify", &verify, py::arg("spec"), py::arg("arch"));
    m.def("batched_contraction_is_valid", &is_valid, py::arg("spec"), py::arg("arch"));
    m.def("batched_contraction_kernel_name", &kernel_name, py::arg("spec"));
    m.def("batched_contraction_grid", &grid, py::arg("spec"), py::arg("m"), py::arg("n"));
    m.def("batched_contraction_flatten_batch_strides",
          &flatten_batch_strides,
          py::arg("batch_shape"),
          py::arg("inner_size"));
}
