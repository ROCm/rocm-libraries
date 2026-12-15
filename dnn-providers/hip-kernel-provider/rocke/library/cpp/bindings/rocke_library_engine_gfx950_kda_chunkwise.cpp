// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * library/cpp/bindings/rocke_library_engine_gfx950_kda_chunkwise.cpp --
 * pybind11 bindings for the gfx950 chunkwise KDA & GDN kernel family (prep,
 * fused, scan). Mirrors library/kernels/gfx950/kda_chunkwise.py, including
 * strict bool (__post_init__ / require_annotated_bool_fields) and int/float
 * type trust boundaries.
 * register_gfx950_kda_chunkwise(m) adds:
 *   gfx950_kda_chunk_{prep,fused,scan}_{lower_llvm,serialize_ir,verify}
 */
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <climits>
#include <cstring>
#include <string>
#include <vector>

#include "builder_lifetime.hpp"
#include "family_glue.hpp"
#include "llvm_flavor.hpp"

extern "C" {
#include "rocke/instance_gfx950_kda_chunkwise.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

py::object dict_get(const py::dict& d, const char* key, size_t& recognized)
{
    auto* v = PyDict_GetItemWithError(d.ptr(), py::str(key).ptr());
    if(!v && PyErr_Occurred())
        throw py::error_already_set();
    if(v)
        ++recognized;
    return py::reinterpret_borrow<py::object>(v);
}

int read_int(const char* key, py::handle v)
{
    if(!PyLong_CheckExact(v.ptr()))
        throw py::type_error(std::string(key) + " must be an int");
    int overflow = 0;
    const long long value = PyLong_AsLongLongAndOverflow(v.ptr(), &overflow);
    if(value == -1 && PyErr_Occurred())
        throw py::error_already_set();
    if(overflow != 0 || value < INT_MIN || value > INT_MAX)
    {
        // Python's spec refuses these cleanly; the C struct holds an int, so the
        // engine says so rather than leaking pybind's opaque cast failure.
        PyErr_SetString(PyExc_NotImplementedError,
                        (std::string(key)
                         + " is outside the C int range [-2147483648, 2147483647], which the "
                           "C++ engine's C struct cannot carry; use the python backend")
                            .c_str());
        throw py::error_already_set();
    }
    return static_cast<int>(value);
}

double read_double(const char* key, py::handle v)
{
    if(PyFloat_Check(v.ptr()))
        return v.cast<double>();
    if(PyLong_Check(v.ptr()) && !PyBool_Check(v.ptr()))
        return v.cast<double>();
    throw py::type_error(std::string(key) + " must be a float");
}

// Mirror library/kernels/gfx950/kda_chunkwise.py: strict bool fields matching
// __post_init__ -> require_annotated_bool_fields(self).
bool read_bool(const char* owner, const char* key, py::handle v)
{
    return rocke_bind::spec_flag(owner, key, v);
}

py::object read_str(const char* key, py::handle v, const char*& out)
{
    if(!PyUnicode_Check(v.ptr()))
        throw py::type_error(std::string(key) + " must be a str");
    Py_ssize_t n = 0;
    out = PyUnicode_AsUTF8AndSize(v.ptr(), &n);
    if(!out)
        throw py::error_already_set();
    if(std::memchr(out, '\0', static_cast<size_t>(n)))
        throw py::value_error(std::string(key) + " contains an embedded NUL");
    return py::reinterpret_borrow<py::object>(v);
}

void parse_tile(const py::dict& d, rocke_gfx950_kda_tile_spec_t& t)
{
    size_t recognized = 0;
    auto int_field = [&](const char* key, int& out) {
        if(auto v = dict_get(d, key, recognized))
            out = read_int(key, v);
    };
    int_field("chunk", t.chunk);
    int_field("block_size", t.block_size);
    int_field("pad_dk", t.pad_dk);
    int_field("pad_c", t.pad_c);
    int_field("pad_cb", t.pad_cb);
    int_field("tile_atom_m", t.tile_atom_m);
    int_field("solve_block", t.solve_block);
    int_field("scan_atom_m", t.scan_atom_m);
    int_field("waves_per_eu", t.waves_per_eu);
    if(recognized != d.size())
        throw py::type_error("unexpected field in KdaTileSpec");
}

void parse_tile_attr(const py::dict& d,
                     size_t& recognized,
                     rocke_gfx950_kda_tile_spec_t& t,
                     const char* owner)
{
    auto v = dict_get(d, "tile", recognized);
    if(!v)
        return;
    if(!py::isinstance<py::dict>(v))
        throw py::type_error(std::string(owner) + ".tile must be a dict");
    parse_tile(v.cast<py::dict>(), t);
}

struct PrepSpec
{
    rocke_gfx950_kda_chunk_prep_spec_t spec = rocke_gfx950_kda_chunk_prep_spec_default();
    std::array<py::object, 3> strings;

    explicit PrepSpec(const py::dict& d)
    {
        size_t recognized = 0;
        if(auto v = dict_get(d, "head_k", recognized))
            spec.head_k = read_int("head_k", v);
        if(auto v = dict_get(d, "head_v", recognized))
            spec.head_v = read_int("head_v", v);
        if(auto v = dict_get(d, "dtype", recognized))
            strings[0] = read_str("dtype", v, spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkPrepSpec");
        if(auto v = dict_get(d, "name", recognized))
            strings[1] = read_str("name", v, spec.name);
        if(auto v = dict_get(d, "raw_inputs", recognized))
            spec.raw_inputs = read_bool("KdaChunkPrepSpec", "raw_inputs", v);
        if(auto v = dict_get(d, "fuse_qk_l2norm", recognized))
            spec.fuse_qk_l2norm = read_bool("KdaChunkPrepSpec", "fuse_qk_l2norm", v);
        if(auto v = dict_get(d, "fuse_gate", recognized))
            spec.fuse_gate = read_bool("KdaChunkPrepSpec", "fuse_gate", v);
        if(auto v = dict_get(d, "fuse_beta_sigmoid", recognized))
            spec.fuse_beta_sigmoid = read_bool("KdaChunkPrepSpec", "fuse_beta_sigmoid", v);
        if(auto v = dict_get(d, "has_dt_bias", recognized))
            spec.has_dt_bias = read_bool("KdaChunkPrepSpec", "has_dt_bias", v);
        if(auto v = dict_get(d, "lower_bound", recognized))
            spec.lower_bound = read_double("lower_bound", v);
        if(auto v = dict_get(d, "gate_kind", recognized))
            strings[2] = read_str("gate_kind", v, spec.gate_kind);
        if(auto v = dict_get(d, "kv_group", recognized))
            spec.kv_group = read_int("kv_group", v);
        if(recognized != d.size())
            throw py::type_error("unexpected field in KdaChunkPrepSpec");
    }
};

struct FusedSpec
{
    rocke_gfx950_kda_chunk_fused_spec_t spec = rocke_gfx950_kda_chunk_fused_spec_default();
    std::array<py::object, 2> strings;

    explicit FusedSpec(const py::dict& d)
    {
        size_t recognized = 0;
        if(auto v = dict_get(d, "head_k", recognized))
            spec.head_k = read_int("head_k", v);
        if(auto v = dict_get(d, "head_v", recognized))
            spec.head_v = read_int("head_v", v);
        if(auto v = dict_get(d, "dtype", recognized))
            strings[0] = read_str("dtype", v, spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkFusedSpec");
        if(auto v = dict_get(d, "has_initial_state", recognized))
            spec.has_initial_state = read_bool("KdaChunkFusedSpec", "has_initial_state", v);
        if(auto v = dict_get(d, "store_final_state", recognized))
            spec.store_final_state = read_bool("KdaChunkFusedSpec", "store_final_state", v);
        if(auto v = dict_get(d, "prefetch_inputs", recognized))
            spec.prefetch_inputs = read_bool("KdaChunkFusedSpec", "prefetch_inputs", v);
        if(auto v = dict_get(d, "overlay_lds", recognized))
            spec.overlay_lds = read_bool("KdaChunkFusedSpec", "overlay_lds", v);
        if(auto v = dict_get(d, "name", recognized))
            strings[1] = read_str("name", v, spec.name);
        if(recognized != d.size())
            throw py::type_error("unexpected field in KdaChunkFusedSpec");
    }
};

struct ScanSpec
{
    rocke_gfx950_kda_chunk_scan_spec_t spec = rocke_gfx950_kda_chunk_scan_spec_default();
    std::array<py::object, 2> strings;

    explicit ScanSpec(const py::dict& d)
    {
        size_t recognized = 0;
        if(auto v = dict_get(d, "head_k", recognized))
            spec.head_k = read_int("head_k", v);
        if(auto v = dict_get(d, "head_v", recognized))
            spec.head_v = read_int("head_v", v);
        if(auto v = dict_get(d, "dtype", recognized))
            strings[0] = read_str("dtype", v, spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkScanSpec");
        if(auto v = dict_get(d, "has_initial_state", recognized))
            spec.has_initial_state = read_bool("KdaChunkScanSpec", "has_initial_state", v);
        if(auto v = dict_get(d, "store_final_state", recognized))
            spec.store_final_state = read_bool("KdaChunkScanSpec", "store_final_state", v);
        if(auto v = dict_get(d, "min_occupancy", recognized))
            spec.min_occupancy = read_int("min_occupancy", v);
        if(auto v = dict_get(d, "value_splits", recognized))
            spec.value_splits = read_int("value_splits", v);
        if(auto v = dict_get(d, "token_major_io", recognized))
            spec.token_major_io = read_bool("KdaChunkScanSpec", "token_major_io", v);
        if(auto v = dict_get(d, "name", recognized))
            strings[1] = read_str("name", v, spec.name);
        if(recognized != d.size())
            throw py::type_error("unexpected field in KdaChunkScanSpec");
    }
};

template <typename SpecHolder, typename BuildFn, typename Consume>
auto with_kernel(
    const py::dict& d, const std::string& arch, const char* fn, BuildFn build_fn, Consume consume)
{
    const char* target = require_arch(arch);
    if(arch.find('\0') != std::string::npos)
        throw py::value_error("arch contains an embedded NUL");
    SpecHolder s(d);
    rocke_ir_builder_t b;
    auto* k = build_fn(&b, &s.spec, target);
    auto guard = rocke_bindings::own_builder(&b, rocke_ir_builder_free);
    if(!k || !rocke_ir_builder_ok(&b))
    {
        const char* err = rocke_ir_builder_error(&b);
        if(rocke_ir_builder_status(&b) == ROCKE_ERR_VALUE)
            throw py::value_error(err ? err : "invalid spec");
        throw std::runtime_error(std::string(fn) + " build failed: " + (err ? err : "unknown"));
    }
    return consume(k);
}

template <typename SpecHolder, typename BuildFn>
std::string
    lower_llvm_impl(const py::dict& d, const std::string& arch, const char* fn, BuildFn build_fn)
{
    return with_kernel<SpecHolder>(d, arch, fn, build_fn, [&](rocke_kernel_def_t* k) {
        char* ll = nullptr;
        char err[ROCKE_ERR_MSG_CAP] = {};
        auto status = rocke_lower_kernel_to_llvm_ex(
            k, resolve_python_llvm_flavor(), arch.c_str(), &ll, err, sizeof(err));
        return rocke_bind::take_lowered(status, ll, err, fn);
    });
}

template <typename SpecHolder, typename BuildFn>
std::string
    serialize_ir_impl(const py::dict& d, const std::string& arch, const char* fn, BuildFn build_fn)
{
    return with_kernel<SpecHolder>(d, arch, fn, build_fn, [&](rocke_kernel_def_t* k) {
        return rocke_bind::serialize_kernel(k, fn);
    });
}

template <typename SpecHolder, typename BuildFn>
std::vector<std::string>
    verify_impl(const py::dict& d, const std::string& arch, const char* fn, BuildFn build_fn)
{
    return with_kernel<SpecHolder>(d, arch, fn, build_fn, rocke_bind::verify_kernel);
}

std::string prep_lower_llvm(const py::dict& d, const std::string& arch)
{
    return lower_llvm_impl<PrepSpec>(d,
                                     arch,
                                     "rocke_library_engine.gfx950_kda_chunk_prep_lower_llvm",
                                     rocke_build_gfx950_kda_chunk_prep_new);
}

std::string prep_serialize_ir(const py::dict& d, const std::string& arch)
{
    return serialize_ir_impl<PrepSpec>(d,
                                       arch,
                                       "rocke_library_engine.gfx950_kda_chunk_prep_serialize_ir",
                                       rocke_build_gfx950_kda_chunk_prep_new);
}

std::vector<std::string> prep_verify(const py::dict& d, const std::string& arch)
{
    return verify_impl<PrepSpec>(d,
                                 arch,
                                 "rocke_library_engine.gfx950_kda_chunk_prep_verify",
                                 rocke_build_gfx950_kda_chunk_prep_new);
}

std::string fused_lower_llvm(const py::dict& d, const std::string& arch)
{
    return lower_llvm_impl<FusedSpec>(d,
                                      arch,
                                      "rocke_library_engine.gfx950_kda_chunk_fused_lower_llvm",
                                      rocke_build_gfx950_kda_chunk_fused_new);
}

std::string fused_serialize_ir(const py::dict& d, const std::string& arch)
{
    return serialize_ir_impl<FusedSpec>(d,
                                        arch,
                                        "rocke_library_engine.gfx950_kda_chunk_fused_serialize_ir",
                                        rocke_build_gfx950_kda_chunk_fused_new);
}

std::vector<std::string> fused_verify(const py::dict& d, const std::string& arch)
{
    return verify_impl<FusedSpec>(d,
                                  arch,
                                  "rocke_library_engine.gfx950_kda_chunk_fused_verify",
                                  rocke_build_gfx950_kda_chunk_fused_new);
}

std::string scan_lower_llvm(const py::dict& d, const std::string& arch)
{
    return lower_llvm_impl<ScanSpec>(d,
                                     arch,
                                     "rocke_library_engine.gfx950_kda_chunk_scan_lower_llvm",
                                     rocke_build_gfx950_kda_chunk_scan_new);
}

std::string scan_serialize_ir(const py::dict& d, const std::string& arch)
{
    return serialize_ir_impl<ScanSpec>(d,
                                       arch,
                                       "rocke_library_engine.gfx950_kda_chunk_scan_serialize_ir",
                                       rocke_build_gfx950_kda_chunk_scan_new);
}

std::vector<std::string> scan_verify(const py::dict& d, const std::string& arch)
{
    return verify_impl<ScanSpec>(d,
                                 arch,
                                 "rocke_library_engine.gfx950_kda_chunk_scan_verify",
                                 rocke_build_gfx950_kda_chunk_scan_new);
}

} // namespace

void register_gfx950_kda_chunkwise(py::module_& m)
{
    m.def("gfx950_kda_chunk_prep_lower_llvm", &prep_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def(
        "gfx950_kda_chunk_prep_serialize_ir", &prep_serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("gfx950_kda_chunk_prep_verify", &prep_verify, py::arg("spec"), py::arg("arch"));

    m.def("gfx950_kda_chunk_fused_lower_llvm", &fused_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("gfx950_kda_chunk_fused_serialize_ir",
          &fused_serialize_ir,
          py::arg("spec"),
          py::arg("arch"));
    m.def("gfx950_kda_chunk_fused_verify", &fused_verify, py::arg("spec"), py::arg("arch"));

    m.def("gfx950_kda_chunk_scan_lower_llvm", &scan_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def(
        "gfx950_kda_chunk_scan_serialize_ir", &scan_serialize_ir, py::arg("spec"), py::arg("arch"));
    m.def("gfx950_kda_chunk_scan_verify", &scan_verify, py::arg("spec"), py::arg("arch"));
}
