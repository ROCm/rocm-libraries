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
#include "spec_dict_readers.hpp"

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

// The strict readers and the build/lower/serialize/verify driver are shared with
// the other library bridges (spec_dict_readers.hpp). Local to this bridge: the
// float reader (an int or float, not numbers.Real) and the flag wrapper.
using rocke_bind::dict_get_required;
using rocke_bind::lower_llvm_impl;
using rocke_bind::read_int;
using rocke_bind::read_str;
using rocke_bind::serialize_ir_impl;
using rocke_bind::verify_impl;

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

void parse_tile(const py::dict& d, rocke_gfx950_kda_tile_spec_t& t)
{
    size_t recognized = 0;
    auto int_field = [&](const char* key, int& out) {
        out = read_int(key, dict_get_required(d, key, recognized, "KdaTileSpec"));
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
    auto v = dict_get_required(d, "tile", recognized, owner);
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
        spec.head_k
            = read_int("head_k", dict_get_required(d, "head_k", recognized, "KdaChunkPrepSpec"));
        spec.head_v
            = read_int("head_v", dict_get_required(d, "head_v", recognized, "KdaChunkPrepSpec"));
        strings[0] = read_str(
            "dtype", dict_get_required(d, "dtype", recognized, "KdaChunkPrepSpec"), spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkPrepSpec");
        strings[1] = read_str(
            "name", dict_get_required(d, "name", recognized, "KdaChunkPrepSpec"), spec.name);
        spec.raw_inputs
            = read_bool("KdaChunkPrepSpec",
                        "raw_inputs",
                        dict_get_required(d, "raw_inputs", recognized, "KdaChunkPrepSpec"));
        spec.fuse_qk_l2norm
            = read_bool("KdaChunkPrepSpec",
                        "fuse_qk_l2norm",
                        dict_get_required(d, "fuse_qk_l2norm", recognized, "KdaChunkPrepSpec"));
        spec.fuse_gate
            = read_bool("KdaChunkPrepSpec",
                        "fuse_gate",
                        dict_get_required(d, "fuse_gate", recognized, "KdaChunkPrepSpec"));
        spec.fuse_beta_sigmoid
            = read_bool("KdaChunkPrepSpec",
                        "fuse_beta_sigmoid",
                        dict_get_required(d, "fuse_beta_sigmoid", recognized, "KdaChunkPrepSpec"));
        spec.has_dt_bias
            = read_bool("KdaChunkPrepSpec",
                        "has_dt_bias",
                        dict_get_required(d, "has_dt_bias", recognized, "KdaChunkPrepSpec"));
        spec.lower_bound = read_double(
            "lower_bound", dict_get_required(d, "lower_bound", recognized, "KdaChunkPrepSpec"));
        strings[2] = read_str("gate_kind",
                              dict_get_required(d, "gate_kind", recognized, "KdaChunkPrepSpec"),
                              spec.gate_kind);
        spec.kv_group = read_int("kv_group",
                                 dict_get_required(d, "kv_group", recognized, "KdaChunkPrepSpec"));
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
        spec.head_k
            = read_int("head_k", dict_get_required(d, "head_k", recognized, "KdaChunkFusedSpec"));
        spec.head_v
            = read_int("head_v", dict_get_required(d, "head_v", recognized, "KdaChunkFusedSpec"));
        strings[0] = read_str(
            "dtype", dict_get_required(d, "dtype", recognized, "KdaChunkFusedSpec"), spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkFusedSpec");
        spec.has_initial_state
            = read_bool("KdaChunkFusedSpec",
                        "has_initial_state",
                        dict_get_required(d, "has_initial_state", recognized, "KdaChunkFusedSpec"));
        spec.store_final_state
            = read_bool("KdaChunkFusedSpec",
                        "store_final_state",
                        dict_get_required(d, "store_final_state", recognized, "KdaChunkFusedSpec"));
        spec.prefetch_inputs
            = read_bool("KdaChunkFusedSpec",
                        "prefetch_inputs",
                        dict_get_required(d, "prefetch_inputs", recognized, "KdaChunkFusedSpec"));
        spec.overlay_lds
            = read_bool("KdaChunkFusedSpec",
                        "overlay_lds",
                        dict_get_required(d, "overlay_lds", recognized, "KdaChunkFusedSpec"));
        strings[1] = read_str(
            "name", dict_get_required(d, "name", recognized, "KdaChunkFusedSpec"), spec.name);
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
        spec.head_k
            = read_int("head_k", dict_get_required(d, "head_k", recognized, "KdaChunkScanSpec"));
        spec.head_v
            = read_int("head_v", dict_get_required(d, "head_v", recognized, "KdaChunkScanSpec"));
        strings[0] = read_str(
            "dtype", dict_get_required(d, "dtype", recognized, "KdaChunkScanSpec"), spec.dtype);
        parse_tile_attr(d, recognized, spec.tile, "KdaChunkScanSpec");
        spec.has_initial_state
            = read_bool("KdaChunkScanSpec",
                        "has_initial_state",
                        dict_get_required(d, "has_initial_state", recognized, "KdaChunkScanSpec"));
        spec.store_final_state
            = read_bool("KdaChunkScanSpec",
                        "store_final_state",
                        dict_get_required(d, "store_final_state", recognized, "KdaChunkScanSpec"));
        spec.min_occupancy = read_int(
            "min_occupancy", dict_get_required(d, "min_occupancy", recognized, "KdaChunkScanSpec"));
        spec.value_splits = read_int(
            "value_splits", dict_get_required(d, "value_splits", recognized, "KdaChunkScanSpec"));
        spec.token_major_io
            = read_bool("KdaChunkScanSpec",
                        "token_major_io",
                        dict_get_required(d, "token_major_io", recognized, "KdaChunkScanSpec"));
        strings[1] = read_str(
            "name", dict_get_required(d, "name", recognized, "KdaChunkScanSpec"), spec.name);
        if(recognized != d.size())
            throw py::type_error("unexpected field in KdaChunkScanSpec");
    }
};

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
