// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * library/cpp/bindings/rocke_library_engine_gfx950_gdn_decode.cpp --
 * pybind11 bindings for the gfx950 GDN & KDA single-token decode kernel
 * family. Mirrors library/kernels/gfx950/gdn_decode.py, including strict
 * bool (bool_flag_reason / PyBool_Check), numbers.Integral, numbers.Real,
 * and strict str (PyUnicode_CheckExact) trust boundaries.
 *
 * register_gfx950_gdn_decode(m) adds:
 *   gfx950_gdn_decode_{lower_llvm,serialize_ir,verify}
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
#include "rocke/arch_target.h"
#include "rocke/instance_gfx950_gdn_decode.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"
}

namespace py = pybind11;

namespace
{

// The strict readers and the build/lower/serialize/verify driver are shared with
// the KDA bridges (spec_dict_readers.hpp). What stays here is this family's
// policy: every field is required, a flag / int / real is refused with the
// validator's "invalid gdn_decode spec for <arch>: ..." text, and an int beyond
// int32 is a ValueError (the KDA bridges raise NotImplementedError).
using rocke_bind::read_str;

// Every GdnDecodeSpec field is required: an absent key would leave the C
// default and silently build a kernel the Python spec does not describe.
py::object dict_get(const py::dict& d, const char* key, size_t& recognized)
{
    return rocke_bind::dict_get_required(d, key, recognized, "GdnDecodeSpec");
}

std::string py_repr_str(py::handle v)
{
    return py::repr(v).cast<std::string>();
}

std::string invalid_prefix(const std::string& arch)
{
    return "invalid gdn_decode spec for " + arch + ": ";
}

// Strict bool check matching bool_flag_reason (type(v) is bool -> PyBool_Check).
// Rejects 1, 0, "true", "false", None, numpy.bool_, etc.
bool read_strict_bool(const std::string& arch, const char* key, py::handle v)
{
    if(!PyBool_Check(v.ptr()))
    {
        throw py::value_error(invalid_prefix(arch) + key + "=" + py_repr_str(v)
                              + ", expected a bool");
    }
    return v.ptr() == Py_True;
}

// Strict int check matching _field_type_error (non-bool numbers.Integral).
// Accepts int, IntEnum, numpy.int32/int64, etc.; rejects bool, float, str, None, overflow.
int read_strict_int(const std::string& arch, const char* key, py::handle v)
{
    if(PyBool_Check(v.ptr()))
    {
        throw py::value_error(invalid_prefix(arch) + key + " must be an integer, got "
                              + py_repr_str(v));
    }
    py::object long_obj;
    PyObject* long_ptr = nullptr;
    if(PyLong_CheckExact(v.ptr()))
    {
        long_ptr = v.ptr();
    }
    else
    {
        py::object integral_abc = py::module_::import("numbers").attr("Integral");
        const int is_inst = PyObject_IsInstance(v.ptr(), integral_abc.ptr());
        if(is_inst < 0)
            throw py::error_already_set();
        if(is_inst == 0)
        {
            throw py::value_error(invalid_prefix(arch) + key + " must be an integer, got "
                                  + py_repr_str(v));
        }
        PyObject* indexed = PyNumber_Index(v.ptr());
        if(!indexed)
            throw py::error_already_set();
        long_obj = py::reinterpret_steal<py::object>(indexed);
        long_ptr = long_obj.ptr();
    }
    int out = 0;
    if(!rocke_bind::as_c_int(long_ptr, out))
    {
        throw py::value_error(invalid_prefix(arch) + key + " out of 32-bit int range, got "
                              + py_repr_str(v));
    }
    return out;
}

// Strict real number check matching _field_type_error (non-bool numbers.Real).
// Accepts float, int, numpy.float64, fractions.Fraction, etc.; rejects bool, str, complex, None.
void check_strict_real(const std::string& arch, const char* key, py::handle v)
{
    if(!rocke_bind::is_real_number(v))
    {
        throw py::value_error(invalid_prefix(arch) + key + " must be a real number, got "
                              + py_repr_str(v));
    }
}

double read_real_double(py::handle v)
{
    if(PyFloat_CheckExact(v.ptr()))
        return PyFloat_AS_DOUBLE(v.ptr());
    const double val = PyFloat_AsDouble(v.ptr());
    if(val == -1.0 && PyErr_Occurred())
        throw py::error_already_set();
    return val;
}

struct GdnDecodeSpecHolder
{
    rocke_gfx950_gdn_decode_spec_t spec = rocke_gfx950_gdn_decode_spec_default();
    std::array<py::object, 7> strings;

    GdnDecodeSpecHolder(const py::dict& d, const std::string& arch)
    {
        size_t recognized = 0;

        // Collect every field first: a missing key is refused by dict_get, and a
        // key the spec does not have leaves recognized != d.size().
        auto v_use_qk_l2norm = dict_get(d, "use_qk_l2norm", recognized);
        auto v_fuse_gate = dict_get(d, "fuse_gate", recognized);
        auto v_simple = dict_get(d, "simple", recognized);
        auto v_fuse_conv = dict_get(d, "fuse_conv", recognized);
        auto v_fuse_out_norm = dict_get(d, "fuse_out_norm", recognized);
        auto v_dpp_reduce = dict_get(d, "dpp_reduce", recognized);
        auto v_xcd_remap = dict_get(d, "xcd_remap", recognized);
        auto v_stream_rows = dict_get(d, "stream_rows", recognized);
        auto v_interleave_cols = dict_get(d, "interleave_cols", recognized);
        auto v_conv_once = dict_get(d, "conv_once", recognized);
        auto v_norm_gate_once = dict_get(d, "norm_gate_once", recognized);
        auto v_out_lds = dict_get(d, "out_lds", recognized);
        auto v_state_saddr = dict_get(d, "state_saddr", recognized);

        auto v_num_k_heads = dict_get(d, "num_k_heads", recognized);
        auto v_num_v_heads = dict_get(d, "num_v_heads", recognized);
        auto v_head_k_dim = dict_get(d, "head_k_dim", recognized);
        auto v_head_v_dim = dict_get(d, "head_v_dim", recognized);
        auto v_wave_size = dict_get(d, "wave_size", recognized);
        auto v_num_warps = dict_get(d, "num_warps", recognized);
        auto v_warp_threads_k = dict_get(d, "warp_threads_k", recognized);
        auto v_blocks_per_v_dim = dict_get(d, "blocks_per_v_dim", recognized);
        auto v_waves_per_eu = dict_get(d, "waves_per_eu", recognized);

        auto v_lower_bound = dict_get(d, "lower_bound", recognized);

        auto v_dtype = dict_get(d, "dtype", recognized);
        auto v_state_dtype = dict_get(d, "state_dtype", recognized);
        auto v_gate_kind = dict_get(d, "gate_kind", recognized);
        auto v_state_load_hint = dict_get(d, "state_load_hint", recognized);
        auto v_state_store_hint = dict_get(d, "state_store_hint", recognized);
        auto v_row_loads = dict_get(d, "row_loads", recognized);
        auto v_name = dict_get(d, "name", recognized);

        if(recognized != d.size())
            throw py::type_error("unexpected field in GdnDecodeSpec");

        // Mirror _spec_error order: check arch before _field_type_error.
        if(rocke_arch_target_from_gfx(arch.c_str()) == nullptr)
        {
            char why[4096] = "";
            rocke_set_unknown_arch_reason(why, sizeof(why), arch.c_str());
            throw py::value_error(invalid_prefix(arch) + why);
        }

        // Mirror _field_type_error order: 13 strict bools, 9 strict ints, lower_bound.
        spec.use_qk_l2norm = read_strict_bool(arch, "use_qk_l2norm", v_use_qk_l2norm);
        spec.fuse_gate = read_strict_bool(arch, "fuse_gate", v_fuse_gate);
        spec.simple = read_strict_bool(arch, "simple", v_simple);
        spec.fuse_conv = read_strict_bool(arch, "fuse_conv", v_fuse_conv);
        spec.fuse_out_norm = read_strict_bool(arch, "fuse_out_norm", v_fuse_out_norm);
        spec.dpp_reduce = read_strict_bool(arch, "dpp_reduce", v_dpp_reduce);
        spec.xcd_remap = read_strict_bool(arch, "xcd_remap", v_xcd_remap);
        spec.stream_rows = read_strict_bool(arch, "stream_rows", v_stream_rows);
        spec.interleave_cols = read_strict_bool(arch, "interleave_cols", v_interleave_cols);
        spec.conv_once = read_strict_bool(arch, "conv_once", v_conv_once);
        spec.norm_gate_once = read_strict_bool(arch, "norm_gate_once", v_norm_gate_once);
        spec.out_lds = read_strict_bool(arch, "out_lds", v_out_lds);
        spec.state_saddr = read_strict_bool(arch, "state_saddr", v_state_saddr);

        spec.num_k_heads = read_strict_int(arch, "num_k_heads", v_num_k_heads);
        spec.num_v_heads = read_strict_int(arch, "num_v_heads", v_num_v_heads);
        spec.head_k_dim = read_strict_int(arch, "head_k_dim", v_head_k_dim);
        spec.head_v_dim = read_strict_int(arch, "head_v_dim", v_head_v_dim);
        spec.wave_size = read_strict_int(arch, "wave_size", v_wave_size);
        spec.num_warps = read_strict_int(arch, "num_warps", v_num_warps);
        spec.warp_threads_k = read_strict_int(arch, "warp_threads_k", v_warp_threads_k);
        spec.blocks_per_v_dim = read_strict_int(arch, "blocks_per_v_dim", v_blocks_per_v_dim);
        spec.waves_per_eu = read_strict_int(arch, "waves_per_eu", v_waves_per_eu);

        check_strict_real(arch, "lower_bound", v_lower_bound);

        strings[0] = read_str("dtype", v_dtype, spec.dtype);
        strings[1] = read_str("state_dtype", v_state_dtype, spec.state_dtype);
        strings[2] = read_str("gate_kind", v_gate_kind, spec.gate_kind);
        if(std::strcmp(spec.gate_kind, "kda") == 0 && spec.fuse_gate != 0)
            spec.lower_bound = read_real_double(v_lower_bound);
        if(!PyUnicode_Check(v_state_load_hint.ptr()))
        {
            throw py::value_error(invalid_prefix(arch)
                                  + "state_load_hint must be one of ('default', 'streaming'), "
                                    "got "
                                  + py_repr_str(v_state_load_hint));
        }
        strings[3] = read_str("state_load_hint", v_state_load_hint, spec.state_load_hint);
        if(!PyUnicode_Check(v_state_store_hint.ptr()))
        {
            throw py::value_error(invalid_prefix(arch)
                                  + "state_store_hint must be one of ('default', 'streaming'), "
                                    "got "
                                  + py_repr_str(v_state_store_hint));
        }
        strings[4] = read_str("state_store_hint", v_state_store_hint, spec.state_store_hint);
        if(!PyUnicode_CheckExact(v_row_loads.ptr()))
        {
            throw py::value_error(invalid_prefix(arch)
                                  + "row_loads must be one of ('auto', 'first', 'late'), got "
                                  + py_repr_str(v_row_loads));
        }
        strings[5] = read_str("row_loads", v_row_loads, spec.row_loads, true);
        strings[6] = read_str("name", v_name, spec.name);
    }
};

// A builder ValueError is the validator's text behind the arch prefix when the
// C validator names a reason; otherwise the builder's own message.
std::string refuse_value(GdnDecodeSpecHolder& s,
                         const char* target,
                         const char* err,
                         const std::string& arch)
{
    char reason[1024] = "";
    if(err && std::strlen(err) == ROCKE_ERR_MSG_CAP - 1
       && !rocke_gfx950_gdn_decode_is_valid_spec(&s.spec, target, reason, sizeof(reason))
       && reason[0] != '\0')
    {
        return invalid_prefix(arch) + reason;
    }
    return err ? err : "invalid spec";
}

std::string gdn_decode_lower_llvm(const py::dict& d, const std::string& arch)
{
    return rocke_bind::lower_llvm_kernel(
        arch,
        "rocke_library_engine.gfx950_gdn_decode_lower_llvm",
        [&] { return GdnDecodeSpecHolder(d, arch); },
        rocke_build_gfx950_gdn_decode_new,
        [&](GdnDecodeSpecHolder& s, const char* target, const char* err) {
            return refuse_value(s, target, err, arch);
        });
}

std::string gdn_decode_serialize_ir(const py::dict& d, const std::string& arch)
{
    return rocke_bind::serialize_ir_kernel(
        arch,
        "rocke_library_engine.gfx950_gdn_decode_serialize_ir",
        [&] { return GdnDecodeSpecHolder(d, arch); },
        rocke_build_gfx950_gdn_decode_new,
        [&](GdnDecodeSpecHolder& s, const char* target, const char* err) {
            return refuse_value(s, target, err, arch);
        });
}

std::vector<std::string> gdn_decode_verify(const py::dict& d, const std::string& arch)
{
    return rocke_bind::verify_kernel_of(
        arch,
        "rocke_library_engine.gfx950_gdn_decode_verify",
        [&] { return GdnDecodeSpecHolder(d, arch); },
        rocke_build_gfx950_gdn_decode_new,
        [&](GdnDecodeSpecHolder& s, const char* target, const char* err) {
            return refuse_value(s, target, err, arch);
        });
}

} // namespace

void register_gfx950_gdn_decode(py::module_& m)
{
    m.def("gfx950_gdn_decode_lower_llvm", &gdn_decode_lower_llvm, py::arg("spec"), py::arg("arch"));
    m.def("gfx950_gdn_decode_serialize_ir",
          &gdn_decode_serialize_ir,
          py::arg("spec"),
          py::arg("arch"));
    m.def("gfx950_gdn_decode_verify", &gdn_decode_verify, py::arg("spec"), py::arg("arch"));
}
