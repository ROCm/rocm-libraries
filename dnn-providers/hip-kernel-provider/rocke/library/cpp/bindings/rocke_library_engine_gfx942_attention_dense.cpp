// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_binding_common.hpp"
#include "rocke/instance_gfx942_attention_dense_builder.h"

namespace py = pybind11;

namespace
{
struct DenseSpec
{
    rocke_gfx942_attention_dense_spec_t spec = rocke_gfx942_attention_dense_spec_default();
    std::array<py::object, 3> base_strings;
    py::object pv_loop_order_str;

    explicit DenseSpec(const py::dict& d)
    {
        rocke_dense_bind::SpecReader r{d, "Gfx942AttentionDenseSpec"};
        r.read_base(spec.base, base_strings);
        pv_loop_order_str = r.text("pv_loop_order", spec.pv_loop_order);
        r.field("lds_row_pad", spec.lds_row_pad);
        r.field("v_row_pad", spec.v_row_pad, &spec.has_v_row_pad);
        r.field("use_cfvst", spec.use_cfvst, &spec.has_use_cfvst);
        r.field("use_v_swizzle", spec.use_v_swizzle, &spec.has_use_v_swizzle);
        r.field("use_exp2_fast", spec.use_exp2_fast, &spec.has_use_exp2_fast);
        r.field("iglp", spec.iglp);
        r.field("lds_num_buffers", spec.lds_num_buffers);
        r.field("v_reg_prefetch", spec.v_reg_prefetch);
        r.field("iglp_mode", spec.iglp_mode);
        r.field("o_store_width", spec.o_store_width);
        r.field("pv_priority", spec.pv_priority);
        r.field("pv_sched_fence_mask", spec.pv_sched_fence_mask, &spec.has_pv_sched_fence_mask);
        r.field("causal_diag_split", spec.causal_diag_split);
        r.field("window_wave_skip", spec.window_wave_skip);
        r.field("emit_lse", spec.emit_lse);
        r.field("kv_segments", spec.kv_segments);
        r.field("use_additive_bias", spec.use_additive_bias);
        r.field("use_bias_x4", spec.use_bias_x4, &spec.has_use_bias_x4);
        r.finish();
    }
};

// A reason as native bytes: the native reason buffer can cut a long reason
// mid-codepoint, so undecodable bytes survive as surrogate escapes.
py::str reason_text(const char* reason)
{
    PyObject* text = PyUnicode_DecodeUTF8(
        reason, static_cast<Py_ssize_t>(std::strlen(reason)), "surrogateescape");
    if(!text)
        throw py::error_already_set();
    return py::reinterpret_steal<py::str>(text);
}

py::list field_names(const rocke_attention_dense_fields_t& fields)
{
    py::list out;
    for(size_t i = 0; i < fields.count; ++i)
        out.append(fields.names[i]);
    return out;
}

void require_ok(rocke_status_t status, const char* what)
{
    if(status != ROCKE_OK)
        throw std::runtime_error(std::string("gfx942_attention_dense_describe: ") + what
                                 + " failed");
}

py::list int3(const int (&v)[3])
{
    return py::list(py::make_tuple(v[0], v[1], v[2]));
}

// The native host view of one spec: verdicts, resolved knobs, launch geometry and
// the runtime kernarg ABI with its values. A refused spec still returns (its
// verdicts and reasons); a malformed one raises like the build entries.
py::dict describe(const py::dict& d, const std::string& arch)
{
    const char* target = require_arch(arch);
    if(arch.find('\0') != std::string::npos)
        throw py::value_error("arch contains an embedded NUL");
    DenseSpec ds(d);
    const auto* s = &ds.spec;
    char reason[ROCKE_ATTENTION_DENSE_REASON_CAP] = {};
    py::dict out;
    out["valid"] = rocke_gfx942_attention_dense_spec_validate(s, reason, sizeof(reason));
    out["reason"] = reason_text(reason);
    reason[0] = '\0';
    const bool supported = rocke_gfx942_supports_attention_dense(s, target, reason, sizeof(reason));
    out["supports"] = supported;
    out["supports_reason"] = reason_text(reason);
    if(!supported)
        return out;
    out["resolved_use_cfvst"] = rocke_gfx942_attention_dense_resolved_use_cfvst(s);
    out["resolved_v_row_pad"] = rocke_gfx942_attention_dense_resolved_v_row_pad(s);
    out["resolved_use_v_swizzle"] = rocke_gfx942_attention_dense_resolved_use_v_swizzle(s);
    out["resolved_use_exp2_fast"] = rocke_gfx942_attention_dense_resolved_use_exp2_fast(s);
    out["resolved_use_bias_x4"] = rocke_gfx942_attention_dense_resolved_use_bias_x4(s);
    out["resolved_waves_per_eu"] = rocke_gfx942_attention_dense_resolved_waves_per_eu(s);
    out["resolved_persist_decode"]
        = rocke_attention_dense_spec_resolved_persist_decode(&s->base, false);
    out["resolved_nonpersist_decode"]
        = rocke_attention_dense_spec_resolved_nonpersist_decode(&s->base, false);
    out["runtime_shape"] = rocke_gfx942_attention_dense_runtime_shape(s);
    out["reads_strides"] = rocke_gfx942_dense_reads_strides(s);
    out["bf16_cfvst_supported"] = rocke_gfx942_dense_bf16_cfvst_supported(s);
    out["lds_row_stride"] = rocke_gfx942_dense_lds_row_stride(s);
    out["k_group_pad_active"] = rocke_gfx942_dense_k_group_pad_active(&s->base);
    out["k_group_stride"] = rocke_gfx942_dense_k_group_stride(&s->base);
    int64_t lds_bytes = 0;
    require_ok(rocke_gfx942_dense_lds_bytes(s, &lds_bytes), "lds_bytes");
    out["lds_bytes"] = lds_bytes;
    int dims[3];
    require_ok(rocke_gfx942_attention_dense_grid(s, dims), "grid");
    out["grid"] = int3(dims);
    require_ok(rocke_gfx942_attention_dense_block(s, dims), "block");
    out["block"] = int3(dims);
    rocke_attention_dense_fields_t fields{};
    require_ok(rocke_gfx942_attention_dense_runtime_param_fields(s, &fields),
               "runtime_param_fields");
    out["runtime_param_fields"] = field_names(fields);
    require_ok(rocke_gfx942_attention_dense_runtime_kernarg_fields(s, &fields),
               "runtime_kernarg_fields");
    out["runtime_kernarg_fields"] = field_names(fields);
    rocke_attention_dense_runtime_args_t args{};
    reason[0] = '\0';
    const bool args_ok
        = rocke_gfx942_attention_dense_runtime_args(s, &args, reason, sizeof(reason));
    out["runtime_args_ok"] = args_ok;
    out["runtime_args_reason"] = reason_text(reason);
    py::list values;
    for(size_t i = 0; args_ok && i < args.count; ++i)
        values.append(py::make_tuple(args.items[i].name, args.items[i].value));
    out["runtime_args"] = values;
    return out;
}
} // namespace

void register_gfx942_attention_dense(py::module_& m)
{
    rocke_dense_bind::register_family<DenseSpec,
                                      rocke_gfx942_build_attention_dense_new,
                                      rocke_gfx942_supports_attention_dense>(
        m, "gfx942_attention_dense");
    m.def("gfx942_attention_dense_describe", &describe, py::arg("spec"), py::arg("arch"));
}
