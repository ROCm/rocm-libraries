// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_binding_common.hpp"
#include "rocke/instance_gfx950_attention_dense_builder.h"

namespace py = pybind11;

namespace
{
struct DenseSpec
{
    rocke_gfx950_attention_dense_spec_t spec = rocke_gfx950_attention_dense_spec_default();
    std::array<py::object, 3> base_strings;
    std::array<py::object, 2> arch_strings;

    explicit DenseSpec(const py::dict& d)
    {
        rocke_dense_bind::SpecReader r{d, "Gfx950AttentionDenseSpec"};
        r.read_base(spec.base, base_strings);
        arch_strings = {r.text("kv_storage_dtype", spec.kv_storage_dtype, true),
                        r.text("pv_loop_order", spec.pv_loop_order, true)};
        r.field("lds_v_row_pad", spec.lds_v_row_pad);
        r.field("wide_lds_dma", spec.wide_lds_dma);
        r.field("emit_lse", spec.emit_lse);
        r.field("dropout", spec.dropout);
        r.field("dropout_mask", spec.dropout_mask);
        r.field("right_bound", spec.right_bound);
        r.field("kv_segments", spec.kv_segments);
        r.field("use_additive_bias", spec.use_additive_bias);
        r.field("lds_num_buffers", spec.lds_num_buffers);
        r.field("lds_k_row_pad", spec.lds_k_row_pad);
        r.field("lazy_rescale_threshold", spec.lazy_rescale_threshold);
        r.field("use_exp2_fast", spec.use_exp2_fast);
        r.field("exp_per_pv_step", spec.exp_per_pv_step, &spec.has_exp_per_pv_step);
        r.field("partial_vmcnt_prefetch", spec.partial_vmcnt_prefetch);
        r.field("pv_priority", spec.pv_priority);
        r.field("pv_sched_fence", spec.pv_sched_fence, &spec.has_pv_sched_fence);
        r.field("pv_sched_fence_mask", spec.pv_sched_fence_mask);
        r.field("pv_sched_group_template",
                spec.pv_sched_group_template,
                &spec.has_pv_sched_group_template);
        r.field("pv_sched_group_ds_read", spec.pv_sched_group_ds_read);
        r.field("iglp_mode", spec.iglp_mode, &spec.has_iglp_mode);
        r.field("causal_diag_split", spec.causal_diag_split);
        r.field("o_store_width", spec.o_store_width);
        r.field("scalar_dma_offset", spec.scalar_dma_offset);
        r.field("scalar_mask_key", spec.scalar_mask_key);
        r.finish();
    }
};
} // namespace

void register_gfx950_attention_dense(py::module_& m)
{
    rocke_dense_bind::register_family<DenseSpec,
                                      rocke_gfx950_build_attention_dense_new,
                                      rocke_gfx950_supports_attention_dense>(
        m, "gfx950_attention_dense");
}
