/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * Host-only mirror of library/kernels/gfx942/attention_dense.py. No IR builders
 * live here. The shared spec, validation, decode policy and name join belong to
 * instance_attention_dense_spec.h; this layer supplies the gfx942 overrides.
 *
 * Tri-state optional fields retain their presence (has_*), not just their
 * resolved meaning, because explicit overrides affect validation and kernel
 * names. Strings are caller-owned and use rocke_py_str_repr's Unicode limits.
 *
 * validate mirrors Gfx942AttentionDenseSpec.__post_init__; supports additionally
 * runs shared preflight, gfx942 knob admission, KV-segment and LDS-capacity
 * checks in Python's exact order. Property/name/launch accessors require a
 * supported spec. runtime_args has the additional fast-division dividend check,
 * just as Python does; it is not folded into supports.
 */
#ifndef ROCKE_INSTANCE_GFX942_ATTENTION_DENSE_H
#define ROCKE_INSTANCE_GFX942_ATTENTION_DENSE_H

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/instance_attention_dense_spec.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rocke_gfx942_attention_dense_spec
{
    rocke_attention_dense_spec_t base;
    int lds_row_pad; /* 8 */
    bool has_v_row_pad;
    int v_row_pad;
    bool has_use_cfvst;
    bool use_cfvst;
    bool has_use_v_swizzle;
    bool use_v_swizzle;
    bool has_use_exp2_fast;
    bool use_exp2_fast;
    bool iglp; /* false */
    int lds_num_buffers; /* 1 */
    bool v_reg_prefetch; /* false */
    int iglp_mode; /* 0 */
    const char* pv_loop_order; /* "d_major" */
    int o_store_width; /* 4 */
    int pv_priority; /* 0 */
    bool has_pv_sched_fence_mask;
    int pv_sched_fence_mask;
    bool causal_diag_split; /* false */
    bool window_wave_skip; /* false */
    bool emit_lse; /* false */
    int kv_segments; /* 1 */
    bool use_additive_bias; /* false */
    bool has_use_bias_x4;
    bool use_bias_x4;
    bool qk_lookahead; /* false */
    const char* kv_storage_dtype; /* NULL or "fp8e4m3" */
    /* Keys visible ahead of the diagonal (causal only; 0 = plain causal). */
    int right_bound; /* 0 */
} rocke_gfx942_attention_dense_spec_t;

rocke_gfx942_attention_dense_spec_t rocke_gfx942_attention_dense_spec_default(void);
rocke_attention_dense_traits_t rocke_gfx942_attention_dense_traits(void);
bool rocke_gfx942_attention_dense_spec_validate(const rocke_gfx942_attention_dense_spec_t* spec,
                                                char* reason,
                                                size_t reason_cap);
bool rocke_gfx942_supports_attention_dense(const rocke_gfx942_attention_dense_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);
int rocke_gfx942_attention_dense_kv_elem_bytes(const rocke_gfx942_attention_dense_spec_t* spec);

/* Policy and layout helpers mirroring library/kernels/gfx942/attention_dense.py. */
int rocke_gfx942_dense_rows_per_instr(int head_size);
bool rocke_gfx942_dense_default_use_exp2_fast(int head_size, const char* dtype, bool persistent);
bool rocke_gfx942_dense_default_use_cfvst(int head_size, const char* dtype, bool paged);
/* Exact for every int block_n: the swizzle width reaches 2^31 above block_n = 2^30,
 * and the derived pad is a wide result too, so both are int64 (matching Python's
 * unbounded ints). */
int64_t rocke_gfx942_dense_v_swizzle_width(int block_n);
bool rocke_gfx942_dense_use_v_swizzle(int head_size, const char* dtype, bool paged);
int64_t rocke_gfx942_dense_v_row_pad(int head_size, const char* dtype, int block_n, bool paged);
int rocke_gfx942_dense_tuned_waves_per_eu(int head_size, const char* dtype);
/* Wide results remain exact even for refused specs whose pads exceed int32. */
int64_t rocke_gfx942_dense_lds_row_stride(const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_dense_k_group_pad_active(const rocke_attention_dense_spec_t* base);
int64_t rocke_gfx942_dense_k_group_stride(const rocke_attention_dense_spec_t* base);
bool rocke_gfx942_dense_bf16_cfvst_supported(const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_dense_use_kdb(const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_dense_use_vpf(const rocke_gfx942_attention_dense_spec_t* spec);
/* The opt-in lds_num_buffers=2 / v_reg_prefetch=True pipeline body is selected. */
bool rocke_gfx942_dense_uses_pipeline(const rocke_gfx942_attention_dense_spec_t* spec);
/* V^T row stride (V_LDROW) in elements: block_n plus the resolved V row pad. */
int64_t rocke_gfx942_dense_v_row_stride(const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_dense_reads_strides(const rocke_gfx942_attention_dense_spec_t* spec);
/* ROCKE_ERR_VALUE when head_size is outside 1..128 (no K/V row fits one async-DMA
 * instruction, so the footprint is undefined) or the footprint overflows int64. */
rocke_status_t rocke_gfx942_dense_lds_bytes(const rocke_gfx942_attention_dense_spec_t* spec,
                                            int64_t* out);

/* Resolved per-spec properties. */
bool rocke_gfx942_attention_dense_resolved_use_cfvst(
    const rocke_gfx942_attention_dense_spec_t* spec);
int64_t rocke_gfx942_attention_dense_resolved_v_row_pad(
    const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_attention_dense_resolved_use_v_swizzle(
    const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_attention_dense_resolved_use_exp2_fast(
    const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_attention_dense_resolved_use_bias_x4(
    const rocke_gfx942_attention_dense_spec_t* spec);
int rocke_gfx942_attention_dense_resolved_waves_per_eu(
    const rocke_gfx942_attention_dense_spec_t* spec);
bool rocke_gfx942_attention_dense_runtime_shape(const rocke_gfx942_attention_dense_spec_t* spec);
/* has_keyless_bottom_right_rows(): bottom-right causal where a query row may see
 * no key -- a runtime-shape body, or a baked seqlen_q > seqlen_kv. */
bool rocke_gfx942_attention_dense_has_keyless_bottom_right_rows(
    const rocke_gfx942_attention_dense_spec_t* spec);

rocke_status_t rocke_gfx942_attention_dense_runtime_param_fields(
    const rocke_gfx942_attention_dense_spec_t* spec, rocke_attention_dense_fields_t* out);
rocke_status_t rocke_gfx942_attention_dense_runtime_kernarg_fields(
    const rocke_gfx942_attention_dense_spec_t* spec, rocke_attention_dense_fields_t* out);

rocke_status_t
    rocke_gfx942_attention_dense_name_parts(const rocke_gfx942_attention_dense_spec_t* spec,
                                            rocke_attention_dense_name_parts_t* out);
rocke_status_t rocke_gfx942_attention_dense_kernel_name(
    const rocke_gfx942_attention_dense_spec_t* spec, char* out, size_t out_cap);

rocke_status_t rocke_gfx942_attention_dense_grid(const rocke_gfx942_attention_dense_spec_t* spec,
                                                 int out[3]);
rocke_status_t rocke_gfx942_attention_dense_block(const rocke_gfx942_attention_dense_spec_t* spec,
                                                  int out[3]);
rocke_status_t
    rocke_gfx942_attention_dense_signature(rocke_arena_t* arena,
                                           const rocke_gfx942_attention_dense_spec_t* spec,
                                           const rocke_sig_entry_t** out_items,
                                           size_t* out_count);

bool rocke_gfx942_attention_dense_runtime_args(const rocke_gfx942_attention_dense_spec_t* spec,
                                               rocke_attention_dense_runtime_args_t* out,
                                               char* reason,
                                               size_t reason_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif
#endif /* ROCKE_INSTANCE_GFX942_ATTENTION_DENSE_H */
