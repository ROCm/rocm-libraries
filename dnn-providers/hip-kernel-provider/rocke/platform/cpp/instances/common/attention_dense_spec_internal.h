// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_ATTENTION_DENSE_SPEC_INTERNAL_H
#define ROCKE_ATTENTION_DENSE_SPEC_INTERNAL_H

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/instance_attention_dense_spec.h"
#include <string>

/* Per-spec storage hooks. The public base C API uses two-byte K/V and no
 * storage name token; a concrete spec supplies its own answers here. */
namespace rocke_dense_detail
{
constexpr int base_kv_elem_bytes = 2;

bool validate(const rocke_attention_dense_spec_t* s,
              const rocke_attention_dense_traits_t* t,
              bool lookahead,
              int kv_elem_bytes,
              char* reason,
              size_t cap);
bool preflight(const rocke_attention_dense_spec_t* s,
               const rocke_attention_dense_traits_t* t,
               bool lookahead,
               int kv_elem_bytes,
               rocke_attention_dense_validate_fn arch_validate,
               const void* ctx,
               char* reason,
               size_t cap);
rocke_status_t kernel_name(const rocke_attention_dense_spec_t* s,
                           const rocke_attention_dense_name_parts_t* np,
                           const char* kv_storage_token,
                           char* out,
                           size_t out_cap);
rocke_status_t
    grid(const rocke_attention_dense_spec_t* base, bool lookahead, int kv_segments, int out[3]);
rocke_status_t block(const rocke_attention_dense_spec_t* base, int out[3]);
/* The last check of Python's base __post_init__, run by the arch validators because
 * emit_lse is an arch field in C; no later base check can fail for a spec reaching
 * it. hipDNN defines ALiBi on the top-left diagonal only; off it, the LSE depends on
 * which query index the term uses (O does not). */
bool validate_alibi_lse(const rocke_attention_dense_spec_t& base,
                        bool emit_lse,
                        char* reason,
                        size_t cap);
/* The kernel-name part of the resolved mode (NULL = ALiBi off, no part); false for an
 * unknown mode. */
bool set_alibi_name_part(const char* resolved_mode, rocke_attention_dense_name_parts_t* out);
std::string partial_tile_reason(const rocke_attention_dense_spec_t* base);

/* The runtime kernarg ABI both architectures share. An arch fills only what
 * differs between them; everything else is derived from the base spec. */
struct abi_t
{
    const rocke_attention_dense_spec_t* base;
    const char* arch; /* names fast-division refusals */
    bool runtime_shape; /* shape scalars are kernargs, not baked */
    bool lookahead; /* the arch's right_bound != 0 */
    bool baked_shape_fallback; /* non-persistent baked specs still pass b/sq/skv */
    const char* fp8_kv_dtype; /* K/V storage dtype with k_scale/v_scale; NULL otherwise */
    bool varlen_ptrs; /* cu_seqlens_q / cu_seqlens_kv follow the sinks */
    bool emit_lse;
    int kv_segments;
    bool use_additive_bias;
};
/* The shape scalars only (empty unless runtime_shape). */
rocke_status_t abi_runtime_param_fields(const abi_t& abi, rocke_attention_dense_fields_t* out);
/* The shape scalars and fast-division pairs, in signature order. */
rocke_status_t abi_kernarg_fields(const abi_t& abi, rocke_attention_dense_fields_t* out);
rocke_status_t abi_signature(rocke_arena_t* arena,
                             const abi_t& abi,
                             const rocke_sig_entry_t** items,
                             size_t* count);
bool abi_runtime_args(const abi_t& abi,
                      rocke_attention_dense_runtime_args_t* out,
                      char* reason,
                      size_t cap);
} // namespace rocke_dense_detail

#endif /* ROCKE_ATTENTION_DENSE_SPEC_INTERNAL_H */
