/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_qwen3_qk_norm_rope.h -- C ABI of the C++ twin of
 * platform/python/rocke/instances/gfx1250/qwen3_qk_norm_rope.py;
 * hand-maintained.
 *
 * Rules: what a function returns is owned by the caller (free with free(); a
 * list of strings: free each string, then the list); errors of entries
 * that take the builder are recorded on it (false / NULL / -1), the
 * others fill reason.
 */
#ifndef ROCKE_INSTANCE_QWEN3_QK_NORM_ROPE_H
#define ROCKE_INSTANCE_QWEN3_QK_NORM_ROPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocke_qwen3_qk_norm_rope_spec rocke_qwen3_qk_norm_rope_spec_t;

/* py: Qwen3QkNormRopeSpec */
typedef struct rocke_qwen3_qk_norm_rope_spec
{
    int num_heads;
    int head_dim;
    const char* dtype;
    double eps;
    const char* rope_layout;
    int block_size;
    const char* name;
} rocke_qwen3_qk_norm_rope_spec_t;

/* py: Qwen3QkNormRopeSpec.__post_init__ */
bool rocke_qwen3_qk_norm_rope_spec_validate(const rocke_qwen3_qk_norm_rope_spec_t* self,
                                            char* reason,
                                            size_t reason_cap);

/* py: Qwen3QkNormRopeSpec.kernel_name */
rocke_status_t rocke_qwen3_qk_norm_rope_spec_kernel_name(
    const rocke_qwen3_qk_norm_rope_spec_t* self, char* out, size_t out_cap);

/* py: Qwen3QkNormRopeSpec<default>. Python's field defaults. */
rocke_qwen3_qk_norm_rope_spec_t rocke_qwen3_qk_norm_rope_spec_default(void);

/* py: build_qwen3_qk_norm_rope */
rocke_kernel_def_t* rocke_build_qwen3_qk_norm_rope_new(rocke_ir_builder_t* b,
                                                       const rocke_qwen3_qk_norm_rope_spec_t* spec,
                                                       const char* arch);

/* py: qwen3_qk_norm_rope_grid. 1D grid: one thread per ``(token, head)`` row. */
bool rocke_qwen3_qk_norm_rope_grid(int num_tokens,
                                   const rocke_qwen3_qk_norm_rope_spec_t* spec,
                                   int* out);

/* py: build_qwen3_qk_norm_rope's `_require_supported(arch)` check (hand-added
 * entry). Returns true when `arch` is a known target (NULL means "gfx1250", the
 * Python default). Otherwise returns false and writes the NotImplementedError
 * message the Python build raises into `reason`; the caller's buffer carries
 * the whole text, which the builder's 256-byte error record would cut. */
bool rocke_qwen3_qk_norm_rope_arch_supported(const char* arch, char* reason, size_t reason_cap);

/* The kernel attribute max_workgroup_size as Python stores it: block_size
 * itself, whatever type it has, which the IR serializer encodes by type
 * (b:true, i:64, f:4.0, s:"4"). `kind` selects the field read. */
typedef enum
{
    ROCKE_QWEN3_QK_NORM_ROPE_ATTR_INT = 0, /* i */
    ROCKE_QWEN3_QK_NORM_ROPE_ATTR_BOOL, /* i != 0 */
    ROCKE_QWEN3_QK_NORM_ROPE_ATTR_FLOAT, /* f */
    ROCKE_QWEN3_QK_NORM_ROPE_ATTR_STR /* s (NUL-terminated) */
} rocke_qwen3_qk_norm_rope_attr_kind_t;

typedef struct rocke_qwen3_qk_norm_rope_block_attr
{
    rocke_qwen3_qk_norm_rope_attr_kind_t kind;
    int64_t i;
    double f;
    const char* s;
} rocke_qwen3_qk_norm_rope_block_attr_t;

/* py: build_qwen3_qk_norm_rope for a caller that already ran the validator and
 * the arch check with Python's own conversions and names the kernel itself
 * (hand-added entry). Runs neither the validator nor the generated name;
 * `kernel_name` NULL uses the generated name. `block_attr` NULL stores the
 * spec's block_size as an int attribute; otherwise the typed attribute (the
 * lowering reads only an int attribute, so a typed one is for serializing).
 * Errors are recorded on `b`. */
rocke_kernel_def_t* rocke_build_qwen3_qk_norm_rope_named_new(
    rocke_ir_builder_t* b,
    const rocke_qwen3_qk_norm_rope_spec_t* spec,
    const char* arch,
    const char* kernel_name,
    const rocke_qwen3_qk_norm_rope_block_attr_t* block_attr);
#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_QWEN3_QK_NORM_ROPE_H */
