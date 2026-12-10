/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_dgrad_weight_flip.h
 *
 * C99 port of:
 *   library/kernels/common/conv_dgrad_weight_flip.py
 *   (DgradWeightFlipSpec + build_conv_dgrad_weight_flip)
 *
 * Weight transform for a stride-1 dgrad run through the forward kernels. A
 * stride-1 dgrad is a forward convolution of dY with the filter flipped in both
 * spatial axes and its two channel axes swapped:
 *
 *   W'[g][c][y][x][k] = W[g][k][Y-1-y][X-1-x][c],   p' = d * (Y - 1) - p
 *
 * W is [G][kpg][T][cpg] (T = Y * X taps) and W' is [G][cpg][T][kpg]. The
 * element type does not matter (a permutation of 16-bit values), so one binary
 * serves fp16 and bf16. Each thread moves an 8 x 8 block: eight 16-byte loads,
 * a register transpose, eight 16-byte stores. Requires kpg % 8 == 0 and
 * cpg % 8 == 0.
 *
 * Kernel signature:
 *   w_ptr    : i16 global ptr (readonly) -- W  [G * kpg * T * cpg]
 *   wt_ptr   : i16 global ptr            -- W' [G * cpg * T * kpg]
 *   kpg      : i32 -- output channels per group (multiple of 8)
 *   cpg      : i32 -- input channels per group (multiple of 8)
 *   taps     : i32 -- Y * X
 *   w_bytes  : i32 -- ABI boundary
 *   wt_bytes : i32 -- ABI boundary
 *
 * Grid: (ceil(kpg / (8 * block_size)), cpg / 8, G * taps); block
 * (block_size, 1, 1).
 */
#ifndef ROCKE_INSTANCE_CONV_DGRAD_WEIGHT_FLIP_H
#define ROCKE_INSTANCE_CONV_DGRAD_WEIGHT_FLIP_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h" /* for rocke_llvm_flavor_t */

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------- DgradWeightFlipSpec
 *
 * Mirror of Python DgradWeightFlipSpec (frozen dataclass):
 *
 *   block_size: int = 64   -- 32, 64, 128 or 256
 *   name:       str = "conv_dgrad_wflip"
 */
typedef struct rocke_dgrad_weight_flip_spec
{
    int block_size; /* default 64 */
    const char* name; /* default "conv_dgrad_wflip" */
} rocke_dgrad_weight_flip_spec_t;

/* Default-constructed spec (every field == the Python dataclass default). */
rocke_dgrad_weight_flip_spec_t rocke_dgrad_weight_flip_spec_default(void);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap).
 * ROCKE_ERR_VALUE on a name that does not fit. */
rocke_status_t rocke_dgrad_weight_flip_kernel_name(const rocke_dgrad_weight_flip_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);

/* spec.validate(). Returns true if valid; false + reason string otherwise. */
bool rocke_dgrad_weight_flip_is_valid_spec(const rocke_dgrad_weight_flip_spec_t* spec,
                                           char* reason,
                                           size_t reason_cap);

/* dgrad_weight_flip_supported(kpg, cpg): both channel counts move 8 at a time. */
bool rocke_dgrad_weight_flip_supported(long long kpg, long long cpg);

/* Build the weight-flip kernel IR into the (initialised) builder b.
 * Returns b->kernel on success, NULL on error (check b's sticky error). */
rocke_kernel_def_t* rocke_build_conv_dgrad_weight_flip(rocke_ir_builder_t* b,
                                                       const rocke_dgrad_weight_flip_spec_t* spec,
                                                       const char* arch);

/* Validate spec, init b with spec.kernel_name(), then build. b is zeroed
 * first, so on any failure (including a name that does not fit) it holds the
 * error and can be queried and rocke_ir_builder_free()d. */
rocke_kernel_def_t* rocke_build_conv_dgrad_weight_flip_new(
    rocke_ir_builder_t* b, const rocke_dgrad_weight_flip_spec_t* spec, const char* arch);

/* Launch grid: (max(1, ceil(kpg / (8 * block_size))), cpg / 8, groups * taps). */
void rocke_dgrad_weight_flip_grid(const rocke_dgrad_weight_flip_spec_t* spec,
                                  long long groups,
                                  long long kpg,
                                  long long cpg,
                                  long long taps,
                                  int* out_gx,
                                  int* out_gy,
                                  int* out_gz);

/* The kernel signature (7 entries: w_ptr, wt_ptr, kpg, cpg, taps, w_bytes,
 * wt_bytes). arena must not be NULL. */
rocke_status_t rocke_dgrad_weight_flip_signature(rocke_arena_t* arena,
                                                 const rocke_dgrad_weight_flip_spec_t* spec,
                                                 const rocke_sig_entry_t** out_items,
                                                 size_t* out_count);

/* Convenience: build + lower to LLVM IR in one shot. */
rocke_status_t rocke_dgrad_weight_flip_lower_to_llvm(const rocke_dgrad_weight_flip_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_CONV_DGRAD_WEIGHT_FLIP_H */
