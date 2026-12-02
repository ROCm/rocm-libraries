/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_tf32_presplit.h
 *
 * C99 port of:
 *   library/kernels/common/conv_tf32_presplit.py
 *   (Tf32PresplitSpec + build_conv_tf32_presplit)
 *
 * TF32 global pre-split: split an fp32 operand tensor once into its BF16x3
 * (big, small) halves, ahead of a conv kernel built with the matching
 * tf32_global_presplit flag. The image has the tensor's byte size: chunk j of
 * `group` consecutive elements occupies the bytes of fp32 elements
 * [j * group, (j + 1) * group) and holds the group big halves followed by the
 * group small halves, so a conv loader of vector width `group` reads one
 * chunk at the fp32 vector's own address.
 *
 * Kernel signature:
 *   x_ptr    : f32 global ptr (readonly)   -- the fp32 tensor [elems]
 *   ws_ptr   : bf16 global ptr (writeonly) -- its pre-split image [2 * elems]
 *   elems    : i32 -- element count
 *   x_bytes  : i32 -- source byte size (ABI boundary)
 *   ws_bytes : i32 -- image byte size (ABI boundary)
 *
 * Grid: (ceil(elems / (vec * block_size)), 1, 1); block (block_size, 1, 1).
 */
#ifndef ROCKE_INSTANCE_CONV_TF32_PRESPLIT_H
#define ROCKE_INSTANCE_CONV_TF32_PRESPLIT_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h" /* for rocke_llvm_flavor_t */

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------- Tf32PresplitSpec
 *
 * Mirror of Python Tf32PresplitSpec (frozen dataclass):
 *
 *   group:      int = 4    -- chunk width, the consuming loader's (1, 2 or 4)
 *   vec:        int = 4    -- elements per thread (1, 2 or 4; group divides it)
 *   block_size: int = 256  -- 64, 128, 256, 512 or 1024
 *   name:       str = "conv_tf32_presplit"
 */
typedef struct rocke_tf32_presplit_spec
{
    int group; /* default 4 */
    int vec; /* default 4 */
    int block_size; /* default 256 */
    const char* name; /* default "conv_tf32_presplit" */
} rocke_tf32_presplit_spec_t;

/* Default-constructed spec (every field == the Python dataclass default). */
rocke_tf32_presplit_spec_t rocke_tf32_presplit_spec_default(void);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap). */
rocke_status_t rocke_tf32_presplit_kernel_name(const rocke_tf32_presplit_spec_t* spec,
                                               char* out,
                                               size_t out_cap);

/* spec.validate(). Returns true if valid; false + reason string otherwise. */
bool rocke_tf32_presplit_is_valid_spec(const rocke_tf32_presplit_spec_t* spec,
                                       char* reason,
                                       size_t reason_cap);

/* Build the pre-split kernel IR into the (initialised) builder b.
 * Returns b->kernel on success, NULL on error (check b's sticky error). */
rocke_kernel_def_t* rocke_build_conv_tf32_presplit(rocke_ir_builder_t* b,
                                                   const rocke_tf32_presplit_spec_t* spec,
                                                   const char* arch);

/* Validate spec, init b with spec.kernel_name(), then build. b is zeroed
 * first, so on any failure it holds the error and can be queried and
 * rocke_ir_builder_free()d. */
rocke_kernel_def_t* rocke_build_conv_tf32_presplit_new(rocke_ir_builder_t* b,
                                                       const rocke_tf32_presplit_spec_t* spec,
                                                       const char* arch);

/* Launch grid: (max(1, ceil(elems / (vec * block_size))), 1, 1). */
void rocke_tf32_presplit_grid(
    const rocke_tf32_presplit_spec_t* spec, long long elems, int* out_gx, int* out_gy, int* out_gz);

/* Bytes of one pre-split image of elems fp32 elements: the tensor's own
 * size rounded up to ROCKE_TF32_PRESPLIT_ALIGN (Python
 * tf32_presplit_image_nbytes). */
#define ROCKE_TF32_PRESPLIT_ALIGN 256
long long rocke_tf32_presplit_image_nbytes(long long elems);

/* The kernel signature (5 entries: x_ptr, ws_ptr, elems, x_bytes, ws_bytes).
 * arena must not be NULL. */
rocke_status_t rocke_tf32_presplit_signature(rocke_arena_t* arena,
                                             const rocke_tf32_presplit_spec_t* spec,
                                             const rocke_sig_entry_t** out_items,
                                             size_t* out_count);

/* Convenience: build + lower to LLVM IR in one shot. */
rocke_status_t rocke_tf32_presplit_lower_to_llvm(const rocke_tf32_presplit_spec_t* spec,
                                                 const char* arch,
                                                 rocke_llvm_flavor_t flavor,
                                                 char** out_ll,
                                                 char* err,
                                                 size_t err_cap);


/* -------------------------------------------------- HaloPadSpec
 *
 * Mirror of Python HaloPadSpec: the zero-halo image pre-pass of the wgrad
 * x_halo_image kernels. Copies an [N, D, H, W, C] fp32 tensor into the
 * interior of a zero-filled [N, D + 2 pD, H + 2 pH, W + 2 pW, C] image, as a
 * plain fp32 copy (group == 0) or BF16x3 pre-split on the way (group 1, 2 or
 * 4; the image of the haloed tensor in chunks of `group`).
 *
 *   group:      int = 0    -- 0 (fp32 copy) or the chunk width (1, 2 or 4)
 *   vec:        int = 4    -- elements per thread (1, 2 or 4; group divides it)
 *   block_size: int = 256  -- 64, 128, 256, 512 or 1024
 *   name:       str = "conv_halo_pad"
 *
 * Kernel signature (grid (H + 2 pH, D + 2 pD, N), block (block_size, 1, 1)):
 *   x_ptr f32 (readonly), ws_ptr bf16 (group > 0) or f32 (writeonly), dims
 *   (D; 1 in 2-D), hgt (H), wc (W*C), pd, ph, lead (pW*C), wpc ((W+2pW)*C),
 *   dpn (D+2pD), hpn (H+2pH), x_bytes, ws_bytes -- all i32.
 */
typedef struct rocke_halo_pad_spec
{
    int group; /* default 0 */
    int vec; /* default 4 */
    int block_size; /* default 256 */
    const char* name; /* default "conv_halo_pad" */
} rocke_halo_pad_spec_t;

rocke_halo_pad_spec_t rocke_halo_pad_spec_default(void);
rocke_status_t
    rocke_halo_pad_kernel_name(const rocke_halo_pad_spec_t* spec, char* out, size_t out_cap);
bool rocke_halo_pad_is_valid_spec(const rocke_halo_pad_spec_t* spec,
                                  char* reason,
                                  size_t reason_cap);
rocke_kernel_def_t* rocke_build_conv_halo_pad(rocke_ir_builder_t* b,
                                              const rocke_halo_pad_spec_t* spec,
                                              const char* arch);
rocke_kernel_def_t* rocke_build_conv_halo_pad_new(rocke_ir_builder_t* b,
                                                  const rocke_halo_pad_spec_t* spec,
                                                  const char* arch);

#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_CONV_TF32_PRESPLIT_H */
