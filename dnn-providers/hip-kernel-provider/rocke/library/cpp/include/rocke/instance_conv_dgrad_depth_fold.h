/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_dgrad_depth_fold.h
 *
 * C99 port of:
 *   library/kernels/common/conv_dgrad_depth_fold.py
 *   (DgradDepthFoldSpec + build_conv_dgrad_depth_fold + the problem mapping)
 *
 * Depth-fold helpers of a single-channel 3x3x3 dgrad and forward convolution: a 3-D dgrad with C == 1,
 * a 3-deep filter, unit depth stride / dilation and depth padding 1 is, per
 * depth plane, the 2-D stem dgrad of a 3-channel image (the depth tap is the
 * channel). Two fp32 passes surround it:
 *   weights      W[K, Z, Y*X] -> W'[K, Y*X, Z]
 *   overlap_add  Z[N*D, H, W, 3] -> dX[N, D, H, W]:
 *                dX[n, p] = sum_d Z[n*D + p + 1 - d, :, :, d] over the planes in [0, D)
 *
 * The forward pass folds the same way: gather stacks the depth taps of the input
 * into channels, X'[n*D + d, h, w, t] = X[n, d + t - 1, h, w] (zero outside [0, D)),
 * and with the same W' the 2-D stem forward over N*D planes is y itself.
 *   gather       X[N, D, H, W] -> X'[N*D, H, W, 3]
 *
 * Kernel signatures:
 *   weights:     w_ptr f32 ro, wt_ptr f32 wo, elems i32, taps i32, yx i32,
 *                w_bytes i32, wt_bytes i32
 *   overlap_add: z_ptr f32 ro, dx_ptr f32 wo, pix i32, depth i32,
 *                z_bytes i32, dx_bytes i32
 *   gather:      x_ptr f32 ro, xs_ptr f32 wo, pix i32, depth i32,
 *                x_bytes i32, xs_bytes i32
 * Grids: weights (ceil(elems / block), 1, 1);
 *        overlap_add and gather (ceil(pix / block), depth, n); block (block_size, 1, 1).
 */
#ifndef ROCKE_INSTANCE_CONV_DGRAD_DEPTH_FOLD_H
#define ROCKE_INSTANCE_CONV_DGRAD_DEPTH_FOLD_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h" /* for rocke_llvm_flavor_t */

#ifdef __cplusplus
extern "C" {
#endif

#define ROCKE_DEPTH_FOLD_TAPS 3

typedef enum rocke_dgrad_depth_fold_kind
{
    ROCKE_DEPTH_FOLD_WEIGHTS = 0,
    ROCKE_DEPTH_FOLD_OVERLAP_ADD = 1,
    ROCKE_DEPTH_FOLD_GATHER = 2,
} rocke_dgrad_depth_fold_kind_t;

/* Mirror of Python DgradDepthFoldSpec: kind ("overlap_add" default),
 * block_size (256), name ("conv_dgrad_depth_fold"). */
typedef struct rocke_dgrad_depth_fold_spec
{
    rocke_dgrad_depth_fold_kind_t kind; /* default OVERLAP_ADD */
    int block_size; /* default 256 */
    const char* name; /* default "conv_dgrad_depth_fold" */
} rocke_dgrad_depth_fold_spec_t;

rocke_dgrad_depth_fold_spec_t rocke_dgrad_depth_fold_spec_default(void);

rocke_status_t rocke_dgrad_depth_fold_kernel_name(const rocke_dgrad_depth_fold_spec_t* spec,
                                                  char* out,
                                                  size_t out_cap);

bool rocke_dgrad_depth_fold_is_valid_spec(const rocke_dgrad_depth_fold_spec_t* spec,
                                          char* reason,
                                          size_t reason_cap);

rocke_kernel_def_t* rocke_build_conv_dgrad_depth_fold(rocke_ir_builder_t* b,
                                                      const rocke_dgrad_depth_fold_spec_t* spec,
                                                      const char* arch);

/* Validate spec, init b with spec.kernel_name(), then build. */
rocke_kernel_def_t* rocke_build_conv_dgrad_depth_fold_new(rocke_ir_builder_t* b,
                                                          const rocke_dgrad_depth_fold_spec_t* spec,
                                                          const char* arch);

/* dgrad_depth_fold_reason: NULL when a 3-D problem folds, else why not.
 * Arguments are the problem's own: channels, groups, filter depth, depth
 * stride / dilation / padding. */
const char* rocke_dgrad_depth_fold_reason(
    long long c, long long groups, long long z, long long sd, long long dd, long long pd);

/* Grids (depth_fold_weights_grid / depth_fold_overlap_add_grid). */
void rocke_depth_fold_weights_grid(const rocke_dgrad_depth_fold_spec_t* spec,
                                   long long elems,
                                   int* out_gx,
                                   int* out_gy,
                                   int* out_gz);
void rocke_depth_fold_overlap_add_grid(const rocke_dgrad_depth_fold_spec_t* spec,
                                       long long n,
                                       long long depth,
                                       long long pixels,
                                       int* out_gx,
                                       int* out_gy,
                                       int* out_gz);

rocke_status_t rocke_depth_fold_signature(rocke_arena_t* arena,
                                          const rocke_dgrad_depth_fold_spec_t* spec,
                                          const rocke_sig_entry_t** out_items,
                                          size_t* out_count);

rocke_status_t rocke_dgrad_depth_fold_lower_to_llvm(const rocke_dgrad_depth_fold_spec_t* spec,
                                                    const char* arch,
                                                    rocke_llvm_flavor_t flavor,
                                                    char** out_ll,
                                                    char* err,
                                                    size_t err_cap);

#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_CONV_DGRAD_DEPTH_FOLD_H */
