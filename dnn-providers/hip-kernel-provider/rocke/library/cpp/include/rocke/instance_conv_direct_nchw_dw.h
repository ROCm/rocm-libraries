/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_dw.h -- C++ engine port of the native-NCHW
 * depthwise direct convolution builders in
 * library/kernels/common/conv_direct_nchw_dw_fwd.py (forward) and
 * library/kernels/common/conv_direct_nchw_dw_bwd.py (dgrad, wgrad).
 *
 * Depthwise (groups == C, one input and one output channel per group) in
 * NCHW: a 2-D stencil per (n, c) plane, VALU FMA with fp32 accumulation. A
 * workgroup stages the fp32 input window of `planes` planes in LDS
 * (element-masked 16-bit loads: any extent, padding and alignment) and every
 * thread computes `rows x vec` outputs of one plane.
 *
 *   forward: X (NCHW) -> Y (NCHW); W is [C][1][KH][KW] as torch stores it.
 *   dgrad:   the forward builder with the stride-phase gather index math: the
 *            window is staged from dY, every dX pixel gathers the taps of its
 *            phase (tile_h, tile_w, rows, vec multiples of the stride).
 *   wgrad:   a workgroup owns one channel and one partition of its work
 *            units, accumulates every tap in fp32, reduces its threads and
 *            stores one fp32 partial slot ws[part][tap][c]; the depthwise fold
 *            (direct_wgrad_fold) sums the partitions into dW.
 *
 *   Python                                  C++ (this header)
 *   ------------------------------------    ---------------------------------
 *   DirectNchwDwFwdSpec                     rocke_direct_nchw_dw_fwd_spec_t
 *   DirectNchwDwDgradSpec                   rocke_direct_nchw_dw_dgrad_spec_t
 *   DirectNchwDwWgradSpec                   rocke_direct_nchw_dw_wgrad_spec_t
 *     .kernel_name() / .grid()              rocke_direct_nchw_dw_*_kernel_name / _grid
 *   is_valid_direct_nchw_dw_*_spec          rocke_direct_nchw_dw_*_is_valid_spec
 *   build_direct_conv_nchw_dw_*(spec, arch) rocke_build_direct_nchw_dw_*(_new)
 *   (+ convenience: build -> lower .ll)     rocke_direct_nchw_dw_*_lower_to_llvm
 *
 * Kernargs: the direct-conv parameter block (rocke_dconv_emit_params):
 * direction "fwd" for the forward (A = X, B = W, D = Y) and the dgrad (the
 * block of the forward problem: A = dY, B = W, D = dX), "wgrad" for the wgrad
 * (A = dY, B = X, D = the fp32 partial slots). Batch, channels and extents
 * are runtime; the filter, stride and paddings are baked.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_DW_H
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_DW_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  DirectNchwDwFwdSpec / DirectNchwDwDgradSpec
 *
 *  @dataclass(frozen=True)
 *  class DirectNchwDwFwdSpec:
 *      problem: DirectConvProblem
 *      name: str = "conv_direct_nchw_dw_fwd"
 *      tile_h: int = 16
 *      tile_w: int = 32
 *      rows: int = 2
 *      vec: int = 4
 *      planes: int = 4
 *      wave_size: int = 64
 *      waves_per_eu: int = 0
 *
 *  class DirectNchwDwDgradSpec(DirectNchwDwFwdSpec):
 *      name: str = "conv_direct_nchw_dw_dgrad"
 * ===================================================================== */
typedef struct rocke_direct_nchw_dw_fwd_spec
{
    rocke_direct_conv_problem_t problem; /* groups == C, cpg == kpg == 1 */
    const char* name; /* default "conv_direct_nchw_dw_fwd" */
    int tile_h; /* default 16 */
    int tile_w; /* default 32 */
    int rows; /* default 2: output rows per thread (1, 2 or 4) */
    int vec; /* default 4: output columns per thread (4 or 8) */
    int planes; /* default 4: (n, c) planes per workgroup */
    int wave_size; /* default 64 */
    int waves_per_eu; /* default 0 */
    /* Opt-in packed path: the window staged as 16-bit pairs, the taps
     * accumulated two at a time with v_dot2c_f32. Appended. */
    bool dot2; /* default false */
    /* Opt-in Toeplitz MFMA path (stride 1): 16 x 16 output sub-tiles, each
     * filter row one 16x16x32 MFMA against a banded filter matrix. Appended. */
    bool mfma; /* default false */
} rocke_direct_nchw_dw_fwd_spec_t;

typedef struct rocke_direct_nchw_dw_dgrad_spec
{
    rocke_direct_conv_problem_t problem; /* the forward problem */
    const char* name; /* default "conv_direct_nchw_dw_dgrad" */
    int tile_h; /* default 16 (dX rows; a multiple of the stride) */
    int tile_w; /* default 32 */
    int rows; /* default 2 */
    int vec; /* default 4 */
    int planes; /* default 4 */
    int wave_size; /* default 64 */
    int waves_per_eu; /* default 0 */
    bool dot2; /* default false (as the forward's; appended) */
    bool mfma; /* default false (as the forward's; appended) */
} rocke_direct_nchw_dw_dgrad_spec_t;

/* ===================================================================== *
 *  DirectNchwDwWgradSpec
 *
 *  class DirectNchwDwWgradSpec(DirectNchwDwFwdSpec):
 *      name: str = "conv_direct_nchw_dw_wgrad"
 *      target_blocks: int = 1024
 * ===================================================================== */
typedef struct rocke_direct_nchw_dw_wgrad_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "conv_direct_nchw_dw_wgrad" */
    int tile_h; /* default 16 */
    int tile_w; /* default 32 */
    int rows; /* default 2 */
    int vec; /* default 4 */
    int planes; /* default 4: consecutive images of one work unit */
    int wave_size; /* default 64 */
    int waves_per_eu; /* default 0 */
    /* Partition count: min(units, ceil(target_blocks / C)). */
    int target_blocks; /* default 1024 */
} rocke_direct_nchw_dw_wgrad_spec_t;

/* Specs with the Python dataclass defaults; problem == problem_default(). */
rocke_direct_nchw_dw_fwd_spec_t rocke_direct_nchw_dw_fwd_spec_default(void);
rocke_direct_nchw_dw_dgrad_spec_t rocke_direct_nchw_dw_dgrad_spec_default(void);
rocke_direct_nchw_dw_wgrad_spec_t rocke_direct_nchw_dw_wgrad_spec_default(void);

/* kernel_name(): kernel_name_join(name, f"f{KH}x{KW}s{stride}p{PAD}" (+
 * f"q{PAD_W}" if PAD_W != PAD), f"t{tile_h}x{tile_w}", f"r{rows}v{vec}",
 * f"pl{planes}", f"wpe{waves_per_eu}" (if nonzero), "bf16" (if bf16), "d2" (if
 * dot2), "mf" (if mfma)); the wgrad joins f"tb{target_blocks}" to that. */
rocke_status_t rocke_direct_nchw_dw_fwd_kernel_name(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap);
rocke_status_t rocke_direct_nchw_dw_dgrad_kernel_name(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                                      char* out,
                                                      size_t out_cap);
rocke_status_t rocke_direct_nchw_dw_wgrad_kernel_name(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                                      char* out,
                                                      size_t out_cap);

/* spec.grid(): forward / dgrad (tiles of the output (Y / dX) planes x
 * ceil(N * C / planes), 1, 1); wgrad (C, n_partitions, 1). */
void rocke_direct_nchw_dw_fwd_grid(const rocke_direct_nchw_dw_fwd_spec_t* spec, int grid[3]);
void rocke_direct_nchw_dw_dgrad_grid(const rocke_direct_nchw_dw_dgrad_spec_t* spec, int grid[3]);
void rocke_direct_nchw_dw_wgrad_grid(const rocke_direct_nchw_dw_wgrad_spec_t* spec, int grid[3]);

/* The wgrad's workspace contract: n_units(), n_partitions() and
 * workspace_bytes() (fp32 slots ws[n_partitions][KH * KW][C]). */
long long rocke_direct_nchw_dw_wgrad_n_units(const rocke_direct_nchw_dw_wgrad_spec_t* spec);
long long rocke_direct_nchw_dw_wgrad_n_partitions(const rocke_direct_nchw_dw_wgrad_spec_t* spec);
long long rocke_direct_nchw_dw_wgrad_workspace_bytes(const rocke_direct_nchw_dw_wgrad_spec_t* spec);

/* is_valid_direct_nchw_dw_*_spec(spec, arch) -> (ok, reason). `arch` NULL =>
 * "gfx950". */
bool rocke_direct_nchw_dw_fwd_is_valid_spec(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap);
bool rocke_direct_nchw_dw_dgrad_is_valid_spec(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                              const char* arch,
                                              char* reason,
                                              size_t reason_cap);
bool rocke_direct_nchw_dw_wgrad_is_valid_spec(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                              const char* arch,
                                              char* reason,
                                              size_t reason_cap);

/* build_direct_conv_nchw_dw_*(spec, arch) into an already-initialised builder. */
rocke_kernel_def_t* rocke_build_direct_nchw_dw_fwd(rocke_ir_builder_t* b,
                                                   const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                                   const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_dw_dgrad(rocke_ir_builder_t* b,
                                                     const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                                     const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_dw_wgrad(rocke_ir_builder_t* b,
                                                     const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                                     const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_direct_nchw_dw_fwd_new(rocke_ir_builder_t* b,
                                                       const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                                       const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_dw_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_dgrad_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_dw_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_dw_wgrad_spec_t* spec, const char* arch);

/* Convenience: build + lower to LLVM IR text. *out_ll is malloc'd (caller
 * frees); on failure the builder/lowerer message is written to err. */
rocke_status_t rocke_direct_nchw_dw_fwd_lower_to_llvm(const rocke_direct_nchw_dw_fwd_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap);
rocke_status_t
    rocke_direct_nchw_dw_dgrad_lower_to_llvm(const rocke_direct_nchw_dw_dgrad_spec_t* spec,
                                             const char* arch,
                                             rocke_llvm_flavor_t flavor,
                                             char** out_ll,
                                             char* err,
                                             size_t err_cap);
rocke_status_t
    rocke_direct_nchw_dw_wgrad_lower_to_llvm(const rocke_direct_nchw_dw_wgrad_spec_t* spec,
                                             const char* arch,
                                             rocke_llvm_flavor_t flavor,
                                             char** out_ll,
                                             char* err,
                                             size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_DW_H */
