/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_patch.h -- C++ engine port of the
 * native-NCHW "patch" convolutions in
 * library/kernels/common/conv_direct_nchw_patch.py.
 *
 * Filters that tile the input in whole stride steps (KH = mH * S_h,
 * KW = mW * S_w, m 1 or 2: the 4x4 stride-4 / 16x16 stride-16 stems and the
 * 1 x 16 stride-8 audio rows), one implicit GEMM per direction whose MFMA
 * (32x32x8) operands are read straight from global memory:
 *
 *   fwd    rows = output positions (n, ho, wo), columns = k; W as KCYX.
 *   dgrad  rows = (c, qh, qw) stride phases, columns = phase-grid positions;
 *          W in the [C][KH][KW][K] repack; one plain store per dX element.
 *   wgrad  rows = k, columns = (c, r, kw) (C baked); fp32 partial slots
 *          ws[part][(c, r, kw)][k] that direct_wgrad_fold sums into dW.
 *
 *   Python (conv_direct_nchw_patch.py)        C++ (this header)
 *   --------------------------------------    -------------------------------
 *   @dataclass(frozen) DirectNchwPatch*Spec    rocke_direct_nchw_patch_spec_t
 *     .kernel_name()                          rocke_direct_nchw_patch_*_kernel_name
 *     .grid()                                 rocke_direct_nchw_patch_*_grid
 *     .n_partitions() / .workspace_bytes()    rocke_direct_nchw_patch_wgrad_*
 *   patch_row_step(problem)                    rocke_direct_nchw_patch_row_step
 *   is_valid_direct_nchw_patch_*_spec          rocke_direct_nchw_patch_*_is_valid_spec
 *   build_direct_conv_nchw_patch_*(spec, arch) rocke_build_direct_nchw_patch_*(_new)
 *   (+ convenience: build -> lower .ll)        rocke_direct_nchw_patch_*_lower_to_llvm
 *
 * AOT: every kernel declares the direct-conv kernarg block
 * (rocke_dconv_emit_params; fwd / dgrad: direction "fwd" of the forward
 * problem, wgrad: "wgrad"). N, C (fwd / dgrad), K and the extents are
 * runtime; the filter, stride and padding are baked (the wgrad also bakes C).
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_PATCH_H
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_PATCH_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  _PatchSpec and its three directions
 *
 *  @dataclass(frozen=True)
 *  class _PatchSpec:
 *      problem: DirectConvProblem
 *      tm: int = 2
 *      tn: int = 2
 *      waves_m: int = 2
 *      waves_n: int = 2
 *      ku: int = 2
 *      wave_size: int = 64
 *      name: str = ""
 *
 *  class DirectNchwPatchFwdSpec(_PatchSpec):
 *      name: str = "conv_direct_nchw_patch_fwd"
 *  class DirectNchwPatchDgradSpec(_PatchSpec):
 *      name: str = "conv_direct_nchw_patch_dgrad"
 *  class DirectNchwPatchWgradSpec(_PatchSpec):
 *      name: str = "conv_direct_nchw_patch_wgrad"
 *      ku: int = 1
 *      target_blocks: int = 1024
 *
 *  One struct serves the three directions; target_blocks is read by the
 *  wgrad only. Use the direction's *_spec_default() for its defaults.
 * ===================================================================== */
typedef struct rocke_direct_nchw_patch_spec
{
    rocke_direct_conv_problem_t problem;
    int tm; /* default 2: MFMA tiles per wave along the GEMM rows (1/2/4) */
    int tn; /* default 2: MFMA tiles per wave along the GEMM columns (1/2/4) */
    int waves_m; /* default 2 */
    int waves_n; /* default 2 */
    int ku; /* default 2 (wgrad 1): reduction steps of 8 per loop iteration */
    int wave_size; /* default 64 */
    const char* name; /* the direction's kernel name prefix */
    int target_blocks; /* wgrad only, default 1024: tiles x partitions aimed at */
} rocke_direct_nchw_patch_spec_t;

typedef rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_fwd_spec_t;
typedef rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_dgrad_spec_t;
typedef rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_wgrad_spec_t;

/* Specs with the Python dataclass defaults; problem == problem_default(). */
rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_fwd_spec_default(void);
rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_dgrad_spec_default(void);
rocke_direct_nchw_patch_spec_t rocke_direct_nchw_patch_wgrad_spec_default(void);

/* patch_row_step(problem): 1 on a 1-D row (KH == H == 1, PAD 0), else the
 * stride. The dgrad's row phase step. */
int rocke_direct_nchw_patch_row_step(const rocke_direct_conv_problem_t* p);

/* kernel_name(): kernel_name_join(name, f"f{KH}x{KW}s{stride}p{PAD}",
 * f"pw{PAD_W}" (if PAD_W != PAD), f"t{tm}x{tn}", f"w{waves_m}x{waves_n}",
 * f"ku{ku}", [wgrad: f"c{cpg}", f"tb{target_blocks}"], "bf16" (if bf16)). */
rocke_status_t rocke_direct_nchw_patch_fwd_kernel_name(const rocke_direct_nchw_patch_spec_t* spec,
                                                       char* out,
                                                       size_t out_cap);
rocke_status_t rocke_direct_nchw_patch_dgrad_kernel_name(const rocke_direct_nchw_patch_spec_t* spec,
                                                         char* out,
                                                         size_t out_cap);
rocke_status_t rocke_direct_nchw_patch_wgrad_kernel_name(const rocke_direct_nchw_patch_spec_t* spec,
                                                         char* out,
                                                         size_t out_cap);

/* spec.grid(): fwd / dgrad (row tiles x column tiles, 1, 1); wgrad
 * (tiles * n_partitions, 1, 1). */
void rocke_direct_nchw_patch_fwd_grid(const rocke_direct_nchw_patch_spec_t* spec, int grid[3]);
void rocke_direct_nchw_patch_dgrad_grid(const rocke_direct_nchw_patch_spec_t* spec, int grid[3]);
void rocke_direct_nchw_patch_wgrad_grid(const rocke_direct_nchw_patch_spec_t* spec, int grid[3]);

/* DirectNchwPatchWgradSpec.taps / .tiles() / .n_partitions() /
 * .workspace_bytes() (bytes of the fp32 partial slots). */
int rocke_direct_nchw_patch_wgrad_taps(const rocke_direct_nchw_patch_spec_t* spec);
long long rocke_direct_nchw_patch_wgrad_tiles(const rocke_direct_nchw_patch_spec_t* spec);
long long rocke_direct_nchw_patch_wgrad_n_partitions(const rocke_direct_nchw_patch_spec_t* spec);
long long rocke_direct_nchw_patch_wgrad_workspace_bytes(const rocke_direct_nchw_patch_spec_t* spec);

/* is_valid_direct_nchw_patch_*_spec(spec, arch) -> (ok, reason). `arch`
 * NULL => "gfx950". */
bool rocke_direct_nchw_patch_fwd_is_valid_spec(const rocke_direct_nchw_patch_spec_t* spec,
                                               const char* arch,
                                               char* reason,
                                               size_t reason_cap);
bool rocke_direct_nchw_patch_dgrad_is_valid_spec(const rocke_direct_nchw_patch_spec_t* spec,
                                                 const char* arch,
                                                 char* reason,
                                                 size_t reason_cap);
bool rocke_direct_nchw_patch_wgrad_is_valid_spec(const rocke_direct_nchw_patch_spec_t* spec,
                                                 const char* arch,
                                                 char* reason,
                                                 size_t reason_cap);

/* build_direct_conv_nchw_patch_*(spec, arch) into an already-initialised
 * builder. */
rocke_kernel_def_t* rocke_build_direct_nchw_patch_fwd(rocke_ir_builder_t* b,
                                                      const rocke_direct_nchw_patch_spec_t* spec,
                                                      const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_patch_dgrad(rocke_ir_builder_t* b,
                                                        const rocke_direct_nchw_patch_spec_t* spec,
                                                        const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_patch_wgrad(rocke_ir_builder_t* b,
                                                        const rocke_direct_nchw_patch_spec_t* spec,
                                                        const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_direct_nchw_patch_fwd_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_patch_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_nchw_patch_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_nchw_patch_spec_t* spec, const char* arch);

/* Convenience: build + lower to LLVM IR text. *out_ll is malloc'd (caller
 * frees); on failure the builder/lowerer message is written to err. */
rocke_status_t rocke_direct_nchw_patch_fwd_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                                         const char* arch,
                                                         rocke_llvm_flavor_t flavor,
                                                         char** out_ll,
                                                         char* err,
                                                         size_t err_cap);
rocke_status_t
    rocke_direct_nchw_patch_dgrad_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                                const char* arch,
                                                rocke_llvm_flavor_t flavor,
                                                char** out_ll,
                                                char* err,
                                                size_t err_cap);
rocke_status_t
    rocke_direct_nchw_patch_wgrad_lower_to_llvm(const rocke_direct_nchw_patch_spec_t* spec,
                                                const char* arch,
                                                rocke_llvm_flavor_t flavor,
                                                char** out_ll,
                                                char* err,
                                                size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_PATCH_H */
