/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_dgrad_smallc_mfma.h -- C++ engine port of the wave64
 * MFMA small-C stem dgrad builder in
 * library/kernels/common/conv_dgrad_smallc_mfma.py (fp32 / TF32 storage).
 *
 * For a stem convolution (C <= 4 dX channels, ungrouped) the kernel flattens
 * the filter taps and the dX channels into one GEMM dimension,
 * Z[q, (r, s, c)] = dY[q, :] x W[:, (r, s, c)], for the dY window that
 * reaches a block's dX tile. The fragments are loaded straight from global
 * memory into logical 16x16 MMAs of reduction depth 32 (exact 16x16x4 fp32
 * atoms or the TF32 atom); the columns are computed in passes of
 * waves_c * tiles_c column tiles, each pass staged in LDS (fp32) and
 * overlap-added phase by phase (dX row / column mod S, compile-time tap
 * lists) into the dX outputs each thread holds in registers.
 *
 *   Python (conv_dgrad_smallc_mfma.py)       C (this header)
 *   ------------------------------------     ---------------------------------------
 *   @dataclass(frozen) DgradSmallcMfmaSpec   rocke_dgrad_smallc_mfma_spec_t
 *     derived @property geometry             rocke_dgrad_smallc_mfma_{block_p,
 *                                              passes,dy_h,dy_w,threads_per_block,
 *                                              lds_bytes,grid}
 *     .kernel_name()                         rocke_dgrad_smallc_mfma_kernel_name
 *   dgrad_smallc_mfma_reason / is_valid_*    rocke_dgrad_smallc_mfma_is_valid_spec
 *   build_dgrad_smallc_mfma(spec, arch)      rocke_build_dgrad_smallc_mfma(_new)
 *   (+ convenience: build -> lower .ll)      rocke_dgrad_smallc_mfma_lower_to_llvm
 *
 * AOT: the kernel declares the direct-conv kernarg block of
 * rocke_conv_direct_arg_names("dgrad"). Batch, extents and the dY channel
 * count are runtime; the filter, stride, PAD, the dX channel count, dtype and
 * the tile geometry are baked.
 */
#ifndef ROCKE_INSTANCE_CONV_DGRAD_SMALLC_MFMA_H
#define ROCKE_INSTANCE_CONV_DGRAD_SMALLC_MFMA_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  DgradSmallcMfmaSpec
 *
 *  @dataclass(frozen=True)
 *  class DgradSmallcMfmaSpec:
 *      problem: DirectConvProblem
 *      name: str = "dgrad_smallc_mfma"
 *      waves_c: int = 2      # waves along GEMM columns (r, s, c)
 *      waves_p: int = 4      # waves along dY window pixels
 *      tiles_c: int = 1      # 16-column tiles per wave and column pass
 *      tiles_p: int = 3      # 16-pixel tiles per wave
 *      out_h: int = 32       # dX rows per block (multiple of the stride)
 *      out_w: int = 32       # dX columns per block (multiple of the stride)
 *      wave_size: int = 64
 * ===================================================================== */
typedef struct rocke_dgrad_smallc_mfma_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* NULL -> "dgrad_smallc_mfma" */
    int waves_c;
    int waves_p;
    int tiles_c;
    int tiles_p;
    int out_h;
    int out_w;
    int wave_size;
} rocke_dgrad_smallc_mfma_spec_t;

/* The Python dataclass defaults (problem from rocke_direct_conv_problem_default). */
rocke_dgrad_smallc_mfma_spec_t rocke_dgrad_smallc_mfma_spec_default(void);

/* Derived geometry (@property twins). */
int rocke_dgrad_smallc_mfma_ncols(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_col_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_group_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_passes(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_dy_h(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_dy_w(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_block_p(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_threads_per_block(const rocke_dgrad_smallc_mfma_spec_t* spec);
long rocke_dgrad_smallc_mfma_lds_bytes(const rocke_dgrad_smallc_mfma_spec_t* spec);
void rocke_dgrad_smallc_mfma_grid(const rocke_dgrad_smallc_mfma_spec_t* spec, int grid[3]);

/* .kernel_name(): NUL-terminated into out. ROCKE_OK or ROCKE_ERR_VALUE. */
rocke_status_t rocke_dgrad_smallc_mfma_kernel_name(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);

/* dgrad_smallc_mfma_reason: true when valid ("ok" in reason); else false and
 * the Python reason string. arch NULL -> "gfx950". */
bool rocke_dgrad_smallc_mfma_is_valid_spec(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* build_dgrad_smallc_mfma(spec, arch) into an initialised builder. Returns
 * b->kernel, or NULL with the builder error set. */
rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma(rocke_ir_builder_t* b,
                                                  const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                  const char* arch);
/* As above, initialising `b` (named by the spec's kernel name) first. */
rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma_new(rocke_ir_builder_t* b,
                                                      const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                      const char* arch);

/* Build + lower to LLVM text (*out_ll is malloc'd; free with free()). */
rocke_status_t rocke_dgrad_smallc_mfma_lower_to_llvm(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_INSTANCE_CONV_DGRAD_SMALLC_MFMA_H */
