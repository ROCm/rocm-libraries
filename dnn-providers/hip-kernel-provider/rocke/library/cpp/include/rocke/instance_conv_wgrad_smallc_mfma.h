/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_wgrad_smallc_mfma.h -- C++ engine port of the wave64
 * MFMA small-C stem wgrad builder in
 * library/kernels/common/conv_wgrad_smallc_mfma.py (fp32 / TF32 storage).
 *
 * dW[k, (r, s, c)] = sum over output pixels of dY[q, k] * im2col(X)[q, (r, s, c)]:
 * a block stages the input window of a tile_h x 32 output tile in LDS (TF32 on
 * an emulated atom: pre-split bf16 big / small halves side by side), each lane
 * gathers its X fragment from it and loads its dY fragment from global memory;
 * every wave owns tiles_m dY-channel tiles and all column tiles, walks
 * tiles_per_block output tiles and adds its accumulators into the fp32 dW with
 * one atomic per element.
 *
 *   Python (conv_wgrad_smallc_mfma.py)       C (this header)
 *   ------------------------------------     ---------------------------------------
 *   @dataclass(frozen) WgradSmallcMfmaSpec   rocke_wgrad_smallc_mfma_spec_t
 *     derived @property geometry             rocke_wgrad_smallc_mfma_{block_k,
 *                                              threads_per_block,lds_bytes,grid}
 *     .kernel_name()                         rocke_wgrad_smallc_mfma_kernel_name
 *   wgrad_smallc_mfma_reason / is_valid_*    rocke_wgrad_smallc_mfma_is_valid_spec
 *   build_wgrad_smallc_mfma(spec, arch)      rocke_build_wgrad_smallc_mfma(_new)
 *   (+ convenience: build -> lower .ll)      rocke_wgrad_smallc_mfma_lower_to_llvm
 *
 * AOT: the kernel declares the direct-conv kernarg block of
 * rocke_conv_direct_arg_names("wgrad"). Batch, extents and the dY channel
 * count are runtime; the filter, stride, PAD, the X channel count, dtype and
 * the tile geometry are baked.
 */
#ifndef ROCKE_INSTANCE_CONV_WGRAD_SMALLC_MFMA_H
#define ROCKE_INSTANCE_CONV_WGRAD_SMALLC_MFMA_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  WgradSmallcMfmaSpec
 *
 *  @dataclass(frozen=True)
 *  class WgradSmallcMfmaSpec:
 *      problem: DirectConvProblem
 *      name: str = "wgrad_smallc_mfma"
 *      waves: int = 4            # waves along dY channels
 *      tiles_m: int = 1          # 16-channel dY tiles per wave
 *      tile_h: int = 4           # output rows per tile (32 columns each)
 *      tiles_per_block: int = 8  # output tiles a block walks
 *      wave_size: int = 64
 * ===================================================================== */
typedef struct rocke_wgrad_smallc_mfma_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* NULL -> "wgrad_smallc_mfma" */
    int waves;
    int tiles_m;
    int tile_h;
    int tiles_per_block;
    int wave_size;
} rocke_wgrad_smallc_mfma_spec_t;

/* The Python dataclass defaults (problem from rocke_direct_conv_problem_default). */
rocke_wgrad_smallc_mfma_spec_t rocke_wgrad_smallc_mfma_spec_default(void);

/* Derived geometry (@property twins). */
int rocke_wgrad_smallc_mfma_block_k(const rocke_wgrad_smallc_mfma_spec_t* spec);
int rocke_wgrad_smallc_mfma_threads_per_block(const rocke_wgrad_smallc_mfma_spec_t* spec);
long rocke_wgrad_smallc_mfma_lds_bytes(const rocke_wgrad_smallc_mfma_spec_t* spec);
void rocke_wgrad_smallc_mfma_grid(const rocke_wgrad_smallc_mfma_spec_t* spec, int grid[3]);

/* .kernel_name(): NUL-terminated into out. ROCKE_OK or ROCKE_ERR_VALUE. */
rocke_status_t rocke_wgrad_smallc_mfma_kernel_name(const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);

/* wgrad_smallc_mfma_reason: true when valid ("ok" in reason); else false and
 * the Python reason string. arch NULL -> "gfx950". */
bool rocke_wgrad_smallc_mfma_is_valid_spec(const rocke_wgrad_smallc_mfma_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* build_wgrad_smallc_mfma(spec, arch) into an initialised builder. Returns
 * b->kernel, or NULL with the builder error set. */
rocke_kernel_def_t* rocke_build_wgrad_smallc_mfma(rocke_ir_builder_t* b,
                                                  const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                  const char* arch);
/* As above, initialising `b` (named by the spec's kernel name) first. */
rocke_kernel_def_t* rocke_build_wgrad_smallc_mfma_new(rocke_ir_builder_t* b,
                                                      const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                      const char* arch);

/* Build + lower to LLVM text (*out_ll is malloc'd; free with free()). */
rocke_status_t rocke_wgrad_smallc_mfma_lower_to_llvm(const rocke_wgrad_smallc_mfma_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_INSTANCE_CONV_WGRAD_SMALLC_MFMA_H */
