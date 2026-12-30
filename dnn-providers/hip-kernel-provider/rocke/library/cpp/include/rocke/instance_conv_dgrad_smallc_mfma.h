/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_dgrad_smallc_mfma.h -- C++ engine port of the gfx950
 * wave64 MFMA small-C NHWC dgrad builder in
 * library/kernels/common/conv_dgrad_smallc_mfma.py.
 *
 * For a stride-1 dgrad whose dX has few channels (C 4, 8 or 16) the kernel
 * runs the GEMM over the flattened filter, Z[q, (r, s, c)] = dY[q, :] x
 * W[:, (r, s, c)], for the dY window that reaches a block's dX tile: dY A
 * fragments straight from global memory, the KRSC filter's ck-channel chunks
 * DMA'd into two LDS stages and read as B fragments with transposing LDS
 * reads, Z (fp32) staged in LDS over the W stages, then col2im in LDS (one dX
 * pixel, all channels, per thread and pass).
 *
 *   Python (conv_dgrad_smallc_mfma.py)       C (this header)
 *   ------------------------------------     ---------------------------------------
 *   @dataclass(frozen) DgradSmallcMfmaSpec   rocke_dgrad_smallc_mfma_spec_t
 *     derived @property geometry             rocke_dgrad_smallc_mfma_{ncols,n_tiles,
 *                                              n_px,m_total,m_tiles,
 *                                              threads_per_block,lds_bytes,grid}
 *     .kernel_name()                         rocke_dgrad_smallc_mfma_kernel_name
 *   dgrad_smallc_mfma_reason                 rocke_dgrad_smallc_mfma_is_valid_spec
 *   build_dgrad_smallc_mfma(spec, arch)      rocke_build_dgrad_smallc_mfma(_new)
 *   (+ convenience: build -> lower .ll)      rocke_dgrad_smallc_mfma_lower_to_llvm
 *
 * AOT: the kernel declares the direct-conv kernarg block of
 * rocke_conv_direct_arg_names("dgrad"). Batch, extents and K (the dY channel
 * count) are runtime; the filter, PAD, C, dtype and the tile are baked.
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
 *      waves: int = 4
 *      out_h: int = 4        # dX rows per block
 *      out_w: int = 16       # dX columns per block
 *      ck: int = 64          # dY channels per W stage
 *      wave_size: int = 64
 *      waves_per_eu: int = 2 # occupancy hint (amdgpu-waves-per-eu)
 * ===================================================================== */
typedef struct rocke_dgrad_smallc_mfma_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "dgrad_smallc_mfma" */
    int waves; /* default 4 */
    int out_h; /* default 4 */
    int out_w; /* default 16 */
    int ck; /* default 64 */
    int wave_size; /* default 64 */
    int waves_per_eu; /* default 2 */
} rocke_dgrad_smallc_mfma_spec_t;

/* Spec with the Python dataclass defaults; problem == problem_default(). */
rocke_dgrad_smallc_mfma_spec_t rocke_dgrad_smallc_mfma_spec_default(void);

/* Derived geometry (Python @property / methods). */
int rocke_dgrad_smallc_mfma_ncols(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_n_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_n_px(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_m_total(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_m_tiles(const rocke_dgrad_smallc_mfma_spec_t* spec);
int rocke_dgrad_smallc_mfma_threads_per_block(const rocke_dgrad_smallc_mfma_spec_t* spec);
long rocke_dgrad_smallc_mfma_lds_bytes(const rocke_dgrad_smallc_mfma_spec_t* spec);
/* spec.grid() -> (ceil(W / out_w), ceil(H / out_h), N). */
void rocke_dgrad_smallc_mfma_grid(const rocke_dgrad_smallc_mfma_spec_t* spec, int grid[3]);

/* kernel_name(): kernel_name_join(name, f{KH}x{KW}, s{stride}, p{PAD}, c{C}, w{waves},
 * oh{out_h}, ow{out_w}, ck{ck}, [bf16]). */
rocke_status_t rocke_dgrad_smallc_mfma_kernel_name(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);

/* dgrad_smallc_mfma_reason(spec, arch) is None -> (ok, reason). `arch` NULL =>
 * "gfx950"; the reason texts are Python's. */
bool rocke_dgrad_smallc_mfma_is_valid_spec(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* build_dgrad_smallc_mfma(spec, arch) into an already-initialised builder. */
rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma(rocke_ir_builder_t* b,
                                                  const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                  const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_dgrad_smallc_mfma_new(rocke_ir_builder_t* b,
                                                      const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                      const char* arch);

/* Convenience: build + lower to LLVM IR text. *out_ll is malloc'd (caller
 * frees); on failure the builder/lowerer message is written to err. */
rocke_status_t rocke_dgrad_smallc_mfma_lower_to_llvm(const rocke_dgrad_smallc_mfma_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DGRAD_SMALLC_MFMA_H */
