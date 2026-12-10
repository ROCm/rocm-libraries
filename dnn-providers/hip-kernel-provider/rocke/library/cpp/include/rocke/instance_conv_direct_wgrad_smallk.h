/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_wgrad_smallk.h -- C++ engine port of the dense
 * small-K direct wgrad on the wave32 VALU in
 * library/kernels/common/conv_direct_wgrad_smallk.py.
 *
 * A lane owns cpl consecutive input channels and keeps K * KH * KW * cpl fp32
 * accumulators; a wave streams whole input rows in chunks of `unroll` columns
 * (X read once, one chunk prefetched) and stages the chunk's dY pixels as fp32
 * in a wave-private LDS slot, read back with wave-uniform LDS loads. The waves
 * of a block split its rows and meet in LDS; the block stores one partial slot
 * ws[part][k][r][s][c] (dW's KRSC order), folded into dW by the
 * DwWgradFoldSpec kernel (rocke/instance_conv_direct_dw_wgrad.h) with taps = 1
 * and channels = K * KH * KW * C. Offered on the gfx12 and gfx11 RDNA target families.
 *
 *   Python (conv_direct_wgrad_smallk.py)     C (this header)
 *   -------------------------------------    ---------------------------------
 *   @dataclass(frozen) WgradSmallKSpec        rocke_direct_wgrad_smallk_spec_t
 *     host-side geometry                      rocke_direct_wgrad_smallk_{threads,
 *                                               n_acc,lds_bytes,n_partitions,
 *                                               fold_channels,workspace_bytes,
 *                                               launch_geometry}
 *     .kernel_name()                          rocke_direct_wgrad_smallk_kernel_name
 *   is_valid_wgrad_smallk_spec(spec, arch)    rocke_direct_wgrad_smallk_is_valid_spec
 *   build_wgrad_smallk(spec, arch)            rocke_build_direct_wgrad_smallk(_new)
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_WGRAD_SMALLK_H
#define ROCKE_INSTANCE_CONV_DIRECT_WGRAD_SMALLK_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/instance_conv_direct_grouped.h" /* rocke_direct_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ===================================================================== *
 *  WgradSmallKSpec
 *
 *  @dataclass(frozen=True)
 *  class WgradSmallKSpec:
 *      problem: DirectConvProblem          # groups 1, K = kpg baked
 *      name: str = "wgrad_smallk"
 *      cpl: int = 2
 *      waves: int = 4
 *      unroll: int = 8
 *      target_blocks: int = 512
 * ===================================================================== */
typedef struct rocke_direct_wgrad_smallk_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "wgrad_smallk" */
    int cpl; /* input channels per lane, default 2 */
    int waves; /* waves per block, default 4 */
    int unroll; /* input columns per inner step, default 8 */
    int target_blocks; /* default 512 */
} rocke_direct_wgrad_smallk_spec_t;

rocke_direct_wgrad_smallk_spec_t rocke_direct_wgrad_smallk_spec_default(void);
int rocke_direct_wgrad_smallk_threads(const rocke_direct_wgrad_smallk_spec_t* spec);
/* K * KH * KW * cpl fp32 accumulators per lane. */
int rocke_direct_wgrad_smallk_n_acc(const rocke_direct_wgrad_smallk_spec_t* spec);
long rocke_direct_wgrad_smallk_lds_bytes(const rocke_direct_wgrad_smallk_spec_t* spec);
int rocke_direct_wgrad_smallk_n_partitions(const rocke_direct_wgrad_smallk_spec_t* spec);
/* fold_taps() = 1; fold_channels() = K * KH * KW * C. */
long rocke_direct_wgrad_smallk_fold_channels(const rocke_direct_wgrad_smallk_spec_t* spec);
long rocke_direct_wgrad_smallk_workspace_bytes(const rocke_direct_wgrad_smallk_spec_t* spec);
void rocke_direct_wgrad_smallk_launch_geometry(const rocke_direct_wgrad_smallk_spec_t* spec,
                                               int grid[3],
                                               int block[3]);
/* kernel_name_join(name, f{KH}x{KW}p{PAD}s{stride}k{K}, cpl{n}, w{n}, u{n},
 * tb{n}, flags [bf16]). */
rocke_status_t rocke_direct_wgrad_smallk_kernel_name(const rocke_direct_wgrad_smallk_spec_t* spec,
                                                     char* out,
                                                     size_t out_cap);
/* is_valid_wgrad_smallk_spec(spec, arch) -> (ok, reason). arch NULL => "gfx1201". */
bool rocke_direct_wgrad_smallk_is_valid_spec(const rocke_direct_wgrad_smallk_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap);
rocke_kernel_def_t* rocke_build_direct_wgrad_smallk(rocke_ir_builder_t* b,
                                                    const rocke_direct_wgrad_smallk_spec_t* spec,
                                                    const char* arch);
rocke_kernel_def_t* rocke_build_direct_wgrad_smallk_new(
    rocke_ir_builder_t* b, const rocke_direct_wgrad_smallk_spec_t* spec, const char* arch);
rocke_status_t rocke_direct_wgrad_smallk_lower_to_llvm(const rocke_direct_wgrad_smallk_spec_t* spec,
                                                       const char* arch,
                                                       rocke_llvm_flavor_t flavor,
                                                       char** out_ll,
                                                       char* err,
                                                       size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_WGRAD_SMALLK_H */
