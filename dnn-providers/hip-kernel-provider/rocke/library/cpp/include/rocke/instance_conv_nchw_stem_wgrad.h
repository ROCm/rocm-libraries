/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_nchw_stem_wgrad.h -- C++ engine port of the two helper
 * kernels of the polyphase native-NCHW stem / patch wgrad plans in
 * library/kernels/common/conv_direct_nchw_stem_wgrad.py:
 *
 *   Python (conv_direct_nchw_stem_wgrad.py)  C++ (this header)
 *   ------------------------------------     ---------------------------------
 *   @dataclass(frozen) StemPhaseSplitSpec    rocke_nchw_stem_phase_split_spec_t
 *     .kernel_name()                         rocke_nchw_stem_phase_split_kernel_name
 *   build_stem_phase_split(spec, arch)       rocke_build_nchw_stem_phase_split(_new)
 *   @dataclass(frozen) StemGatherSpec        rocke_nchw_stem_gather_spec_t
 *     .kernel_name()                         rocke_nchw_stem_gather_kernel_name
 *   build_stem_gather(spec, arch)            rocke_build_nchw_stem_gather(_new)
 *
 * phase split: Xp[n][(c*F + a)*F + b][i][j] = X[n][c][F*i + a][F*j + b]
 * (F = factor: 2 for the stride-2 stems; 4, 8 or 16, a patch filter's stride,
 * kernel-only: no recipe or plan uses it); threads below z8 also zero eight
 * elements of Z.
 * gather: dW[k][c][y][x] = dW'[k][4c + 2a + b][ty][tx] (the phase-domain dW'
 * of the R x R / pad P stem back into KCYX).
 * Every extent is a kernarg; the specs carry the dtype and the baked
 * factor / filter.
 */
#ifndef ROCKE_INSTANCE_CONV_NCHW_STEM_WGRAD_H
#define ROCKE_INSTANCE_CONV_NCHW_STEM_WGRAD_H

#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* @dataclass(frozen=True) class StemPhaseSplitSpec:
 *     dtype: str = "fp16"
 *     factor: int = 2
 *     name: str = "conv_nchw_stem_phase_split" */
typedef struct rocke_nchw_stem_phase_split_spec
{
    const char* dtype; /* default "fp16" */
    int factor; /* default 2 */
    const char* name; /* default "conv_nchw_stem_phase_split" */
} rocke_nchw_stem_phase_split_spec_t;

/* @dataclass(frozen=True) class StemGatherSpec:
 *     R: int = 7
 *     P: int = 3
 *     dtype: str = "fp16"
 *     name: str = "conv_nchw_stem_wgrad_gather" */
typedef struct rocke_nchw_stem_gather_spec
{
    int R; /* default 7 */
    int P; /* default 3 */
    const char* dtype; /* default "fp16" */
    const char* name; /* default "conv_nchw_stem_wgrad_gather" */
} rocke_nchw_stem_gather_spec_t;

rocke_nchw_stem_phase_split_spec_t rocke_nchw_stem_phase_split_spec_default(void);
rocke_nchw_stem_gather_spec_t rocke_nchw_stem_gather_spec_default(void);

/* kernel_name(): kernel_name_join(name, f"f{factor}" if factor != 2,
 * "bf16" if bf16). */
rocke_status_t rocke_nchw_stem_phase_split_kernel_name(
    const rocke_nchw_stem_phase_split_spec_t* spec, char* out, size_t out_cap);
/* kernel_name(): kernel_name_join(name, f"r{R}p{P}", "bf16" if bf16). */
rocke_status_t rocke_nchw_stem_gather_kernel_name(const rocke_nchw_stem_gather_spec_t* spec,
                                                  char* out,
                                                  size_t out_cap);

/* build_stem_phase_split / build_stem_gather(spec, arch) into an
 * already-initialised builder (`arch` is not read: the kernels are
 * target-neutral). */
rocke_kernel_def_t* rocke_build_nchw_stem_phase_split(
    rocke_ir_builder_t* b, const rocke_nchw_stem_phase_split_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_nchw_stem_gather(rocke_ir_builder_t* b,
                                                 const rocke_nchw_stem_gather_spec_t* spec,
                                                 const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_nchw_stem_phase_split_new(
    rocke_ir_builder_t* b, const rocke_nchw_stem_phase_split_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_nchw_stem_gather_new(rocke_ir_builder_t* b,
                                                     const rocke_nchw_stem_gather_spec_t* spec,
                                                     const char* arch);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_NCHW_STEM_WGRAD_H */
