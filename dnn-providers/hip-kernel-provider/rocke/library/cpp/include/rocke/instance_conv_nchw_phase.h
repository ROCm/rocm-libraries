/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_nchw_phase.h -- C++ engine port of the two helper
 * kernels of the phase-split native-NCHW plans for 1x1 stride-2 rows in
 * library/kernels/common/conv_direct_nchw_phase.py:
 *
 *   Python (conv_direct_nchw_phase.py)       C++ (this header)
 *   ------------------------------------     ---------------------------------
 *   @dataclass(frozen) SubsampleSpec         rocke_nchw_subsample_spec_t
 *     .kernel_name()                         rocke_nchw_subsample_kernel_name
 *   build_subsample(spec, arch)              rocke_build_nchw_subsample(_new)
 *   @dataclass(frozen) ScatterSpec           rocke_nchw_scatter_spec_t
 *     .kernel_name()                         rocke_nchw_scatter_kernel_name
 *   build_scatter(spec, arch)                rocke_build_nchw_scatter(_new)
 *
 * subsample: Xs[n][c][i][j] = X[n][c][2i][2j] (the pointwise stride-2
 * forward's input); element slots below z8 also zero eight elements of Z.
 * scatter: dX[n][c][h][w] = Xs[n][c][h/2][w/2] at even (h, w), zero
 * elsewhere (the pointwise stride-2 dgrad's output), as column pairs.
 * Both are dtype-only specs (fp16 / bf16); every extent is a kernarg.
 */
#ifndef ROCKE_INSTANCE_CONV_NCHW_PHASE_H
#define ROCKE_INSTANCE_CONV_NCHW_PHASE_H

#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* @dataclass(frozen=True) class SubsampleSpec:
 *     dtype: str = "fp16"
 *     name: str = "conv_nchw_subsample2" */
typedef struct rocke_nchw_subsample_spec
{
    const char* dtype; /* default "fp16" */
    const char* name; /* default "conv_nchw_subsample2" */
} rocke_nchw_subsample_spec_t;

/* @dataclass(frozen=True) class ScatterSpec:
 *     dtype: str = "fp16"
 *     name: str = "conv_nchw_scatter2" */
typedef struct rocke_nchw_scatter_spec
{
    const char* dtype; /* default "fp16" */
    const char* name; /* default "conv_nchw_scatter2" */
} rocke_nchw_scatter_spec_t;

rocke_nchw_subsample_spec_t rocke_nchw_subsample_spec_default(void);
rocke_nchw_scatter_spec_t rocke_nchw_scatter_spec_default(void);

/* kernel_name(): kernel_name_join(name, "bf16" if bf16). */
rocke_status_t rocke_nchw_subsample_kernel_name(const rocke_nchw_subsample_spec_t* spec,
                                                char* out,
                                                size_t out_cap);
rocke_status_t rocke_nchw_scatter_kernel_name(const rocke_nchw_scatter_spec_t* spec,
                                              char* out,
                                              size_t out_cap);

/* build_subsample / build_scatter(spec, arch) into an already-initialised
 * builder (`arch` is not read: the kernels are target-neutral). */
rocke_kernel_def_t* rocke_build_nchw_subsample(rocke_ir_builder_t* b,
                                               const rocke_nchw_subsample_spec_t* spec,
                                               const char* arch);
rocke_kernel_def_t* rocke_build_nchw_scatter(rocke_ir_builder_t* b,
                                             const rocke_nchw_scatter_spec_t* spec,
                                             const char* arch);

/* Initialise `b` with the spec's kernel name, then build. */
rocke_kernel_def_t* rocke_build_nchw_subsample_new(rocke_ir_builder_t* b,
                                                   const rocke_nchw_subsample_spec_t* spec,
                                                   const char* arch);
rocke_kernel_def_t* rocke_build_nchw_scatter_new(rocke_ir_builder_t* b,
                                                 const rocke_nchw_scatter_spec_t* spec,
                                                 const char* arch);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_NCHW_PHASE_H */
