/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_fwd_fma_igemm.h
 *
 * C++ port of:
 *   library/kernels/common/conv_fwd_fma_igemm.py
 *   (ConvFwdFmaIgemmSpec + build_conv_fwd_fma_igemm)
 *
 * Forward convolution as an implicit GEMM on scalar fused multiply-adds:
 * out[m][k] = sum_r A[m][r] * B[k][r], with m over the N * Do * Ho * Wo output
 * positions, k over the output channels of one group and r over the filter
 * taps and the input channels of one group. Neither operand is materialised
 * and no matrix instruction is used, so one builder serves fp32, fp16 and bf16
 * and does not read the arch; the accumulation is fp32.
 *
 * One block computes a 128 x tile_n output tile in 16-channel steps of r, from
 * two double-buffered shared-memory tiles.
 *
 * Kernel signature:
 *   A        : dtype global ptr (readonly)  -- input
 *   B        : dtype global ptr (readonly)  -- weights
 *   D        : dtype global ptr (writeonly) -- output
 *   bias     : dtype global ptr (readonly)  -- [K]            (has_bias)
 *   residual : dtype global ptr (readonly)  -- output's shape (has_residual)
 *   p_N p_C p_Di p_Hi p_Wi           : i32 -- input extents
 *   p_K p_Z p_Y p_X                  : i32 -- filter extents
 *   p_Do p_Ho p_Wo                   : i32 -- output extents
 *   p_sD p_sH p_sW                   : i32 -- strides
 *   p_pD p_pH p_pW                   : i32 -- leading paddings
 *   p_dD p_dH p_dW                   : i32 -- dilations
 *   p_groups                         : i32
 *   p_act                            : i32 -- activation mode  (has_act)
 *   p_act_p0 p_act_p1 p_act_p2       : f32 -- its parameters   (has_act)
 *   p_has_bias                       : i32 -- 0: bias not read (has_act)
 *   p_residual_after_act             : i32 -- 0: add before    (has_residual)
 *
 * Grid: (ceil(M / 128), groups * ceil(kpg / tile_n), 1); block (256, 1, 1).
 */
#ifndef ROCKE_INSTANCE_CONV_FWD_FMA_IGEMM_H
#define ROCKE_INSTANCE_CONV_FWD_FMA_IGEMM_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h" /* for rocke_llvm_flavor_t */

#ifdef __cplusplus
extern "C" {
#endif

/* Output positions per block (Python TILE_M). */
#define ROCKE_CONV_FWD_FMA_IGEMM_TILE_M 128
/* Threads per block (Python BLOCK_SIZE). */
#define ROCKE_CONV_FWD_FMA_IGEMM_BLOCK_SIZE 256

/* p_act values (Python ACT_*). A value that is not listed leaves the output
 * unchanged. */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_RELU 0 /* v <= p0 ? p2 * (v - p0) + p0 : min(v, p1) */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_SIGMOID 1
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_TANH 2
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_ELU 3 /* v > 0 ? v : p0 * expm1(v) */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU 4 /* 0.5 * v * (1 + erf(v / sqrt(2))) */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_GELU_APPROX_TANH 5
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_SWISH 6 /* v * sigmoid(p0 * v) */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_SOFTPLUS 7 /* log1p(exp(p0 * v)) / p0 */
#define ROCKE_CONV_FWD_FMA_IGEMM_ACT_IDENTITY 8

/* -------------------------------------------------- ConvFwdFmaIgemmSpec
 *
 * Mirror of Python ConvFwdFmaIgemmSpec (frozen dataclass):
 *
 *   dtype:         str  = "fp32"  -- fp32, fp16 or bf16
 *   channels_last: bool = True    -- N[D]HWC / K[Z]YXC, else NC[D]HW / KC[Z]YX
 *   tile_n:        int  = 128     -- output channels per block (32, 64 or 128)
 *   has_bias:      bool = False
 *   has_act:       bool = False   -- requires has_bias
 *   has_residual:  bool = False   -- requires has_act
 *   name:          str  = "conv_fwd_fma_igemm"
 */
typedef struct rocke_conv_fwd_fma_igemm_spec
{
    const char* dtype; /* default "fp32" (spec_default); NULL is rejected */
    bool channels_last; /* default true */
    int tile_n; /* default 128 */
    bool has_bias; /* default false */
    bool has_act; /* default false */
    bool has_residual; /* default false */
    const char* name; /* default "conv_fwd_fma_igemm" */
} rocke_conv_fwd_fma_igemm_spec_t;

/* Default-constructed spec (every field == the Python dataclass default). */
rocke_conv_fwd_fma_igemm_spec_t rocke_conv_fwd_fma_igemm_spec_default(void);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap).
 * ROCKE_ERR_VALUE on a NULL dtype or a name that does not fit. */
rocke_status_t rocke_conv_fwd_fma_igemm_kernel_name(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap);

/* spec.validate(). Returns true if valid; false + reason string otherwise. */
bool rocke_conv_fwd_fma_igemm_is_valid_spec(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                            char* reason,
                                            size_t reason_cap);

/* Build the kernel IR into the (initialised) builder b.
 * Returns b->kernel on success, NULL on error (check b's sticky error). */
rocke_kernel_def_t* rocke_build_conv_fwd_fma_igemm(rocke_ir_builder_t* b,
                                                   const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                   const char* arch);

/* Validate spec, init b with spec.kernel_name(), then build. b is zeroed
 * first, so on any failure (including a name that does not fit) it holds the
 * error and can be queried and rocke_ir_builder_free()d. */
rocke_kernel_def_t* rocke_build_conv_fwd_fma_igemm_new(rocke_ir_builder_t* b,
                                                       const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                       const char* arch);

/* Launch grid for M output positions and kpg output channels in each of
 * `groups` groups: (max(1, ceil(M / 128)), groups * ceil(kpg / tile_n), 1). */
void rocke_conv_fwd_fma_igemm_grid(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                   long long M,
                                   long long kpg,
                                   long long groups,
                                   int* out_gx,
                                   int* out_gy,
                                   int* out_gz);

/* The kernel signature, in the order listed above. arena must not be NULL. */
rocke_status_t rocke_conv_fwd_fma_igemm_signature(rocke_arena_t* arena,
                                                  const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                  const rocke_sig_entry_t** out_items,
                                                  size_t* out_count);

/* Convenience: build + lower to LLVM IR in one shot. */
rocke_status_t rocke_conv_fwd_fma_igemm_lower_to_llvm(const rocke_conv_fwd_fma_igemm_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap);

#ifdef __cplusplus
}
#endif
#endif /* ROCKE_INSTANCE_CONV_FWD_FMA_IGEMM_H */
