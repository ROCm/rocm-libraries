/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_batchnorm2d_bwd_internal.h -- builder pieces shared by the
 * NCHW backward (batchnorm2d_bwd.cpp) and NHWC (batchnorm2d_nhwc.cpp)
 * BatchNorm2D mirrors, plus the parameter / statistic ABI helpers every
 * BatchNorm2D kind shares. Not part of the public C surface.
 */
#ifndef ROCKE_INSTANCE_BATCHNORM2D_BWD_INTERNAL_H
#define ROCKE_INSTANCE_BATCHNORM2D_BWD_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pointer-parameter access facts for rocke_bn_ptr_param. */
#define ROCKE_BN_PARAM_PLAIN 0 /* noalias only                    */
#define ROCKE_BN_PARAM_READONLY 1 /* noalias, readonly=True          */
#define ROCKE_BN_PARAM_WRITEONLY 2 /* noalias, writeonly=True         */
#define ROCKE_BN_PARAM_NOT_READONLY 3 /* noalias, readonly=False (explicit) */

/* b.param(name, PtrType(elem, "global"), noalias=True, <access>, align=<align>);
 * align 0 leaves the alignment unset. */
rocke_value_t* rocke_bn_ptr_param(
    rocke_ir_builder_t* b, const char* name, const rocke_type_t* elem, int access, int align);

/* Plain fp32 add for rocke_tree_reduce (Python ``b.fadd``). */
rocke_value_t*
    rocke_bn_fadd_combine(rocke_ir_builder_t* b, rocke_value_t* a, rocke_value_t* c, void* user);

/* Python _wave_size_error: true when wave_size is a positive power of two.
 * Every BatchNorm2D validator refuses a spec for which this is false. */
static inline int rocke_bn_wave_size_ok(int w)
{
    return w > 0 && (w & (w - 1)) == 0;
}

/* Python i32_index_fits: true when `extent` elements plus the `margin` a kernel's
 * loops may index past the end stay below the i32 limit (2^31). */
static inline int rocke_bn_i32_index_fits(long long extent, long long margin)
{
    return extent + margin < (1LL << 31);
}

/* Python bn_channel_shift(b, spec, X, channel, hw) with a runtime H*W Value:
 * the channel's first sample (sample 0, pixel 0) as f32, the shift of the
 * training / fused-statistics sums. */
rocke_value_t* rocke_bn_channel_shift(rocke_ir_builder_t* b,
                                      const char* dtype,
                                      rocke_value_t* X,
                                      rocke_value_t* channel,
                                      rocke_value_t* hw);

/* ------------------------------------------------------------------------
 * Register-cached single-pass kernels (Python build_batchnorm2d_train_cached
 * and build_batchnorm2d_bwd_cached). Implemented in batchnorm2d_bwd.cpp. */

/* REG_CHUNKS: the register-cache depths (chunks per thread) both kernels
 * admit, and the refusal text of any other depth. */
#define ROCKE_BN_REG_CHUNKS_REASON "reg_chunks must be one of 1/2/3/4/6/8/12/16"
#define ROCKE_BN_MAX_REG_CHUNKS 16
static inline int rocke_bn_reg_chunks_ok(int k)
{
    return k == 1 || k == 2 || k == 3 || k == 4 || k == 6 || k == 8 || k == 12 || k == 16;
}

/* Python train_cached_admits / bwd_cached_admits (one body): runtime-shape
 * admission of a register-cached instance. */
bool rocke_bn_cached_admits(bool ragged,
                            int vec,
                            int reg_chunks,
                            int block_size,
                            long long n,
                            long long c,
                            long long h,
                            long long w,
                            char* reason,
                            size_t reason_cap);

/* Runtime chunk geometry of a register-cached kernel: `last_start` always;
 * with `ragged` the per-row chunk count, the channel's chunk count, its last
 * chunk and the last end-aligned column. */
typedef struct rocke_bn_cached_geom
{
    bool ragged;
    int vec;
    int block_size;
    rocke_value_t *HW, *total, *tid, *channel, *p_c, *last_start;
    rocke_value_t *chunks_per_row, *total_chunks, *last_chunk, *last_col;
} rocke_bn_cached_geom_t;

/* Emits last_start = total - vec, then (ragged) chunks_per_row, total_chunks,
 * last_chunk and last_col, in Python's order. */
void rocke_bn_cached_geom_init(rocke_ir_builder_t* b,
                               rocke_bn_cached_geom_t* g,
                               bool ragged,
                               int vec,
                               int block_size,
                               rocke_value_t* HW,
                               rocke_value_t* total,
                               rocke_value_t* tid,
                               rocke_value_t* channel,
                               rocke_value_t* p_n,
                               rocke_value_t* p_c);

/* Chunk j's validity, flat element index and (ragged) per-lane "new element"
 * masks: lane_ok[i] is NULL where Python's entry is None (lane vec - 1, and
 * every lane of a non-ragged chunk). */
void rocke_bn_cached_chunk(rocke_ir_builder_t* b,
                           const rocke_bn_cached_geom_t* g,
                           int j,
                           rocke_value_t** valid,
                           rocke_value_t** flat,
                           rocke_value_t* lane_ok[8]);

/* The chunk's `vec` elements of `ptr` (dtype `dtype`) as f32: one scalar load
 * at vec 1, an element-aligned vector load when ragged, else load_vec_as_f32. */
void rocke_bn_cached_load(rocke_ir_builder_t* b,
                          const rocke_bn_cached_geom_t* g,
                          rocke_value_t* ptr,
                          rocke_value_t* flat,
                          const char* dtype,
                          rocke_value_t** out);

/* The chunk's `vec` f32 values packed to `dtype` and stored at `flat`: one
 * scalar store at vec 1, an element-aligned vector store when ragged (the
 * overlapped lanes rewrite the previous chunk's values), else store_vec. */
void rocke_bn_cached_store(rocke_ir_builder_t* b,
                           const rocke_bn_cached_geom_t* g,
                           rocke_value_t* ptr,
                           rocke_value_t* flat,
                           const char* dtype,
                           rocke_value_t* const* vals);

/* ok = valid, or land(valid, lane_ok) where lane_ok is non-NULL (Python's
 * per-lane mask of the cached kernels). `lane_ok` NULL = no lane masks. */
rocke_value_t* rocke_bn_lane_valid(rocke_ir_builder_t* b,
                                   rocke_value_t* valid,
                                   rocke_value_t* const* lane_ok,
                                   int i);

/* Block-wide sums of `count` (<= 4) per-thread f32 partials in one round with
 * the wave butterflies: every value's butterfly, one barrier through `lds`
 * (one f32[block_size] buffer per value), then every thread adds the per-wave
 * partials (the fast_reduce branch of Python _train_block_sums2 /
 * _bwd_block_sums4). */
void rocke_bn_wave_block_sums(rocke_ir_builder_t* b,
                              int block_size,
                              int wave_size,
                              int count,
                              rocke_value_t* const* vals,
                              rocke_value_t* const* lds,
                              rocke_value_t* tid,
                              rocke_value_t** out);

/* Python _bwd_coefs(b, s1, s2, scale, mean, invstd, m_f): out = (a, k2, k3)
 * with dx = a * dy - k2 * (x - mean) - k3. */
void rocke_bn_bwd_coefs(rocke_ir_builder_t* b,
                        rocke_value_t* s1,
                        rocke_value_t* s2,
                        rocke_value_t* scale,
                        rocke_value_t* mean,
                        rocke_value_t* invstd,
                        rocke_value_t* m_f,
                        rocke_value_t* out[3]);

/* Per-CTA ranges of the dynamic split kernels (Python _split_dyn_geometry);
 * shared by the forward split (batchnorm2d.cpp) and backward split
 * (batchnorm2d_bwd.cpp) builders. */
typedef struct rocke_bn_split_geom
{
    rocke_value_t *sh_id, *sn_id, *hw_lo, *seg_len, *n_lo, *n_hi, *n_cnt;
} rocke_bn_split_geom_t;

void rocke_bn_split_dyn_geometry(rocke_ir_builder_t* b,
                                 rocke_value_t* p_n,
                                 rocke_value_t* p_nch,
                                 rocke_value_t* p_hwch,
                                 rocke_value_t* HW,
                                 rocke_bn_split_geom_t* g);

/* ------------------------------------------------------------------------
 * Shared parameter / statistic ABI of every batchnorm kind (Python
 * batchnorm2d.py "Shared parameter / statistic ABI" section). Implemented in
 * batchnorm2d.cpp. */

/* Python bn_out_dtype: `out_dtype` when non-empty, else `dtype`. */
const char* rocke_bn_out_dtype(const char* dtype, const char* out_dtype);

/* Python bn_out_is_mixed: the Y / dY stream dtype differs from `dtype`. */
bool rocke_bn_out_is_mixed(const char* dtype, const char* out_dtype);

/* Python bn_out_dtype_error: NULL when the pair is usable, else the reason. */
const char* rocke_bn_out_dtype_error(const char* dtype, const char* out_dtype);

/* Python bn_out_name_flag: writes the "o<out dtype>" flag name into `buf`
 * (capacity cap) and returns 1 when the flag is on (mixed spec and `used`),
 * else writes "" and returns 0. */
int rocke_bn_out_name_flag(
    const char* dtype, const char* out_dtype, bool used, char* buf, size_t cap);

/* Python bn_f32_param(b, name, readonly=, writeonly=): `access` is
 * ROCKE_BN_PARAM_READONLY or ROCKE_BN_PARAM_WRITEONLY. */
rocke_value_t* rocke_bn_f32_param(rocke_ir_builder_t* b, const char* name, int access);

/* Python bn_gamma_beta_params: Gamma, Beta (f32, readonly). */
void rocke_bn_gamma_beta_params(rocke_ir_builder_t* b, rocke_value_t** gamma, rocke_value_t** beta);

/* Python BnStatPtrs / bn_stat_ptr_params: RunningMeanIn/VarIn,
 * RunningMeanOut/VarOut (no noalias: In and Out may alias), SavedMean /
 * SavedInvStd. */
typedef struct rocke_bn_stat_ptrs
{
    rocke_value_t *rm_in, *rv_in, *rm_out, *rv_out, *saved_mean, *saved_inv_std;
} rocke_bn_stat_ptrs_t;

void rocke_bn_stat_ptr_params(rocke_ir_builder_t* b, rocke_bn_stat_ptrs_t* st);

/* Python INFER_STAT_PARAM / INFER_FLAG_PARAM: every inference kernel reads
 * one per-channel f32 statistic (variance, or inverse standard deviation when
 * the runtime i32 inv_var argument is non-zero) and always takes eps. */
#define ROCKE_BN_INFER_STAT_PARAM "VarOrInvVar"
#define ROCKE_BN_INFER_FLAG_PARAM "inv_var"

/* Python bn_infer_stat_params: Mean and VarOrInvVar (f32, readonly) of an
 * inference kernel. */
void rocke_bn_infer_stat_params(rocke_ir_builder_t* b, rocke_value_t** mean, rocke_value_t** var);

/* Python bn_infer_scalar_params: trailing eps (f32) and inv_var (i32) params
 * of an inference kernel. */
void rocke_bn_infer_scalar_params(rocke_ir_builder_t* b,
                                  rocke_value_t** eps,
                                  rocke_value_t** inv_flag);

/* Python bn_inv_flag_set: i1 `inv_var != 0` (uniform). */
rocke_value_t* rocke_bn_inv_flag_set(rocke_ir_builder_t* b, rocke_value_t* inv_flag);

/* Python bn_ptr_nonnull: i1 `ptr != null`. */
rocke_value_t* rocke_bn_ptr_nonnull(rocke_ir_builder_t* b, rocke_value_t* ptr);

/* Python bn_unbias_factor: count / max(count - 1, 1). */
rocke_value_t* rocke_bn_unbias_factor(rocke_ir_builder_t* b, rocke_value_t* count);

/* Python bn_running_update (no null test; see rocke_bn_emit_stat_outputs). */
void rocke_bn_running_update(rocke_ir_builder_t* b,
                             const rocke_bn_stat_ptrs_t* st,
                             rocke_value_t* ch,
                             rocke_value_t* mean,
                             rocke_value_t* var,
                             rocke_value_t* unbias,
                             rocke_value_t* momentum);

/* Python bn_save_stats. */
void rocke_bn_save_stats(rocke_ir_builder_t* b,
                         const rocke_bn_stat_ptrs_t* st,
                         rocke_value_t* ch,
                         rocke_value_t* mean,
                         rocke_value_t* inv_std);

/* Python bn_emit_stat_outputs: the optional running update and the optional
 * saved-statistics store of one channel. */
void rocke_bn_emit_stat_outputs(rocke_ir_builder_t* b,
                                const rocke_bn_stat_ptrs_t* st,
                                rocke_value_t* ch,
                                rocke_value_t* mean,
                                rocke_value_t* var,
                                rocke_value_t* count,
                                rocke_value_t* eps,
                                rocke_value_t* momentum);

/* Python bn_inv_std: rsqrt(var + eps) for training (`inv_flag` NULL); for
 * inference select(inv_var != 0, var_or_inv, rsqrt(var_or_inv + eps)) on the
 * runtime inv_var kernel argument `inv_flag`. */
rocke_value_t* rocke_bn_inv_std(rocke_ir_builder_t* b,
                                rocke_value_t* inv_flag,
                                rocke_value_t* var_or_inv,
                                rocke_value_t* eps);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_BATCHNORM2D_BWD_INTERNAL_H */
