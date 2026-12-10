/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_batchnorm2d.h -- C99 port of the BatchNorm2D forward kernel
 * instance builder rocke/instances/common/batchnorm2d.py.
 *
 * For an (N, C, H, W) activation tensor the kernel computes, per channel c:
 *
 *     mean[c]    = sum_{n,h,w}(X[n,c,h,w]) / (N*H*W)
 *     var[c]     = sum_{n,h,w}((X[n,c,h,w] - mean[c])^2) / (N*H*W)  (Welford)
 *     inv_std[c] = 1 / sqrt(var[c] + eps)
 *     Y[n,c,h,w] = (X[n,c,h,w] - mean[c]) * inv_std[c] * gamma[c] + beta[c]
 *
 * training=true additionally updates the running statistics
 * (RunningMean{In,Out} / RunningVar{In,Out}, optional at run time) with the
 * usual EMA (running = (1-momentum)*running + momentum*batch_stat, where
 * RunningVar takes the unbiased batch variance var*M/(M-1), M = N*H*W, and
 * training refuses M == 1) and stores the optional saved statistics;
 * training=false skips the reduction and normalises with the caller's Mean
 * and VarOrInvVar (variance or inverse standard deviation, picked by the
 * runtime inv_var kernel argument). All per-channel parameters and
 * statistics are f32.
 *
 * See the Python module's docstring for why this is its own family (not a
 * third `kind` in dispatch/families/norm.py), why the layout is NCHW, and
 * why the single-kernel reduction is an N-loop of per-row sweeps inside one
 * CTA per channel group. The standalone two-kernel split path declared at
 * the end of this header spreads one channel over several CTAs through a
 * workspace.
 *
 * The build entry mirrors build_batchnorm2d(spec) -> KernelDef:
 *
 *   Python (batchnorm2d.py)                C99 (this header)
 *   -----------------------------------    --------------------------------------
 *   class BatchNorm2DSpec                  rocke_batchnorm2d_spec_t
 *   is_valid_spec(spec, arch)              rocke_batchnorm2d_is_valid_spec(...)
 *   train_cached_admits(spec, n, c, h, w)  rocke_batchnorm2d_train_cached_admits(...)
 *   build_batchnorm2d(spec)                rocke_build_batchnorm2d(b, spec)
 *   build_batchnorm2d_train_cached(spec)   (dispatched by rocke_build_batchnorm2d
 *                                           when dynamic and reg_chunks > 0)
 *   batchnorm2d_grid(c, spec)              rocke_batchnorm2d_grid(...)
 *   batchnorm2d_signature(spec)            rocke_batchnorm2d_signature(...)
 *   (+ convenience: build -> lower .ll)    rocke_batchnorm2d_lower_to_llvm(...)
 */
#ifndef ROCKE_INSTANCE_BATCHNORM2D_H
#define ROCKE_INSTANCE_BATCHNORM2D_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ BatchNorm2DSpec
 *
 * Mirror of Python BatchNorm2DSpec. `dtype` is the Literal["f16","bf16","f32"]
 * string (compared by strcmp like Python). The computed @property fields
 * (hw, n_per_channel, elems_per_thread) are NOT stored; use the accessor
 * functions below. */
typedef struct rocke_batchnorm2d_spec
{
    int n;
    int c;
    int h;
    int w;
    int block_size; /* default 256                       */
    int vec; /* default 4                         */
    const char* dtype; /* default "f16" ("f16"|"bf16"|"f32") */
    const char* out_dtype; /* default "" (= dtype); Y stream dtype, "f32"
                            * with an f16 / bf16 dtype is a mixed spec   */
    bool training; /* default true                      */
    int channels_per_block; /* default 1 (byte-identical when 1) */
    int n_groups; /* default 1 (byte-identical when 1) */
    bool fast_reduce; /* default false (byte-identical when false) */
    int wave_size; /* default 64                        */
    bool dynamic; /* default false; AOT-generic variant: one compiled binary
                   * serves any runtime N/H/W. channels_per_block > 1 and
                   * n_groups > 1 need no kernel-body change here either;
                   * "CPB divides C" / "N divides n_groups" become a
                   * dispatch-time admission check against the REAL runtime
                   * shape instead of a build-time one (see is_valid_spec /
                   * dispatch/families/batchnorm.py)                  */
    const char* name; /* default "rocke_batchnorm2d_fwd"  */
    /* > 0 (dynamic training): register-cached single-pass form
     * (build_batchnorm2d_train_cached): every thread keeps reg_chunks vector
     * chunks of the CTA's channel of X in registers, all loads issued up
     * front; channels_per_block and n_groups stay 1. Runtime admission:
     * rocke_batchnorm2d_train_cached_admits. */
    int reg_chunks; /* default 0 */
    /* With reg_chunks: H*W need not be a multiple of vec. The last chunk of a
     * row is loaded end-aligned and its overlapped lanes are masked out of
     * the sums (their stores rewrite the same values). */
    bool ragged; /* default false */
} rocke_batchnorm2d_spec_t;

/* Default-constructed spec (every field == Python dataclass default). The
 * caller must still set n/c/h/w. */
rocke_batchnorm2d_spec_t rocke_batchnorm2d_spec_default(void);

/* BatchNorm2DSpec.hw property: h * w. */
int rocke_batchnorm2d_hw(const rocke_batchnorm2d_spec_t* spec);

/* BatchNorm2DSpec.n_per_channel property: n * h * w. */
int rocke_batchnorm2d_n_per_channel(const rocke_batchnorm2d_spec_t* spec);

/* BatchNorm2DSpec.elems_per_thread property: n_per_channel // block_size. */
int rocke_batchnorm2d_elems_per_thread(const rocke_batchnorm2d_spec_t* spec);

/* BatchNorm2DSpec.kernel_name() -> NUL-terminated into out (capacity out_cap).
 * Returns ROCKE_OK or ROCKE_ERR_VALUE (buffer too small). */
rocke_status_t
    rocke_batchnorm2d_kernel_name(const rocke_batchnorm2d_spec_t* spec, char* out, size_t out_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". On a
 * reject, `reason` (if non-NULL, capacity reason_cap) receives the structured
 * message; returns false. On accept returns true and writes "". */
bool rocke_batchnorm2d_is_valid_spec(const rocke_batchnorm2d_spec_t* spec,
                                     const char* arch,
                                     char* reason,
                                     size_t reason_cap);

/* train_cached_admits(spec, n, c, h, w): runtime-shape admission of a
 * register-cached training instance (H*W % vec == 0, or H*W >= vec with
 * ragged; the channel's chunks within reg_chunks * block_size; element count
 * within i32). Same reason contract as rocke_batchnorm2d_is_valid_spec. */
bool rocke_batchnorm2d_train_cached_admits(const rocke_batchnorm2d_spec_t* spec,
                                           long long n,
                                           long long c,
                                           long long h,
                                           long long w,
                                           char* reason,
                                           size_t reason_cap);

/* build_batchnorm2d(spec, arch). Builds the IR into the supplied (already
 * rocke_ir_builder_init'd with spec.kernel_name()) builder `b`, exactly as the
 * Python build does, and returns the kernel (b->kernel) on success or NULL with
 * b's sticky error set. The caller owns `b`'s lifetime. The spec is validated
 * against `arch` (NULL => "gfx950"), the target the kernel will run on, so the
 * arch-bound rules (wave size, thread and LDS limits) see the real target. */
rocke_kernel_def_t* rocke_build_batchnorm2d(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_spec_t* spec,
                                            const char* arch);

/* Convenience: init `b` with spec.kernel_name(), then build for `arch`. The
 * caller owns `b` and frees it with rocke_ir_builder_free(). Returns the
 * kernel or NULL. */
rocke_kernel_def_t* rocke_build_batchnorm2d_new(rocke_ir_builder_t* b,
                                                const rocke_batchnorm2d_spec_t* spec,
                                                const char* arch);

/* batchnorm2d_grid(c, spec) -> (x, y, z). Returns
 * (c / spec->channels_per_block, 1, 1) -- one CTA per channels_per_block
 * channels (1, the default, is one CTA per channel). ROCKE_ERR_VALUE when
 * the kernel would not cover `c` exactly: c not positive, c != spec->c for a
 * static spec (it bakes spec->c into its row offset; a dynamic spec reads C
 * at run time), or c not a multiple of channels_per_block. */
rocke_status_t rocke_batchnorm2d_grid(int c, const rocke_batchnorm2d_spec_t* spec, int out[3]);

/* batchnorm2d_signature(spec): build the {name,type} manifest into the
 * caller-provided `sb` (already rocke_signature_builder_init'd). Returns the
 * accumulated entries via *out_items / *out_count (arena-owned by sb). */
rocke_status_t rocke_batchnorm2d_signature(rocke_signature_builder_t* sb,
                                           const rocke_batchnorm2d_spec_t* spec,
                                           const rocke_sig_entry_t** out_items,
                                           size_t* out_count);

/* Convenience: given a spec, init a builder, build, and lower to LLVM .ll text.
 * `arch` NULL => "gfx950". On ROCKE_OK *out_ll receives a malloc'd NUL-terminated
 * string the caller frees with free(); on failure it is left NULL and (if
 * err!=NULL, capacity err_cap) a diagnostic is written. Internally owns and
 * frees its IRBuilder. */
rocke_status_t rocke_batchnorm2d_lower_to_llvm(const rocke_batchnorm2d_spec_t* spec,
                                               const char* arch,
                                               rocke_llvm_flavor_t flavor,
                                               char** out_ll,
                                               char* err,
                                               size_t err_cap);

/* ------------------------------------------------------ cross-CTA split reduction
 *
 * C99 port of rocke/instances/common/batchnorm2d.py's
 * BatchNorm2DSplitSpec / build_batchnorm2d_reduce_partial /
 * build_batchnorm2d_combine_apply: a two-kernel, workspace-based design for
 * large-H*W/small-C shapes where one CTA per channel leaves most CUs idle.
 * See the Python module's "Cross-CTA spatial-split reduction" section for
 * the full design rationale (why this needs two kernels, not an atomic
 * epilogue). Deliberately standalone (no dispatch/KernelCandidate wiring)
 * -- see that section's docstring for scope notes. */
typedef struct rocke_batchnorm2d_split_spec
{
    int n;
    int c;
    int h;
    int w;
    int split_hw;
    int block_size; /* default 256 */
    int vec; /* default 4   */
    const char* dtype; /* default "f16" ("f16"|"bf16") */
    const char* out_dtype; /* default "" (= dtype); Y stream dtype */
    int channels_per_block; /* default 1 */
    bool fast_reduce; /* default false */
    int wave_size; /* default 64 */
    const char* name; /* default "rocke_batchnorm2d_split" */
} rocke_batchnorm2d_split_spec_t;

/* Default-constructed spec (every field == Python dataclass default). The
 * caller must still set n/c/h/w/split_hw. */
rocke_batchnorm2d_split_spec_t rocke_batchnorm2d_split_spec_default(void);

/* BatchNorm2DSplitSpec.hw property: h * w. */
int rocke_batchnorm2d_split_hw(const rocke_batchnorm2d_split_spec_t* spec);

/* BatchNorm2DSplitSpec.hw_chunk property: ceil(h*w / split_hw). */
int rocke_batchnorm2d_split_hw_chunk(const rocke_batchnorm2d_split_spec_t* spec);

/* batchnorm2d_split_workspace_floats(spec): f32 element count the caller
 * must allocate for Workspace (c * split_hw * 3). */
int rocke_batchnorm2d_split_workspace_floats(const rocke_batchnorm2d_split_spec_t* spec);

/* is_valid_split_spec(spec, arch) -> (ok, reason). Same reason/arch
 * contract as rocke_batchnorm2d_is_valid_spec. */
bool rocke_batchnorm2d_is_valid_split_spec(const rocke_batchnorm2d_split_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* batchnorm2d_reduce_partial_grid(c, spec) -> (c/cpb, split_hw, 1);
 * ROCKE_ERR_VALUE unless c == spec->c and cpb divides it. */
rocke_status_t rocke_batchnorm2d_reduce_partial_grid(int c,
                                                     const rocke_batchnorm2d_split_spec_t* spec,
                                                     int out[3]);

/* batchnorm2d_combine_apply_grid(c, spec) -> (c/cpb, 1, 1);
 * ROCKE_ERR_VALUE unless c == spec->c and cpb divides it. */
rocke_status_t rocke_batchnorm2d_combine_apply_grid(int c,
                                                    const rocke_batchnorm2d_split_spec_t* spec,
                                                    int out[3]);

/* build_batchnorm2d_reduce_partial(spec, arch): kernel A of the split-reduction
 * pair. Builds into `b` (already rocke_ir_builder_init'd); returns b->kernel
 * or NULL with b's sticky error set. */
rocke_kernel_def_t* rocke_build_batchnorm2d_reduce_partial(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch);

/* Convenience: init `b` with spec.kernel_name("reduce"), then build for
 * `arch` (NULL => "gfx950"). */
rocke_kernel_def_t* rocke_build_batchnorm2d_reduce_partial_new(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch);

/* build_batchnorm2d_combine_apply(spec, arch): kernel B of the split-reduction
 * pair. Builds into `b` (already rocke_ir_builder_init'd); returns b->kernel
 * or NULL with b's sticky error set. */
rocke_kernel_def_t* rocke_build_batchnorm2d_combine_apply(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch);

/* Convenience: init `b` with spec.kernel_name("combine"), then build for
 * `arch` (NULL => "gfx950"). */
rocke_kernel_def_t* rocke_build_batchnorm2d_combine_apply_new(
    rocke_ir_builder_t* b, const rocke_batchnorm2d_split_spec_t* spec, const char* arch);

/* ------------------------------------------------ flat elementwise inference
 *
 * C99 port of batchnorm2d.py's BatchNorm2DFlatInferSpec /
 * build_batchnorm2d_flat_infer: an AOT-generic inference kernel gridded over
 * the flat N*C*H*W element space (see the Python "Flat elementwise
 * inference" section). The Python dataclass also carries interface-parity
 * fields (training, dynamic, channels_per_block, n_groups, fast_reduce) for
 * its host-side launch code; they never reach the IR and are not mirrored. */
typedef struct rocke_batchnorm2d_flat_infer_spec
{
    int block_size; /* default 256 */
    int vec; /* default 8 */
    int unroll; /* default 1 */
    bool aligned; /* default true */
    const char* dtype; /* default "f16" ("f16"|"bf16") */
    const char* out_dtype; /* default "" (= dtype); Y stream dtype */
    int wave_size; /* default 64 */
    const char* name; /* default "rocke_batchnorm2d_flat_infer" */
} rocke_batchnorm2d_flat_infer_spec_t;

rocke_batchnorm2d_flat_infer_spec_t rocke_batchnorm2d_flat_infer_spec_default(void);

/* BatchNorm2DFlatInferSpec.tile_elems property: block_size * vec * unroll. */
int rocke_batchnorm2d_flat_infer_tile_elems(const rocke_batchnorm2d_flat_infer_spec_t* spec);

/* BatchNorm2DFlatInferSpec.kernel_name(). */
rocke_status_t rocke_batchnorm2d_flat_infer_kernel_name(
    const rocke_batchnorm2d_flat_infer_spec_t* spec, char* out, size_t out_cap);

/* is_valid_flat_infer_spec(spec, arch); same reason/arch contract as
 * rocke_batchnorm2d_is_valid_spec. */
bool rocke_batchnorm2d_is_valid_flat_infer_spec(const rocke_batchnorm2d_flat_infer_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap);

/* flat_infer_admits(spec, n, c, h, w): runtime-shape admission. */
bool rocke_batchnorm2d_flat_infer_admits(const rocke_batchnorm2d_flat_infer_spec_t* spec,
                                         int n,
                                         int c,
                                         int h,
                                         int w,
                                         char* reason,
                                         size_t reason_cap);

/* batchnorm2d_flat_infer_grid(n, c, h, w, spec) -> (ceil(NCHW / tile), 1, 1). */
rocke_status_t rocke_batchnorm2d_flat_infer_grid(
    int n, int c, int h, int w, const rocke_batchnorm2d_flat_infer_spec_t* spec, int out[3]);

/* build_batchnorm2d_flat_infer(spec) into an initialised builder `b`. */
rocke_kernel_def_t*
    rocke_build_batchnorm2d_flat_infer(rocke_ir_builder_t* b,
                                       const rocke_batchnorm2d_flat_infer_spec_t* spec);

/* Convenience: init `b` with spec.kernel_name(), then build. */
rocke_kernel_def_t*
    rocke_build_batchnorm2d_flat_infer_new(rocke_ir_builder_t* b,
                                           const rocke_batchnorm2d_flat_infer_spec_t* spec);

/* ------------------------------------------ dynamic cross-CTA split reduction
 *
 * C99 port of batchnorm2d.py's BatchNorm2DSplitDynSpec /
 * build_batchnorm2d_split_dyn_reduce / build_batchnorm2d_split_dyn_apply:
 * the shape-generic training split pair, grid (C, SH, SN), split geometry
 * passed as kernargs (see the Python "Dynamic (AOT-generic) cross-CTA split
 * reduction" section). */
typedef struct rocke_batchnorm2d_split_dyn_spec
{
    int block_size; /* default 256 */
    int vec; /* default 8 */
    const char* dtype; /* default "f16" ("f16"|"bf16"|"f32") */
    const char* out_dtype; /* default "" (= dtype); Y stream dtype of apply */
    bool fast_reduce; /* default false */
    int wave_size; /* default 64 */
    bool dynamic; /* default true (interface parity; always dynamic) */
    const char* name; /* default "rocke_batchnorm2d_splitdyn" */
} rocke_batchnorm2d_split_dyn_spec_t;

rocke_batchnorm2d_split_dyn_spec_t rocke_batchnorm2d_split_dyn_spec_default(void);

/* BatchNorm2DSplitDynSpec.kernel_name(kind), kind "reduce" | "apply". */
rocke_status_t rocke_batchnorm2d_split_dyn_kernel_name(
    const rocke_batchnorm2d_split_dyn_spec_t* spec, const char* kind, char* out, size_t out_cap);

/* BatchNorm2DSplitPlan: runtime split geometry of one launch pair. */
typedef struct rocke_batchnorm2d_split_plan
{
    int n_chunk;
    int hw_chunk;
    int sn;
    int sh;
} rocke_batchnorm2d_split_plan_t;

/* batchnorm2d_split_plan(spec, n, h, w, sn_req=, sh_req=). Returns true and
 * fills *out on a valid plan; false where Python returns None. */
bool rocke_batchnorm2d_split_plan(const rocke_batchnorm2d_split_dyn_spec_t* spec,
                                  int n,
                                  int h,
                                  int w,
                                  int sn_req,
                                  int sh_req,
                                  rocke_batchnorm2d_split_plan_t* out);

/* batchnorm2d_split_dyn_workspace_floats(c, plan): c * sn * sh * 3. */
int rocke_batchnorm2d_split_dyn_workspace_floats(int c, const rocke_batchnorm2d_split_plan_t* plan);

/* batchnorm2d_split_dyn_grid(c, plan) -> (c, sh, sn). */
rocke_status_t
    rocke_batchnorm2d_split_dyn_grid(int c, const rocke_batchnorm2d_split_plan_t* plan, int out[3]);

/* is_valid_split_dyn_spec(spec, arch); same reason/arch contract as
 * rocke_batchnorm2d_is_valid_spec. */
bool rocke_batchnorm2d_is_valid_split_dyn_spec(const rocke_batchnorm2d_split_dyn_spec_t* spec,
                                               const char* arch,
                                               char* reason,
                                               size_t reason_cap);

/* build_batchnorm2d_split_dyn_reduce(spec) / _apply(spec) into an
 * initialised builder `b`; the _new variants init `b` with
 * spec.kernel_name("reduce") / ("apply") first. */
rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_reduce(rocke_ir_builder_t* b,
                                             const rocke_batchnorm2d_split_dyn_spec_t* spec);
rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_reduce_new(rocke_ir_builder_t* b,
                                                 const rocke_batchnorm2d_split_dyn_spec_t* spec);
rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_apply(rocke_ir_builder_t* b,
                                            const rocke_batchnorm2d_split_dyn_spec_t* spec);
rocke_kernel_def_t*
    rocke_build_batchnorm2d_split_dyn_apply_new(rocke_ir_builder_t* b,
                                                const rocke_batchnorm2d_split_dyn_spec_t* spec);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_BATCHNORM2D_H */
