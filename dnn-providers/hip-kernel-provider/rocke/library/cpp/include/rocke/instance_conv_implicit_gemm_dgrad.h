/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_implicit_gemm_dgrad.h -- C99 port of the implicit-GEMM
 * backward-data (dgrad) convolution kernel instance builder
 * rocke/instances/common/conv_implicit_gemm_dgrad.py (dY x W -> dX).
 *
 * GEMM orientation (dgrad):
 *
 *   M     = N*Hi*Wi       (input spatial positions)
 *   N_dg  = cpg           (input channels per group; C when ungrouped)
 *   K_dg  = Y*X*kpg       (filter spatial x output channels per group -- reduction)
 *   A: dY (NHWK), B: W (KYXC, per-group packed [K, Y, X, cpg]), D: dX (NHWC)
 *
 * Grouped convolution (problem.groups > 1) runs grid-per-group with the conv
 * group on blockIdx.y, as the Python builder does; depthwise (cpg == 1) is a
 * one-column GEMM per group.
 *
 * For stride=1 a single GEMM is used (compile-time descriptor transforms).
 * For stride>1 a tilde decomposition splits the problem into up to 64+
 * sub-GEMMs dispatched inside a single kernel via a parameter buffer +
 * binary search.
 *
 *   Python (conv_implicit_gemm_dgrad.py)    C99 (this header)
 *   -----------------------------------    ----------------------------------------
 *   @dataclass DgradConvSpec               rocke_dgrad_conv_spec_t
 *   spec.* @property / methods             rocke_dgrad_conv_spec_*(...)
 *   is_valid_dgrad_spec(spec, arch)        rocke_dgrad_conv_is_valid_spec(...)
 *   make_dgrad_dy_descriptor(p)            rocke_dgrad_make_dy_descriptor(...)
 *   make_dgrad_w_descriptor(p)             rocke_dgrad_make_w_descriptor(...)
 *   make_dgrad_dx_descriptor(p)            rocke_dgrad_make_dx_descriptor(...)
 *   TildeDecomposition                     rocke_tilde_decomposition_t
 *   SubGemmParams                          rocke_sub_gemm_params_t
 *   compute_tilde(p)                       rocke_compute_tilde(...)
 *   enumerate_sub_gemms(...)               rocke_enumerate_sub_gemms(...)
 *   pack_sub_gemm_buffer(...)              rocke_pack_sub_gemm_buffer(...)
 *   build_implicit_gemm_conv_dgrad(spec)   rocke_build_implicit_gemm_conv_dgrad(...)
 *   (+ convenience: build -> lower .ll)    rocke_dgrad_conv_implicit_gemm_lower_to_llvm
 *
 * ConvProblem is reused verbatim from the already-ported value-type helper
 * (helper_rocke.instances.common.conv_implicit_gemm.h); this header includes it.
 */
#ifndef ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_DGRAD_H
#define ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_DGRAD_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.instances.common.conv_implicit_gemm.h" /* rocke_conv_problem_t */
#include "rocke/instance_conv_implicit_gemm.h" /* rocke_conv_acc_epilogue_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================ *
 * DgradConvSpec   (Python lines 462-675)
 * ============================================================ *
 *
 * One concrete implicit-GEMM backward-data convolution configuration.
 * Field order follows the Python dataclass declaration order.
 *
 * pipeline / epilogue are compared by strcmp:
 *   pipeline : "mem" | "compv3" | "compv4" | "wavelet"
 *   epilogue : "default" | "cshuffle"
 *
 * split_k:
 *   -1 = auto (resolved at build time via CK formula)
 *    1 = disabled (default, normal store)
 *   >1 = fixed split-K degree
 *
 * dtype_a / dtype_b / dtype_d: "fp16" | "bf16" | "fp32" (default all "fp16").
 */
typedef struct rocke_dgrad_conv_spec
{
    rocke_conv_problem_t problem;
    const char* name; /* default "conv_igemm_dgrad" */

    /* dtype fields (ConvDataSpec) */
    const char* dtype_a; /* default "fp16" */
    const char* dtype_b; /* default "fp16" */
    const char* dtype_d; /* default "fp16" */
    const char* dtype_acc; /* default "fp32" */
    /* ConvDataSpec.mma_dtype: NULL (Python None, the default) = the MMA
     * consumes dtype_a / dtype_b as stored; "tf32" = fp32 storage in memory and
     * LDS, each LDS fragment reinterpreted as vec<tf32xN> for the catalog's
     * TF32 atom (native XF32 on gfx942, BF16x3 emulation on gfx950). */
    const char* mma_dtype; /* default NULL */

    int tile_m; /* default 64 */
    int tile_n; /* default 64 */
    int tile_k; /* default 64 */

    int warp_m; /* default 2 */
    int warp_n; /* default 2 */

    int warp_tile_m; /* default 32 */
    int warp_tile_n; /* default 32 */
    int warp_tile_k; /* default 16 */

    int wave_size; /* default 64 */

    const char* pipeline; /* default "mem"     */
    const char* epilogue; /* default "default" */
    bool async_dma; /* default false */
    bool unroll_k; /* default false */

    /* Mirrors DgradConvSpec.lds_k_outer. Strictly additive: default false, and
     * the B tile only. A (dY, NHWK) already has a stride-1 reduction axis, so
     * only B pays a transpose-on-store. */
    bool lds_k_outer; /* default false */

    bool has_lds_k_pad; /* false => Python None */
    int lds_k_pad;
    void* lds_layout; /* NULL => Python None */

    bool chiplet_swizzle; /* default false */
    int chiplet_wgm; /* default 8  */
    int chiplet_num_xcds; /* default 8  */
    int chiplet_chunk_size; /* default 64 */

    bool has_waves_per_eu; /* false => Python None */
    int waves_per_eu;

    bool has_vector_size_a;
    int vector_size_a;
    bool has_vector_size_b;
    int vector_size_b;
    bool has_vector_size_c;
    int vector_size_c;

    rocke_conv_acc_epilogue_t acc_epilogue; /* default identity */

    /* split_k: -1 = auto, 1 = off, >1 = fixed degree. */
    int split_k; /* default 1 */

    /* Wavelet pipeline (pipeline="wavelet", WMMA/gfx1250 only).
     * num_load_waves: extra load waves appended after the math waves (default 4).
     * launch_block_size = block_size + num_load_waves * wave_size. */
    int num_load_waves; /* default 4 */

    /* AOT: upper bound on the sub-GEMM record count the kernel can search.
     * The tilde decomposition produces a different record count per
     * stride/dilation, so the count itself is a kernarg, and the binary
     * search runs ceil(log2(count)) steps, worked out in the kernel against
     * this bound. A launch whose record count exceeds it must pick a kernel
     * built with a larger bound. Default 1024 (strides up to 32x32). */
    int max_sub_gemms;

    /* uniform_k_decode: decode the reduction index once per K tile, in uniform
     * registers. Adds a K loop that carries the tile's (k_out, xdot, ydot) and
     * splits every load offset into a loop-invariant per-element part and a
     * uniform per-tile part; it runs when kpg (K when ungrouped) is a multiple
     * of tile_k (checked at run time), and the plain K loop -- also emitted --
     * runs otherwise.
     * Rejected with pipeline="wavelet". Mirrors DgradConvSpec.uniform_k_decode.
     * Appended last so existing aggregate initialisers keep their layout.
     * Default false: every existing config emits byte-identical IR. */
    bool uniform_k_decode; /* default false */

    /* patch: a patch embedding (stride >= filter, no padding or dilation,
     * ungrouped) as ONE GEMM over the filter's (y, x, c): M = N*Ho*Wo,
     * N = Y*X*C, K = K. The record is the pointwise problem's, so the K loop
     * is unchanged; the dX store splits column n into (y, x*C + c) and lands
     * y*Wi*C + x*C + c past the patch's first element. MFMA only; rejected
     * with split_k > 1, wavelet and groups > 1. Mirrors DgradConvSpec.patch.
     * Appended last; default false: every existing config is byte-identical. */
    bool patch; /* default false */
    /* tap_outer_k: stride-1 K loop as (filter tap outer) x (output-channel
     * chunk inner). Needs stride 1, dilation 1, kpg % tile_k == 0, split_k
     * == 1, the wave64 MFMA loop, and uniform_k_decode off; the validator
     * rejects anything else (the loop has no fallback). Mirrors
     * DgradConvSpec.tap_outer_k; tags the kernel name "_tapk". Appended last
     * so existing aggregate initialisers keep their layout. */
    bool tap_outer_k; /* default false */

    /* xcd_tile_order: XCD-contiguous tile order for grouped stride-1 kernels
     * on gfx950, applied when the kernargs ask for it (see
     * _dgrad_xcd_tile_order_xcds). An A/B knob, default true (set by
     * rocke_dgrad_conv_spec_default); false tags the kernel name "_noxcd".
     * Mirrors DgradConvSpec.xcd_tile_order. Appended last. */
    bool xcd_tile_order; /* default true */

    /* dY halo reuse, a mode of the tap-outer K loop (Python
     * DgradConvSpec.dy_halo / dy_halo_setprio / dy_halo_kouter_pad /
     * halo_max_wo): dy_halo 0 = off, 1 = staged halo, 2 = staged halo with a
     * double-buffered B tile; setprio 0..3; kouter_pad a multiple of 8 (0
     * keeps ROCKE_DGRAD_KOUTER_PAD); halo_max_wo the widest Wo served (the
     * staged halo is sized for it). All default 0. Name tags "_halo<n>",
     * "_hprio<n>", "_hkp<n>", "_hwo<n>". Appended last. */
    int dy_halo;
    int dy_halo_setprio;
    int dy_halo_kouter_pad;
    int halo_max_wo;

    /* TF32 global pre-split per GEMM operand (Python
     * DgradConvSpec.tf32_global_presplit_a / _b; A = dY, B = W): the operand
     * buffer holds the conv_tf32_presplit image (per loader-width chunk, the
     * bf16 big halves then the small halves), which the pre-split LDS store
     * takes apart instead of splitting. Needs the pre-split LDS tiles. Both
     * default false. Name tags "_gpsa", "_gpsb". Appended last. */
    bool tf32_global_presplit_a;
    bool tf32_global_presplit_b;

    /* zero_flag: the atomic split-K kernel clears dX itself (Python
     * DgradConvSpec.zero_flag). K slice 0 of each tile stores zeros over the
     * dX elements its atomic epilogue covers, releases them and writes the
     * launch token (zf_tok_lo / zf_tok_hi kernargs) into the tile's ready
     * words in zf_flags; the other slices wait for both words (relaxed
     * polls) before their atomics. 2-D, fp32 dX, ROCKE_DGRAD_ZERO_FLAG_ARCH
     * (wave64 MFMA); not with patch, chiplet_swizzle or wavelet. Default
     * false: every existing config emits byte-identical IR. Name tag "_zf".
     * Appended last. */
    bool zero_flag;

    /* split_order: the split-K kernel's K slice comes from the low bits of
     * the flat launch id (slice = id % split_k, (group, tile) pair = id /
     * split_k), so the slices of one tile run adjacent and, with split_k a
     * multiple of the XCD count, each XCD owns one slice (Python
     * DgradConvSpec.split_order). Needs split_k > 1 and the folded record
     * (stride 1, 2-D); not with chiplet_swizzle, patch or wavelet.
     * ROCKE_DGRAD_SPLIT_ORDER_ARCH (wave64). Default false: every existing
     * config emits byte-identical IR. Name tag "_sko". Appended last. */
    bool split_order;
} rocke_dgrad_conv_spec_t;

/* Default-constructed spec (every field == Python dataclass default). */
/* Row stride pad, in elements, for the K-outer B tile. Mirrors _KOUTER_PAD in
 * conv_implicit_gemm_dgrad.py: the stride must not be a multiple of the
 * 32-dword LDS bank period or the transpose read degenerates. */
#define ROCKE_DGRAD_KOUTER_PAD 8
/* Row pad of the fp32-math K-outer B tile, read in place (Python
 * _KOUTER_F32_PAD); TF32 takes none (_kouter_f32_b_pad). */
#define ROCKE_DGRAD_KOUTER_F32_PAD 4

/* Upper bound on fp32 accumulators per lane accepted by
 * rocke_dgrad_conv_is_valid_spec. Mirrors _MAX_ACC_REGS_PER_LANE. */
#define ROCKE_DGRAD_MAX_ACC_REGS_PER_LANE 256

rocke_dgrad_conv_spec_t rocke_dgrad_conv_spec_default(void);

/* ---- DgradConvSpec @property analogues (pure int arithmetic) ---- */

/* spec.block_size: warp_m * warp_n * wave_size. */
int rocke_dgrad_conv_spec_block_size(const rocke_dgrad_conv_spec_t* s);

/* spec.launch_block_size: block_size for non-wavelet; block_size + num_load_waves * wave_size
 * for pipeline="wavelet". */
int rocke_dgrad_conv_spec_launch_block_size(const rocke_dgrad_conv_spec_t* s);

/* spec.k_atoms_per_tile_k: tile_k / warp_tile_k. */
int rocke_dgrad_conv_spec_k_atoms_per_tile_k(const rocke_dgrad_conv_spec_t* s);

/* spec.mfmas_per_warp_m: tile_m / (warp_m * warp_tile_m). */
int rocke_dgrad_conv_spec_mfmas_per_warp_m(const rocke_dgrad_conv_spec_t* s);

/* spec.mfmas_per_warp_n: tile_n / (warp_n * warp_tile_n). */
int rocke_dgrad_conv_spec_mfmas_per_warp_n(const rocke_dgrad_conv_spec_t* s);

/* spec.dg_M: N * Hi * Wi (input spatial positions). */
int rocke_dgrad_conv_spec_dg_M(const rocke_dgrad_conv_spec_t* s);

/* spec.dg_N: C / groups (input channels per group). */
int rocke_dgrad_conv_spec_dg_N(const rocke_dgrad_conv_spec_t* s);

/* spec.dg_K: Y * X * (K / groups) (filter x output channels per group). */
int rocke_dgrad_conv_spec_dg_K(const rocke_dgrad_conv_spec_t* s);

/* spec.dg_K_padded(): K_dg rounded up to next multiple of tile_k * split_k. */
int rocke_dgrad_conv_spec_dg_K_padded(const rocke_dgrad_conv_spec_t* s);

/* spec.is_strided: true when sH != 1 or sW != 1 or dH != 1 or dW != 1. */
bool rocke_dgrad_conv_spec_is_strided(const rocke_dgrad_conv_spec_t* s);

/* spec.needs_atomic: true when split_k > 1 (atomic accumulation across CTAs).
 * Tilde sub-GEMMs with split_k=1 use direct buffer_store (disjoint writes). */
bool rocke_dgrad_conv_spec_needs_atomic(const rocke_dgrad_conv_spec_t* s);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap). */
rocke_status_t
    rocke_dgrad_conv_spec_kernel_name(const rocke_dgrad_conv_spec_t* s, char* out, size_t out_cap);

/* is_valid_dgrad_spec(spec, arch) -> (ok, reason).
 * arch NULL => "gfx950".  Returns false + reason string on reject. */
bool rocke_dgrad_conv_is_valid_spec(const rocke_dgrad_conv_spec_t* s,
                                    const char* arch,
                                    char* reason,
                                    size_t reason_cap);

/* ============================================================ *
 * Tilde decomposition   (Python lines 128-330)
 * ============================================================ *
 *
 * For stride > 1 the backward-data convolution decomposes into
 * y_tilde * x_tilde independent sub-GEMMs. These types and helpers
 * compute the decomposition on the host side; the kernel receives
 * the packed parameter buffer at launch time.
 */

typedef struct rocke_tilde_decomposition
{
    int gcd_h;
    int gcd_w;
    int y_tilde;
    int x_tilde;
    int y_dot;
    int x_dot;
    int h_tilde;
    int w_tilde;
    /* The depth axis of a 3-D problem; the identity (1, 1, 1, 1) in 2-D. */
    int gcd_d;
    int z_tilde;
    int z_dot;
    int d_tilde;
} rocke_tilde_decomposition_t;

/* Number of i32 fields packed per sub-GEMM record in the parameter buffer. */
#define ROCKE_DGRAD_SUB_GEMM_RECORD_FIELDS 22
/* i32 fields per magic-division table entry; the table follows the records,
 * one entry per record (Python _MAGIC_FIELDS / sub_gemm_magic_pairs). */
#define ROCKE_DGRAD_SUB_GEMM_MAGIC_FIELDS 8
/* 3-D: the depth fields follow the 2-D ones in each record, and the magic
 * table adds y_dot_slice and the depth*height*width slice (Python
 * _RECORD_FIELDS_3D / _MAGIC_FIELDS_3D). */
#define ROCKE_DGRAD_SUB_GEMM_RECORD_FIELDS_3D 30
#define ROCKE_DGRAD_SUB_GEMM_MAGIC_FIELDS_3D 12

typedef struct rocke_sub_gemm_params
{
    int i_ytilde;
    int i_xtilde;
    int y_dot_slice;
    int x_dot_slice;
    int h_tilde_slice_begin;
    int h_tilde_slice;
    int w_tilde_slice_begin;
    int w_tilde_slice;
    int gemm_m; /* N * HTildeSlice * WTildeSlice */
    int gemm_n; /* C per group */
    int gemm_k; /* YDotSlice * XDotSlice * K per group */
    int block_start; /* cumulative tile offset */
    int block_end;

    /* Pre-computed offset coefficients for the kernel. */
    int a_embed_h_coeff;
    int a_embed_w_coeff;
    int b_y_stride;
    int b_y_offset;
    int b_x_stride;
    int b_x_offset;
    int d_h_stride;
    int d_h_offset;
    int d_w_stride;
    int d_w_offset;
    int gemm_k_padded;

    /* 3-D only (is_3d): the depth axis, packed after the 22 2-D fields. A 2-D
     * record leaves them at the identity. */
    bool is_3d;
    int i_ztilde;
    int z_dot_slice;
    int d_tilde_slice_begin;
    int d_tilde_slice;
    int a_embed_d_coeff;
    int b_z_stride;
    int b_z_offset;
    int d_d_stride;
    int d_d_offset;
} rocke_sub_gemm_params_t;

/* Compute tilde decomposition parameters from a ConvProblem. */
rocke_tilde_decomposition_t rocke_compute_tilde(const rocke_conv_problem_t* p);

/* Enumerate all non-empty sub-GEMMs. Writes up to out_cap entries into out[].
 * Returns the number written (may be less than y_tilde * x_tilde if some
 * phases are empty). */
int rocke_enumerate_sub_gemms(const rocke_conv_problem_t* p,
                              const rocke_tilde_decomposition_t* tilde,
                              int tile_m,
                              int tile_n,
                              int tile_k,
                              int split_k,
                              rocke_sub_gemm_params_t* out,
                              int out_cap);

/* Pack sub-GEMM records into a flat i32 buffer for the kernel: the records,
 * then one magic-division table entry per record. Writes
 * (ROCKE_DGRAD_SUB_GEMM_RECORD_FIELDS + ROCKE_DGRAD_SUB_GEMM_MAGIC_FIELDS) *
 * count i32s into out_buf (the _3D widths for 3-D records). Returns the total
 * number of i32s written. */
int rocke_pack_sub_gemm_buffer(const rocke_sub_gemm_params_t* sgs,
                               int count,
                               int tile_m,
                               int tile_n,
                               int* out_buf,
                               int out_cap);

/* ============================================================ *
 * Descriptor builders   (Python lines 332-450)
 * ============================================================ */
struct rocke_tensor_descriptor; /* fwd (full decl in helper transforms header) */

struct rocke_tensor_descriptor* rocke_dgrad_make_dy_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* dtype);

struct rocke_tensor_descriptor* rocke_dgrad_make_w_descriptor(rocke_ir_builder_t* b,
                                                              const rocke_conv_problem_t* p,
                                                              const char* dtype);

struct rocke_tensor_descriptor* rocke_dgrad_make_dx_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* dtype);

/* ============================================================ *
 * build_implicit_gemm_conv_dgrad   (Python lines 813-1295)
 * ============================================================ *
 *
 * Builds the IR for one implicit-GEMM backward-data conv kernel.
 * For stride=1 uses compile-time descriptors. For stride>1 emits a
 * single kernel with runtime sub-GEMM dispatch (binary search over
 * a parameter buffer).
 *
 * arch NULL => "gfx950". Returns the kernel or NULL with b's sticky
 * error set.
 */
rocke_kernel_def_t* rocke_build_implicit_gemm_conv_dgrad(rocke_ir_builder_t* b,
                                                         const rocke_dgrad_conv_spec_t* spec,
                                                         const char* arch);

/* Convenience: init `b` from spec.kernel_name() then build. */
rocke_kernel_def_t* rocke_build_implicit_gemm_conv_dgrad_new(rocke_ir_builder_t* b,
                                                             const rocke_dgrad_conv_spec_t* spec,
                                                             const char* arch);

/* Convenience: build + lower to LLVM .ll text in one shot. */
rocke_status_t rocke_dgrad_conv_implicit_gemm_lower_to_llvm(const rocke_dgrad_conv_spec_t* spec,
                                                            const char* arch,
                                                            rocke_llvm_flavor_t flavor,
                                                            char** out_ll,
                                                            char* err,
                                                            size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_DGRAD_H */
