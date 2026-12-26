/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_grouped.h -- C99 port of the two direct grouped
 * convolution kernel instance builders in
 * rocke/instances/common/conv_direct_grouped.py.
 *
 * Direct grouped conv is a DSL-native streaming row-by-row pipeline: each output
 * row is computed by streaming the input row through MFMAs without ever
 * materialising an im2col / implicit-GEMM tile. Two kernels share the authoring
 * surface and differ only in BLOCK_GROUPS + the MFMA atom:
 *   - 16c variant (cpg=kpg=16): one wave owns one group; mfma_f32_16x16x16_f16
 *     (and, when fold_k32=True, the wide 16x16x32 f16 atom for S=0/1). 8 waves /
 *     block, LDS double-buffered ping-pong, 3-slot circular accumulator over H.
 *   - 4c  variant (cpg=kpg=4): mfma_f32_4x4x4_f16 (bf16 I/O: mfma_f32_4x4x4_bf16)
 *     emits 16 independent 4x4x4 matmuls per wave, mapping one wave to 16 groups
 *     at once. No LDS staging;
 *     per-lane register inputs only.
 *
 *   Python (conv_direct_grouped.py)        C99 (this header)
 *   ------------------------------------   -------------------------------------
 *   @dataclass(frozen) DirectConvProblem    rocke_direct_conv_problem_t
 *     .total_c/.total_k/.flops (@property)   rocke_direct_conv_problem_total_c/...
 *     .Ho/.Wo (@property)                    rocke_direct_conv_problem_Ho / _Wo
 *     .short()                               rocke_direct_conv_problem_short
 *   @dataclass(frozen) DirectConv16cSpec     rocke_direct_conv_16c_spec_t
 *     .threads_per_block / .n_acc_slots      rocke_direct_conv_16c_*
 *     .kernel_name() / .validate()           rocke_direct_conv_16c_kernel_name / _validate
 *   @dataclass(frozen) DirectConv4cSpec      rocke_direct_conv_4c_spec_t
 *     .threads_per_block                     rocke_direct_conv_4c_threads_per_block
 *     .kernel_name() / .validate()           rocke_direct_conv_4c_kernel_name / _validate
 *   is_valid_spec_16c(spec, arch)            rocke_direct_conv_16c_is_valid_spec
 *   is_valid_spec_4c(spec, arch)             rocke_direct_conv_4c_is_valid_spec
 *   build_direct_conv_16c(spec, arch)        rocke_build_direct_conv_16c
 *   build_direct_conv_4c(spec, arch)         rocke_build_direct_conv_4c
 *   @dataclass(frozen) DirectConvSpec        rocke_direct_conv_spec_t
 *   is_valid_spec(spec, arch)                rocke_direct_conv_is_valid_spec
 *   build_direct_conv(spec, arch)            rocke_build_direct_conv
 *   build_direct_transpose_weights_dgrad     rocke_build_direct_transpose_weights_dgrad_new
 *   build_direct_reorganize_weights          rocke_build_direct_reorganize_weights_new
 *   (+ convenience: build -> lower .ll)      rocke_direct_conv_{,16c,4c}_lower_to_llvm
 *
 * SPEC AS EXPLICIT C STRUCTS. The frozen Python dataclasses become value
 * structs; rocke_direct_conv_problem_default() / rocke_direct_conv_16c_spec_default()
 * / rocke_direct_conv_4c_spec_default() install the Python dataclass defaults so a
 * caller overrides only the fields it cares about. Both spec structs embed the
 * shared problem by value (Python `problem: DirectConvProblem`).
 *
 * REUSED PORTED HELPERS (no new helper port required for this instance):
 *   - rocke/helper_rocke.helpers.transforms.h : TensorDescriptor.naive/.transform
 *     /.offset/.unmerge_lower + embed + unmerge_magic (the entire conv address
 *     algebra). All already ported.
 *   - rocke/helper_rocke.helpers.spec.h       : kernel_name_join, rocke_sig_entry_t.
 *   - rocke/helper_rocke.core.arch.h          : ArchTarget.from_gfx + mma.has_shape.
 *
 * Error model mirrors the rest of the C port: build/lower route errors through
 * the sticky-error IRBuilder (rocke_b_*); the validity gates return a bool + a
 * reason string; the convenience lower returns a rocke_status_t.
 *
 * Internal build-context + phase-function contract live in
 * rocke/instance_conv_direct_grouped_internal.h (included only by the .c TUs).
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_GROUPED_H
#define ROCKE_INSTANCE_CONV_DIRECT_GROUPED_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "rocke/arch_target.h"
#include "rocke/helper_rocke.helpers.grid.h" /* ROCKE_NUM_XCDS_GFX950 */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

struct rocke_sig_entry; /* fwd (rocke/helper_rocke.helpers.spec.h) */
struct rocke_arena; /* fwd (rocke/arena.h)                      */

/* ===================================================================== *
 *  DirectConvProblem
 *
 *  @dataclass(frozen=True)
 *  class DirectConvProblem:
 *      N, H, W, groups, cpg, kpg          # required
 *      KH=3, KW=3, PAD=1, stride=1
 *      dtype="fp16"                        # "fp16" or "bf16"
 *      dil_h=1, dil_w=1
 *      pad_w=-1                            # column padding; -1: PAD
 *
 *  Layouts:
 *    A: NHWC, [N, H, W, groups*cpg]
 *    B: KRSC, [groups*kpg, KH, KW, cpg]
 *    D: NHWK, [N, H, W, groups*kpg]
 * ===================================================================== */
typedef struct rocke_direct_conv_problem
{
    int N;
    int H;
    int W;
    int groups;
    int cpg; /* channels per group */
    int kpg; /* filters per group  */
    int KH; /* default 3 */
    int KW; /* default 3 */
    int PAD; /* default 1 */
    int stride; /* default 1 */
    const char* dtype; /* "fp16" or "bf16" (the non-grouped family also takes
                        * "fp32" / "tf32"); NULL is treated as "fp16" by all
                        * build functions.  Always set this field explicitly or
                        * use rocke_direct_conv_problem_default() which sets it
                        * to "fp16".  Zero-initialising the struct leaves dtype
                        * NULL, which silently selects fp16 and will silently
                        * drop a bf16 request. */
    int dil_h; /* default 1; filter dilation: direct_nongrouped, the WMMA */
    int dil_w; /* forward / tap-outer / dgrad take it, the rest refuse it */
    int pad_w; /* default -1 (= PAD); column padding where it differs from
                * PAD. Only the variants of Python's PER_AXIS_PAD_VARIANTS
                * (library/kernels/conv/direct_variants.py) take such a
                * problem (direct_spec_for_problem refuses it for every other
                * variant). Values below -1 are no padding
                * (rocke_direct_conv_pad_w_reason). */
} rocke_direct_conv_problem_t;

/* DirectConvProblem with dataclass defaults (KH=KW=3, PAD=1, stride=1) and the
 * six required dims zeroed.  dtype is initialised to "fp16".
 * Caller fills N,H,W,groups,cpg,kpg; override dtype for bf16. */
rocke_direct_conv_problem_t rocke_direct_conv_problem_default(void);

/* @property PAD_W -> PAD if pad_w < 0 else pad_w. Every Wo below uses it. */
int rocke_direct_conv_problem_pad_w(const rocke_direct_conv_problem_t* p);

/* pad_w_reason(p): only -1 (PAD) or a value of at least 0 is a column
 * padding. Returns true (and writes `prefix` + the reason) when pad_w is
 * neither. */
bool rocke_direct_conv_pad_w_reason(const rocke_direct_conv_problem_t* p,
                                    const char* prefix,
                                    char* reason,
                                    size_t reason_cap);

/* one_padding_reason(p): the kernels that offset columns by PAD compute no
 * per-axis padding. Returns true (and writes `prefix` + the reason) when
 * pad_w is no column padding or PAD_W != PAD. */
bool rocke_direct_conv_one_padding_reason(const rocke_direct_conv_problem_t* p,
                                          const char* prefix,
                                          char* reason,
                                          size_t reason_cap);

/* dilation_reason(p): why a direct-conv kernel without dilation support
 * cannot compute p. Returns true (and writes the reason) when p is dilated --
 * any dilation other than 1, zero and negatives included, as in Python's
 * is_dilated. */
bool rocke_direct_dilation_reason(const rocke_direct_conv_problem_t* p, char* why, size_t why_cap);
/* channel_totals_reason(p): why p's channel totals (groups * cpg, groups *
 * kpg) do not fit the i32 the direct-conv builders keep them in. Returns true
 * (and writes the reason) when either exceeds INT32_MAX. */
bool rocke_direct_channel_totals_reason(const rocke_direct_conv_problem_t* p,
                                        char* why,
                                        size_t why_cap);
/* problem_dims_reason(p): why p is not a convolution the forward WMMA kernels
 * can launch. Returns true (and writes "<name> must be >= 1 (got <v>)" for the
 * first of N, H, W, groups, cpg, kpg, KH, KW below 1) when an extent is zero
 * or negative; the dw fwd validator and rocke_wmma_fwd_gate check it before
 * any divisibility, size or grid rule. */
bool rocke_direct_problem_dims_reason(const rocke_direct_conv_problem_t* p,
                                      char* why,
                                      size_t why_cap);

/* direct_lds_dma_mfma_caps_reason: the one capability gate of the LDS-DMA MFMA
 * direct kernels (fwd pp / flex, dgrad pp, tiled and gather wgrad); twin of Python's
 * direct_lds_dma_mfma_caps_reason. Returns true (and writes the reason) when
 * `target` is not wave64 or `wave_size` != 64 ("<family> is a wave64 MFMA
 * kernel"), lacks the transposing LDS read while `needs_ds_read_tr`, lacks the
 * 16-byte LDS DMA, or lacks mfma_f32_16x16x32 for the operand dtype (`bf16`
 * picks bf16, else f16), in that order. The caller has checked the dtype. */
bool rocke_direct_lds_dma_mfma_caps_reason(const rocke_arch_target_t* target,
                                           const char* arch,
                                           const char* family,
                                           int wave_size,
                                           bool needs_ds_read_tr,
                                           bool bf16,
                                           char* why,
                                           size_t why_cap);

/* The problem's dtype, NULL read as "fp16" (see the dtype field). */
const char* rocke_direct_conv_problem_dtype(const rocke_direct_conv_problem_t* p);
/* p.dtype == "bf16". */
bool rocke_direct_conv_problem_is_bf16(const rocke_direct_conv_problem_t* p);

/* @property total_c -> groups * cpg and @property total_k -> groups * kpg,
 * in 64 bits like Python's ints: the validators compare tensor sizes built
 * from them against the i32 limits, so the product must not wrap. The
 * validators of every builder that keeps a total in an int (the grouped
 * direct-conv families and the grouped wgrad MFMA) refuse totals past
 * INT32_MAX first (rocke_direct_channel_totals_reason), so those builders'
 * (int) casts are exact. */
long long rocke_direct_conv_problem_total_c(const rocke_direct_conv_problem_t* p);
long long rocke_direct_conv_problem_total_k(const rocke_direct_conv_problem_t* p);
/* @property Ho -> (H + 2*PAD - (KH-1)*dil_h - 1) // stride + 1 and
 * @property Wo -> (W + 2*PAD_W - (KW-1)*dil_w - 1) // stride + 1: the output
 * extents of a strided, dilated convolution, with Python's floor division
 * (rocke_floor_div), so a too-small input gives the same value as Python. */
long long rocke_direct_conv_problem_Ho(const rocke_direct_conv_problem_t* p);
long long rocke_direct_conv_problem_Wo(const rocke_direct_conv_problem_t* p);
/* @property flops -> 2*N*H*W*groups*kpg*KH*KW*cpg (returned as int64). */
long long rocke_direct_conv_problem_flops(const rocke_direct_conv_problem_t* p);

/* short(): f"N{N}H{H}W{W}_g{groups}_c{cpg}k{kpg}". Writes NUL-terminated into
 * out (capacity out_cap). Returns ROCKE_OK or ROCKE_ERR_VALUE (NULL / too small). */
rocke_status_t rocke_direct_conv_problem_short(const rocke_direct_conv_problem_t* p,
                                               char* out,
                                               size_t out_cap);

/* ===================================================================== *
 *  DirectConv16cSpec  (cpg = kpg = 16)
 *
 *  @dataclass(frozen=True)
 *  class DirectConv16cSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_16c"
 *      block_q: int = 16
 *      block_groups: int = 8
 *      wave_size: int = 64
 *      double_buffer: bool = True
 *      fold_k32: bool = True
 * ===================================================================== */
typedef struct rocke_direct_conv_16c_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_16c" */
    int block_q; /* default 16 */
    int block_groups; /* default 8  */
    int wave_size; /* default 64 */
    bool double_buffer; /* default true  */
    bool fold_k32; /* default true  */
} rocke_direct_conv_16c_spec_t;

/* Default 16c spec (name "direct_conv_16c", block_q 16, block_groups 8,
 * wave_size 64, double_buffer true, fold_k32 true, problem == default()). */
rocke_direct_conv_16c_spec_t rocke_direct_conv_16c_spec_default(void);

/* @property threads_per_block -> block_groups * wave_size. */
int rocke_direct_conv_16c_threads_per_block(const rocke_direct_conv_16c_spec_t* spec);
/* @property n_acc_slots -> problem.KH. */
int rocke_direct_conv_16c_n_acc_slots(const rocke_direct_conv_16c_spec_t* spec);

/* kernel_name():
 *   kernel_name_join(name, problem.short(), f"bq{block_q}", f"bg{block_groups}",
 *                    "db" if double_buffer else "sb",
 *                    flags={"k32": fold_k32, "bf16": problem.dtype=="bf16"})
 * Writes NUL-terminated into out (capacity out_cap). */
rocke_status_t rocke_direct_conv_16c_kernel_name(const rocke_direct_conv_16c_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap);

/* validate(): the hard assertions of DirectConv16cSpec.validate (cpg==kpg==16,
 * groups % block_groups == 0, dtype in {"fp16","bf16"}). On a violated invariant
 * returns ROCKE_ERR_VALUE and (if reason non-NULL, cap reason_cap) writes the
 * message; else ROCKE_OK. */
rocke_status_t rocke_direct_conv_16c_validate(const rocke_direct_conv_16c_spec_t* spec,
                                              char* reason,
                                              size_t reason_cap);

/* is_valid_spec_16c(spec, arch) -> (ok, reason). `arch` NULL => "gfx950".
 * Checks: ArchTarget.from_gfx(arch) resolves; dtype in {"fp16","bf16"};
 * cpg==kpg==16; groups % block_groups == 0; the 16x16x16 {f16,bf16} MFMA atom
 * present on arch; and when fold_k32 the 16x16x32 {f16,bf16} atom present on arch
 * (absent on gfx942 -> clean reject). On reject writes the reason (if non-NULL)
 * and returns false; on accept writes "ok", returns true. */
bool rocke_direct_conv_16c_is_valid_spec(const rocke_direct_conv_16c_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap);

/* ===================================================================== *
 *  DirectConv4cSpec  (cpg = kpg = 4)
 *
 *  @dataclass(frozen=True)
 *  class DirectConv4cSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_4c"
 *      block_q: int = 4
 *      block_groups: int = 16
 *      wave_size: int = 64
 *      dgrad_fused_weights: bool = False
 *      dgrad_weights_lds: bool = False
 *      stage_rows: bool = False
 *      waves_q: int = 1
 * ===================================================================== */
typedef struct rocke_direct_conv_4c_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_4c" */
    int block_q; /* default 4  */
    int block_groups; /* default 16 */
    int wave_size; /* default 64 */
    /* Dgrad only: B is the original weight W[groups*cpg, KH, KW, kpg] and the
     * prologue builds the flipped, k<->c transposed fragments itself. */
    bool dgrad_fused_weights; /* default false */
    /* With dgrad_fused_weights: stage W in LDS and use ds_read_b64_tr_b16
     * instead of per-element gathers (needs has_ds_read_tr). */
    bool dgrad_weights_lds; /* default false */
    /* Row-staged dgrad form (needs dgrad_fused_weights + dgrad_weights_lds and
     * a stride-1 'same'-padded filter): the workgroup's input row is copied
     * to a double-buffered padded LDS row with 16-byte loads, one row ahead,
     * and the waves read their B fragments with ds_read_b64. The rows stream
     * through a runtime loop bounded by p_Hi. */
    bool stage_rows; /* default false */
    /* stage_rows only: waves along q (4 columns each); block_q == 4*waves_q. */
    int waves_q; /* default 1 */
} rocke_direct_conv_4c_spec_t;

/* Default 4c spec (name "direct_conv_4c", block_q 4, block_groups 16,
 * wave_size 64, problem == default()). */
rocke_direct_conv_4c_spec_t rocke_direct_conv_4c_spec_default(void);

/* @property threads_per_block -> (block_groups // 16) * waves_q * wave_size. */
int rocke_direct_conv_4c_threads_per_block(const rocke_direct_conv_4c_spec_t* spec);

/* kernel_name():
 *   kernel_name_join(name, problem.short(), f"bq{block_q}", f"bg{block_groups}",
 *                    flags={"bf16": dtype == "bf16",
 *                           "fw": dgrad_fused_weights and not dgrad_weights_lds,
 *                           "fwl": dgrad_fused_weights and dgrad_weights_lds,
 *                           f"sr{waves_q}": stage_rows})
 * Writes NUL-terminated into out (capacity out_cap). */
rocke_status_t rocke_direct_conv_4c_kernel_name(const rocke_direct_conv_4c_spec_t* spec,
                                                char* out,
                                                size_t out_cap);

/* validate(): the hard assertions of DirectConv4cSpec.validate (dtype in
 * {fp16, bf16}, cpg==kpg==4, block_groups % 16 == 0, block_q % 4 == 0,
 * groups % block_groups == 0, dgrad_weights_lds implies dgrad_fused_weights,
 * and the stage_rows / waves_q rules of rocke_dconv4c_stage_rows_reject). On a
 * violated invariant returns ROCKE_ERR_VALUE + (reason if non-NULL); else ROCKE_OK. */
rocke_status_t rocke_direct_conv_4c_validate(const rocke_direct_conv_4c_spec_t* spec,
                                             char* reason,
                                             size_t reason_cap);

/* is_valid_spec_4c(spec, arch) -> (ok, reason). `arch` NULL => "gfx950".
 * Checks: ArchTarget.from_gfx(arch) resolves; dtype in {fp16, bf16}; "same"
 * padding; stride 1; cpg==kpg==4; block_groups % 16 == 0; block_q % 4 == 0;
 * groups % block_groups == 0; KH*KW <= ROCKE_DCONV4C_MAX_TAPS; the stage_rows
 * / waves_q rules; dgrad_weights_lds needs dgrad_fused_weights, a target with
 * ds_read_tr and at most ROCKE_DCONV4C_MAX_WL_PASSES staging passes;
 * stage_rows needs at most ROCKE_DCONV4C_MAX_ROW_PASSES row passes and fits
 * the target's LDS. The 4x4x4 f16 / bf16 (_1k) atom is NOT gated
 * through has_shape (catalog lists only warp tiles; comgr selects it on both
 * targets). On reject writes the reason and returns false; else "ok" + true. */
bool rocke_direct_conv_4c_is_valid_spec(const rocke_direct_conv_4c_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap);

/* ===================================================================== *
 *  DirectConv8cSpec  (cpg = kpg = 8)
 *
 *  @dataclass(frozen=True)
 *  class DirectConv8cSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_8c"
 *      block_q: int = 16
 *      block_groups: int = 8
 *      wave_size: int = 64
 *      double_buffer: bool = True
 * ===================================================================== */
typedef struct rocke_direct_conv_8c_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_8c" */
    int block_q; /* default 16 */
    int block_groups; /* default 8  */
    int wave_size; /* default 64 */
    bool double_buffer; /* default true */
} rocke_direct_conv_8c_spec_t;

rocke_direct_conv_8c_spec_t rocke_direct_conv_8c_spec_default(void);
int rocke_direct_conv_8c_threads_per_block(const rocke_direct_conv_8c_spec_t* spec);
rocke_status_t rocke_direct_conv_8c_kernel_name(const rocke_direct_conv_8c_spec_t* spec,
                                                char* out,
                                                size_t out_cap);
rocke_status_t rocke_direct_conv_8c_validate(const rocke_direct_conv_8c_spec_t* spec,
                                             char* reason,
                                             size_t reason_cap);
bool rocke_direct_conv_8c_is_valid_spec(const rocke_direct_conv_8c_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap);

/* ===================================================================== *
 *  DirectConv32cSpec  (cpg = kpg = 32)
 *
 *  @dataclass(frozen=True)
 *  class DirectConv32cSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_32c"
 *      block_q: int = 32
 *      block_groups: int = 4
 *      wave_size: int = 64
 *      double_buffer: bool = True
 * ===================================================================== */
typedef struct rocke_direct_conv_32c_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_32c" */
    int block_q; /* default 32 */
    int block_groups; /* default 4  */
    int wave_size; /* default 64 */
    bool double_buffer; /* default true */
} rocke_direct_conv_32c_spec_t;

rocke_direct_conv_32c_spec_t rocke_direct_conv_32c_spec_default(void);
int rocke_direct_conv_32c_threads_per_block(const rocke_direct_conv_32c_spec_t* spec);
rocke_status_t rocke_direct_conv_32c_kernel_name(const rocke_direct_conv_32c_spec_t* spec,
                                                 char* out,
                                                 size_t out_cap);
rocke_status_t rocke_direct_conv_32c_validate(const rocke_direct_conv_32c_spec_t* spec,
                                              char* reason,
                                              size_t reason_cap);
bool rocke_direct_conv_32c_is_valid_spec(const rocke_direct_conv_32c_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseSpec  (cpg = kpg = 1, scalar FMA, no MFMA)
 *
 *  @dataclass(frozen=True)
 *  class DirectDepthwiseSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise"
 *      block_w: int = 8
 *      block_waves: int = 1
 *      wave_size: int = 64
 *      cpl: int = 1          # channels per lane (1, 2 or 4)
 *      stride_skip: bool = False   # cpl > 1, stride > 1: output-row accs only
 *      block_h: int = 0            # cpl > 1: output rows per block (0 = whole image)
 *
 *  cpl > 1 packs `cpl` adjacent channels per lane: cpl-wide vector loads and
 *  stores, taps as packed <2 x f32> FMAs over channel pairs.
 *  stride_skip reduces the accumulator rows from KH to ceil(KH / stride),
 *  keeping only slots that will be output rows, so wider tiles fit in registers.
 *  block_h > 0 splits the image into row blocks (z = n * ceil(Ho / block_h) +
 *  row block) for launches where whole-image blocks leave most SIMDs idle.
 * ===================================================================== */
typedef struct rocke_direct_depthwise_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise" */
    int block_w; /* default 8  */
    int block_waves; /* default 1  */
    int wave_size; /* default 64 */
    int cpl; /* default 1  */
    bool stride_skip; /* default false; cpl > 1 and stride > 1 required when true */
    int block_h; /* default 0; cpl > 1 required when > 0 */
} rocke_direct_depthwise_spec_t;

rocke_direct_depthwise_spec_t rocke_direct_depthwise_spec_default(void);
/* @property threads_per_block -> block_waves * wave_size */
int rocke_direct_depthwise_threads_per_block(const rocke_direct_depthwise_spec_t* spec);
/* @property block_ch -> block_waves * wave_size * cpl */
int rocke_direct_depthwise_block_ch(const rocke_direct_depthwise_spec_t* spec);
/* @property acc_rows -> ceil(KH / stride) if stride_skip else KH */
int rocke_direct_depthwise_acc_rows(const rocke_direct_depthwise_spec_t* spec);
rocke_status_t rocke_direct_depthwise_kernel_name(const rocke_direct_depthwise_spec_t* spec,
                                                  char* out,
                                                  size_t out_cap);
rocke_status_t rocke_direct_depthwise_validate(const rocke_direct_depthwise_spec_t* spec,
                                               char* reason,
                                               size_t reason_cap);
bool rocke_direct_depthwise_is_valid_spec(const rocke_direct_depthwise_spec_t* spec,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseColSpec  (cpg = kpg = 1, column-streamed, no MFMA)
 *
 *  @dataclass(frozen=True)
 *  class DirectDepthwiseColSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise_col"
 *      block_w: int = 1
 *      block_waves: int = 1
 *      wave_size: int = 64
 *      dtype: str = "fp16"
 *      max_live_f32: Optional[int] = None
 *      block_h: int = 16
 *
 *  Loop order s (runtime scf.for over KW) -> y (unrolled input rows of one
 *  block_h-row output tile) -> r (unrolled over KH), so live f32 per lane is
 *  block_h*block_w + KH -- linear in KH and independent of KW, unlike the
 *  preload sibling's KH*KW + KH*block_w.  AOT: block_h is the build-time
 *  capability, the image extents are kernargs.
 *  Grid: (ceil(Wo / block_w), ceil(groups / block_ch), N * ceil(Ho / block_h)).
 * ===================================================================== */
typedef struct rocke_direct_depthwise_col_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_col" */
    int block_w; /* default 1  */
    int block_waves; /* default 1  */
    int wave_size; /* default 64 */
    const char* dtype; /* default "fp16"; one of fp16 / bf16 */
    /* Python's Optional[int] max_live_f32.
     * 0  = sentinel for Python None: use the arch VGPR budget as-is.
     * >0 = tighten via min(max_live_f32, arch_budget).
     * <0 = invalid; is_valid_spec() will reject it. */
    int max_live_f32;
    int block_h; /* default 16; output rows per block (the unrolled row tile) */
} rocke_direct_depthwise_col_spec_t;

rocke_direct_depthwise_col_spec_t rocke_direct_depthwise_col_spec_default(void);
/* @property threads_per_block / block_ch -> block_waves * wave_size */
int rocke_direct_depthwise_col_threads_per_block(const rocke_direct_depthwise_col_spec_t* spec);
int rocke_direct_depthwise_col_block_ch(const rocke_direct_depthwise_col_spec_t* spec);
/* @property n_iters -> (block_h - 1) * problem.stride + problem.KH */
int rocke_direct_depthwise_col_n_iters(const rocke_direct_depthwise_col_spec_t* spec);
/* @property live_f32 -> block_h * block_w + problem.KH */
int rocke_direct_depthwise_col_live_f32(const rocke_direct_depthwise_col_spec_t* spec);
/* resolve_max_live_f32(arch) -> min(spec.max_live_f32, vgprs * 3 // 8) when the
 * override is set, else the budget. Returns 0 on unknown arch. */
int rocke_direct_depthwise_col_resolve_max_live_f32(const rocke_direct_depthwise_col_spec_t* spec,
                                                    const char* arch);
/* dtype_tag() -> the IR scalar name ("f16"/"bf16") when the dtype string
 * resolves, else the string with non-alphanumerics replaced by '_'. */
rocke_status_t rocke_direct_depthwise_col_dtype_tag(const rocke_direct_depthwise_col_spec_t* spec,
                                                    char* out,
                                                    size_t out_cap);
rocke_status_t rocke_direct_depthwise_col_kernel_name(const rocke_direct_depthwise_col_spec_t* spec,
                                                      char* out,
                                                      size_t out_cap);
rocke_status_t rocke_direct_depthwise_col_validate(const rocke_direct_depthwise_col_spec_t* spec,
                                                   char* reason,
                                                   size_t reason_cap);
bool rocke_direct_depthwise_col_is_valid_spec(const rocke_direct_depthwise_col_spec_t* spec,
                                              const char* arch,
                                              char* reason,
                                              size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseSpatialSpec  (cpg = kpg = 1, groups <= wave_size)
 *
 *  Thread layout: ch = tid % groups, w_in_wave = tid // groups.
 *  Each wave covers n_w_per_wave = wave_size // groups output W positions.
 *  block_w = block_waves * n_w_per_wave.
 *  Grid: (ceil(Wo / block_w), 1, N) — no channel tile.
 * ===================================================================== */
typedef struct rocke_direct_depthwise_spatial_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_spatial" */
    int block_waves; /* default 1  */
    int wave_size; /* default 64 */
    int block_h; /* output rows per block; default 0 = the whole image */
    /* dot2: pack 16-bit weight & input tap pairs onto arith.fdot2 (gfx950).
     * Appended last so existing aggregate initialisers keep their layout. */
    bool dot2; /* default false */
    /* Stride-1 depthwise dgrad as a forward pass over the 180-degree rotated
     * filter, reading dY and writing dX through the dgrad kernarg block
     * (Python: DirectDepthwiseSpatialSpec.dgrad). Default 0. */
    int dgrad;
    /* Output rows per block on grid y, 0 = the whole image (Python:
     * DirectDepthwiseSpatialSpec.row_tile); exclusive with block_h. A block
     * streams (row_tile - 1) * stride + KH input rows. Default 0. */
    int row_tile;
} rocke_direct_depthwise_spatial_spec_t;

/* Refusal of a spec that sets both block_h and row_tile (Python:
 * _SPATIAL_BH_RT_REASON). */
#define ROCKE_DCONV_DW_SPATIAL_BH_RT_REASON \
    "block_h (grid z) and row_tile (grid y) are exclusive; set at most one"

rocke_direct_depthwise_spatial_spec_t rocke_direct_depthwise_spatial_spec_default(void);
int rocke_direct_depthwise_spatial_n_w_per_wave(const rocke_direct_depthwise_spatial_spec_t* spec);
int rocke_direct_depthwise_spatial_block_w(const rocke_direct_depthwise_spatial_spec_t* spec);
int rocke_direct_depthwise_spatial_threads_per_block(
    const rocke_direct_depthwise_spatial_spec_t* spec);
rocke_status_t rocke_direct_depthwise_spatial_kernel_name(
    const rocke_direct_depthwise_spatial_spec_t* spec, char* out, size_t out_cap);
bool rocke_direct_depthwise_spatial_is_valid_spec(const rocke_direct_depthwise_spatial_spec_t* spec,
                                                  const char* arch,
                                                  char* reason,
                                                  size_t reason_cap);
rocke_status_t rocke_direct_depthwise_spatial_validate(
    const rocke_direct_depthwise_spatial_spec_t* spec, char* reason, size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseTiledSpec  (cpg = kpg = 1, output-stationary)
 *
 *  @dataclass(frozen=True)
 *  class DirectDepthwiseTiledSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise_tiled"
 *      block_w: int = 8
 *      block_h: int = 4
 *      block_waves: int = 1
 *      unroll_rows: bool = False
 *      wave_size: int = 64
 *      dgrad: bool = False
 *      cpl: int = 1          # channels per lane (see DirectDepthwiseSpec)
 *
 *  A block owns a block_h x block_w output tile of block_ch channels; a
 *  runtime loop walks the filter rows with one weight row and a sliding
 *  window of input rows in registers.
 *  Grid: (ceil(Wo / block_w), ceil(C / block_ch), N * ceil(Ho / block_h)).
 *
 *  dgrad = true: a stride-1 depthwise dgrad as the forward correlation of dY
 *  with the filter rotated by 180 degrees at padding KH-1-PAD / KW-1-PAD_W.
 *  The kernel takes the dgrad kernarg block, reads dY (Ho x Wo) and writes dX
 *  (H x W); the grid tiles H x W instead. Filters up to
 *  ROCKE_DCONV_DW_TILED_DGRAD_MAX_K on a side and per-axis padding (pad_w)
 *  are accepted in this mode only.
 * ===================================================================== */
typedef struct rocke_direct_depthwise_tiled_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_tiled" */
    int block_w; /* default 8  */
    int block_h; /* default 4  */
    int block_waves; /* default 1  */
    bool unroll_rows; /* default false */
    int wave_size; /* default 64 */
    bool dgrad; /* default false */
    int cpl; /* default 1  */
} rocke_direct_depthwise_tiled_spec_t;

/* Register budget and unrolled-FMA cap (Python: _DW_TILED_REG_BUDGET /
 * _DW_TILED_UNROLL_MAX_FMAS). */
#define ROCKE_DCONV_DW_TILED_REG_BUDGET 256
#define ROCKE_DCONV_DW_TILED_UNROLL_MAX_FMAS 6144

/* Blocks a persistent direct-conv kernel is launched with: one XCD count of
 * the platform grid helper (ROCKE_NUM_XCDS_GFX950) x 32 workgroups, the
 * constants the generic kernel decodes its cells against. Twins of Python's
 * DIRECT_PERSISTENT_{NUM_XCD,BLOCKS_PER_XCD,BLOCKS}. */
#define ROCKE_DIRECT_PERSISTENT_NUM_XCD ROCKE_NUM_XCDS_GFX950
#define ROCKE_DIRECT_PERSISTENT_BLOCKS_PER_XCD 32
#define ROCKE_DIRECT_PERSISTENT_BLOCKS \
    (ROCKE_DIRECT_PERSISTENT_NUM_XCD * ROCKE_DIRECT_PERSISTENT_BLOCKS_PER_XCD)
/* The XCD count the xcd_tiles remap is built for (Python: _XCD_TILES_ARCHES);
 * 0 when the target has none. */
static inline int rocke_direct_conv_xcd_tiles_count(const char* arch)
{
    return (arch != NULL && strcmp(arch, "gfx950") == 0) ? ROCKE_NUM_XCDS_GFX950 : 0;
}
/* Largest filter extent the dgrad mode takes (Python: _DW_TILED_DGRAD_MAX_K). */
#define ROCKE_DCONV_DW_TILED_DGRAD_MAX_K 64

rocke_direct_depthwise_tiled_spec_t rocke_direct_depthwise_tiled_spec_default(void);
int rocke_direct_depthwise_tiled_threads_per_block(const rocke_direct_depthwise_tiled_spec_t* spec);
int rocke_direct_depthwise_tiled_block_ch(const rocke_direct_depthwise_tiled_spec_t* spec);
/* @property n_cols -> (block_w - 1) * stride + KW */
int rocke_direct_depthwise_tiled_n_cols(const rocke_direct_depthwise_tiled_spec_t* spec);
/* @property live_regs -> cpl * (block_h * block_w + block_h * n_cols + 2 * KW) */
int rocke_direct_depthwise_tiled_live_regs(const rocke_direct_depthwise_tiled_spec_t* spec);
/* @property unrolled_fmas -> KH * block_h * block_w * KW */
int rocke_direct_depthwise_tiled_unrolled_fmas(const rocke_direct_depthwise_tiled_spec_t* spec);
/* @property out_hw -> (H, W) if dgrad else (Ho, Wo): the written tensor. */
void rocke_direct_depthwise_tiled_out_hw(const rocke_direct_depthwise_tiled_spec_t* spec,
                                         int* out_h,
                                         int* out_w);
/* kernel_name_join(name, p.short(), f"f{KH}x{KW}",
 *                  f"p{PAD}x{PAD_W}" if PAD_W != PAD else "", f"bw{block_w}",
 *                  f"bh{block_h}", f"bw{block_waves}wv",
 *                  flags={"ur", "dg", "bf16"}) */
rocke_status_t rocke_direct_depthwise_tiled_kernel_name(
    const rocke_direct_depthwise_tiled_spec_t* spec, char* out, size_t out_cap);
rocke_status_t rocke_direct_depthwise_tiled_validate(
    const rocke_direct_depthwise_tiled_spec_t* spec, char* reason, size_t reason_cap);
bool rocke_direct_depthwise_tiled_is_valid_spec(const rocke_direct_depthwise_tiled_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap);

/* ===================================================================== *
 *  DirectConvDgradSpec  (grouped dgrad: scalar FMA, any cpg/kpg, stride>=1)
 *
 *  @dataclass(frozen=True)
 *  class DirectConvDgradSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_dgrad"
 *      block_q: int = 16       # input W positions per block
 *      block_groups: int = 8   # waves per workgroup (one group per wave)
 *      wave_size: int = 64
 *
 *  Grid: (ceil(Wi / block_q), ceil(total_c / (block_groups * wave_size)), N)
 *  Block: (block_groups * wave_size, 1, 1)
 * ===================================================================== */
typedef struct rocke_direct_conv_dgrad_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_dgrad" */
    int block_q; /* default 16 */
    int block_groups; /* default 8  */
    int wave_size; /* default 64 */
} rocke_direct_conv_dgrad_spec_t;

rocke_direct_conv_dgrad_spec_t rocke_direct_conv_dgrad_spec_default(void);
int rocke_direct_conv_dgrad_threads_per_block(const rocke_direct_conv_dgrad_spec_t* spec);
rocke_status_t rocke_direct_conv_dgrad_kernel_name(const rocke_direct_conv_dgrad_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);
rocke_status_t rocke_direct_conv_dgrad_validate(const rocke_direct_conv_dgrad_spec_t* spec,
                                                char* reason,
                                                size_t reason_cap);
bool rocke_direct_conv_dgrad_is_valid_spec(const rocke_direct_conv_dgrad_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseDgradSpec  (cpg=kpg=1 dgrad, scalar FMA, any stride)
 *
 *  @dataclass(frozen=True)
 *  class DirectDepthwiseDgradSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise_dgrad"
 *      block_w: int = 8
 *      block_waves: int = 1
 *      wave_size: int = 64
 *
 *  Grid: (ceil(Wi / block_w), ceil(groups / block_ch), N)
 *  Block: (block_waves * wave_size, 1, 1)
 * ===================================================================== */
typedef struct rocke_direct_depthwise_dgrad_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_dgrad" */
    int block_w; /* default 8  */
    int block_waves; /* default 1  */
    int wave_size; /* default 64 */
} rocke_direct_depthwise_dgrad_spec_t;

rocke_direct_depthwise_dgrad_spec_t rocke_direct_depthwise_dgrad_spec_default(void);
int rocke_direct_depthwise_dgrad_threads_per_block(const rocke_direct_depthwise_dgrad_spec_t* spec);
int rocke_direct_depthwise_dgrad_block_ch(const rocke_direct_depthwise_dgrad_spec_t* spec);
rocke_status_t rocke_direct_depthwise_dgrad_kernel_name(
    const rocke_direct_depthwise_dgrad_spec_t* spec, char* out, size_t out_cap);
rocke_status_t rocke_direct_depthwise_dgrad_validate(
    const rocke_direct_depthwise_dgrad_spec_t* spec, char* reason, size_t reason_cap);
bool rocke_direct_depthwise_dgrad_is_valid_spec(const rocke_direct_depthwise_dgrad_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap);

/* ===================================================================== *
 *  DirectDepthwiseDgradWindowedSpec  (cpg=kpg=1 dgrad, stride 1, windowed)
 *
 *  @dataclass(frozen=True)
 *  class DirectDepthwiseDgradWindowedSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise_dgrad_win"
 *      block_w: int = 8
 *      block_waves: int = 1
 *      ch_per_lane: int = 1
 *      block_h: int = 8          # dX rows per block (a tile; must be > 0)
 *      dot2: bool = False        # fdot2 tap pairs (gfx950)
 *      mfma: bool = False        # Toeplitz form: MFMA at wave64 (gfx950),
 *                                # WMMA 16x16x32 at wave_size 32 (gfx1250)
 *      w_fold: int = 1           # images per MFMA tile (mfma only)
 *      prefetch_rows: int = 1    # dY rows in flight (mfma only)
 *      wave_size: int = 64
 *      fwd: bool = False         # rotated filter: the forward pass (mfma only);
 *                                # a forward problem may be grouped, cpg = kpg
 *                                # a multiple of 8 up to ROCKE_DW_WIN_MAX_GROUP_CH,
 *                                # or 2 / 4 (block-diagonal 8-channel chunks)
 *      out_stride: int = 1       # fwd: 2 keeps every 2nd row/col of the grid
 *      dense: bool = False       # dense channel form (grouped, cpg % 32 == 0)
 *      lds_swz: bool = False     # swizzled LDS staging (wave64 MFMA)
 *      xcd_tiles: bool = False   # XCD-contiguous tile order (gfx950)
 *      dma: bool = False         # dense lds_swz: dY rows by 16-byte LDS DMA
 *      wdma: bool = False        # dma: the dense weights by LDS DMA too
 *
 *  The dgrad form (not fwd) is grouped too on the wave64 MFMA (cpg = kpg
 *  a multiple of 8), and runs stride 2 over the zero-upsampled dY (wave64
 *  MFMA, an even block_h). library/tests/test_conv_dgrad_depthwise_windowed.py
 *  checks the depthwise stride-1 dgrad and the forward forms against an fp32
 *  reference on gfx950; the grouped and stride-2 dgrad forms have no numeric
 *  test there yet.
 *
 *  AOT: with fwd=False, takes the direct dgrad kernarg block (N, H, W, Ho, Wo,
 *  groups and the dY/dX strides are runtime); with fwd=True, the rotated
 *  filter runs the forward pass and the kernel takes the forward kernarg
 *  block instead (A = input, D = output). KH, KW and PAD are baked either way.
 *  Grid (VALU):  (ceil(W / block_w), ceil(groups / block_ch), N * ceil(H / block_h))
 *  Grid (mfma):  (ceil(W / tile_w), ceil(groups / block_ch),
 *                 ceil(N / w_fold) * ceil(H / block_h))
 * ===================================================================== */
#define ROCKE_DW_DGRAD_WIN_MAX_UNROLL (1 << 15)
#define ROCKE_DW_DGRAD_WIN_OOB_LANE (1 << 30)
#define ROCKE_DW_DGRAD_WIN_OOB_UNIFORM ((1 << 30) - 1)
#define ROCKE_DW_DGRAD_WIN_MAX_TENSOR_BYTES ((1 << 30) - 1)
#define ROCKE_DW_DGRAD_MFMA_CH 8
#define ROCKE_DW_DGRAD_MFMA_MAX_UNROLL 512
#define ROCKE_DW_DGRAD_MFMA_MAX_WAVES 16
#define ROCKE_DW_DGRAD_MFMA_MAX_FRAG_VGPRS 224
#define ROCKE_DW_DGRAD_MFMA_MAX_PREFETCH_ROWS 4
#define ROCKE_DW_DGRAD_MFMA_LDS_BUDGET (64 * 1024)
/* Widest group (cpg = kpg) the grouped forward form contracts per wave. */
#define ROCKE_DW_WIN_MAX_GROUP_CH 64
/* The dense channel form (dense): 16 channels per wave, 32-channel K. */
#define ROCKE_DW_WIN_DENSE_CH 16
#define ROCKE_DW_WIN_DENSE_K 32

typedef struct rocke_direct_depthwise_dgrad_win_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_dgrad_win" */
    int block_w; /* default 8 */
    int block_waves; /* default 1 */
    int ch_per_lane; /* default 1 */
    int block_h; /* default 8 */
    bool dot2; /* default false */
    bool mfma; /* default false */
    int w_fold; /* default 1 */
    int prefetch_rows; /* default 1 */
    int wave_size; /* default 64 */
    bool fwd; /* default false */
    int out_stride; /* default 1; 2 with fwd */
    bool dense; /* default false; wave64 grouped form, cpg % 32 == 0 */
    bool lds_swz; /* default false; swizzled LDS staging (wave64 MFMA) */
    bool xcd_tiles; /* default false; XCD-contiguous tile order (gfx950) */
    /* default false; dense lds_swz form (wave64, stride-1 window): the dY
     * window rows reach LDS by 16-byte LDS-DMA copies into prefetch_rows + 1
     * ring buffers. Name flag dma. */
    bool dma;
    /* default false; dma form: the dense weights reach LDS by the same
     * copies, one filter row per window row. Name flag wd. */
    bool wdma;
} rocke_direct_depthwise_dgrad_win_spec_t;

rocke_direct_depthwise_dgrad_win_spec_t rocke_direct_depthwise_dgrad_win_spec_default(void);
int rocke_direct_depthwise_dgrad_win_threads_per_block(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec);
int rocke_direct_depthwise_dgrad_win_block_ch(const rocke_direct_depthwise_dgrad_win_spec_t* spec);
int rocke_direct_depthwise_dgrad_win_tile_w(const rocke_direct_depthwise_dgrad_win_spec_t* spec);
long long rocke_direct_depthwise_dgrad_win_unrolled_fmas(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec);
long long rocke_direct_depthwise_dgrad_win_unrolled_mfmas(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec);
int rocke_direct_depthwise_dgrad_win_mfma_frag_vgprs(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec);
int rocke_direct_depthwise_dgrad_win_mfma_lds_bytes(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec);
rocke_status_t rocke_direct_depthwise_dgrad_win_kernel_name(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec, char* out, size_t out_cap);
bool rocke_direct_depthwise_dgrad_win_is_valid_spec(
    const rocke_direct_depthwise_dgrad_win_spec_t* spec,
    const char* arch,
    char* reason,
    size_t reason_cap);

/* ===================================================================== *
 *  DirectConvWgradSpec  (backward-weights, dW = dY^T * X)
 *
 *  @dataclass(frozen=True)
 *  class DirectConvWgradSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv_wgrad"
 *      wave_tile_k: int = 16
 *      wave_tile_c: int = 16
 *      waves_k: int = 1
 *      waves_c: int = 1
 *      waves_q: int = 1
 *      wave_size: int = 64
 *      ho_per_block: int = 4
 *      mfma_k: int = 32
 *      runtime_channels: bool = False
 *      image_per_block: bool = False
 *      wave_tiles_k: int = 1
 *      wave_tiles_c: int = 1
 *      rows_per_sync: int = 1
 *      row_blocks: int = 1
 *      tdm_stages: int = 0
 *      ws_replicas: int = 1
 *      lds_epilogue: bool = False
 *
 *  Computes dW[k, r, s, c] = sum_{n,ho,wo} dY[n,ho,wo,k] * X[n,hi,wi,c] with
 *  one block owning every (r, s) filter tap: the dY row ring is reused KH times
 *  and one LDS S-row strip serves all KW s-taps. dW is fp32 and reached by
 *  global_atomic_add, so the caller must zero it before launch.
 *
 *  ABI note: D is a `ptr<f32, global>` here (the other five variants take
 *  `ptr<f16, global>`); the argument names and order are still those of
 *  rocke_conv_direct_arg_names().
 * ===================================================================== */
typedef struct rocke_direct_conv_wgrad_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv_wgrad" */
    int wave_tile_k; /* default 16 -- K output channels per wave (MFMA M) */
    int wave_tile_c; /* default 16 -- C input channels per wave (MFMA N)  */
    int waves_k; /* default 1  -- waves along K                       */
    int waves_c; /* default 1  -- waves along C                       */
    int waves_q; /* default 1  -- waves along Q (one wo_tile each)    */
    int wave_size; /* default 64 */
    int ho_per_block; /* default 4  -- output rows per block               */
    int mfma_k; /* default 32 -- MFMA K-inner: 16 or 32             */
    /* default 0 -- nonzero: cpg/kpg come from p_total_c/p_groups and
     * p_total_k/p_groups at run time instead of being baked; the kernel name
     * gains the "rtc" flag. Mirrors DirectConvWgradSpec.runtime_channels. */
    int runtime_channels;
    /* Appended (aggregate initialisers keep their layout). Mirror
     * DirectConvWgradSpec.image_per_block / wave_tiles_k / wave_tiles_c /
     * rows_per_sync. */
    /* default 0 -- nonzero: one workgroup per image and k x c tile walks every
     * wo tile and input row itself (wave32 only); kernel name gains "img". */
    int image_per_block;
    /* default 1 -- 16x16 tiles per wave along K / C (register blocking; needs
     * image_per_block). block_k / block_c include them. Name flags tk<n>/tc<n>. */
    int wave_tiles_k;
    int wave_tiles_c;
    /* default 1 -- image-per-block input rows per LDS synchronisation: 1 or KH.
     * Name flag rps<n> when > 1. */
    int rows_per_sync;
    /* Appended after rows_per_sync. Mirror DirectConvWgradSpec.row_blocks /
     * tdm_stages. */
    /* default 1 -- image-per-block row split: grid y is this many blocks of
     * whole KH-row steps. Name flag rb<n> when > 1. */
    int row_blocks;
    /* default 0 -- image-per-block staging: 0 stages rows through registers;
     * n in 2..4 has gfx1250 TDM fill an n-deep LDS ring n - 1 steps ahead.
     * Name flag tdm<n> when nonzero. */
    int tdm_stages;
    /* Appended after tdm_stages. Mirrors DirectConvWgradSpec.ws_replicas.
     * default 1 -- R > 1: D is an fp32 scratch of R replica slabs per group
     * that conv_wgrad_workspace_reduce folds into dW; block (n, row block) adds
     * into replica (n * row_blocks + row_block) % R. Name flag wsr<n> when > 1. */
    int ws_replicas;
    /* Appended after ws_replicas. Mirrors DirectConvWgradSpec.lds_epilogue.
     * default 0 -- nonzero (needs image_per_block): stage the block's
     * [block_k][KH*KW][block_c] fp32 dW tile in LDS, then walk it
     * channel-fastest so one atomic covers a contiguous run of dW channels.
     * Name flag ldsepi when set. */
    int lds_epilogue;
    /* Appended after lds_epilogue. Mirror DirectConvWgradSpec.small_c /
     * sub_steps / vec_x / uniform_wave. */
    /* default 0 -- nonzero (wave32): the small-channel variant. dW is a GEMM
     * M = kpg, N = KH*KW*cpg (the flattened KRSC row) reduced over every output
     * pixel; the c tile spans that row and row_blocks splits the pixels along
     * grid y. Name flag sc. */
    int small_c;
    /* default 1 -- small_c: 32-pixel WMMA K-chunks staged per LDS
     * synchronisation. Name flag ss<n> when > 1. */
    int sub_steps;
    /* default 0 -- small_c X loads: 0 gathers 16-bit elements; 4 or 8 pads
     * each filter row's KW*cpg run to that unit and loads groups of it as one
     * vector. Name flag vx<n> when nonzero. */
    int vec_x;
    /* default 0 -- small_c: readfirstlane the wave index. Name flag uw. */
    int uniform_wave;
    /* Appended after uniform_wave. Mirrors DirectConvWgradSpec.small_k.
     * default 0 -- nonzero (needs small_c, stride 1, a square filter): the
     * small_c GEMM on the swapped problem for layers whose kpg is the small
     * side. X (cpg channels) is the 8-channel vector operand, dY (kpg
     * channels) the im2col operand at padding KH - 1 - PAD, and the epilogue
     * writes GEMM element [c][(r', s', k)] to dW[k][KH-1-r'][KW-1-s'][c]. The
     * kernargs, the scratch and its fold stay those of the real problem.
     * Name flag sk. */
    int small_k;
} rocke_direct_conv_wgrad_spec_t;

/* ===================================================================== *
 *  DirectDepthwiseWgradSpec (backward weights, cpg = kpg = 1)
 *  Mirrors library/kernels/common/conv_direct_grouped.py:
 *      problem: DirectConvProblem
 *      name: str = "direct_depthwise_wgrad"
 *      wave_size: int = 64
 *      chan_per_lane: int = 2
 *      waves: int = 8
 *      rows_per_wave: int = 4
 *      wo_chunk: int = 8
 *      r_split: int = 1
 *      ws_replicas: int = 16
 *      prefetch: bool = True
 *      carry: bool = True
 * ===================================================================== */
typedef struct rocke_direct_depthwise_wgrad_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_depthwise_wgrad" */
    int wave_size; /* default 64 */
    int chan_per_lane; /* default 2 -- contiguous channels per lane: 2, 4 or 8 */
    int waves; /* default 8 -- waves per block */
    int rows_per_wave; /* default 4 -- flattened output rows per wave */
    int wo_chunk; /* default 8 -- output columns per chunk */
    int r_split; /* default 1 -- wave groups over the filter rows */
    int ws_replicas; /* default 16 -- fp32 scratch replica slabs */
    int prefetch; /* default 1 -- issue the next chunk before this one's FMAs */
    int carry; /* default 1 -- keep the KW - stride shared X columns */
} rocke_direct_depthwise_wgrad_spec_t;

rocke_direct_depthwise_wgrad_spec_t rocke_direct_depthwise_wgrad_spec_default(void);
int rocke_direct_depthwise_wgrad_threads_per_block(const rocke_direct_depthwise_wgrad_spec_t* spec);
/* block_ch: wave_size * chan_per_lane; row_waves: waves / r_split;
 * rows_per_group: ceil(KH / r_split); lds_bytes: the epilogue's tiles. */
int rocke_direct_depthwise_wgrad_block_ch(const rocke_direct_depthwise_wgrad_spec_t* spec);
int rocke_direct_depthwise_wgrad_row_waves(const rocke_direct_depthwise_wgrad_spec_t* spec);
int rocke_direct_depthwise_wgrad_rows_per_group(const rocke_direct_depthwise_wgrad_spec_t* spec);
long rocke_direct_depthwise_wgrad_lds_bytes(const rocke_direct_depthwise_wgrad_spec_t* spec);
rocke_status_t rocke_direct_depthwise_wgrad_kernel_name(
    const rocke_direct_depthwise_wgrad_spec_t* spec, char* out, size_t out_cap);
rocke_status_t rocke_direct_depthwise_wgrad_validate(
    const rocke_direct_depthwise_wgrad_spec_t* spec, char* reason, size_t reason_cap);
bool rocke_direct_depthwise_wgrad_is_valid_spec(const rocke_direct_depthwise_wgrad_spec_t* spec,
                                                const char* arch,
                                                char* reason,
                                                size_t reason_cap);
/* build_direct_depthwise_wgrad(spec, arch): _new initialises the builder with
 * the kernel name; the plain entry expects an initialised builder. */
rocke_kernel_def_t* rocke_build_direct_depthwise_wgrad(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_wgrad_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_wgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_wgrad_spec_t* spec, const char* arch);

/* Largest filter this variant accepts. The C++ engine holds the per-tap
 * accumulators and the delta ring in fixed-size arrays sized by these, so the
 * cap is part of the SPEC contract and is enforced by both validators (Python:
 * _WGRAD_MAX_KH / _WGRAD_MAX_KW) -- otherwise a KH=9 spec would build under
 * Python and fail to build here. */
#define ROCKE_DCONV_WGRAD_MAX_KH 8
#define ROCKE_DCONV_WGRAD_MAX_KW 8
/* Image-per-block LDS epilogue (lds_epilogue): fp32 channel padding per
 * staged dW row and the most LDS the staged tile may take; the validator and
 * the builder share them. Python: _WGRAD_LDS_EPI_PAD / _WGRAD_LDS_EPI_MAX_BYTES. */
#define ROCKE_WGRAD_LDS_EPI_PAD 4
#define ROCKE_WGRAD_LDS_EPI_MAX_BYTES (192 * 1024)

/* Largest filter the depthwise forward variants (regular and spatial) accept.
 * Their builders hold the KH x KW weights in fixed-size register tables sized
 * by these, so both validators enforce the cap (Python: _DW_MAX_KH /
 * _DW_MAX_KW) and a validated spec always builds. */
#define ROCKE_DCONV_DW_MAX_KH 32
#define ROCKE_DCONV_DW_MAX_KW 32

/* Hardware cap on gridDim.y and gridDim.z (Python: DIRECT_MAX_GRID_DIM). The
 * scalar depthwise forward and the depthwise dgrad validators (scalar,
 * streaming, windowed) refuse a problem whose grid Z exceeds it. */
#define ROCKE_DCONV_MAX_GRID_DIM 65535

rocke_direct_conv_wgrad_spec_t rocke_direct_conv_wgrad_spec_default(void);

/* DirectConvWgradSpec.small_c_run / small_c_n: one filter row's (s, c) run
 * padded to the vec_x unit, and KH of them (the small_c GEMM N). */
int rocke_direct_conv_wgrad_small_c_run(const rocke_direct_conv_wgrad_spec_t* spec);
int rocke_direct_conv_wgrad_small_c_n(const rocke_direct_conv_wgrad_spec_t* spec);
/* DirectConvWgradSpec.sc_cpg / sc_kpg / sc_pad: the small_c GEMM's im2col
 * channels, vector channels and im2col padding (kpg, cpg and KH - 1 - PAD
 * with small_k; cpg, kpg and PAD without). */
int rocke_direct_conv_wgrad_sc_cpg(const rocke_direct_conv_wgrad_spec_t* spec);
int rocke_direct_conv_wgrad_sc_kpg(const rocke_direct_conv_wgrad_spec_t* spec);
int rocke_direct_conv_wgrad_sc_pad(const rocke_direct_conv_wgrad_spec_t* spec);

/* @property block_k -> waves_k * wave_tile_k * wave_tiles_k. */
int rocke_direct_conv_wgrad_block_k(const rocke_direct_conv_wgrad_spec_t* spec);
/* @property block_c -> waves_c * wave_tile_c * wave_tiles_c. */
int rocke_direct_conv_wgrad_block_c(const rocke_direct_conv_wgrad_spec_t* spec);
/* @property threads_per_block -> waves_k * waves_c * waves_q * wave_size. */
int rocke_direct_conv_wgrad_threads_per_block(const rocke_direct_conv_wgrad_spec_t* spec);
/* @property wo_block -> mfma_k (output columns per MFMA chunk). */
int rocke_direct_conv_wgrad_wo_block(const rocke_direct_conv_wgrad_spec_t* spec);
/* n_ho_blocks() -> ceil(problem.H / ho_per_block); row_blocks under
 * image_per_block.
 * Sized on the INPUT height: the builder decodes `by` as an input-row block
 * (hi_block_start = by * ho_per_block) and the row loop walks hi. H and Ho
 * coincide only when 2*PAD == KH-1, so sizing on Ho would leave the last input
 * rows unvisited. */
int rocke_direct_conv_wgrad_n_ho_blocks(const rocke_direct_conv_wgrad_spec_t* spec);
/* n_wo_tiles() -> ceil(Wo / wo_block). */
int rocke_direct_conv_wgrad_n_wo_tiles(const rocke_direct_conv_wgrad_spec_t* spec);
/* n_q_blocks() -> ceil(n_wo_tiles / waves_q). */
int rocke_direct_conv_wgrad_n_q_blocks(const rocke_direct_conv_wgrad_spec_t* spec);

/* kernel_name():
 *   kernel_name_join(name, problem.short(), f"bk{block_k}", f"bc{block_c}",
 *                    f"hpb{ho_per_block}", f"mk{mfma_k}",
 *                    flags={"wq": waves_q} if waves_q > 1 else {},
 *                    + "bf16" for a bf16 problem, + "rtc" for runtime_channels) */
rocke_status_t rocke_direct_conv_wgrad_kernel_name(const rocke_direct_conv_wgrad_spec_t* spec,
                                                   char* out,
                                                   size_t out_cap);

/* validate(): the hard assertions of DirectConvWgradSpec.validate. */
rocke_status_t rocke_direct_conv_wgrad_validate(const rocke_direct_conv_wgrad_spec_t* spec,
                                                char* reason,
                                                size_t reason_cap);

/* is_valid_wgrad_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950".
 * Adds to validate()'s checks: the arch resolves, the 16x16x16 f16 MFMA atom is
 * present, the 16x16x32 f16 atom is present when mfma_k == 32, and the target
 * has ds_read_tr16_b64 (gfx950+) for the LDS transpose staging. */
bool rocke_direct_conv_wgrad_is_valid_spec(const rocke_direct_conv_wgrad_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap);

/* ===================================================================== *
 *  BUILD ENTRIES
 * ===================================================================== */

/* build_direct_conv_16c(spec, arch). Builds the IR into the supplied (already
 * rocke_ir_builder_init'd with spec.kernel_name()) builder `b`, exactly as the
 * Python build does (validate() then is_valid_spec_16c gate then the streaming
 * pipeline), and returns the kernel (b->kernel) on success or NULL with b's
 * sticky error set. `arch` NULL => "gfx950". Does NOT re-init the builder. */
rocke_kernel_def_t* rocke_build_direct_conv_16c(rocke_ir_builder_t* b,
                                                const rocke_direct_conv_16c_spec_t* spec,
                                                const char* arch);

/* Convenience: init `b` with spec.kernel_name(), then build_direct_conv_16c.
 * Caller owns `b` and frees it with rocke_ir_builder_free(). Returns kernel/NULL. */
rocke_kernel_def_t* rocke_build_direct_conv_16c_new(rocke_ir_builder_t* b,
                                                    const rocke_direct_conv_16c_spec_t* spec,
                                                    const char* arch);

/* build_direct_conv_4c(spec, arch). Same contract as the 16c entry for the 4c
 * (mfma_f32_4x4x4_f16) kernel. */
rocke_kernel_def_t* rocke_build_direct_conv_4c(rocke_ir_builder_t* b,
                                               const rocke_direct_conv_4c_spec_t* spec,
                                               const char* arch);

/* Convenience: init `b` with spec.kernel_name(), then build_direct_conv_4c. */
rocke_kernel_def_t* rocke_build_direct_conv_4c_new(rocke_ir_builder_t* b,
                                                   const rocke_direct_conv_4c_spec_t* spec,
                                                   const char* arch);

/* build_direct_conv_8c(spec, arch). Same contract as 16c, for the 8c variant
 * (mfma_f32_16x16x16_f16 with s-fold into K=16). */
rocke_kernel_def_t* rocke_build_direct_conv_8c(rocke_ir_builder_t* b,
                                               const rocke_direct_conv_8c_spec_t* spec,
                                               const char* arch);
rocke_kernel_def_t* rocke_build_direct_conv_8c_new(rocke_ir_builder_t* b,
                                                   const rocke_direct_conv_8c_spec_t* spec,
                                                   const char* arch);

/* build_direct_conv_32c(spec, arch). Same contract for the 32c variant
 * (mfma_f32_32x32x8_f16, 4 atoms per (r,s), 16 acc slots per lane). */
rocke_kernel_def_t* rocke_build_direct_conv_32c(rocke_ir_builder_t* b,
                                                const rocke_direct_conv_32c_spec_t* spec,
                                                const char* arch);
rocke_kernel_def_t* rocke_build_direct_conv_32c_new(rocke_ir_builder_t* b,
                                                    const rocke_direct_conv_32c_spec_t* spec,
                                                    const char* arch);

/* build_direct_depthwise(spec, arch). Scalar FMA depthwise kernel (cpg=kpg=1).
 * No MFMA; each lane owns one channel. */
rocke_kernel_def_t* rocke_build_direct_depthwise(rocke_ir_builder_t* b,
                                                 const rocke_direct_depthwise_spec_t* spec,
                                                 const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_new(rocke_ir_builder_t* b,
                                                     const rocke_direct_depthwise_spec_t* spec,
                                                     const char* arch);

/* build_direct_depthwise_col(spec, arch). Column-streamed depthwise kernel
 * (cpg=kpg=1). The KW axis is a runtime scf.for whose iter_args carry the
 * block_h x block_w accumulator band, so register pressure is independent of
 * KW. AOT: takes the direct-conv kernarg block of rocke_conv_direct_arg_names. */
rocke_kernel_def_t* rocke_build_direct_depthwise_col(rocke_ir_builder_t* b,
                                                     const rocke_direct_depthwise_col_spec_t* spec,
                                                     const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_col_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_col_spec_t* spec, const char* arch);

/* build_direct_depthwise_spatial(spec, arch). Small-group spatial depthwise kernel
 * (cpg=kpg=1, groups <= wave_size). Thread layout: ch=tid%groups, w=tid//groups. */
rocke_kernel_def_t* rocke_build_direct_depthwise_spatial(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_spatial_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_spatial_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_spatial_spec_t* spec, const char* arch);

/* build_direct_depthwise_tiled(spec, arch). Output-stationary depthwise kernel
 * (cpg=kpg=1): runtime filter-row loop, one weight row in registers. */
rocke_kernel_def_t* rocke_build_direct_depthwise_tiled(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_tiled_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_tiled_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_tiled_spec_t* spec, const char* arch);

/* build_direct_conv_dgrad(spec, arch). Grouped dgrad scalar FMA kernel.
 * Computes dX[n,hi,wi,c] = sum_{r,s,k} dY[n,ho,wo,k] * W[k,r,s,c].
 * No MFMA; each thread owns one (c_in, wi) and loops over k_out. */
rocke_kernel_def_t* rocke_build_direct_conv_dgrad(rocke_ir_builder_t* b,
                                                  const rocke_direct_conv_dgrad_spec_t* spec,
                                                  const char* arch);
rocke_kernel_def_t* rocke_build_direct_conv_dgrad_new(rocke_ir_builder_t* b,
                                                      const rocke_direct_conv_dgrad_spec_t* spec,
                                                      const char* arch);

/* build_direct_depthwise_dgrad(spec, arch). Scalar FMA depthwise dgrad kernel
 * (cpg=kpg=1). Each lane owns one channel and loops over (r,s) taps. */
rocke_kernel_def_t* rocke_build_direct_depthwise_dgrad(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_dgrad_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_dgrad_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_dgrad_spec_t* spec, const char* arch);

/* build_direct_depthwise_dgrad_windowed(spec, arch). Windowed depthwise dgrad
 * (stride 1, cpg=kpg=1): a block streams the dY rows of a tile of block_h dX
 * rows once each; VALU, fdot2 or Toeplitz form (MFMA at wave64, wave32 WMMA
 * at wave_size 32). _new validates the spec
 * (as the Python builder does) and names the kernel. */
rocke_kernel_def_t* rocke_build_direct_depthwise_dgrad_win(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_dgrad_win_spec_t* spec, const char* arch);
rocke_kernel_def_t* rocke_build_direct_depthwise_dgrad_win_new(
    rocke_ir_builder_t* b, const rocke_direct_depthwise_dgrad_win_spec_t* spec, const char* arch);

/* build_direct_conv_wgrad(spec, arch). Same contract as the 16c entry for the
 * backward-weights kernel (delta register ring + S-row strip, fp32 atomic dW). */
rocke_kernel_def_t* rocke_build_direct_conv_wgrad(rocke_ir_builder_t* b,
                                                  const rocke_direct_conv_wgrad_spec_t* spec,
                                                  const char* arch);
rocke_kernel_def_t* rocke_build_direct_conv_wgrad_new(rocke_ir_builder_t* b,
                                                      const rocke_direct_conv_wgrad_spec_t* spec,
                                                      const char* arch);

/* ===================================================================== *
 *  DirectConvSpec  (parametric: any cpg that is a multiple of 4)
 *
 *  @dataclass(frozen=True)
 *  class DirectConvSpec:
 *      problem: DirectConvProblem
 *      name: str = "direct_conv"
 *      block_q: int = 16
 *      block_groups: int = 8
 *      wave_size: int = 64
 *      double_buffer: bool = True
 *      block_h: int = 16
 *      waves_q: int = 1
 *      waves_k: int = 1
 *      runtime_k_loop: bool = False
 *      persistent_grid: bool = False
 *      persistent_rounds: int = 64
 *      fold_k32: bool = False
 *      runtime_channels: bool = False
 *      k_atoms: int = 0
 *      m_tiles: int = 0
 *      preload_weights: bool = False
 *      dgrad_fused_weights: bool = False
 *      dgrad_weights_lds: bool = False
 *      waves_per_eu: int = 0
 *      row_guard: bool = False
 *      prefetch_rows: int = 0
 *      lds_only_sync: bool = False
 *      waves_m: int = 1
 *      xcd_tiles: bool = False
 *      lds_pad: int = 0
 *      stage_out: bool = False
 *      row_exit: bool = False
 *
 *  The forward kernel the MFMA dgrad pipeline runs on the transposed problem.
 *  With runtime_channels the per-group channel counts come from
 *  p_total_c / p_groups and p_total_k / p_groups; the binary bakes only the
 *  K-atom and M-tile counts (k_atoms / m_tiles) they round up to.
 *
 *  The fused-weight dgrad knobs (preload_weights, dgrad_fused_weights,
 *  dgrad_weights_lds, waves_per_eu, row_guard) and the row-stream knobs
 *  (prefetch_rows, lds_only_sync, waves_m, xcd_tiles, lds_pad, stage_out,
 *  row_exit) are mirrored field for field; every knob defaults off, so a spec
 *  that leaves them emits the kernel it emitted before they existed.
 * ===================================================================== */
typedef struct rocke_direct_conv_spec
{
    rocke_direct_conv_problem_t problem;
    const char* name; /* default "direct_conv" */
    int block_q; /* default 16 */
    int block_groups; /* default 8  */
    int wave_size; /* default 64 */
    bool double_buffer; /* default true */
    int block_h; /* default 16 -- output rows per block */
    int waves_q; /* default 1 */
    int waves_k; /* default 1 */
    bool runtime_k_loop; /* default false */
    bool persistent_grid; /* default false */
    int persistent_rounds; /* default 64 */
    bool fold_k32; /* default false */
    bool runtime_channels; /* default false */
    int k_atoms; /* default 0 -- runtime_channels only */
    int m_tiles; /* default 0 -- runtime_channels only */
    bool preload_weights; /* default false -- waves_k == 1 prologue weight preload */
    bool dgrad_fused_weights; /* default false -- gather the original dgrad W */
    bool dgrad_weights_lds; /* default false -- stage W in LDS, transpose reads */
    int waves_per_eu; /* default 0 -- > 0: amdgpu-waves-per-eu hint */
    bool row_guard; /* default false -- skip the MFMAs of rows past p_Hi */
    int prefetch_rows; /* default 0 -- input-row prefetch distance (0..3) */
    bool lds_only_sync; /* default false -- LDS-only row barrier */
    int waves_m; /* default 1 -- waves per group along the M-tiles */
    bool xcd_tiles; /* default false -- XCD row-band workgroup remap */
    int lds_pad; /* default 0 -- extra elements per staged input column */
    bool stage_out; /* default false -- 8-element stores via an LDS output tile */
    bool row_exit; /* default false -- leave once the next flush is past p_Hi */
} rocke_direct_conv_spec_t;

/* DirectConvSpec with the dataclass defaults (problem == problem_default()). */
rocke_direct_conv_spec_t rocke_direct_conv_spec_default(void);

/* @property threads_per_block
 *   -> block_groups * waves_q * waves_k * waves_m * wave_size. */
int rocke_direct_conv_threads_per_block(const rocke_direct_conv_spec_t* spec);

/* preload_weight_vgprs(spec): VGPRs per lane the waves_k == 1 preloaded /
 * fused weight fragments keep live, counted at storage width (waves_m must be
 * >= 1). */
int rocke_direct_conv_preload_weight_vgprs(const rocke_direct_conv_spec_t* spec);

/* direct_conv_lds_bytes(spec): LDS bytes build_direct_conv allocates (row
 * buffers, pads and output tiles at storage width). */
long rocke_direct_conv_lds_bytes(const rocke_direct_conv_spec_t* spec);

/* kernel_name():
 *   kernel_name_join(name, problem.short(), f"bq{block_q}", f"bg{block_groups}",
 *                    "db"|"sb", f"bh{block_h}", ["wq{waves_q}"], ["wk{waves_k}"],
 *                    ["rk"], ["k32"], ["bf16"],
 *                    [f"rtc_ka{k_atoms}_mt{m_tiles}"], ["pw"], ["fw"|"fwl"],
 *                    ["we{n}"], ["pf{n}"], ["lso"], ["wm{n}"], ["xc"],
 *                    ["lp{n}"], ["so"], ["rg"], ["rx"]) -- bracketed parts
 *   only when set. */
rocke_status_t
    rocke_direct_conv_kernel_name(const rocke_direct_conv_spec_t* spec, char* out, size_t out_cap);

/* validate(): the ValueErrors of DirectConvSpec.validate. */
rocke_status_t rocke_direct_conv_validate(const rocke_direct_conv_spec_t* spec,
                                          char* reason,
                                          size_t reason_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". */
bool rocke_direct_conv_is_valid_spec(const rocke_direct_conv_spec_t* spec,
                                     const char* arch,
                                     char* reason,
                                     size_t reason_cap);

/* build_direct_conv(spec, arch). Same contract as the 16c entry. */
rocke_kernel_def_t* rocke_build_direct_conv(rocke_ir_builder_t* b,
                                            const rocke_direct_conv_spec_t* spec,
                                            const char* arch);
rocke_kernel_def_t* rocke_build_direct_conv_new(rocke_ir_builder_t* b,
                                                const rocke_direct_conv_spec_t* spec,
                                                const char* arch);

/* ===================================================================== *
 *  MFMA dgrad weight transforms
 *
 *  DirectTransposeWeightsDgradSpec(problem, runtime_channels=False)
 *      W[total_K, KH, KW, cpg] -> W_T[total_C, KH, KW, kpg], spatially flipped.
 *  DirectReorganizeWeightsSpec(problem, fold_k32=False, runtime_channels=False)
 *      W_T -> W_coa, the coalesced per-(r, s, atom, m) preload layout.
 *
 *  Both take A, D, A_bytes, D_bytes; with runtime_channels two more i32
 *  kernargs follow, p_cpg and p_kpg (the original problem's per-group channel
 *  counts), and the kernel names gain "_rtc".
 *
 *  WIP: DirectTransposeWeightsDgradSpec(tiled=True) moves 64 x 64 (k, c)
 *  tiles through LDS with 16-byte loads and stores (runtime channels, cpg and
 *  kpg multiples of 8; fp16 / bf16): kernel name ..._rtc_t64, block 256.
 * ===================================================================== */
typedef struct rocke_direct_transpose_weights_dgrad_spec
{
    rocke_direct_conv_problem_t problem;
    bool runtime_channels; /* default false */
    bool tiled; /* default false (WIP) */
} rocke_direct_transpose_weights_dgrad_spec_t;

typedef struct rocke_direct_reorganize_weights_spec
{
    rocke_direct_conv_problem_t problem;
    bool fold_k32; /* default false */
    bool runtime_channels; /* default false */
} rocke_direct_reorganize_weights_spec_t;

/* build_direct_transpose_weights_dgrad(spec, arch): initialises `b` with the
 * Python kernel name and builds the kernel. */
rocke_kernel_def_t* rocke_build_direct_transpose_weights_dgrad_new(
    rocke_ir_builder_t* b,
    const rocke_direct_transpose_weights_dgrad_spec_t* spec,
    const char* arch);
/* build_direct_reorganize_weights(spec, arch): same contract. */
rocke_kernel_def_t* rocke_build_direct_reorganize_weights_new(
    rocke_ir_builder_t* b, const rocke_direct_reorganize_weights_spec_t* spec, const char* arch);

/* Launch signature: every direct kernel takes the AOT argument list of
 * rocke_conv_direct_arg_names() (instance_conv_abi.h); there is no
 * per-family signature builder. */

/* ===================================================================== *
 *  CONVENIENCE: build -> lower to LLVM .ll text.
 *  `arch` NULL => "gfx950". On ROCKE_OK *out_ll receives a malloc'd
 *  NUL-terminated string the caller frees with free(); on failure it is left
 *  NULL and (if err!=NULL, cap err_cap) a diagnostic is written. Each owns and
 *  frees its IRBuilder.
 * ===================================================================== */
rocke_status_t rocke_direct_conv_16c_lower_to_llvm(const rocke_direct_conv_16c_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap);

rocke_status_t rocke_direct_conv_lower_to_llvm(const rocke_direct_conv_spec_t* spec,
                                               const char* arch,
                                               rocke_llvm_flavor_t flavor,
                                               char** out_ll,
                                               char* err,
                                               size_t err_cap);
rocke_status_t rocke_direct_conv_4c_lower_to_llvm(const rocke_direct_conv_4c_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap);

rocke_status_t rocke_direct_conv_8c_lower_to_llvm(const rocke_direct_conv_8c_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap);

rocke_status_t rocke_direct_conv_32c_lower_to_llvm(const rocke_direct_conv_32c_spec_t* spec,
                                                   const char* arch,
                                                   rocke_llvm_flavor_t flavor,
                                                   char** out_ll,
                                                   char* err,
                                                   size_t err_cap);

rocke_status_t rocke_direct_depthwise_lower_to_llvm(const rocke_direct_depthwise_spec_t* spec,
                                                    const char* arch,
                                                    rocke_llvm_flavor_t flavor,
                                                    char** out_ll,
                                                    char* err,
                                                    size_t err_cap);

rocke_status_t
    rocke_direct_depthwise_col_lower_to_llvm(const rocke_direct_depthwise_col_spec_t* spec,
                                             const char* arch,
                                             rocke_llvm_flavor_t flavor,
                                             char** out_ll,
                                             char* err,
                                             size_t err_cap);

rocke_status_t rocke_direct_conv_dgrad_lower_to_llvm(const rocke_direct_conv_dgrad_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

rocke_status_t
    rocke_direct_depthwise_dgrad_lower_to_llvm(const rocke_direct_depthwise_dgrad_spec_t* spec,
                                               const char* arch,
                                               rocke_llvm_flavor_t flavor,
                                               char** out_ll,
                                               char* err,
                                               size_t err_cap);

rocke_status_t rocke_direct_conv_wgrad_lower_to_llvm(const rocke_direct_conv_wgrad_spec_t* spec,
                                                     const char* arch,
                                                     rocke_llvm_flavor_t flavor,
                                                     char** out_ll,
                                                     char* err,
                                                     size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_DIRECT_GROUPED_H */
