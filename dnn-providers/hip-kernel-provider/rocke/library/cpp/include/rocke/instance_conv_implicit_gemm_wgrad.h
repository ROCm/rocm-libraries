/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_implicit_gemm_wgrad.h -- C99 port of the implicit-GEMM
 * backward-weight (wgrad) convolution kernel instance builder
 * rocke/instances/common/conv_implicit_gemm_wgrad.py (NHWK x NHWC -> KYXC).
 *
 * GEMM orientation (wgrad vs forward):
 *
 *   Forward (conv_implicit_gemm.py):
 *     M     = N*Ho*Wo    (output spatial positions)
 *     N_fwd = K          (output channels)
 *     K_fwd = Y*X*C      (filter x input channel)
 *     A: NHWC, B: KYXC, D: NHWK
 *
 *   Wgrad (this file):
 *     M     = K          (output channels -- weight rows)
 *     N_wg  = Y*X*C      (filter spatial x input channel -- weight cols)
 *     K_wg  = N*Ho*Wo    (output spatial positions -- reduction)
 *     A: dY (NHWK), B: X (NHWC), D: dW (KYXC)
 *
 * The C99 port mirrors the Python WgradConvSpec dataclass and the
 * build_implicit_gemm_conv_wgrad() builder.
 *
 *   Python (conv_implicit_gemm_wgrad.py)   C99 (this header)
 *   -----------------------------------    -----------------------------------------
 *   @dataclass WgradConvSpec               rocke_implicit_gemm_conv_wgrad_spec_t
 *   spec.* @property / methods             rocke_wgrad_conv_spec_*(...)
 *   is_valid_wgrad_spec(spec, arch)        rocke_implicit_gemm_conv_wgrad_is_valid_spec
 *   make_dy_descriptor(p)                  rocke_wgrad_make_dy_descriptor
 *   make_dw_descriptor(p)                  rocke_wgrad_make_dw_descriptor
 *   make_x_wgrad_descriptor(p)             rocke_wgrad_make_x_descriptor
 *   build_implicit_gemm_conv_wgrad(spec)   rocke_build_implicit_gemm_conv_wgrad
 *   (+ convenience: build -> lower .ll)    rocke_conv_implicit_gemm_wgrad_lower_to_llvm
 *
 * Split-K: when split_k > 1 the kernel partitions K_wg into slices along the
 * Z grid axis and atomic-adds each CTA's partial f32
 * accumulator directly into dW.  Supported output dtypes: fp32 (scalar atomic),
 * bf16/fp16 (packed <2 x dtype> atomic, gfx940+).  split_k == -1 triggers
 * automatic selection via the CK formula.  split_k == 1 disables split-K (the
 * default: normal store).  The degree is never compiled in: the slice count
 * and width are the `ks_count` / `ks` kernargs, so every split_k > 1 builds
 * the same kernel and the degree is chosen at launch.
 *
 * ConvProblem is reused verbatim from the already-ported value-type helper
 * (helper_rocke.instances.common.conv_implicit_gemm.h); this header includes it.
 */
#ifndef ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_WGRAD_H
#define ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_WGRAD_H

#include <stdbool.h>

/* Column pad (in elements) for the K-outer wgrad LDS tile. Keeps the row stride
 * off a multiple of the LDS bank period while staying 16-byte aligned for the
 * wide store. Mirrors _KOUTER_PAD in conv_implicit_gemm_wgrad.py. */
#define ROCKE_WGRAD_KOUTER_PAD 8

/* The wave64 regime's arch. The K-outer tile is fed by an LDS transpose read
 * that exists in two regimes: ds_read_tr16_b64 on gfx950 (wave64) and
 * ds_load_tr16_b128 on gfx1250 (wave32); the validator accepts both and pins
 * each arch to its wave size. Retained for the wave64 half.
 * Mirrors _LDS_K_OUTER_ARCH in conv_implicit_gemm_wgrad.py. */
#define ROCKE_WGRAD_LDS_K_OUTER_ARCH "gfx950"
#include <stddef.h>

#include "rocke/helper_rocke.helpers.streamk.h" /* rocke_streamk_iter_partition_t */
#include "rocke/helper_rocke.instances.common.conv_implicit_gemm.h" /* rocke_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================ *
 * WgradConvSpec   (Python lines 256-451)
 * ============================================================ *
 *
 * One concrete implicit-GEMM backward-weight convolution configuration.
 * Field order follows the Python dataclass declaration order.
 *
 * pipeline / epilogue are compared by strcmp:
 *   pipeline : "mem" | "compv3" | "compv4"
 *   epilogue : "default" | "cshuffle"
 *
 * split_k:
 *   -1 = auto (resolved at build time via CK formula)
 *    1 = disabled (default, normal store)
 *   >1 = split-K (atomic epilogue); the degree is a launch parameter
 *
 * Caller contract when split_k > 1:
 *   1. Zero-initialise the dW buffer before EVERY launch:
 *        hipMemset(dW_ptr, 0, dW_bytes)
 *      The kernel only issues atomic-adds, never a direct store, so any
 *      non-zero initial content accumulates into the result, producing
 *      silently wrong gradients with no runtime error.
 *   2. Launch with grid (ceil(wg_N/tile_n), ceil(wg_M/tile_m),
 *      groups * ks_count), passing the degree ks_count (> 1) and the slice
 *      width ks as kernargs.
 *
 * When split_k == 1 the kernel writes dW normally (no atomics, no pre-zeroing
 * required).
 *
 * dtype_a / dtype_b / dtype_d: "fp16" | "bf16" | "fp32" (default all "fp16").
 */
typedef struct rocke_implicit_gemm_conv_wgrad_spec
{
    rocke_conv_problem_t problem;
    const char* name; /* default "conv_igemm_wgrad" */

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
    /* Store the A/B tiles K-outer (LDS[k][m] / LDS[k][n]) and feed the MFMA with
     * gfx950 ds_read_b64_tr_b16 transpose reads instead of transposing on store.
     * Mirrors WgradConvSpec.lds_k_outer. Default false: strictly additive, so
     * every existing config emits byte-identical IR. */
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

    /* ConvAccumulatorEpilogue (bias/scale/relu/clamp) is omitted in the
     * initial port; the default identity epilogue is always used.  Add when
     * needed. */

    /* split_k: -1 = auto, 1 = off, >1 = split-K (degree chosen at launch). */
    int split_k; /* default 1 */

    /* two_stage: when true and split_k > 1, Stage 1 f32-atomic-adds its
     * partial sums into a scratch buffer (ws_ptr / ws_bytes kernel params)
     * instead of 16-bit-atomic-adding into dW.  Stage 2
     * (conv_wgrad_workspace_reduce) folds the replica slabs and casts to
     * dtype_d.  This is how split-K reaches a 16-bit dW whose row length
     * wg_N is odd, which the packed <2 x dtype> atomic cannot address. */
    bool two_stage; /* default false */

    /* ws_replicas: number of scratch slabs a group's K-slices spread their
     * atomics over.  A dW-sized scratch is a few dozen cache lines, so
     * pointing every CTA at one slab serialises the atomics in L2; R slabs
     * cut that R-fold and Stage 2 folds them back with a fixed unrolled add.
     * Scratch size is groups * R * wg_M * wg_N * 4 bytes. */
    int ws_replicas; /* default 8 */

    /* Stream-K execution (CK Tile StreamKTilePartitioner). Mirrors
     * WgradConvSpec.streamk / streamk_reduction / streamk_ctas:
     *   streamk           "off" | "dp_sk" | "persistent"
     *   streamk_reduction "linear" | "tree" | "atomic" | "workspace"
     *   streamk_ctas      CTA pool the stream-K remainder is spread over;
     *                     a launch parameter, not part of the kernel, so the
     *                     builder accepts -1 (auto) (unlike split_k=-1); the
     *                     rocke_wgrad_conv_streamk_* host helpers resolve -1
     *                     to the per-arch default pool of the arch they are
     *                     given (rocke_wgrad_conv_streamk_default_pool).
     * "off" keeps every existing config byte-identical.  Stream-K folds the
     * conv groups into GEMM-M, so it is the one path on which this port
     * accepts groups > 1. */
    const char* streamk; /* default "off" */
    const char* streamk_reduction; /* default "linear" */
    int streamk_ctas; /* default -1 */

    /* WgradConvSpec.group_merge.  Only 1 is ported: stream-K folds the
     * groups into GEMM-M itself, and the grid-per-group path is Python-only. */
    int group_merge; /* default 1 */
    /* prefetch_addr: carry each A/B chunk's global byte offset across K
     * iterations, so every iteration issues its buffer loads first and derives
     * the next tile's offsets while they are in flight. Applies to the
     * single-buffer synchronous K loop (mem/compv3/compv4/basic); rejected with
     * async_dma, unroll_k and on WMMA. Mirrors WgradConvSpec.prefetch_addr.
     * Appended last so existing aggregate initialisers keep their layout.
     * Default false: every existing config emits byte-identical IR. */
    bool prefetch_addr; /* default false */
    /* register_prefetch: under pipeline="compv3" with prefetch_addr, go one
     * step further (CK's compv3: one LDS buffer, the next tile prefetched
     * into registers) instead of the plain prefetch_addr loop every other
     * pipeline here uses. Changes the data dependency (LDS publishes a full
     * iteration later), so it is its own flag rather than reusing the
     * pipeline="compv3" + prefetch_addr identity. Ignored off pipeline ==
     * "compv3". Mirrors WgradConvSpec.register_prefetch. Appended last so
     * existing aggregate initialisers keep their layout.
     * Default false: every existing config, including pipeline="compv3" +
     * prefetch_addr=true, emits byte-identical IR. */
    bool register_prefetch; /* default false */
    /* prefetch_global_regs: the register-prefetch form of the plain single-buffer
     * synchronous K loop (no carried offsets): tile k+1's global reads are
     * issued right after the LDS-only barrier that publishes tile k, stay in
     * VGPRs under tile k's MFMAs, and are written to LDS at the top of the next
     * iteration. Rejected with async_dma, unroll_k, prefetch_addr, stream-K
     * and on WMMA. Mirrors WgradConvSpec.prefetch_global_regs. Appended last so
     * existing aggregate initialisers keep their layout.
     * Default false: every existing config emits byte-identical IR. */
    bool prefetch_global_regs; /* default false */
    /* ws_store: two-stage per-split plain stores. K-slice s of the launch
     * writes its f32 tile with plain stores into slab s % ws_replicas
     * (replica_sel = the slice) instead of atomic-adding into slab
     * block_id_z % ws_replicas: no atomics and no scratch zero fill, bitwise
     * deterministic. The host launches at a degree ks_count <= ws_replicas and
     * folds exactly ks_count slabs. Needs two_stage, split_k != 1,
     * ws_replicas > 1 and streamk "off". Mirrors WgradConvSpec.ws_store.
     * Appended last so existing aggregate initialisers keep their layout.
     * Default false: every existing config emits byte-identical IR. */
    bool ws_store; /* default false */
    /* reg_transpose: fill the M-outer A (dY) and B (X) LDS tiles with the
     * register-transpose loader (rocke_reg_transpose_tile_loader_t): micro-tiles
     * of 8 K positions x v free-axis elements read with v-wide global loads and
     * written with one 16-byte LDS store per free-axis row. WMMA (wave32)
     * targets only; rejected with lds_k_outer, async_dma, prefetch_addr,
     * prefetch_global_regs and non-16-bit A/B. vector_size_a / vector_size_b
     * set v exactly when given. Mirrors WgradConvSpec.reg_transpose.
     * Default false: every existing config emits byte-identical IR. */
    bool reg_transpose; /* default false */
    /* regt_prefetch: the register-prefetch K loop of the reg_transpose loaders
     * (kernel-name flag rtp<N>). Each K step issues the next tile's global
     * loads into registers, runs the current tile's MMAs out of LDS, then
     * transposes and stores the prefetched tile. 0 off; 3 LDS-only barriers,
     * the prefetch pinned ahead of the MMAs with sched_barrier and guarded
     * reads of a partially loading tile (the only mode built). Needs
     * reg_transpose; rejected with unroll_k and stream-K, and off gfx12 RDNA.
     * Mirrors WgradConvSpec.regt_prefetch. Default 0: byte-identical IR. */
    int regt_prefetch; /* default 0 */
    /* regt_addr_step: reg_transpose only. Decode each micro-tile's first K
     * position (n, ho, wo) once and step the other 7 (one embed and a bounds
     * check per column) instead of a magic-number decode per column, behind a
     * wave-uniform branch on Wo % 8 == 0 and an 8-aligned slice start that
     * falls back to the per-column decode. 2-D, the plain regt loop and
     * regt_prefetch mode 3 only. Mirrors WgradConvSpec.regt_addr_step.
     * Default false: byte-identical IR. */
    bool regt_addr_step; /* default false */
    /* wmma_atomic_pair: the 16-bit WMMA split-K atomic epilogue pairs the two
     * lanes holding adjacent dW columns (lane l and l ^ 1) with one DPP swap,
     * so each lane issues one full packed atomic per two accumulator rows
     * instead of one zero-partner packed atomic per element. Needs split_k > 1
     * (not two-stage, not stream-K), wave32, the default epilogue and an fp16 /
     * bf16 dW. Mirrors WgradConvSpec.wmma_atomic_pair. Default false:
     * byte-identical IR. */
    bool wmma_atomic_pair; /* default false */
    /* x_run: the X (operand B) free-axis vector spans the (x, c) run of one
     * filter row (X * cpg elements, contiguous in NHWC for an ungrouped 2-D
     * problem without W padding or W dilation) instead of one channel run.
     * Refused with async_dma, lds_k_outer, group_merge, stream-K and 3-D, and
     * on problems that do not meet those conditions. Mirrors
     * WgradConvSpec.x_run. Default false: byte-identical IR. */
    bool x_run; /* default false */
} rocke_implicit_gemm_conv_wgrad_spec_t;

/* Default-constructed spec (every field == Python dataclass default). */
rocke_implicit_gemm_conv_wgrad_spec_t rocke_implicit_gemm_conv_wgrad_spec_default(void);

/* ---- WgradConvSpec @property analogues (pure int arithmetic) ---- */

/* spec.block_size: warp_m * warp_n * wave_size. */
int rocke_wgrad_conv_spec_block_size(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.k_atoms_per_tile_k: tile_k / warp_tile_k. */
int rocke_wgrad_conv_spec_k_atoms_per_tile_k(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.mfmas_per_warp_m: tile_m / (warp_m * warp_tile_m). */
int rocke_wgrad_conv_spec_mfmas_per_warp_m(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.mfmas_per_warp_n: tile_n / (warp_n * warp_tile_n). */
int rocke_wgrad_conv_spec_mfmas_per_warp_n(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.wg_M: output channels per group (p.K / p.groups). */
int rocke_wgrad_conv_spec_wg_M(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.wg_N: filter spatial x input channels per group (Z * Y * X * C/groups). */
int rocke_wgrad_conv_spec_wg_N(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* Is THIS spec's output guaranteed bit-exact across runs?  This is a per-spec
 * predicate, not a property of the kernel family:
 *
 *   split_k <= 1  -> true.  Plain store, no atomics, one CTA per output tile.
 *   split_k >  1  -> false.  The epilogue adds atomically, so the summation
 *                    order is scheduler-dependent and f32/f16 addition is not
 *                    associative.  two_stage=true is NOT an exception: its
 *                    Stage 1 f32-atomic-adds into shared replica slabs, and
 *                    Stage 2's ordered fold over those slabs cannot un-reorder
 *                    sums that were already reordered inside one.
 *
 *   streamk "linear"/"tree" -> true.  The owner of each tile folds the other
 *                    contributors' partials in a fixed order and stores once.
 *   streamk "atomic"/"workspace" -> false, for the split-K reasons above.
 *
 * So a deterministic wgrad is still available -- ask for split_k <= 1 -- but a
 * split-K wgrad, two-stage or not, is not one.  Hosts that need bit-exactness
 * should gate on this predicate rather than on two_stage. */
bool rocke_wgrad_conv_spec_is_deterministic(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* Returns the workspace buffer size in bytes required for the two-stage
 * wgrad path.  Formula: groups * ws_replicas * wg_M * wg_N * 4 (always f32).
 * Returns 0 when two_stage=false or there is no split (split_k == 1, or the
 * unresolved auto sentinel -1); the size does not depend on the degree.
 * Analogous to rocke_streamk_gemm_workspace_bytes / rocke_moe_fused_workspace_bytes. */
size_t rocke_wgrad_conv_workspace_bytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* ---- stream-K host-side helpers (Python wgrad_streamk_*) ---- */

/* Python wgrad_streamk_default_pool(reduction, arch): the CTA pool an auto
 * (streamk_ctas == -1) launch uses -- one CTA per CU for linear/tree, four per
 * CU for atomic/workspace. CU counts come from a static per-arch table that
 * mirrors rocke.helpers.split_k.ARCH_NUM_CUS (DEFAULT_NUM_CUS, 256, for an
 * unknown arch).
 * A NULL arch is gfx950, Python's default. */
int rocke_wgrad_conv_streamk_default_pool(const char* reduction, const char* arch);

/* Python wgrad_streamk_launch(spec, arch=arch).pool: streamk_ctas when > 0,
 * the arch default pool when -1, and 0 for streamk == "off" or an invalid
 * count. A NULL arch is gfx950. */
int rocke_wgrad_conv_streamk_ctas(const rocke_implicit_gemm_conv_wgrad_spec_t* s, const char* arch);

/* The helpers below take the target arch because an auto pool
 * (streamk_ctas == -1) resolves to a per-arch CU count; every one of them
 * resolves it the same way, so the grid, the workspace and the kernarg
 * partition block of one launch always agree. A NULL arch is gfx950, the
 * default of the Python twins (wgrad_streamk_*(spec, arch="gfx950")). */

/* Python wgrad_streamk_partition(spec, arch=arch): the iteration partition the
 * kernel and its launch grid share.  Requires a non-NULL spec with
 * streamk != "off" and streamk_ctas == -1 (auto) or > 0; otherwise
 * *out_status (if non-NULL) is ROCKE_ERR_VALUE and the result is zeroed. */
rocke_streamk_iter_partition_t rocke_wgrad_conv_streamk_partition(
    const rocke_implicit_gemm_conv_wgrad_spec_t* s, const char* arch, rocke_status_t* out_status);

/* Python wgrad_streamk_grid(spec, arch=arch): one-dimensional launch grid.
 * ROCKE_ERR_VALUE when the partition is invalid or out is NULL. */
rocke_status_t rocke_wgrad_conv_streamk_grid(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                             const char* arch,
                                             int out[3]);

/* Python wgrad_streamk_workspace_layout(spec, arch=arch): (flags_bytes,
 * partials_bytes) of a linear/tree kernel; both 0 for the atomic and workspace
 * reductions. ROCKE_ERR_VALUE for a NULL argument or an invalid partition. */
rocke_status_t
    rocke_wgrad_conv_streamk_workspace_layout(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                              const char* arch,
                                              size_t* flags_bytes,
                                              size_t* partials_bytes);

/* Python wgrad_streamk_workspace_nbytes(spec, arch=arch); 0 for a NULL spec,
 * streamk == "off", or an invalid partition. */
size_t rocke_wgrad_conv_streamk_workspace_bytes(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                const char* arch);

/* spec.wg_K: output spatial positions (N * Ho * Wo [* Do]). */
int rocke_wgrad_conv_spec_wg_K(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.wg_K_padded(): wg_K rounded up to tile_k * split_k. */
int rocke_wgrad_conv_spec_wg_K_padded(const rocke_implicit_gemm_conv_wgrad_spec_t* s);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap). */
rocke_status_t rocke_wgrad_conv_spec_kernel_name(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                 char* out,
                                                 size_t out_cap);

/* is_valid_wgrad_spec(spec, arch) -> (ok, reason).
 * arch NULL => "gfx950".  Returns false + reason string on reject. */
bool rocke_implicit_gemm_conv_wgrad_is_valid_spec(const rocke_implicit_gemm_conv_wgrad_spec_t* s,
                                                  const char* arch,
                                                  char* reason,
                                                  size_t reason_cap);

/* ============================================================ *
 * Descriptor builders   (Python lines 147-248)
 * ============================================================ *
 *
 *   make_dy_descriptor(p):       (k_wg, k_out=m_wg) -> NHWK offset.
 *   make_x_wgrad_descriptor(p):  (k_wg, n_wg) -> NHWC offset (== make_a_descriptor).
 *   make_dw_descriptor(p):       (m_wg, n_wg) -> KYXC offset.
 */
struct rocke_tensor_descriptor; /* fwd (full decl in helper transforms header) */

struct rocke_tensor_descriptor* rocke_wgrad_make_dy_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* dtype);

struct rocke_tensor_descriptor* rocke_wgrad_make_x_descriptor(rocke_ir_builder_t* b,
                                                              const rocke_conv_problem_t* p,
                                                              const char* dtype);

struct rocke_tensor_descriptor* rocke_wgrad_make_dw_descriptor(rocke_ir_builder_t* b,
                                                               const rocke_conv_problem_t* p,
                                                               const char* dtype);

/* ============================================================ *
 * build_implicit_gemm_conv_wgrad
 * ============================================================ *
 *
 * Builds the IR for one implicit-GEMM backward-weight conv kernel.
 *
 * Convenience: rocke_build_implicit_gemm_conv_wgrad_new inits `b` from
 * spec.kernel_name() then builds. The caller owns `b` and frees it with
 * rocke_ir_builder_free().
 *
 * rocke_conv_implicit_gemm_wgrad_lower_to_llvm builds a stock-body kernel and
 * lowers it to .ll text in one shot; internally owns and frees its IRBuilder.
 */
rocke_kernel_def_t* rocke_build_implicit_gemm_conv_wgrad(
    rocke_ir_builder_t* b, const rocke_implicit_gemm_conv_wgrad_spec_t* spec, const char* arch);

rocke_kernel_def_t* rocke_build_implicit_gemm_conv_wgrad_new(
    rocke_ir_builder_t* b, const rocke_implicit_gemm_conv_wgrad_spec_t* spec, const char* arch);

rocke_status_t
    rocke_conv_implicit_gemm_wgrad_lower_to_llvm(const rocke_implicit_gemm_conv_wgrad_spec_t* spec,
                                                 const char* arch,
                                                 rocke_llvm_flavor_t flavor,
                                                 char** out_ll,
                                                 char* err,
                                                 size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_WGRAD_H */
