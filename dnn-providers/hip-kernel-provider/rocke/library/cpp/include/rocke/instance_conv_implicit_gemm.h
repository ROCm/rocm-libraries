/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_implicit_gemm.h -- C99 port of the implicit-GEMM
 * convolution kernel instance builder
 * rocke/instances/common/conv_implicit_gemm.py (NHWC x KYXC -> NHWK).
 *
 *   Python (conv_implicit_gemm.py)        C99 (this header)
 *   -----------------------------------   --------------------------------------
 *   @dataclass ConvProblem                rocke_conv_problem_t
 *                                           (already ported: helper_rocke.
 *                                            instances.common.conv_implicit_gemm.h)
 *   @dataclass ConvAccumulatorEpilogue    rocke_conv_acc_epilogue_t
 *                                           (value type defined here; the deep-fused
 *                                            peer carries a narrower slice)
 *   @dataclass ImplicitGemmConvSpec       rocke_implicit_gemm_conv_spec_t
 *   spec.* @property / methods            rocke_implicit_gemm_conv_spec_*(...)
 *   is_valid_spec(spec, arch)             rocke_implicit_gemm_conv_is_valid_spec(...)
 *   make_a_descriptor / _b_ / _d_         rocke_conv_make_{a,b,d}_descriptor(...)
 *   build_implicit_gemm_conv(spec, arch)  rocke_build_implicit_gemm_conv(...)
 *   (+ convenience: build -> lower .ll)   rocke_conv_implicit_gemm_lower_to_llvm(...)
 *
 * SPEC AS AN EXPLICIT C STRUCT. The Python ImplicitGemmConvSpec is a frozen
 * dataclass with defaults plus a stack of derived @property values. In C the
 * caller fills a rocke_implicit_gemm_conv_spec_t (problem + tile geometry are the
 * only required fields); rocke_implicit_gemm_conv_spec_default() returns a struct
 * with every field set to the Python dataclass default. The derived @property
 * values (block_size, k_atoms_per_tile_k, mfmas_per_warp_m/_n, atom) are NOT
 * stored; they are recomputed by the accessor helpers below (matching the Python
 * properties, including the divisibility ValueError -> -1).
 *
 * ConvProblem is reused verbatim from the already-ported value-type helper
 * (helper_rocke.instances.common.conv_implicit_gemm.h); this header includes it
 * and embeds it by value in the spec.
 *
 * The hand-authored conv body in build_implicit_gemm_conv is a ~750-line nested
 * closure stack. Its private shared state + per-phase function contract lives in
 * the sibling PRIVATE header rocke/instance_conv_implicit_gemm_internal.h; public
 * callers only ever touch this header.
 *
 * The Python build_implicit_gemm_conv carries six optional override callbacks
 * (extra_params, m_index_fn, a_mhw_index_fn, input_cache_setup, a_load_override,
 * a_operand_override, epilogue_override) used by the deep-fusion prototype. They
 * are exposed via the rocke_conv_build_overrides_t struct: pass NULL to get the
 * stock conv body (Python's all-None default).
 *
 * Error model mirrors the rest of the C port: build/lower routes errors through
 * the sticky-error IRBuilder (rocke_b_*); the validity gate returns a bool + a
 * reason string; the convenience lower returns a rocke_status_t.
 */
#ifndef ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_H
#define ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.instances.common.conv_implicit_gemm.h" /* rocke_conv_problem_t */
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================ *
 * ConvAccumulatorEpilogue   (Python lines 142-181)
 * ============================================================ *
 *
 * @dataclass(frozen=True) ConvAccumulatorEpilogue:
 *   bias: float = 0.0
 *   scale: float = 1.0
 *   relu: bool = False
 *   clamp_min: Optional[float] = None
 *   clamp_max: Optional[float] = None
 *
 * Static fp32 accumulator transform applied before the conv store. Optionals are
 * encoded with has_clamp_min / has_clamp_max (the Python None). This is the FULL
 * port (with is_identity + tag); the deep-fused peer carries only the predicate
 * slice. */
typedef struct rocke_conv_acc_epilogue
{
    double bias; /* default 0.0   */
    double scale; /* default 1.0   */
    bool relu; /* default false */
    bool has_clamp_min; /* false => None */
    double clamp_min;
    bool has_clamp_max; /* false => None */
    double clamp_max;
} rocke_conv_acc_epilogue_t;

/* Default-constructed ConvAccumulatorEpilogue (identity). */
rocke_conv_acc_epilogue_t rocke_conv_acc_epilogue_default(void);

/* ConvAccumulatorEpilogue.is_identity(): bias==0 && scale==1 && !relu &&
 * clamp_min is None && clamp_max is None. */
bool rocke_conv_acc_epilogue_is_identity(const rocke_conv_acc_epilogue_t* epi);

/* ConvAccumulatorEpilogue.tag() -> "" when identity, else "epi_<pieces>".
 * Writes the NUL-terminated string into out (capacity out_cap). Returns ROCKE_OK,
 * or ROCKE_ERR_VALUE on NULL args / too-small buffer. */
rocke_status_t
    rocke_conv_acc_epilogue_tag(const rocke_conv_acc_epilogue_t* epi, char* out, size_t out_cap);

/* ============================================================ *
 * ImplicitGemmConvSpec   (Python lines 183-376)
 * ============================================================ *
 *
 * One concrete implicit-GEMM convolution kernel configuration. Field order
 * follows the Python dataclass declaration order. pipeline/epilogue are the
 * Python strings compared by strcmp:
 *   pipeline : "mem" | "compv3" | "compv4"
 *   epilogue : "default" | "cshuffle"
 *
 * Optionals (Python Optional[int] / Optional[LdsLayout]) are encoded with
 * companion has_* flags. lds_layout is an opaque override pointer (the LdsLayout
 * C port is a peer); NULL == Python None, which selects effective_lds_layout's
 * derivation. */
typedef struct rocke_implicit_gemm_conv_spec
{
    rocke_conv_problem_t problem;
    const char* name; /* default "conv_igemm" */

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

    /* wavelet pipeline: number of dedicated load waves appended to the math
     * waves. launch_block_size = block_size + num_load_waves * wave_size.
     * Only used (and required > 0) when pipeline == "wavelet". Default 2. */
    int num_load_waves; /* default 2 */

    bool has_lds_k_pad; /* false => Python None */
    int lds_k_pad;
    /* Optional LdsLayout override (LdsLayout C port is a peer). NULL => Python
     * None (effective_lds_layout derives the policy). */
    void* lds_layout;

    bool chiplet_swizzle; /* default false */
    int chiplet_wgm; /* default 8  */
    int chiplet_num_xcds; /* default 8  */
    int chiplet_chunk_size; /* default 64 */

    bool has_waves_per_eu; /* false => Python None */
    int waves_per_eu;

    bool k0_k1_split; /* default false */
    int groups; /* default 1     */

    /* Merged groups: fold `group_merge` conv groups into a single GEMM so the
     * per-group channel count the vector-width picker sees becomes group_merge
     * rather than 1. Depthwise only -- see rocke_conv_fwd_group_merge_available
     * for the full admission rule. Default 1 is inert: every merged-aware site
     * reduces to the unmerged expression, and no extra IR is emitted, so the
     * default path stays byte-identical. */
    int group_merge; /* default 1     */

    /* Split-K forward (WMMA only). split_k > 1 builds the split-K binary, not a
     * fixed degree: the degree and the slice width arrive as the ks_count / ks
     * kernargs (as in wgrad), after a ws_ptr / ws_bytes fp32 workspace pair.
     * Every CTA reduces one slice of the [Z*]Y*X*cpg reduction and stores its
     * fp32 partial tile into slab `slice` of the [ks_count][M][K] workspace;
     * Stage 2 (instance_conv_fwd_split_k_reduce.h) folds the slabs into D.
     * Default 1 emits none of this. Mirrors Python ImplicitGemmConvSpec.split_k. */
    int split_k; /* default 1     */
    /* The atomic form of the wave64 MFMA split binary
     * (rocke_conv_fwd_split_k_atomic): ks / ks_count follow the problem block
     * and every slice atomic-adds its partial tile into the zeroed D -- no
     * workspace, no Stage 2. A 3-D problem always takes it (the two-stage
     * split above serves 2-D problems only); split_atomic selects it for a
     * 2-D problem too. Default false. Mirrors
     * ImplicitGemmConvSpec.split_atomic. */
    bool split_atomic; /* default false */
    /* Single-launch split-K through a gfx1250 workgroup cluster (0 = off). The
     * split_k_cluster slices of one output tile form one (1, 1, S) cluster;
     * after a cluster barrier each slice folds 1/S of the tile's rows across
     * the S slabs into D. Requires split_k > 1. Mirrors
     * ImplicitGemmConvSpec.split_k_cluster. */
    int split_k_cluster; /* default 0     */

    /* #8624 vector-sizes-as-args: per-operand load/store vector widths
     * (elements). has_* false => Python None => auto-select (choose_load_vec /
     * CShuffleEpilogue.from_grid default). When set they override the per-A/B
     * load width and the cshuffle C store width. */
    bool has_vector_size_a;
    int vector_size_a;
    bool has_vector_size_b;
    int vector_size_b;
    bool has_vector_size_c;
    int vector_size_c;

    /* #8624 ConvDataSpec: element / accumulator dtypes. Defaults all "fp16"
     * (acc "fp32"). dtype_a drives choose_load_vec's elem_bytes; A/B/D drive the
     * IR param types and the descriptor naive dtype (descriptor naive pins f16 in
     * the C port, so only the load-vec elem_bytes is observable for non-fp16). */
    const char* dtype_a; /* default "fp16" */
    const char* dtype_b; /* default "fp16" */
    const char* dtype_d; /* default "fp16" */
    const char* dtype_acc; /* default "fp32" */
    /* ConvDataSpec.mma_dtype: the matrix-core input type when it differs from
     * the storage type. NULL (Python None, the default) = the MMA consumes
     * dtype_a / dtype_b as stored. "tf32": A and B stay fp32 in memory and LDS
     * and each LDS fragment is reinterpreted as vec<tf32xN> for the catalog's
     * TF32 atom (native XF32 on gfx942, BF16x3 emulation on gfx950). */
    const char* mma_dtype; /* default NULL */

    rocke_conv_acc_epilogue_t acc_epilogue; /* default identity */

    /* cshuffle epilogue LDS aliasing (same knob as UniversalGemmSpec.trait).
     * False (default): the smem-pool packer aliases the cshuffle C tile onto the
     * A/B staging bytes (pool = max(ab,c)) with a step-0 reuse barrier. True: C
     * gets its own LDS bytes (pool = ab+c) and the barrier is elided -> lower
     * small-tile latency, more LDS. Only affects epilogue == "cshuffle". */
    bool cshuffle_no_alias; /* default false */

    /* prefetch_global_regs: the register-prefetch form of the plain single-buffer
     * synchronous K loop (mem/compv3/compv4/basic): tile k+1's global reads stay
     * in VGPRs under tile k's MFMAs and are written to LDS at the top of the next
     * iteration, behind LDS-only barriers. Rejected with async_dma, unroll_k, the
     * wavelet pipeline and on WMMA. Mirrors ImplicitGemmConvSpec.
     * prefetch_global_regs; the loop is rocke_conv_emit_kloop_prefetch_global_regs,
     * shared with wgrad. Appended last so it sits in the struct's old tail
     * padding. */
    bool prefetch_global_regs; /* default false */

    /* patch: the width-folded patch-embedding GEMM (X == 1, no padding or
     * dilation, sH >= Y, ungrouped): A's k part is one channel divide with no
     * bounds test, B is a row-major [K, Y*C] matrix. Same kernargs; tagged
     * "patch". Mirrors ImplicitGemmConvSpec.patch. */
    bool patch; /* default false */

    /* dtl (gfx950, patch only): the patch GEMM's K loop as two LDS stages
     * filled by 16-byte DRAM->LDS DMAs (inline asm), one barrier per K tile
     * and an XOR-swizzled packed tile (16-byte chunk c of row r at slot
     * c ^ (r & (min(cpr, 8) - 1)), cpr = tile_k / 8 chunks per row, so a slot
     * never leaves its row). Tagged "dtl". Mirrors ImplicitGemmConvSpec.dtl.
     * Appended last. */
    bool dtl; /* default false */

    /* out_nchw (0 = off; 1, 2, 4 or 8): the cshuffle epilogue stages the C
     * tile transposed and stores out_nchw consecutive GEMM-M elements (along
     * (n, ho, wo)) of one output channel per thread, so Y lands NCHW instead
     * of NHWC. Same kernargs; serves problems whose Ho*Wo is a multiple of
     * out_nchw. Tagged "onchw<v>". Mirrors ImplicitGemmConvSpec.out_nchw.
     * Appended last. */
    int out_nchw; /* default 0 */
    /* XCD-contiguous tile order (Python ImplicitGemmConvSpec.xcd_remap): each of
     * the xcd_remap XCDs walks one contiguous run of num_wgs / xcd_remap tiles
     * (M-major), so the input-row reuse between neighbouring M tiles stays in
     * one L2. A bijection of the launch grid. 0 (default) = launch order. */
    int xcd_remap; /* default 0 */
    /* Output-plane band order of the M tiles on top of xcd_remap
     * (kernels/conv/conv_m_band.py). 0 (default) = off. */
    int m_band; /* default 0 */

    /* Register-staged global prefetch of the next K tile (Python
     * ImplicitGemmConvSpec.reg_prefetch): tile t+1's global reads go into
     * registers ahead of tile t's MFMAs and to LDS after them. 1: one LDS
     * buffer (a barrier retires the reads, a second publishes); 2: two LDS
     * buffers, x2-unrolled ping-pong plus a 0/1-trip tail. 0 (default) = off. */
    int reg_prefetch; /* default 0 */
    /* XOR-swizzled A/B LDS tiles in place of the +8 row pad (lds_xor): the
     * 16-byte chunk of tile element (r, c) moves by the row's key. Needs the
     * reg_prefetch / uniform_k_decode loops and tile_k >= 32. */
    bool lds_xor; /* default false */
    /* k-packed fragment reads (lds_kpack_read): one 16-byte LDS read serves
     * two kk steps. reg_prefetch / uniform_k_decode loops, even kk count. */
    bool lds_kpack_read; /* default false */
    /* lds_xor_rowkey: key the k-packed lds_xor swizzle of tile_k 32 on the
     * row itself (not the 128-byte span). */
    bool lds_xor_rowkey; /* default false */

    /* Not ported (Python engine only): prefetch_regs, xh_dpp, a_direct,
     * xh_subtile, pp_fetch_deep. This struct has no field for them; the conv
     * binding refuses a spec dict that sets one to a non-default value, so no
     * kernel is built here under such a spec's name. */

    /* Uniform-tap K loop (uniform_k_decode): when cpg % tile_k == 0 the tile's
     * channel base and filter tap are carried as uniform counters, so the
     * per-element k decode disappears; otherwise the plain fallback loop. */
    bool uniform_k_decode; /* default false */
    /* uk_tap_fast: the 3-D uniform-tap loop walks the filter taps fastest and
     * the channel chunk outermost. */
    bool uk_tap_fast; /* default false */
    /* uk_nopad: the uniform-tap loop without the per-element bounds checks
     * (unpadded / halo-form input; only the tap-range check stays). */
    bool uk_nopad; /* default false */
    /* uk_chunk_group (power of two >= 2, uk_tap_fast only): chunks fastest
     * inside a group of that many, then the tap, then the next group. */
    int uk_chunk_group; /* default 0 */
    /* fb_skip_empty: the uniform_k_decode kernels' fallback loop skips its
     * prologue load when its range is empty. */
    bool fb_skip_empty; /* default false */

    /* lds_ahead: the LDS fragment reads of kk step kk+1 issue before the
     * MFMAs of step kk (reg_prefetch loops). */
    bool lds_ahead; /* default false */
    /* defer_mfma: the MFMAs of the last defer_mfma kk steps of a tile run after
     * the barrier that retires its LDS reads, interleaved with the next tile's
     * LDS store (reg_prefetch=1 loop). */
    int defer_mfma; /* default 0 */
    /* defer_mfma_per_write: MFMAs per ds_write of that store phase. */
    int defer_mfma_per_write; /* default 0 */
    /* vmem_interleave: the next tile's buffer_loads go one per that many
     * MFMAs of the reg_prefetch / rpf_pingpong phase (hint pipelines). */
    int vmem_interleave; /* default 0 */
    /* rpf_setprio (1..3): raise the wave priority over the load issue + MFMAs
     * of the reg_prefetch loops. */
    int rpf_setprio; /* default 0 */
    /* rpf_pingpong (1..5): the 8-wave block ping-pong of the uniform_k_decode
     * + reg_prefetch=1 loop (two waves per SIMD alternate memory and compute
     * phases). 4/5: tile t+2's global reads in [mem B] / [compute B]. */
    int rpf_pingpong; /* default 0 */
    /* pp_pre_mfma: MFMAs of each compute phase placed ahead of its barrier. */
    int pp_pre_mfma; /* default 0 */
    /* pp_b_double: rpf_pingpong with B in two LDS buffers (pairs + tail). */
    bool pp_b_double; /* default false */
    /* pp_split_fetch (rpf_pingpong 5): where each operand's global reads go.
     * The C port carries 1-4 and 10; 5-9 are Python-only (rejected here). */
    int pp_split_fetch; /* default 0 */
    /* split_addr_k_decode: on the 3-D split-addressing path the tile's tap
     * is decoded once from its k origin (cpg % tile_k == 0) and the channel
     * is the origin's plus the column. */
    bool split_addr_k_decode; /* default false */
    /* pp_end_guard: the plain rpf_pingpong loop's uniform-tap fetches read
     * nothing for a tile at or past the loop's end (t_ok &= k < hi). */
    bool pp_end_guard; /* default false */

    /* Knobs of the wave64 MFMA atomic split-K forward (split_k > 1). */
    /* split_tail: the first full_tiles tiles (launch order) run the whole
     * reduction unsplit and store plainly; their other slices exit. Appends
     * the full_tiles kernarg. */
    bool split_tail; /* default false */
    /* split_atomic_agent: the split-K packed atomics at device (agent) scope,
     * performed in the L2 (Python split_atomic_agent; tag saa). */
    bool split_atomic_agent; /* default false */
    /* split_atomic_pairs: the bf16 atomic store as lane-contiguous pairs (one
     * 4-byte LDS read per pair). */
    bool split_atomic_pairs; /* default false */
    /* split_atomic_fast (with split_atomic_pairs, unchunked): a wholly
     * in-bounds tile walks its pairs at a constant row step (tag sapf). */
    bool split_atomic_fast; /* default false */
    /* epi_store_fast: the unchunked bf16 cshuffle store walks a packed,
     * in-bounds tile at a constant row step (tag esf). */
    bool epi_store_fast; /* default false */
    /* split_flag_store: slice 0 stores its tile plainly and raises the tile's
     * flag, the other slices wait and atomic-add; no zeroed D (tag sfs). */
    bool split_flag_store; /* default false */
    /* split_zero_first: slice 0 zeroes its D tile before its K loop and raises
     * the flag every slice's atomic store waits for (tag szf). Both append the
     * sk_flags kernarg. */
    bool split_zero_first; /* default false */
    /* split_tail_compact (split_tail): one flat grid -- full tiles, then the
     * tail slice-major -- decoded into the default launch's (x, y, z) (tag stc). */
    bool split_tail_compact; /* default false */
    /* split_det (1, 2, 3): deterministic split: every non-owner slice stores
     * its f32 partial tile into its slot of sk_partials and counts in; the
     * owner (last slice) folds them in slot order and stores D once. 2 moves
     * the partials through agent-coherent (SC1) buffer accesses. Appends
     * sk_flags and sk_partials. 3 instead stores every slice's f32 partial
     * tile into its own [M, K] slab of sk_partials (slot = slice); a separate
     * fold kernel sums the slabs in slot order into D (not with split_tail). */
    int split_det; /* default 0 */
    /* split_xcd_remap: the whole split launch of one group, slice-major,
     * remapped XCD-contiguously (replaces xcd_remap / chiplet_swizzle). */
    int split_xcd_remap; /* default 0 */
    /* split_streamk: workgroup w of the flat grid of ks_count runs the global
     * K iterations [w*T/G, (w+1)*T/G) of the tile-major T, one segment per
     * tile it touches (the kernel body runs in a segment loop). */
    bool split_streamk; /* default false */
    /* split_hybrid (E >= 0): S aligned slices per tile plus whole-tile
     * remainder workgroups (E: the remainder's extra K tiles of balance). */
    int split_hybrid; /* default 0 */

    /* The fwd 3-D x-halo loop family (uniform_k_decode + reg_prefetch=1 +
     * lds_xor): uk_xhalo stages tile_m + uk_xhalo input pixels once per
     * (chunk, z, y) and serves the 3 x taps from LDS. The C port carries the
     * wave-private DMA staging form (fxh_dma >= 1000, xh_stride_m). */
    int uk_xhalo; /* default 0 */
    bool xh_wait_smem; /* retire scalar loads before the x-halo loop */
    int epi_quad_xpose; /* 1..4: register-only quad-transpose store (16x16 atom) */
    bool no_agpr; /* agpr_alloc "0,0" */
    bool xh_stride_m; /* x-halo A rows M-strided across a wave's MFMAs */
    int fxh_dma; /* x-halo DMA staging schedule (>= 1000: wave-private A) */
    int xh_yring; /* x-halo input-row ring across the y taps (2 / 4 rows, + 10:
                   * early reload; + 20, early ring rows, is Python-only) */
    bool xh_pad; /* fxh_dma >= 1000 loop on padded inputs (zero halo from masked DMA) */

    /* cshuffle_m_chunks: stage the cshuffle C tile in that many row slabs
     * (bf16 wave64 MFMA cshuffle). Default 1 (0 reads as 1). */
    int cshuffle_m_chunks; /* default 1 */
    /* epi_lds_barriers: the cshuffle epilogue's barriers as LDS-only ones. */
    bool epi_lds_barriers; /* default false */
    /* reg_prefetch=1 loop: LDS-only per-tile barriers (rpf_lds_barrier) and
     * the next tile's reads after the first fragment reads (rpf_fetch_late). */
    bool rpf_lds_barrier;
    bool rpf_fetch_late;
    /* AMDGPU machine-scheduler strategy (0 = default, 1..5). */
    int sched_strategy;
} rocke_implicit_gemm_conv_spec_t;

/* Default-constructed spec (every field == Python dataclass default). The caller
 * must still set `problem` and may override the tile geometry. */
rocke_implicit_gemm_conv_spec_t rocke_implicit_gemm_conv_spec_default(void);

/* ---- ImplicitGemmConvSpec @property analogues (pure int arithmetic) ---- */

/* spec.block_size: warp_m * warp_n * wave_size. */
int rocke_implicit_gemm_conv_spec_block_size(const rocke_implicit_gemm_conv_spec_t* s);

/* spec.launch_block_size: block_size + num_load_waves * wave_size.
 * Equals block_size for all non-wavelet pipelines (num_load_waves == 0). */
int rocke_implicit_gemm_conv_spec_launch_block_size(const rocke_implicit_gemm_conv_spec_t* s);

/* spec.k_atoms_per_tile_k: tile_k / warp_tile_k. */
int rocke_implicit_gemm_conv_spec_k_atoms_per_tile_k(const rocke_implicit_gemm_conv_spec_t* s);

/* spec.mfmas_per_warp_m: tile_m / (warp_m * warp_tile_m). */
int rocke_implicit_gemm_conv_spec_mfmas_per_warp_m(const rocke_implicit_gemm_conv_spec_t* s);

/* spec.mfmas_per_warp_n: tile_n / (warp_n * warp_tile_n). */
int rocke_implicit_gemm_conv_spec_mfmas_per_warp_n(const rocke_implicit_gemm_conv_spec_t* s);

/* spec.merged_problem: the problem the *tile* covers. Folds `group_merge` conv
 * groups into one by dividing `groups`, so the merged cpg/kpg become
 * cpg*Gm / kpg*Gm. Writes through `out` (never NULL). At group_merge <= 1 this
 * is a plain copy of spec->problem, which is what keeps the default inert.
 *
 * Mirrors Python ImplicitGemmConvSpec.merged_problem. Callers hold the result
 * by value; the conv build ctx stores it once and exposes it as ctx->p_load. */
void rocke_implicit_gemm_conv_spec_merged_problem(const rocke_implicit_gemm_conv_spec_t* s,
                                                  rocke_conv_problem_t* out);

/* spec.grid_M / grid_N_gemm / grid_K_gemm / grid_groups -- the merged-aware
 * launch dims. grid_groups is the conv-group count actually launched
 * (gridDim.z), i.e. groups / group_merge. Each equals its unmerged counterpart
 * at group_merge 1. */
int rocke_implicit_gemm_conv_spec_grid_m(const rocke_implicit_gemm_conv_spec_t* s);
int rocke_implicit_gemm_conv_spec_grid_n_gemm(const rocke_implicit_gemm_conv_spec_t* s);
int rocke_implicit_gemm_conv_spec_grid_k_gemm(const rocke_implicit_gemm_conv_spec_t* s);
int rocke_implicit_gemm_conv_spec_grid_groups(const rocke_implicit_gemm_conv_spec_t* s);

/* The single admission gate for spec.group_merge, called from BOTH
 * rocke_implicit_gemm_conv_spec_validate and
 * rocke_implicit_gemm_conv_is_valid_spec so the dispatcher cannot hand the
 * builder a spec the builder then rejects. Returns true when the degree is
 * admissible (including the inert default of 1); on false writes the reason.
 *
 * Mirrors Python fwd_group_merge_available. `arch` is accepted for signature
 * parity with the Python gate and is currently unused. */
bool rocke_conv_fwd_group_merge_available(const rocke_implicit_gemm_conv_spec_t* s,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap);

/* Admission gate for spec.split_k != 1 / spec.split_k_cluster, called from
 * rocke_implicit_gemm_conv_is_valid_spec after the WMMA gates. `family` is the
 * MMA family ("wmma" / "mma"); `arch` (NULL = unchecked, Python target=None)
 * gates the cluster form on workgroup-cluster launch. Returns true when the
 * split-K forward can be built; on false writes the reason. Mirrors Python
 * fwd_split_k_reason. */
bool rocke_conv_fwd_split_k_available(const rocke_implicit_gemm_conv_spec_t* s,
                                      const char* family,
                                      const char* arch,
                                      char* reason,
                                      size_t reason_cap);

/* The cluster split-K forward's problem rule (K and kpg multiples of 4), on
 * the build problem and on every launched one. Mirrors Python
 * fwd_split_k_cluster_problem_reason; returns true when `p` can run. */
bool rocke_conv_fwd_split_k_cluster_problem_ok(const rocke_conv_problem_t* p,
                                               char* reason,
                                               size_t reason_cap);

/* The forward kernel's TF32 gate, used by both
 * rocke_implicit_gemm_conv_spec_validate (arch NULL) and
 * rocke_implicit_gemm_conv_is_valid_spec (with the arch), as dgrad and wgrad
 * share rocke_conv_tf32_conv_spec_reason. Every non-TF32 spec passes unless it
 * spells TF32 as a storage dtype. Returns true and writes the reason when the
 * spec cannot build; false when it can. Mirrors Python _fwd_tf32_reason. */
bool rocke_conv_fwd_tf32_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                const char* arch,
                                char* reason,
                                size_t reason_cap);

/* spec.kernel_name() -> NUL-terminated into out (capacity out_cap). Returns
 * ROCKE_OK or ROCKE_ERR_VALUE (buffer too small). */
rocke_status_t rocke_implicit_gemm_conv_spec_kernel_name(const rocke_implicit_gemm_conv_spec_t* s,
                                                         char* out,
                                                         size_t out_cap);

/* spec.validate(): the geometry / block-size / async / clamp ValueErrors. On a
 * failure returns false and (if reason!=NULL, capacity reason_cap) writes the
 * structured message. On success returns true. (Does not touch the IR.) */
bool rocke_implicit_gemm_conv_spec_validate(const rocke_implicit_gemm_conv_spec_t* s,
                                            char* reason,
                                            size_t reason_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". The
 * arch-aware predicate (MMA-atom catalog + LDS cap + WMMA narrow-subset gates).
 * On reject returns false and writes the structured reason; on accept returns
 * true and writes "ok". */
bool rocke_implicit_gemm_conv_is_valid_spec(const rocke_implicit_gemm_conv_spec_t* s,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap);

/* ============================================================ *
 * Descriptor builders   (Python lines 509-629)
 * ============================================================ *
 *
 * The user-visible coordinate-transform-DAG surface. Each builds a
 * rocke_tensor_descriptor_t into the supplied builder's arena (transforms are
 * builder-allocated, so they take `b`). Returns NULL with b's sticky error set
 * on failure.
 *
 *   make_a_descriptor(p, decompose_m=True): (m, k)->NHWC offset DAG. When
 *     decompose_m is false the leading unmerge('m'->n,ho,wo) is dropped and the
 *     user-facing upper coords become (n, ho, wo, k).
 *   make_b_descriptor(p):                   (n_gemm, k_gemm)->KYXC offset DAG.
 *   make_d_descriptor(p):                   (m, k_out)->NHWK offset DAG.
 *
 * The opaque return type avoids a transforms.h include in the public surface;
 * the concrete rocke_tensor_descriptor_t is declared in transforms.h, which the
 * internal/body TUs include. */
struct rocke_tensor_descriptor; /* fwd (full decl in helper transforms header) */
struct rocke_dynamic_tensor_descriptor; /* fwd (full decl in helper transforms header) */
struct rocke_conv_build_ctx; /* fwd (full decl in instance_conv_implicit_gemm_internal.h) */

struct rocke_tensor_descriptor* rocke_conv_make_a_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p,
                                                             bool decompose_m);
struct rocke_tensor_descriptor* rocke_conv_make_b_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p);
struct rocke_tensor_descriptor* rocke_conv_make_d_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p);

/* AOT runtime-param versions (mirrors Python _make_a/b/d_descriptor_dynamic). */
/* One (mult, shift) magic pair; `dim` comes from the ctx extent. */
typedef struct rocke_conv_dyn_magic
{
    rocke_value_t* mult;
    rocke_value_t* shift;
} rocke_conv_dyn_magic_t;

/* Which strides and magic families a dynamic descriptor should read.
 *
 * The forward A descriptor uses the p_A_stride_* slots and the m_/k_ magic
 * families; wgrad's X operand has the identical transform DAG but reads the
 * p_X_stride_* slots and the k_/n_ families. Passing the choice in keeps one
 * builder for both instead of a near-duplicate. */
typedef struct rocke_conv_dyn_desc_opts
{
    const char* name; /* descriptor name                     */
    /* Upper coord names. NULL falls back to the forward pair ("m", "k").
     * Coord names do not affect the emitted IR, but the surrounding phase
     * functions query the descriptor by name, so each direction keeps the
     * names its own callers use. */
    const char* spatial_upper;
    const char* channel_upper;
    rocke_value_t* stride_n; /* leading (batch) stride              */
    rocke_value_t* stride_di; /* depth stride (3-D only)             */
    rocke_value_t* stride_hi; /* row stride                          */
    rocke_value_t* stride_wi; /* column stride                       */
    rocke_conv_dyn_magic_t spatial_di; /* divisor Do (3-D only)              */
    rocke_conv_dyn_magic_t spatial_hi; /* divisor Ho (or Hi for dgrad)       */
    rocke_conv_dyn_magic_t spatial_wi; /* divisor Wo (or Wi)                 */
    rocke_conv_dyn_magic_t channel_y; /* divisor Y (3-D only)               */
    rocke_conv_dyn_magic_t channel_x; /* divisor X                          */
    rocke_conv_dyn_magic_t channel_c; /* divisor cpg                        */
} rocke_conv_dyn_desc_opts_t;

/* Takes a mutable ctx: it emits p_pH_neg / p_pW_neg here, where Python emits
 * them, and records them for the later transform chain. */
struct rocke_dynamic_tensor_descriptor* rocke_conv_make_a_descriptor_dynamic(
    rocke_ir_builder_t* b, struct rocke_conv_build_ctx* ctx, bool decompose_m);

/* Same builder with the stride / magic sources supplied explicitly. */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_a_descriptor_dynamic_opts(rocke_ir_builder_t* b,
                                              struct rocke_conv_build_ctx* ctx,
                                              bool decompose_m,
                                              const rocke_conv_dyn_desc_opts_t* opts);

/* wgrad dY descriptor: (k, m) -> NHWK, coord-named like the forward A so the
 * shared load phase can query it unchanged. */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_dy_descriptor_dynamic(rocke_ir_builder_t* b,
                                          const struct rocke_conv_build_ctx* ctx,
                                          const rocke_conv_dyn_desc_opts_t* opts);

/* B/weight-layout descriptor with explicit stride + magic sources
 * (k_out, n) -> K[Z]YXC. wgrad's dW uses this with the n_ magic family. */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_b_descriptor_dynamic_opts(rocke_ir_builder_t* b,
                                              const struct rocke_conv_build_ctx* ctx,
                                              const char* upper_name,
                                              const rocke_conv_dyn_desc_opts_t* opts);
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_b_descriptor_dynamic(rocke_ir_builder_t* b,
                                         const struct rocke_conv_build_ctx* ctx);
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_d_descriptor_dynamic(rocke_ir_builder_t* b,
                                         const struct rocke_conv_build_ctx* ctx);
/* spec.out_nchw: the NCHW Y descriptor "D_nkhw" (strides (D_stride_n, Wo, 1,
 * Ho*Wo), the same m -> (n, ho, wo) decode). 2-D only. */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_d_nchw_descriptor_dynamic(rocke_ir_builder_t* b,
                                              const struct rocke_conv_build_ctx* ctx);

/* ============================================================ *
 * Build-time override callbacks   (Python build_implicit_gemm_conv args)
 * ============================================================ *
 *
 * The Python builder accepts six optional Callable overrides used by the
 * deep-fusion prototype. Bundled here: a NULL rocke_conv_build_overrides_t*
 * argument (or a zeroed struct) reproduces Python's all-None default = the stock
 * conv body. `extra_context` / `input_cache_context` are the opaque `object`
 * return values threaded back to the later callbacks (Python returns from
 * extra_params / input_cache_setup). Each fn pointer NULL => Python None for
 * that hook.
 *
 * NOTE: the override signatures intentionally take a rocke_warp_grid_t* (the bound
 * WarpGrid the closures read) and the descriptor-derived offset Values, matching
 * the Python callable signatures. rocke_warp_grid_t is declared in the epilogues
 * helper header, included by the body TUs. */
struct rocke_warp_grid; /* fwd (full decl in epilogues helper header) */

typedef struct rocke_conv_build_overrides
{
    /* extra_params(b) -> object. Materialise extra kernel params; the returned
     * opaque pointer is threaded to epilogue_override as extra_context. */
    void* (*extra_params)(rocke_ir_builder_t* b, void* user);

    /* m_index_fn(b, row, grid) -> Value. Custom m index for the A descriptor. */
    rocke_value_t* (*m_index_fn)(rocke_ir_builder_t* b,
                                 rocke_value_t* row,
                                 struct rocke_warp_grid* grid,
                                 void* user);

    /* a_mhw_index_fn(b, row, grid) -> (n, ho, wo). Feeds the decomposed A
     * descriptor (decompose_m=False) directly. Writes the three Values through
     * the out-params; presence (!= NULL) also flips make_a_descriptor's
     * decompose_m to false in the driver. */
    void (*a_mhw_index_fn)(rocke_ir_builder_t* b,
                           rocke_value_t* row,
                           struct rocke_warp_grid* grid,
                           rocke_value_t** out_n,
                           rocke_value_t** out_ho,
                           rocke_value_t** out_wo,
                           void* user);

    /* input_cache_setup(b, spec, grid, a_rsrc) -> object. Returns the opaque
     * input-cache context threaded to a_load_override / a_operand_override. */
    void* (*input_cache_setup)(rocke_ir_builder_t* b,
                               const rocke_implicit_gemm_conv_spec_t* spec,
                               struct rocke_warp_grid* grid,
                               rocke_value_t* a_rsrc,
                               void* user);

    /* a_load_override(b, spec, k_off, A_dst, grid, input_cache_context). */
    void (*a_load_override)(rocke_ir_builder_t* b,
                            const rocke_implicit_gemm_conv_spec_t* spec,
                            rocke_value_t* k_off,
                            rocke_value_t* A_dst,
                            struct rocke_warp_grid* grid,
                            void* input_cache_context,
                            void* user);

    /* a_operand_override(b, spec, a_row, k_off, col_base, a_per_lane, grid,
     * input_cache_context) -> Value. */
    rocke_value_t* (*a_operand_override)(rocke_ir_builder_t* b,
                                         const rocke_implicit_gemm_conv_spec_t* spec,
                                         rocke_value_t* a_row,
                                         rocke_value_t* k_off,
                                         rocke_value_t* col_base,
                                         int a_per_lane,
                                         struct rocke_warp_grid* grid,
                                         void* input_cache_context,
                                         void* user);

    /* epilogue_override(b, spec, accs, grid, d_rsrc, extra_context). */
    void (*epilogue_override)(rocke_ir_builder_t* b,
                              const rocke_implicit_gemm_conv_spec_t* spec,
                              rocke_value_t* const* accs,
                              int num_accs,
                              struct rocke_warp_grid* grid,
                              rocke_value_t* d_rsrc,
                              void* extra_context,
                              void* user);

    /* Opaque user pointer threaded to every callback above. */
    void* user;
} rocke_conv_build_overrides_t;

/* ============================================================ *
 * build_implicit_gemm_conv   (Python lines 730-1378)
 * ============================================================ *
 *
 * Builds the IR into the supplied (already rocke_ir_builder_init'd) builder `b`,
 * exactly as the Python build does, and returns the kernel (b->kernel) on
 * success or NULL with b's sticky error set. `arch` NULL => "gfx950".
 * `overrides` NULL => the stock conv body (Python all-None default).
 *
 * Like the Python, this expects the builder to have been created with the spec's
 * kernel_name(). Use rocke_build_implicit_gemm_conv_new() for the init-from-spec
 * convenience. */
rocke_kernel_def_t* rocke_build_implicit_gemm_conv(rocke_ir_builder_t* b,
                                                   const rocke_implicit_gemm_conv_spec_t* spec,
                                                   const char* arch,
                                                   const rocke_conv_build_overrides_t* overrides);

/* Convenience: init `b` with spec.kernel_name(), then build. The caller owns `b`
 * and frees it with rocke_ir_builder_free(). Returns the kernel or NULL. */
rocke_kernel_def_t*
    rocke_build_implicit_gemm_conv_new(rocke_ir_builder_t* b,
                                       const rocke_implicit_gemm_conv_spec_t* spec,
                                       const char* arch,
                                       const rocke_conv_build_overrides_t* overrides);

/* Convenience: given a spec, init a builder, build (stock body), and lower to
 * LLVM .ll text. `arch` NULL => "gfx950". On ROCKE_OK *out_ll receives a malloc'd
 * NUL-terminated string the caller frees with free(); on failure it is left NULL
 * and (if err!=NULL, capacity err_cap) a diagnostic is written. Internally owns
 * and frees its IRBuilder. */
rocke_status_t rocke_conv_implicit_gemm_lower_to_llvm(const rocke_implicit_gemm_conv_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_H */
