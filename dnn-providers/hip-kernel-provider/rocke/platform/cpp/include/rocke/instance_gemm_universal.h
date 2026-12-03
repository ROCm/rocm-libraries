/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gemm_universal.h -- C99 port of the universal GEMM kernel
 * instance builder rocke/instances/common/gemm_universal.py.
 *
 * This is the DSL-side counterpart of CK's
 * dispatcher/codegen/unified_gemm_codegen.py: given the exact same config
 * schema CK's dispatcher enumerates, build a CK DSL IR (rocke_kernel_def_t)
 * that lowers to AMDGPU LLVM IR.
 *
 *   Python (gemm_universal.py)            C99 (this header)
 *   -----------------------------------   --------------------------------------
 *   class TileSpec                        rocke_gemm_tile_spec_t
 *   class TraitSpec                       rocke_gemm_trait_spec_t
 *   class DataSpec                        rocke_gemm_data_spec_t
 *   class UniversalGemmSpec               rocke_gemm_universal_spec_t
 *   is_valid_spec(spec, arch)             rocke_gemm_universal_is_valid_spec(...)
 *   build_universal_gemm(spec, arch)      rocke_build_universal_gemm(...)
 *   (+ convenience: build -> lower .ll)   rocke_gemm_universal_lower_to_llvm(...)
 *
 * SPEC AS AN EXPLICIT C STRUCT. The Python dataclasses are frozen value types
 * with defaults + a __post_init__ that derives block_size. In C the caller
 * fills a rocke_gemm_universal_spec_t. rocke_gemm_universal_spec_default() returns
 * a struct with every field set to the Python dataclass default; the caller
 * then overrides the fields it cares about (name + tile geometry are required)
 * and calls rocke_gemm_universal_spec_finalize() which runs the
 * WarpTileBlockSizeMixin._init_block_size() derivation (block_size==0 =>
 * warp_m*warp_n*warp_k*wave_size).
 *
 * Error model mirrors the rest of the C port: build/lower routes errors through
 * the sticky-error IRBuilder (rocke_b_*); the validity gate returns a bool + a
 * reason string; the convenience lower returns a rocke_status_t.
 */
#ifndef ROCKE_INSTANCE_GEMM_UNIVERSAL_H
#define ROCKE_INSTANCE_GEMM_UNIVERSAL_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/ir.h"
#include "rocke/lower_llvm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ TileSpec *
 *
 * Mirror of Python TileSpec. The three computed @property values
 * (mfmas_per_warp_m, mfmas_per_warp_n, k_atoms_per_tile_k) are NOT stored;
 * they are recomputed by the accessor helpers below (matching the Python
 * properties, including the divisibility ValueError -> -1 / builder error). */
typedef struct rocke_gemm_tile_spec
{
    int tile_m;
    int tile_n;
    int tile_k;
    int warp_m;
    int warp_n;
    int warp_k; /* default 1  */
    int warp_tile_m; /* default 32 */
    int warp_tile_n; /* default 32 */
    int warp_tile_k; /* default 16 */
} rocke_gemm_tile_spec_t;

/* TileSpec.mfmas_per_warp_m / _n / k_atoms_per_tile_k. Return -1 on the Python
 * divisibility ValueError (caller treats as invalid). */
int rocke_gemm_tile_mfmas_per_warp_m(const rocke_gemm_tile_spec_t* t);
int rocke_gemm_tile_mfmas_per_warp_n(const rocke_gemm_tile_spec_t* t);
int rocke_gemm_tile_k_atoms_per_tile_k(const rocke_gemm_tile_spec_t* t);

/* ----------------------------------------------------------------- TraitSpec *
 *
 * pipeline / scheduler / epilogue are the Python Literal strings:
 *   pipeline  : "mem" | "compv3" | "compv4" | "wsp3"
 *   scheduler : "intrawave" | "interwave"
 *   epilogue  : "default" | "cshuffle"
 * Stored as const char* (string literals); compared by strcmp like Python. */
typedef struct rocke_gemm_trait_spec
{
    const char* pipeline; /* default "compv4"    */
    const char* scheduler; /* default "intrawave" */
    const char* epilogue; /* default "cshuffle"  */
    bool pad_m;
    bool pad_n;
    bool pad_k;
    bool persistent;
    bool chiplet_swizzle;
    int chiplet_wgm; /* default 8  */
    int chiplet_num_xcds; /* default 8  */
    int chiplet_chunk_size; /* default 64 */
    /* Python waves_per_eu: Optional[int]. waves_per_eu_set==false => None. */
    bool waves_per_eu_set;
    int waves_per_eu;
    bool preshuffle_b;
    bool direct_to_lds;
    int dtl_cache_a; /* default 0 (CACHE_ALL)    */
    int dtl_cache_b; /* default 2 (CACHE_STREAM) */
    bool dtl_prefetch;
    bool active_tile_skip;
    int lds_k_pad; /* default 0 */
    /* TDM (Tensor Data Mover): replace per-lane coalesced stores with a single
     * tensor_load_to_lds descriptor per operand. gfx1250 only; mutually
     * exclusive with direct_to_lds. Python TraitSpec.tdm / TraitSpec.tdm_depth. */
    bool tdm; /* default false */
    int tdm_depth; /* buffer count; 1 = unpipelined, >=2 = ring; default 1 */
    bool lds_swizzle;
    /* compv4/compv3 schedule-hint policy. Python: Optional[bool] = None.
     * emit_sched_hints_set==false mirrors Python None (arch-resolved: hints
     * OFF on gfx950, ON elsewhere). When set, emit_sched_hints forces the
     * choice. Gates the per-cluster s_setprio/sched_barrier fences AND the
     * two-stage sched_group_barrier HotLoop interleave. */
    bool emit_sched_hints_set; /* false => Python None (arch-resolved) */
    bool emit_sched_hints;
    /* Split-K over the production universal body. When > 1, the kernel takes a
     * third grid dim block_id_z in [0, split_k) selecting a K-slice
     * [z*ks, (z+1)*ks) (ks = K // split_k) for the CTA's K-loop, replaces the
     * C output param with an f32 workspace Cf32[M, N], and the epilogue
     * atomic-adds each warp's f32 accumulator into it. split_k == 1 (default)
     * keeps the canonical single-K-pass body byte-identical. */
    int split_k; /* default 1 */
    /* cshuffle epilogue LDS aliasing. False (default): the smem-pool packer
     * aliases the cshuffle C tile onto the A/B staging bytes (pool = max(ab,c))
     * with a step-0 reuse barrier. True: C gets its own LDS bytes (pool = ab+c)
     * and the barrier is elided -> lower small-tile latency, more LDS. Only
     * affects the cshuffle epilogue; False keeps byte-identical output. */
    bool cshuffle_no_alias; /* default false */
    /* Element width, in bytes, fed to the global A/B load-vector picker, which
     * caps the vector at 16/elem_bytes (the 4-dword buffer_load limit). Unset
     * (Python None) resolves it from data.dtype_a, so each operand type gets
     * the full 16 bytes. An explicit value overrides that; 2 reproduces the
     * older emission that capped 1-byte operands at an 8-byte load. No effect
     * on f16/bf16, which resolve to 2 either way. */
    bool ab_load_elem_bytes_set; /* false => Python None (dtype-resolved) */
    int ab_load_elem_bytes;
    /* Split the per-K-tile workgroup barrier of the TDM K-loop (depth-2
     * ping-pong or depth >= 3 ring) into a signal, raised once the wave's last
     * fragment reads of the tile have drained, and a wait at the top of the
     * next iteration. WMMA `mem` pipeline with tdm and tdm_depth >= 2 only.
     * Python TraitSpec.split_barrier. */
    bool split_barrier; /* default false */
    /* Waves 2p / 2p+1 issue the TDM fills of LDS half p instead of always
     * waves 0 / 1. tdm with tdm_depth == 2 and >= 4 waves only.
     * Python TraitSpec.tdm_alternate_issuers. */
    bool tdm_alternate_issuers; /* default false */
    /* Refill each LDS half as soon as every wave has read it: two K-tiles per
     * iteration with static parity. Needs split_barrier and
     * tdm_alternate_issuers. Python TraitSpec.tdm_early_refill. */
    bool tdm_early_refill; /* default false */
    /* compv4 (VGPR-staged, non-DTL) AB LDS double buffer. Python:
     * Optional[bool] = None. ab_double_buffer_set==false mirrors None (the
     * historical automatic rule: direct epilogue only, and only when the
     * doubled AB fits 2 WG/CU). When set, ab_double_buffer forces the choice;
     * is_valid_spec rejects it off the compv4 non-DTL body. */
    bool ab_double_buffer_set; /* false => Python None (automatic) */
    bool ab_double_buffer;
    /* Opt-in MFMA-cluster priority bookends (Python interwave_setprio, default
     * false): sched_barrier(0); s_setprio(1); <K-atom MFMA cluster>;
     * s_setprio(0); sched_barrier(0). scheduler="interwave" alone keeps the
     * historical (intrawave) emission. MFMA only. */
    bool interwave_setprio;
    /* ---- DTL ring levers (all default-off; the defaults keep every
     * existing kernel byte-identical). Python TraitSpec fields of the same
     * names; see gemm_universal.py for the full rationale. ---- */
    /* Alias-scoped DTL LDS ring: 0 = historical dtl_prefetch body; N >= 2 = one
     * A and one B allocation per stage + lds_alias_scopes + a K-loop unrolled
     * by N with static stages and a partial vmcnt((N-2)*loads) wait. */
    int dtl_stages; /* default 0 */
    /* dtl_stages >= 2: issue the next tile's DTL loads between the MFMAs. */
    bool dtl_issue_spread;
    /* dtl_stages >= 2: one-K-atom-ahead fragment register prefetch + the
     * per-tile wait/barrier/DTL issue in front of the last K atom's MFMAs. */
    bool dtl_frag_prefetch;
    /* dtl_stages >= 2: the in-stream barrier without the fragment prefetch. */
    bool dtl_stream_barrier;
    /* MFMA fed (B, A): the accumulator holds C^T -> 8-byte vector stores in
     * the direct epilogue (MFMA, default epilogue, no pad_n / split-K). */
    bool mfma_swap_ab;
    /* Python iglp_opt: Optional[int]. iglp_opt_set==false => None. */
    bool iglp_opt_set;
    int iglp_opt;
    /* Persistent tile loop with the next tile's DTL prologue issued before the
     * current tile's epilogue stores (0 = off). */
    int persistent_ctas;
    /* MFMA accumulators in AGPRs (agpr_alloc = (n, n), n =
     * per-lane accumulator registers; opaque "=a,0" asm zero seed). */
    bool acc_agpr;
    /* (dtl_frag_prefetch body): every next-K-atom fragment ds_read and
     * every DTL issue between two MFMAs, each MFMA + its slot fenced by
     * sched_barrier(0) (Tensile-style interleave). */
    bool mfma_interleave;
    /* (acc_agpr): pin every MFMA result to the AGPR file
     * (asm "", "=a,0" after each MFMA). */
    bool acc_agpr_pin;
    /* (mfma_interleave): 0 = spread the DTL issues evenly over the
     * cluster; k >= 1 = one every k MFMAs from the first MFMA on. */
    int ilv_dtl_every;
    /* (mfma_interleave): the first k MFMAs of the K tile's last cluster
     * go in front of its wait + barrier (0 = barrier first). */
    int ilv_barrier_after;
    /* (mfma_interleave): ds_reads and DTL issues on one merged schedule. */
    bool ilv_merge;
    /* row shift R of the lds_swizzle XOR key (-1 = geometry default). */
    int lds_swizzle_r;
    /* (dtl_stages >= 2): one buffer resource + soffset per operand and
     * K tile for the DTL loads. */
    bool dtl_hoist;
    /* (persistent_ctas = P): stream-K tail balancing in the
     * persistent loop (in-kernel DP + 2-tile SK partition, linear fixup with
     * self-cleaning ready flags; params SkFlags / SkPart). */
    bool streamk;
    /* (dtl_stages >= 2): DTL buffer resources based at the tile origin
     * with num_records = the operand bytes left (rows past M / N read 0). */
    bool dtl_tight_rsrc;
    /* (pad_m / pad_n, default epilogue): uniform full-tile branch to the
     * unguarded epilogue. */
    bool pad_fast_tile;
    /* Early-release interleave levers, all default off. ilv_early_release (0..3):
     * split the per-tile sync into release + acquire (1: inside the last atom;
     * 2: release in the atom before it; 3: as 2 with the DTL issues spread over
     * the atom boundary). ilv_release_at / ilv_acquire_at: their MFMA
     * positions (0 = auto). */
    int ilv_early_release;
    int ilv_release_at;
    int ilv_acquire_at;
    /* epilogue AGPR hand-out asm "", "=v,0" instead of "=a,0" */
    bool acc_out_vgpr;
    /* front-load a cluster's ds_reads / DTL issues into the first p % of its
     * MFMAs (0 = off) */
    int ilv_read_span;
    int ilv_dtl_span;
    /* ---- row-interleave LDS layout, its vector epilogue and the 64-bit
     * tile-origin levers (Python TraitSpec fields of the same names; every
     * default keeps the emission unchanged). ---- */
    /* (gfx950 ring, dtl_stages >= 2, 16-bit A/B, tile_k 64, 16x16x32 atom):
     * one DTL instruction per wave fills one LDS row of 8 tile rows x tile_k
     * elements + rilv_pad bytes; no XOR swizzle. */
    bool lds_row_interleave;
    /* (lds_row_interleave) pad bytes after each LDS row: 16 / 32 / 48 / 64.
     * 0 is refused, as in Python: set 16 for the default. */
    int rilv_pad;
    /* (lds_row_interleave, default epilogue, no pad_m / pad_n): linear DTL rows
     * and the C mapping carries the interleave -- one 16-byte store per 8
     * consecutive columns. */
    bool rilv_vec_epilogue;
    /* (rilv_vec_epilogue) write C with the streaming (nontemporal) hint. */
    bool rve_store_nt;
    /* (dtl_hoist, no dtl_tight_rsrc) the per-tile global origin in the buffer
     * resource base, inline soffset 0. */
    bool dtl_soff0;
    /* (dtl_hoist + dtl_soff0 or dtl_tight_rsrc, rilv_vec_epilogue,
     * non-persistent, RCR, not batched) 64-bit tile origins: operands past the
     * i32 element offsets / buffer range and C past 2^31 elements. */
    bool wide_addr;
    /* ---- MN-contiguous operands (DataSpec.layout RRR / CRR / CCR) on the DTL
     * ring (gemm_mn_operand; see rocke/instance_gemm_mn_operand.h) ---- */
    /* pad bytes after every 1 KiB LDS block of an MN-contiguous operand:
     * 0 / 16 / 32 / 64. mn_pad_set == false reads as the Python default 32. */
    bool mn_pad_set;
    int mn_pad;
    /* MN chunk width of the LDS block layout (0: default_mn_chunk). */
    int mn_chunk;
    /* the last tile along an MN-contiguous operand's dimension ends at the
     * extent (origin ld - tile), so no DMA row runs past the operand. */
    bool mn_ld_any;
    /* ---- the hb_sched K-tile slot schedule and its levers (Python TraitSpec
     * fields of the same names; see gemm_universal.py for the rationale; every
     * default keeps the emission unchanged). The Python defaults are set by
     * rocke_gemm_universal_spec_default (hb_rel_slot / hb_acq_slot /
     * hb_acq_b_slot -1, hb_read_every 1, hb_rel_gap 4, kloop_unroll 1). ---- */
    /* (dtl_frag_prefetch + mfma_interleave) one MFMA stream per K tile with
     * every fragment read, release / acquire sync and DTL issue pinned to an
     * MFMA slot. */
    bool hb_sched;
    int hb_rel_slot; /* release slot (-1: auto) */
    int hb_acq_slot; /* acquire slot (-1: auto) */
    int hb_read_every; /* MFMAs between two next-atom fragment reads */
    int hb_dtl_every; /* MFMAs between two DTL issues (0: evenly) */
    int hb_acq_b_slot; /* the B operand's own acquire slot (-1: one acquire) */
    bool hb_split_rel; /* per-operand release */
    int hb_rel_gap; /* MFMAs between the last read and the auto release */
    /* (dtl_stages >= 2) K tiles per main-loop trip: kloop_unroll * dtl_stages */
    int kloop_unroll;
    /* (hb_sched + dtl_hoist) the per-tile DTL address math in small steps
     * pinned to free MFMA slots */
    bool dtl_addr_spread;
    int hb_dtl_delay; /* MFMA slots between the release and the first DTL */
    /* two copies of the main loop, the odd one's reads / DTLs one slot later
     * (1: by SIMD parity, 2: by wave-index parity) */
    int hb_skew;
    int hb_skew_dtl; /* the odd copy's DTL shift (0: the read shift) */
    int hb_tile_lgkm0; /* lgkmcnt(0) after every K tile's last MFMA slot */
    bool das_anchor; /* dtl_addr_spread: pin each step's SGPR result */
    bool das_late; /* dtl_addr_spread: the steps after the last read */
    /* MFMA issue order within a K atom: serpentine rows (order 1); mfma_order
     * 2 / 3 the alternatives (mfma_order_perm) */
    bool mfma_serpentine;
    int mfma_order;
    /* (rilv_vec_epilogue + pad_m / pad_n + dtl_tight_rsrc) the vector
     * epilogue on ragged M / N: 1 control-flow guards, 2 branch-free buffer
     * stores over C */
    int rve_pad;
    /* (dtl_tight_rsrc + dtl_hoist + pad_m / pad_n) exact DTL bounds only on
     * the operand whose row dimension is padded */
    bool dtl_tight_ragged_only;
    /* ---- the register-staged global prefetch body of the K-contiguous (RCR)
     * operands and its main-loop levers (Python TraitSpec fields of the same
     * names; see gemm_universal.py; every default keeps the emission
     * unchanged; the defaults vgpr_prefetch_depth 1 / vp_release_atoms 1 are
     * set by rocke_gemm_universal_spec_default) ---- */
    /* 1 / 2: global reads into VGPRs one K tile ahead of their LDS write
     * (before / after the tile's MFMAs, AB LDS double buffer); 3: the
     * instruction-level interleave; 4: as 3 with one LDS buffer */
    int vgpr_prefetch;
    int vgpr_prefetch_depth; /* register sets in flight (1..3; 0 is refused) */
    int vp_unroll; /* 1: D + 1 tiles per loop iteration                    */
    int vp_late_reads; /* (4) the global reads behind the LDS writes        */
    int vp_release_atoms; /* (4) release before atom KA - R (0 is refused)   */
    int vp_tail_pack; /* (4) refill placement in the release window (0..3) */
    int vp_pair_reads; /* (4) load / ds_write pairs in the release window  */
    int vp_mfma_first; /* (3 / 4) sched_barrier after the slot's MFMA      */
    /* ---- split-K slices of whole tiles and the in-launch reduction ---- */
    /* (split_k > 1, pad_k) slices of ceil(K / (split_k * tile_k)) tiles */
    bool split_k_aligned;
    /* (split_k > 1) reduce the partials in the launch: params W (f32 slots)
     * and Cnt (i32 counters) after C; 2: write-through partials, 3: atomic
     * f32 partials (1, the fenced form, is refused) */
    int split_k_serial;
    /* (vgpr_prefetch + lds_swizzle) the XOR group width 2^L halves of the LDS
     * swizzle (W = log2(tile_k >> L)); -1 (default; 0 is refused) = the
     * geometry rule (L = log2 of the MFMA fragment length) */
    int lds_swizzle_l;
} rocke_gemm_trait_spec_t;

/* ------------------------------------------------------------------ DataSpec */
typedef struct rocke_gemm_data_spec
{
    const char* dtype_a; /* default "fp16" */
    const char* dtype_b; /* default "fp16" */
    const char* dtype_c; /* default "fp16" */
    const char* dtype_acc; /* default "fp32" */
    const char* layout; /* default "RCR"  */
} rocke_gemm_data_spec_t;

/* -------------------------------------------------------- UniversalGemmSpec */
typedef struct rocke_gemm_universal_spec
{
    const char* name;
    rocke_gemm_tile_spec_t tile;
    rocke_gemm_trait_spec_t trait;
    rocke_gemm_data_spec_t data;
    int wave_size; /* default 64 */
    int block_size; /* default 0 => derived at finalize() */
    bool batched;
    /* object.__setattr__(spec, "_fused_epilogue", ep) side-channel. NULL =>
     * matmul-only (Python getattr(spec, "_fused_epilogue", None) -> None). The
     * pointed-to object is a rocke_fused_epilogue_t (stock) or, when
     * _fused_epilogue_is_mde is set, a rocke_multi_d_epilogue_t whose first member
     * is that base (so the base methods view it unchanged; only apply_vec
     * dispatches to the _MultiDEpilogue override). Set via
     * rocke_gemm_universal_spec_set_fused_epilogue. */
    void* _fused_epilogue;
    bool _fused_epilogue_is_mde;
    /* object.__setattr__(spec, "_prologue", pro) side channel (Python
     * gemm_prologue.attach_prologue): the fused operand prologue, or NULL (the
     * default: every kernel unchanged). See rocke/instance_gemm_prologue.h. */
    const struct rocke_gemm_prologue* _prologue;
    /* object.__setattr__(spec, "_gett", hooks) side channel: the native tensor
     * contraction hooks, or NULL (the default: every kernel unchanged). See
     * rocke/instance_gemm_gett_hooks.h. */
    const struct rocke_gemm_gett_hooks* _gett;
} rocke_gemm_universal_spec_t;

/* Default-constructed spec (every field == Python dataclass default). The
 * caller must still set `name` and the required `tile` geometry. */
rocke_gemm_universal_spec_t rocke_gemm_universal_spec_default(void);

/* WarpTileBlockSizeMixin._init_block_size(): when block_size==0, derive it as
 * warp_m*warp_n*warp_k*wave_size. Idempotent. Call after filling the spec. */
void rocke_gemm_universal_spec_finalize(rocke_gemm_universal_spec_t* spec);

/* Python acc_agpr_regs(spec): per-lane accumulator registers of one wave. */
int rocke_gemm_acc_agpr_regs(const rocke_gemm_universal_spec_t* spec);

/* Python DTL_BUFFER_NUM_RECORDS (gemm_universal.py): num_records of the A/B
 * buffer resources of the direct-to-LDS load path, the bytes one DTL buffer
 * resource addresses. Loads past it return 0, so a DTL kernel is only correct
 * while each operand is at most this many bytes (the dispatcher enforces it per
 * request). The one C++ copy of the value; instance_gemm_internal.h aliases it
 * and the GEMM dispatcher checks its generated copy against it. */
#define ROCKE_GEMM_UNIVERSAL_DTL_BUFFER_NUM_RECORDS 0x7FFF0000

/* Python streamk_workspace_bytes(spec): (flags_bytes, partials_bytes) of a
 * streamk body ((0, 0) without streamk). False (both 0) when warp_k != 1. */
bool rocke_gemm_universal_streamk_workspace_bytes(const rocke_gemm_universal_spec_t* spec,
                                                  long long* flags_bytes,
                                                  long long* partials_bytes);

/* UniversalGemmSpec.kernel_name() -> NUL-terminated into out (capacity out_cap).
 * Returns ROCKE_OK or ROCKE_ERR_VALUE (buffer too small). */
rocke_status_t rocke_gemm_universal_kernel_name(const rocke_gemm_universal_spec_t* spec,
                                                char* out,
                                                size_t out_cap);

/* is_valid_spec(spec, arch) -> (ok, reason). `arch` NULL => "gfx950". On a
 * reject, `reason` (if non-NULL, capacity reason_cap) receives the structured
 * message; returns false. On accept returns true and writes "ok". */
bool rocke_gemm_universal_is_valid_spec(const rocke_gemm_universal_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap);

/* build_universal_gemm(spec, arch). Builds the IR into the supplied (already
 * rocke_ir_builder_init'd) builder `b`, exactly as the Python build does, and
 * returns the kernel (b->kernel) on success or NULL with b's sticky error set.
 * `arch` NULL => "gfx950". The kernel name is set by the builder init; this
 * routine does NOT re-init the builder (so the caller controls its lifetime).
 *
 * NOTE: like the Python, this expects the builder to have been created with the
 * spec's kernel_name(). Use rocke_build_universal_gemm_new() for the
 * init-from-spec convenience. */
rocke_kernel_def_t* rocke_build_universal_gemm(rocke_ir_builder_t* b,
                                               const rocke_gemm_universal_spec_t* spec,
                                               const char* arch);

/* Convenience: init `b` with spec.kernel_name(), then build. The caller owns
 * `b` and frees it with rocke_ir_builder_free(). Returns the kernel or NULL. */
rocke_kernel_def_t* rocke_build_universal_gemm_new(rocke_ir_builder_t* b,
                                                   const rocke_gemm_universal_spec_t* spec,
                                                   const char* arch);

/* Convenience: given a spec, init a builder, build, and lower to LLVM .ll text.
 * `arch` NULL => "gfx950". On ROCKE_OK *out_ll receives a malloc'd NUL-terminated
 * string the caller frees with free(); on failure it is left NULL and (if
 * err!=NULL, capacity err_cap) a diagnostic is written. Internally owns and
 * frees its IRBuilder. */
rocke_status_t rocke_gemm_universal_lower_to_llvm(const rocke_gemm_universal_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_GEMM_UNIVERSAL_H */
