/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h -- C99 port of
 * the symbols named by the porting task from
 * library/kernels/gfx942/attention_tiled_2d.py (the gfx942/CDNA3 narrow-atom
 * tiled-2D unified-attention kernel).
 *
 * Ported symbols (task list):
 *
 *   Python (attention_tiled_2d.py)              C99 (this header)
 *   -----------------------------------------   ----------------------------------------------
 *   class UnifiedAttention2DTiledSpec           rocke_attention_tiled_2d_spec_t
 *     (the spec dataclass + __post_init__)        + rocke_attention_tiled_2d_spec_default()
 *                                                 + rocke_attention_tiled_2d_spec_validate()
 *   (config constants derived in build_*)       rocke_unified_attention_2d_tiled_config_from_spec
 *   build_unified_attention_2d_tiled            rocke_build_unified_attention_2d_tiled_scalar
 *   _mfma_32x32_c_row(b, lane, elem_idx)        rocke__mfma_32x32_c_row
 *   _mfma_32x32_c_col(b, lane, n_tile32)        rocke__mfma_32x32_c_col
 *
 * The two ``_mfma_32x32_c_*`` helpers reproduce the Python builder-call
 * sequence byte-faithfully (same ops, same order, same operands), routing the
 * 32x32x16 C-warp ``TileDistribution.calculate_x`` through
 * rocke_tile_distribution_calculate_x exactly as the Python drives
 * ``_C32_DIST.calculate_x``.
 *
 * ``rocke_attention_tiled_2d_spec_t`` is a structural mirror of the Python
 * dataclass: every field carries its Python default (materialised by
 * rocke_attention_tiled_2d_spec_default). Python ``Optional`` fields are encoded
 * as a ``has_<field>`` flag + value pair (the absence flag == Python None).
 * ``__post_init__`` maps to rocke_attention_tiled_2d_spec_validate (a builder
 * variant that latches the first Python ValueError onto the sticky-error
 * IRBuilder). The derived ``@property`` accessors (num_queries_per_kv, block_m,
 * tile_size_eff, ...) are folded into
 * rocke_unified_attention_2d_tiled_config_from_spec, which is the faithful port of
 * the "config constants derived from spec" block at the head of
 * build_unified_attention_2d_tiled.
 *
 * ``rocke_build_unified_attention_2d_tiled_scalar`` is the kernel emitter. It
 * is declared and documented in rocke/instance_gfx942_attention_tiled_2d.h; its
 * full IR-emitting body lives in instances/gfx942/attention_tiled_2d_*.cpp.
 *
 * Error model mirrors the rest of the C port: pure helpers return a sentinel
 * (NULL / false); the rocke_b_* / builder variants route the same failure through
 * the sticky-error IRBuilder. A dead builder is a NULL/false no-op.
 *
 * Lifetime: every IR node returned is arena-owned (rocke_ir_builder_t.arena).
 * The spec/config structs are plain by-value PODs the caller owns.
 */
#ifndef ROCKE_HELPER_HELPER_ROCKE_INSTANCES_GFX942_ATTENTION_TILED_2D_H
#define ROCKE_HELPER_HELPER_ROCKE_INSTANCES_GFX942_ATTENTION_TILED_2D_H

#include <stdbool.h>

#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom_t, rocke_make_c_warp_dstr_encoding  */
#include "rocke/helper_rocke.helpers.distribution.h" /* rocke_tile_distribution_t, calculate_x            */
#include "rocke/ir.h" /* rocke_ir_builder_t, rocke_value_t, rocke_kernel_def_t */

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------- module constants *
 * MFMA_M / MFMA_N (module-level in the Python). */
#define ROCKE_ATTN_TILED_2D_MFMA_M 16
#define ROCKE_ATTN_TILED_2D_MFMA_N 16

/* --------------------------------------------------------------- spec struct *
 *
 * Faithful mirror of UnifiedAttention2DTiledSpec. The first block holds the
 * required (no-default) fields; the rest carry the Python field defaults
 * (materialised by rocke_attention_tiled_2d_spec_default).
 *
 * Optional[int] fields are (has_<x>, <x>): has_<x>==false encodes Python None.
 * Optional[str] fields (kv_storage_dtype) are a ``const char*`` that is NULL
 * when Python is None. ``kv_cache_policy`` is a non-optional string ("stream"
 * default). All strings are caller-owned static/long-lived literals; this
 * struct does not copy them. */
typedef struct rocke_attention_tiled_2d_spec
{
    /* ---- required ---- */
    int head_size;
    int block_size;
    int num_query_heads;
    int num_kv_heads;
    const char* dtype; /* "fp16" or "bf16" */
    bool use_sinks;
    int sliding_window;
    bool has_softcap;

    /* ---- defaulted ---- */
    bool use_alibi; /* False */
    bool use_qq_bias; /* False */
    int num_seqs; /* 0 */
    int num_warps; /* 1 */

    bool has_waves_per_eu; /* Optional[int] None */
    int waves_per_eu;

    const char* kv_storage_dtype; /* Optional[str] None ("fp8e4m3") */

    bool use_fp8_mfma_qk; /* False */
    bool use_fp8_mfma_pv; /* False */
    bool use_register_pv; /* False */

    /* Deep K prefetch ring / V-double-buffer / Q re-read schedule controls
     * (Python mirror; gfx950 only). */
    bool use_v_double_buffer; /* False */
    int kv_ring_depth; /* 2 */
    bool use_staggered_iter_wait; /* False */
    bool use_q_reread; /* False */
    /* gfx950: gather the per-lane Q32 MFMA operand straight from global into
     * VGPRs (no Q_lds), freeing the Q LDS slab. Transposed-32x32 path only. */
    bool use_q_direct_reg; /* False */
    /* Lever-3 sched_barrier fence after the QK MFMA cluster (CK-Tile-derived).
     * Emitted by the gfx950 C twin (independent of the V schedule). */
    bool use_sched_barrier; /* False */
    int sched_barrier_mask; /* 0 */

    /* gfx950 softmax-window MFMA interleave. When on it emits a single
     * iglp_opt at the loop top (mode 0/1) or softmax_interleave_groups
     * sched_group_barrier pairs after the QK cluster (mode 2) to schedule the
     * QK/PV MFMAs into the softmax VALU window. */
    bool use_softmax_mfma_interleave; /* False */
    int softmax_interleave_mode; /* 1 */
    int softmax_interleave_groups; /* 4 */

    bool has_tile_size; /* Optional[int] None */
    int tile_size;

    int block_m_per_warp; /* 16 */
    bool use_mfma_32x32; /* False */
    bool use_mfma_32x32x8; /* False */
    bool use_transposed_qk_32x32; /* False */
    bool use_transposed_scalar_state; /* False */
    bool use_transposed_invariant_hoist; /* False */
    bool use_transposed_mask_once; /* False */
    bool use_transposed_half_local_pv; /* False */
    bool use_mfma32_skip_legacy_qreg; /* False */
    bool use_transposed_mask_limit; /* False */
    bool use_grouped_kv2_softmax; /* False */
    bool use_fast_paged_kv_desc; /* False */
    bool use_i64_kv_addr; /* False */
    bool use_early_v_schedule; /* False */
    bool use_agpr_alloc_zero; /* False */
    bool use_conflict_free_v; /* False */
    bool use_conflict_free_v_store; /* False */
    bool use_conflict_free_v_store_split; /* True  */
    bool use_conflict_free_v_ck_vlds; /* True  */
    bool use_k_single_buffer; /* False */
    bool use_k_sliced_ring; /* False */
    /* Sliced-K ring geometry, in Python dataclass field order. ring_depth is how
     * many LDS slots the ring stages K into; k_slice_hd is the head-dim width of
     * one slice, so k_groups = head_size / k_slice_hd and k_slice_hd is also the
     * K_lds row stride the QK read's LDS bank spread follows. Both are meaningful
     * only when use_k_sliced_ring is set, and both are validated there (mirrors
     * the Python __post_init__). */
    int ring_depth; /* 3  */
    int k_slice_hd; /* 32 */
    bool use_k_sliced_ldsseq; /* False */
    bool use_iglp_opt; /* False */
    bool use_qk_pv_sched_group_barrier; /* False */
    bool use_q_direct_global; /* False */
    const char* kv_cache_policy; /* "stream" */
    bool use_global_load_lds_k; /* False */
    bool use_q_major_grid; /* False */
    bool use_qblock_reverse; /* False (gfx950: longest-first query blocks) */
    /* Also write the natural-log softmax normalizer (LSE) as FP32
     * [total_q, num_query_heads] through a trailing lse_ptr param. Off emits
     * no new IR; on appends the "lse" kernel-name token. */
    bool emit_lse; /* False (Python kw_only) */
    /* gfx950 lse_layout == "head_major" (Python kw_only, default "token_major"):
     * each sequence's LSE is a [num_query_heads, q_len] block; the kernel name's
     * "lse" token becomes "lsehm". Needs emit_lse. */
    bool lse_head_major; /* False */
    /* gfx950-only (gfx942 never reads them). K_lds pad of kq_lds_pad_halves
     * halves per async-DMA slab, breaking the row-aliased bank conflict on the
     * QK K read; wired for the K single-buffer path only. */
    bool use_kq_lds_pad; /* False */
    int kq_lds_pad_halves; /* 8 */
    /* gfx950-only: split the KV loop into a mask-free full-tile phase and a
     * masked boundary phase (transposed-32x32 mask-limit path, no SW). */
    bool use_mask_phase_split; /* False */
    /* gfx942 only (the gfx950 builder ignores them, as it does the ring and
     * cfvst fields): read V / K straight from HBM in the PV / QK MFMA loops
     * instead of staging them through LDS, and split the causal KV loop into an
     * unmasked full-tile phase plus a masked boundary phase. */
    bool use_v_hbm_direct; /* False */
    bool use_k_hbm_direct; /* False */
    bool use_causal_mask_phase_split; /* False */
    /* gfx950-only mask band (gfx942 rejects a non-default band). causal_top_left
     * pins context_len = 0; right_bound is the lookahead past the diagonal
     * (0 = causal, R > 0 = R keys ahead, -1 = unbounded). */
    bool causal_top_left; /* False */
    int right_bound; /* 0 */
    /* gfx950 only (on gfx942, rocke_gfx942_attn2d_build_ctx_init rejects it).
     * Adds four kernel params, before lse_ptr. New fields go at the end:
     * inserting a field moves every later one (abi.h). */
    bool use_additive_bias; /* False */
    /* alibi_mode (Python str, "auto" = the path's pick; NULL is read as
     * "auto"). */
    const char* alibi_mode; /* NULL */
} rocke_attention_tiled_2d_spec_t;

/* Materialise every defaulted field (the dataclass defaults). The required
 * fields are zero/NULL-initialised; the caller must set them before use. */
rocke_attention_tiled_2d_spec_t rocke_attention_tiled_2d_spec_default(void);

/* ------------------------------------------------ derived @property accessors *
 *
 * Pure, IR-free; faithful ports of the dataclass @property bodies. */

/* num_queries_per_kv = num_query_heads // num_kv_heads */
int rocke_attention_tiled_2d_spec_num_queries_per_kv(const rocke_attention_tiled_2d_spec_t* s);
/* block_m = block_m_per_warp * num_warps */
int rocke_attention_tiled_2d_spec_block_m(const rocke_attention_tiled_2d_spec_t* s);
/* regs_per_lane: 16 for the 32x32 paths, else block_m_per_warp // 4 */
int rocke_attention_tiled_2d_spec_regs_per_lane(const rocke_attention_tiled_2d_spec_t* s);
/* block_q = block_m // num_queries_per_kv */
int rocke_attention_tiled_2d_spec_block_q(const rocke_attention_tiled_2d_spec_t* s);
/* tile_size_eff = tile_size if has_tile_size else block_size */
int rocke_attention_tiled_2d_spec_tile_size_eff(const rocke_attention_tiled_2d_spec_t* s);
/* n_blocks_per_tile = tile_size_eff // block_size */
int rocke_attention_tiled_2d_spec_n_blocks_per_tile(const rocke_attention_tiled_2d_spec_t* s);
/* resolved_alibi_mode of the gfx942 spec: the ALiBi mode name the body emits,
 * NULL with ALiBi off. */
const char*
    rocke_attention_tiled_2d_spec_resolved_alibi_mode(const rocke_attention_tiled_2d_spec_t* s);
/* One wave's async-DMA slab, in halves: the unit the gfx950 KQ LDS pad lays out. */
#define ROCKE_ATTENTION_KQ_PAD_SLAB_HALVES 512
/* kq_lds_pad_slab_rows: K rows per padded K_lds slab when use_kq_lds_pad is laid out
 * (bf16 K, single K slot, whole slabs tiling the KV tile, a 16-byte-aligned pad
 * width), else 0. Python: spec.kq_lds_pad_slab_rows. */
int rocke_attention_tiled_2d_spec_kq_lds_pad_slab_rows(const rocke_attention_tiled_2d_spec_t* s);
/* q_staged_in_k_lds: Q shares K_lds (not raw-fp8 K, no Q re-read, no direct-register
 * Q, and Q fits the two K slots). Python: spec.q_staged_in_k_lds. */
bool rocke_attention_tiled_2d_spec_q_staged_in_k_lds(const rocke_attention_tiled_2d_spec_t* s);
/* The refusal text when a laid-out KQ pad meets Q staged in the K slot, else NULL.
 * Python: the single-K __post_init__ check. */
const char* rocke_attention_tiled_2d_spec_kq_pad_refusal(const rocke_attention_tiled_2d_spec_t* s);
/* dtype_ir: F16 for "fp16", BF16 otherwise (returns a rocke_type_t*). */
const rocke_type_t*
    rocke_attention_tiled_2d_spec_dtype_ir(const rocke_attention_tiled_2d_spec_t* s);
/* binary_search_iters: 32 if num_seqs<=0, else max(1, ceil(log2(num_seqs+1))).
 * Exported for existing callers; the kernels derive the search at runtime. */
int rocke_attention_tiled_2d_spec_binary_search_iters(const rocke_attention_tiled_2d_spec_t* s);

/* __post_init__ validator (builder variant). Reproduces the Python validation
 * order and messages; on the first failing check it records the Python
 * ValueError text on ``b`` (ROCKE_ERR_VALUE) and returns false. Returns true when
 * the spec is accepted. A dead/NULL builder is a false no-op. */
bool rocke_attention_tiled_2d_spec_validate(rocke_ir_builder_t* b,
                                            const rocke_attention_tiled_2d_spec_t* s);

/* ----------------------------------------------- config-from-spec (build head) *
 *
 * The pile of ALL-CAPS config constants the build function derives from the
 * spec before any IR is emitted (HD/T/BS/BLOCK_M/... plus the umbrella
 * predicates and byte-stride helpers). Faithful port of that block. */
typedef struct rocke_unified_attention_2d_tiled_config
{
    int HD; /* spec.head_size */
    int T; /* spec.tile_size_eff */
    int BS; /* spec.block_size */
    int N_BLOCKS_PER_TILE; /* spec.n_blocks_per_tile */
    int BLOCK_M; /* spec.block_m */
    int BLOCK_Q; /* spec.block_q */
    int NQK; /* spec.num_queries_per_kv */
    int NUM_KV; /* spec.num_kv_heads */
    int NUM_QH; /* spec.num_query_heads */
    int SLIDING_WINDOW; /* spec.sliding_window */
    bool USE_SOFTCAP; /* spec.has_softcap */
    bool USE_SINKS; /* spec.use_sinks */
    bool USE_ALIBI; /* spec.use_alibi */
    bool USE_QQ_BIAS; /* spec.use_qq_bias */

    /* fp8 K/V cache predicates */
    bool KV_FP8; /* kv_storage_dtype == "fp8e4m3" */
    bool FP8_MFMA_QK; /* KV_FP8 && use_fp8_mfma_qk */
    bool FP8_MFMA_PV; /* KV_FP8 && use_fp8_mfma_pv */
    bool FP8_NATIVE_QK; /* always False (documented dead path) */
    int KV_BYTES; /* 1 if KV_FP8 else 2 */

    /* 32x32 umbrella predicates */
    bool USE_MFMA_32X32X8; /* spec.use_mfma_32x32x8 */
    bool USE_MFMA_32X32; /* spec.use_mfma_32x32 || USE_MFMA_32X32X8 */

    bool REGISTER_PV; /* spec.use_register_pv */
    bool TRANSPOSED_QK_32X32;
    bool CONFLICT_FREE_V;
    bool CONFLICT_FREE_V_STORE;
    bool K_SINGLE_BUF;

    /* the selected element dtype (F16/BF16) and the KV io dtype */
    const rocke_type_t* dtype; /* F16 / BF16 */
    const rocke_type_t* kv_io_dtype; /* FP8E4M3 if KV_FP8 else dtype */
} rocke_unified_attention_2d_tiled_config_t;

/* Faithful port of the build_unified_attention_2d_tiled config-derivation head.
 *
 * Validates the spec (must pass rocke_attention_tiled_2d_spec_validate),
 * dtype-gates ("fp16"/"bf16" only -> Python NotImplementedError on others),
 * and fills *out with the derived constants. Returns true on success; on the
 * Python ValueError/NotImplementedError paths it records the message on ``b``
 * and returns false (leaving *out unspecified). */
bool rocke_unified_attention_2d_tiled_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_attention_tiled_2d_spec_t* spec,
    rocke_unified_attention_2d_tiled_config_t* out);

/* --------------------------------------------------------- kernel build *
 *
 * build_unified_attention_2d_tiled(spec, arch="gfx942") analogue: the full
 * kernel emitter (see rocke/instance_gfx942_attention_tiled_2d.h). ``arch``
 * NULL == the Python default "gfx942". */
rocke_kernel_def_t* rocke_build_unified_attention_2d_tiled_scalar(
    rocke_ir_builder_t* b, const rocke_attention_tiled_2d_spec_t* spec, const char* arch);

/* ----------------------------------------------------- 32x32 C helpers *
 *
 * _mfma_32x32_c_row(b, lane, elem_idx): MFMA-local output row for a 32x32x16 C
 * element ``elem_idx`` (0..15). Drives CK Tile's C-warp distribution
 * (_C32_DIST.calculate_x) with ys=[elem_idx//4, elem_idx%4], ps=[[lane//32,
 * lane%32]] and returns the row X-coord. ``elem_idx`` outside 0..15 is a Python
 * ValueError: the builder records ROCKE_ERR_VALUE and the call returns NULL. */
rocke_value_t* rocke__mfma_32x32_c_row(rocke_ir_builder_t* b, rocke_value_t* lane, int elem_idx);

/* _mfma_32x32_c_col(b, lane, n_tile32=0): MFMA-local output col for 32x32x16 C
 * elements in N-tile ``n_tile32``. Drives _C32_DIST.calculate_x with ys=[0,0],
 * ps=[[lane//32, lane%32]] and returns the col X-coord; when n_tile32 != 0,
 * ``n_tile32*32`` is added on top. Returns NULL on a builder error. */
rocke_value_t* rocke__mfma_32x32_c_col(rocke_ir_builder_t* b, rocke_value_t* lane, int n_tile32);

/* Re-entrancy reset for the lazily-built _C32_DIST cache. The cache holds a
 * tile distribution arena-allocated off a build's IRBuilder; that builder is
 * freed at the end of the build, so the cached pointer dangles. Call this at the
 * start of every tiled-attention build entry (gfx942 + gfx950) so a fresh build
 * rebuilds the distribution against its own arena instead of reading freed
 * memory. Safe to call when nothing is cached (no-op). */
void rocke_attn2d_c32_dist_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_HELPER_ROCKE_INSTANCES_GFX942_ATTENTION_TILED_2D_H */
