/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gfx950_attention_tiled_3d_internal.h -- PRIVATE shared state +
 * phase-function contract for the C99 port of the gfx950 WIDE-K tiled split-KV
 * 3D attention kernels (library/kernels/gfx950/attention_tiled_3d.py):
 *
 *   build_unified_attention_3d_tiled       lines 253-950   (segment kernel)
 *   build_unified_attention_reduce_tiled   lines 985-1164  (reduce kernel)
 *   _mfma_16x16_c_row(b, lane, reg)        lines 81-96     (C-accum row decode)
 *   plus the closured load issuers threaded inside the segment body:
 *     _issue_paged_tile / _tile_page_ids             (4-DWORD async DMA, page ids)
 *     _issue_fp8_dequant_loads             lines 645-701   (fp8 -> dtype -> LDS)
 *     _issue_k / _issue_v                  lines 703-713   (dispatch by KV mode)
 *
 * WHY THIS HEADER EXISTS. Same rationale as the gfx942 3D internal header: the
 * segment builder is one long body that (a) declares ~21 params in a load-bearing
 * AITER-order (segm_* workspace ptrs FIRST), (b) computes a prologue stack of
 * grid ids / binary-search seq-idx / cu_q bounds / kv geometry / SSA constants /
 * LDS allocs / paged-KV descriptor / TransposeLdsReader bind, (c) closes over a
 * pile of geometry + the K/V LDS bases + the paged-KV descriptor inside the load
 * issuers (_issue_paged_tile / _issue_fp8_dequant_loads + the
 * _issue_k/_issue_v dispatchers), (d) runs the online-softmax scf.for over
 * [tile_start, tile_end) threading those closures + the bound PV transpose
 * reader, and (e) emits the early-out neutral-fill block + the guarded
 * segment-workspace epilogue.
 *
 * In C there is no closure capture. Each Python closure / phase becomes a free
 * function taking a POINTER to one shared context struct,
 * rocke_gfx950_attention_tiled_3d_build_ctx_t, which holds EXACTLY the set of
 * compile-time geometry + SSA Values + descriptors + LDS handles those closures
 * and the loop body share. The glue driver zero-inits a ctx, populates
 * spec/config + ABI params + prologue in Python order, then calls the phase
 * functions in Python execution order. The reduce kernel is small and self-
 * contained; it reuses the same ctx (its own field subset) so the driver and
 * lower-convenience have one ctx type.
 *
 * GFX950-SPECIFIC DELTAS vs the gfx942 3D internal ctx (the only divergences):
 *   - Transposed QK: the QK loop computes S^T = K Q^T with mfma_16x16x32
 *     (QK_K_STEP fixed 32), so each lane owns one query row (lane % 16) and
 *     the online softmax keeps one (m, l) per lane. P stays in registers as
 *     the B operand of O^T = V^T P^T (mfma_16x16x16, one 16-token block per
 *     MFMA); there is no P LDS tile.
 *   - PV transpose-read state: a bound TransposeLdsReader (K=16) (pv_tr_reader)
 *     + cached tr_col_lane; the PV A operand (V^T) is read via one
 *     ds_read_tr16_b64 per MFMA. gfx942 instead carries _strided_v_b_operand.
 *   - async feed: HALVES_PER_LANE = ASYNC_LDS_DWORDS(4) * 2 = 8; there is NO
 *     wide-b128 sync path (no WIDE_* fields).
 *   - KV-loop invariant hoist: qp_r / qh_r / row_ok / causal_lim are
 *     the lane's query-row quantities that do not change across tiles; they are
 *     emitted once before the scf.for and cached in ctx->row_* (mirrors
 *     the 2D kernel's hoist_* block and the Python PR that applied the same
 *     LICM to attention_tiled_3d.py). ALiBi slope loads are also hoisted.
 *
 * CONTRACT STABILITY (bucket note). This is the ONE shared surface every
 * body-implementing .c binds to. It is DESIGNED TO BE COMPLETE: every
 * local/shared/closured variable the Python body passes around is a field here.
 * A body agent implementing a phase MUST read/write only ctx fields and call the
 * prototypes below WITHOUT editing this header. A genuinely missing value is a
 * header design bug to fix once, deliberately, not patch per-phase.
 *
 *   Naming: ctx fields mirror the Python local names 1:1 (Python `cu_q_start` ->
 *   `ctx->cu_q_start`; Python `qk_scale` -> `ctx->qk_scale`). The all-caps
 *   compile-time config constants keep their Python ALL-CAPS names. Phase
 *   functions mirror the Python closure / build-fn names with the
 *   `rocke_gfx950_attention_tiled_3d_` prefix.
 *
 * WIDE-K MFMA DISPATCH. mfma_16x16x32_for_dtype / mfma_16x16x16_for_dtype /
 * warp_xor_reduce_max are rocke.helpers.attention symbols. The 16x16x16 +
 * wave64 reductions + softcap + binary-search ports live in
 * helper_helper_rocke.helpers.attention.h; warp_xor_reduce_sum +
 * dequant_fp8x8_to_dtype in helper_rocke.helpers.attention.h. The wide-K
 * mfma_16x16x32_for_dtype and warp_xor_reduce_max dispatchers are threaded via
 * those same modules (and resolved against the mfma_atom catalog + ds_read_tr /
 * warp_shuffle_xor ir.h ops); a body .c includes the helper headers below and
 * the ir.h builder ops directly. If a wide-K dispatcher proves to need its own
 * declared entry point, add it here once (header design bug), do not inline it
 * per-phase.
 *
 * THIS HEADER EMITS NO IR AND DECLARES NO PUBLIC API. It is included only by the
 * instance_gfx950_attention_tiled_3d_*.c translation units. Public callers use
 * rocke/instance_gfx950_attention_tiled_3d.h.
 */
#ifndef ROCKE_INSTANCE_GFX950_ATTENTION_TILED_3D_INTERNAL_H
#define ROCKE_INSTANCE_GFX950_ATTENTION_TILED_3D_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/arena.h"
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom_t, mfma_atom catalog  */
#include "rocke/helper_rocke.helpers.distribution.h" /* rocke_tile_distribution_t             */
#include "rocke/helper_rocke.helpers.layouts.h" /* rocke_transpose_lds_reader_t (PV read)*/
#include "rocke/helper_rocke.helpers.transforms.h" /* rocke_tensor_descriptor_t             */
#include "rocke/instance_attention_additive_bias_internal.h"
#include "rocke/instance_attention_strided_kv_internal.h"
#include "rocke/instance_attention_tiled_common_internal.h" /* KvLdsSwizzle */
#include "rocke/instance_gfx950_attention_tiled_3d.h"
#include "rocke/ir.h"
/* apply_softcap_log2, binary_search_seq_idx, wave64_reduce_max/sum (+ the wide-K
 * / narrow mfma_16x16x16_for_dtype dispatch surface). */
#include "rocke/helper_helper_rocke.helpers.attention.h"
/* warp_xor_reduce_sum, dequant_fp8x8_to_dtype (the ONE new helper), masks. */
#include "rocke/helper_rocke.helpers.attention.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================ *
 * Which kernel a ctx is being populated for.
 * ============================================================ */
typedef enum rocke_gfx950_attn_tiled_3d_kind
{
    ROCKE_GFX950_ATTN_TILED_3D_SEGMENT = 0, /* build_unified_attention_3d_tiled     */
    ROCKE_GFX950_ATTN_TILED_3D_REDUCE /* build_unified_attention_reduce_tiled */
} rocke_gfx950_attn_tiled_3d_kind_t;

/* ===================================================================== *
 *  Compile-time config (Python ALL-CAPS locals derived from the spec).
 *
 *  All host-side ints; NO IR. Faithful port of the config block at the head
 *  of build_unified_attention_3d_tiled (lines 274-301) plus the reduce
 *  kernel's HALFS_PER_THREAD / SEG_PER_LANE (lines 1011, 1079).
 * ===================================================================== */
typedef struct rocke_gfx950_attn_tiled_3d_config
{
    int HD; /* spec.head_size                                       */
    int T; /* spec.tile_size (== block_size)                       */
    int BS; /* spec.block_size                                      */
    int BLOCK_M; /* spec.block_m (== 16)                                 */
    int BLOCK_Q; /* spec.block_q                                         */
    int NQK; /* spec.num_queries_per_kv                              */
    int NUM_SEG; /* spec.num_segments                                    */
    int SLIDING_WINDOW; /* spec.sliding_window                                  */
    bool USE_SOFTCAP; /* spec.has_softcap                                     */
    bool USE_SINKS; /* spec.use_sinks                                       */
    bool USE_ALIBI; /* spec.use_alibi                                       */
    bool USE_QQ_BIAS; /* spec.use_qq_bias                                     */
    bool USE_ADDITIVE_BIAS; /* spec.use_additive_bias                               */
    bool KV_FP8; /* kv_storage_dtype == "fp8e4m3"                        */
    bool I64_KV_ADDR; /* spec.use_i64_kv_addr (64-bit paged-KV, caches > 2 GiB) */
    bool DECODE_GRID; /* spec.use_decode_grid (seq_idx = block_id_x, no search) */
    int KV_CACHE_BITS; /* cache_policy_from_name(spec.kv_cache_policy): the K/V copies */
    bool KV_SWZ; /* spec.use_kv_lds_swizzle                              */
    bool WAVE_PAGE_ID_LOAD; /* spec.use_wave_page_id_load (64-page id window) */
    bool TOP_LEFT; /* spec.causal_top_left (context_len = 0)              */
    int RIGHT; /* spec.right_bound (0 causal, R > 0 lookahead, -1 unbounded) */
    int KV_CHUNKS_PER_ROW; /* HD // 8: 16-byte chunks per K/V LDS row        */
    int KV_BYTES; /* 1 if KV_FP8 else 2                                   */

    /* wide-K loop trip counts (lines 293-298). */
    int QK_K_STEP; /* 32 (fixed)                                           */
    int QK_K_ITERS; /* HD // QK_K_STEP                                      */
    int QK_N_TILES; /* T // MFMA_N (also the PV MFMAs per head-dim tile)    */
    int PV_N_TILES; /* HD // MFMA_N                                         */

    int THREADS; /* 64 */

    /* ---- async / fp8 KV feed geometry (lines 565-643) ---- */
    int ASYNC_LDS_DWORDS; /* 4 (CDNA4) */
    int HALVES_PER_LANE; /* ASYNC_LDS_DWORDS * 2 == 8 */
    int KV_HALVES_PER_CALL; /* THREADS * 8 */
    int kv_calls_per_tile; /* (T*HD) // KV_HALVES_PER_CALL */
    int bytes_per_call; /* KV_HALVES_PER_CALL * 2 */
    int kv_stride_h_b; /* HD*KV_BYTES */
    int bytes_per_buf; /* T*HD*2 */
    int N_BLOCKS_PER_TILE; /* T // BS (multi-page tile when > 1) */
    bool PAGE_IDS; /* !KV_FP8: per-tile page-id loader (fp8 keeps the descriptor) */
    int tokens_per_call; /* KV_HALVES_PER_CALL // HD (PAGE_IDS only) */
    int calls_per_block; /* BS // tokens_per_call (PAGE_IDS only) */
    int fp8_elems_per_chunk; /* 8 */
    int fp8_total_chunks; /* (T*HD)//8 */
    int fp8_chunks_per_thread; /* fp8_total_chunks // THREADS */

    /* Q -> LDS feed (lines 483-484) + segment tile-range constant (515). */
    int Q_VECS_PER_ROW; /* HD // 8 */
    int Q_VECS_PER_THREAD; /* (BLOCK_M*Q_VECS_PER_ROW)//THREADS */
    int bm1_div_nqk; /* (BLOCK_M-1)//NQK */

    const rocke_type_t* dtype; /* F16 / BF16                                 */
    const rocke_type_t* kv_io_dtype; /* FP8E4M3 if KV_FP8 else dtype               */

    /* ---- reduce kernel (lines 1010-1079) ---- */
    int HALFS_PER_THREAD; /* HD // THREADS */
    int SEG_PER_LANE; /* (NUM_SEG+THREADS-1)//THREADS */
} rocke_gfx950_attn_tiled_3d_config_t;

/* Fill *out from spec (segment kernel). Validates spec + arch (gfx950 wide-K
 * gate), dtype-gates fp16/bf16, derives every constant above incl. the
 * load-feed asserts (Python asserts -> sticky error + false on violation).
 * arch NULL == "gfx950". Returns true on success. */
bool rocke_gfx950_attn_tiled_3d_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const char* arch,
    rocke_gfx950_attn_tiled_3d_config_t* out);

/* Fill *out from the reduce spec (HD/NUM_SEG/NUM_QH/dtype/THREADS/
 * HALFS_PER_THREAD/SEG_PER_LANE). arch is accepted but ignored (arch-neutral).
 * Asserts HALFS_PER_THREAD*THREADS == HD (line 1012). Returns true on success. */
bool rocke_gfx950_attn_tiled_3d_reduce_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    rocke_gfx950_attn_tiled_3d_config_t* out);

/* ===================================================================== *
 *  rocke_gfx950_attention_tiled_3d_build_ctx_t
 *
 *  Single shared state. Every Value / descriptor / LDS handle the Python
 *  body + its closures pass around. Grouped by the Python prologue phases.
 * ===================================================================== */
typedef struct rocke_gfx950_attention_tiled_3d_build_ctx
{
    bool strided_kv;
    rocke_additive_bias_params_t additive_bias; /* set only when USE_ADDITIVE_BIAS */
    rocke_strided_kv_params_t k_strides;
    rocke_strided_kv_params_t v_strides;
    /* ---------- inputs / configuration ---------- */
    rocke_ir_builder_t* b; /* the IRBuilder (Python `b`)           */
    rocke_gfx950_attn_tiled_3d_kind_t kind; /* segment or reduce                    */
    const rocke_unified_attention_3d_tiled_spec_t* spec; /* segment spec     */
    const rocke_unified_attention_reduce_tiled_spec_t* reduce_spec; /* reduce spec  */
    rocke_gfx950_attn_tiled_3d_config_t cfg; /* derived compile-time config          */
    rocke_kernel_def_t* kernel; /* == b->kernel; returned by the driver */

    /* C-accumulator warp distribution for the 16x16x16 atom (_C16_DIST, lines
     * 76-78). Built once (make_static_tile_distribution of
     * make_c_warp_dstr_encoding(MfmaAtom.f16_16x16x16())); read by
     * _mfma_16x16_c_row. The C layout is dtype-independent so the f16 atom drives
     * it for both fp16 and bf16. */
    const rocke_tile_distribution_t* C16_DIST;

    /* ========================= SEGMENT KERNEL ========================= */

    /* ---------- params (lines 310-358, AITER order: segm_* FIRST) ---------- */
    rocke_value_t* segm_output_ptr; /* F32* writeonly align16                      */
    rocke_value_t* segm_max_ptr; /* F32* writeonly align4                       */
    rocke_value_t* segm_expsum_ptr; /* F32* writeonly align4                       */
    rocke_value_t* query; /* dtype* readonly                             */
    rocke_value_t* key; /* kv_io_dtype* readonly                       */
    rocke_value_t* value; /* kv_io_dtype* readonly                       */
    rocke_value_t* sinks; /* dtype* readonly                             */
    rocke_value_t* block_tables; /* I32* readonly                               */
    rocke_value_t* seq_lens; /* I32* readonly                               */
    rocke_value_t* alibi_slopes_ptr; /* F32* readonly                               */
    rocke_value_t* qq_bias_ptr; /* F32* readonly                               */
    rocke_value_t* cu_q; /* I32* readonly (query_start_len_ptr)         */
    rocke_value_t* scale_p; /* F32 scale                                   */
    rocke_value_t* k_scale_p; /* F32 k_scale                                 */
    rocke_value_t* v_scale_p; /* F32 v_scale                                 */
    rocke_value_t* softcap_p; /* F32 softcap                                 */
    rocke_value_t* num_seqs_p; /* I32 num_seqs                                */
    rocke_value_t* bt_stride_p; /* I32 block_table_stride                      */
    rocke_value_t* qq_bias_stride0_p; /* I32 qq_bias_stride0                         */
    /* RUNTIME_KERNARG_FIELDS params, in declaration order. */
    rocke_value_t* num_qh_p; /* I32 num_query_heads                          */
    rocke_value_t* num_kv_p; /* I32 num_kv_heads                             */
    rocke_value_t* sliding_window_p; /* I32 sliding_window                        */

    /* ---------- grid ids + thread (lines 360-363) ---------- */
    rocke_value_t* q_block_global_idx; /* block_id_x()                              */
    rocke_value_t* kv_head_idx; /* block_id_y()                              */
    rocke_value_t* seg_idx; /* block_id_z()                              */
    rocke_value_t* tid; /* thread_id_x()                             */

    /* ---------- per-sequence geometry (lines 365-386) ---------- */
    rocke_value_t* seq_idx; /* binary_search_seq_idx(...)                */
    rocke_value_t* cu_q_start; /* cu_q[seq_idx]                             */
    rocke_value_t* cu_q_stop; /* cu_q[seq_idx+1]                           */
    rocke_value_t* cur_batch_q_len; /* cu_q_stop - cu_q_start                    */
    rocke_value_t* q_block_start_idx; /* cu_q_start//BLOCK_Q + seq_idx             */
    rocke_value_t* q_block_local_idx; /* q_block_global_idx - q_block_start_idx    */
    rocke_value_t* seq_len; /* seq_lens[seq_idx]                         */
    rocke_value_t* context_len; /* seq_len - cur_batch_q_len                 */
    rocke_value_t* qb_start_pos; /* q_block_local_idx * BLOCK_Q               */
    rocke_value_t* tps; /* tiles_per_segment = cdiv(seq_len,NUM_SEG*T)*/
    rocke_value_t* seg_start_tile_pos; /* seg_idx*tps*T (line 415)                  */

    /* ---------- per-segment tile range (lines 515-523) ---------- */
    rocke_value_t* max_seq_prefix_len; /* min(context_len+qb_start_pos+bm1+1, seq_len)*/
    rocke_value_t* num_tiles; /* cdiv(max_seq_prefix_len, T)               */
    rocke_value_t* tile_start; /* seg_idx*tps                               */
    rocke_value_t* tile_end; /* min((seg_idx+1)*tps, num_tiles)           */

    /* ---------- SSA constants (lines 474-480) ---------- */
    rocke_value_t* neg_inf; /* const_f32(-inf)                           */
    rocke_value_t* zero_f; /* const_f32(0.0)                            */
    rocke_value_t* one_f; /* const_f32(1.0)                            */
    rocke_value_t* rcp_ln2; /* const_f32(1.4426950408889634)             */
    rocke_value_t* qk_scale; /* scale_p * rcp_ln2                         */
    rocke_value_t* sw_const; /* the sliding_window kernarg               */
    rocke_value_t* z8; /* zero_vec(dtype, 8)                        */

    /* ---------- lane decode (lines 533-534) ---------- */
    rocke_value_t* lane_rg; /* tid // 16                                 */
    rocke_value_t* lane_col; /* tid % 16                                  */

    /* ---------- PV transpose-read state (gfx950-only, lines 471-472) ---------- *
     * TransposeLdsReader(K=16, M=16).bind(b, tid) + its cached col. The
     * loop body calls pv_tr_reader->row(b, k_offset, read) and reads
     * pv_tr_reader->col (== tr_col_lane). */
    rocke_bound_transpose_lds_reader_t* pv_tr_reader;
    rocke_value_t* tr_col_lane; /* pv_tr_reader.col                          */

    /* ---------- descriptors (lines 399-413, 593-601) ---------- */
    rocke_tensor_descriptor_t* ml_desc; /* segm_ml (token, head, seg)          */
    rocke_tensor_descriptor_t* seg_acc_desc; /* segm_output (token, head, seg, dim)  */
    rocke_tensor_descriptor_t* q_desc; /* Q (token, head, dim)                 */
    rocke_tensor_descriptor_t* paged_kv_desc; /* paged_kv_bytes + indirect/unmerge    */

    /* ---------- LDS allocations (lines 464-467) ---------- */
    rocke_value_t* Q_lds; /* [BLOCK_M, HD]                             */
    rocke_value_t* K_lds; /* [2, T, HD]                                */
    rocke_value_t* V_lds; /* [1, T, HD]                                */

    /* ---------- async DMA infra (lines 565-585) ---------- */
    rocke_value_t* big_bytes; /* const_i32(0x7FFF0000)                     */
    rocke_value_t* key_rsrc; /* buffer_rsrc(key, big_bytes)               */
    rocke_value_t* value_rsrc; /* buffer_rsrc(value, big_bytes)             */
    rocke_value_t* lane_half_base; /* tid * 8                                   */
    rocke_value_t* K_lds_addr; /* smem_addr_of(K_lds)                       */
    rocke_value_t* V_lds_addr; /* smem_addr_of(V_lds)                       */
    rocke_value_t* zero_soff; /* const_i32(0)                              */
    rocke_value_t* seq_base; /* seq_idx * bt_stride_p                     */
    rocke_value_t* seq_pages; /* cdiv(seq_len, BS): live pages (page-id guard)  */
    rocke_value_t* lane_tok; /* page-id loader: the lane's row within a copy */
    /* Per-lane byte offset within a page (PAGE_IDS), indexed by the call's
     * swizzle phase / tokens_per_call (only [0] without KV_SWZ). The phase
     * count is HD * HD / 4096 <= 16 (HD <= 256). */
    rocke_value_t* lane_within_b[16];
    rocke_value_t* first_page_ids[8]; /* tile_start's page ids (PAGE_IDS; N <= 8) */
    rocke_value_t* seg_first_page; /* tile_start * N_BLOCKS_PER_TILE (WAVE_PAGE_ID_LOAD) */
    rocke_value_t* first_page_id_window; /* the first 64-page id window (WAVE_PAGE_ID_LOAD) */
    /* K/V byte strides; they scale with the runtime kv head count. */
    rocke_value_t* kv_stride_tok_b; /* num_kv_p * HD * KV_BYTES                  */
    rocke_value_t* kv_stride_blk_b; /* kv_stride_tok_b * BS                      */
    rocke_value_t* kv_block_bytes_c; /* kv_stride_blk_b: 1-block buffer bound (i64 path) */
    /* Each call's token offset within a page (PAGE_IDS), indexed by
     * tok0 / tokens_per_call; [0] stays NULL (no offset). */
    rocke_value_t* call_tok_b[64];
    rocke_value_t* kv_stride_blk_i64; /* zext(kv_stride_blk_b) (PAGE_IDS && I64_KV_ADDR) */

    /* ---------- online-softmax loop init carry (lines 536-562, 717-718) ---------- *
     * m_init: the lane's query row (l starts at one_f). acc_inits: PV_N_TILES
     * entries. cur_buf_init = 0. The body-implementing .c sizes the acc arrays
     * from cfg.PV_N_TILES; this fixed-cap holds the legal max (HD=256 ->
     * PV_N_TILES = 16). The sinks path conditions m_init on seg_idx==0. */
    rocke_value_t* m_init;
    rocke_value_t* acc_inits[16]; /* PV_N_TILES <= 16                          */
    rocke_value_t* cur_buf_init; /* const_i32(0)                              */

    /* ---------- KV-loop invariant hoist (before scf.for, lines 772-810) ---------- *
     * The lane's query-row quantities, constant across all KV tiles. Emitted
     * once before the loop and read by the loop body (alibi/mask section) and
     * the epilogue. row_alibi is only populated when cfg.USE_ALIBI. */
    rocke_value_t* row_qp;
    rocke_value_t* row_qh;
    rocke_value_t* row_ok;
    rocke_value_t* row_causal_lim;
    rocke_value_t* row_alibi; /* NULL when USE_ALIBI is false              */

    /* ---------- loop results (epilogue inputs, lines 901-904) ---------- */
    rocke_value_t* m_final;
    rocke_value_t* l_final;
    rocke_value_t* acc_final[16]; /* PV_N_TILES <= 16                          */

    /* ========================= REDUCE KERNEL ========================= */

    /* ---------- params (lines 1019-1027) ---------- */
    rocke_value_t* out; /* dtype* writeonly                          */
    rocke_value_t* seg_out; /* F32* readonly (segm_output)               */
    rocke_value_t* seg_max; /* F32* readonly                             */
    rocke_value_t* seg_l; /* F32* readonly (segm_expsum)               */
    rocke_value_t* red_seq_lens; /* I32* readonly (_seq_lens, unused body)    */
    rocke_value_t* red_lse; /* F32* noalias writeonly (lse_ptr); NULL unless emit_lse */

    /* ---------- grid ids (lines 1029-1031) ---------- */
    rocke_value_t* q_token; /* block_id_x()                              */
    rocke_value_t* q_head; /* block_id_y()                              */
    /* (reduce tid reuses ctx->tid) */

    /* ---------- reduce descriptors (lines 1042-1056) ---------- */
    rocke_tensor_descriptor_t* ml_desc_red; /* segm_ml                         */
    rocke_tensor_descriptor_t* seg_acc_desc_red; /* segm_output                     */
    rocke_tensor_descriptor_t* out_desc_red; /* out (token, head, dim)          */

    /* ---------- reduce state (lines 1061-1132) ---------- */
    rocke_value_t* base_ml; /* ml_desc_red.offset(q_token,q_head,0)      */
    rocke_value_t* factor_lds; /* smem_alloc_f32([NUM_SEG])                 */
    bool use_readlane_factor; /* use_scalar_reduce && SEG_PER_LANE == 1     */
    rocke_value_t* factor_reg; /* per-lane factor VGPR when readlane-factored*/
    rocke_value_t* overall_max; /* wave64_reduce_max(local_max)              */
    rocke_value_t* overall_expsum; /* wave64_reduce_sum(local_den)              */
    rocke_value_t* inv_l; /* safe reciprocal of overall_expsum         */
} rocke_gfx950_attention_tiled_3d_build_ctx_t;

/* Fill the shared KvLdsSwizzle view of this ctx (no IR). */
static inline rocke_attn_tiled_kv_swizzle_t rocke_gfx950_attention_tiled_3d_kv_swizzle(
    const rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx)
{
    rocke_attn_tiled_kv_swizzle_t s;
    s.b = ctx->b;
    s.HD = ctx->cfg.HD;
    s.swizzle = ctx->cfg.KV_SWZ;
    s.chunks_per_row = ctx->cfg.KV_CHUNKS_PER_ROW;
    return s;
}

/* ============================================================ *
 * Shared host-side helper (no IR)
 * ============================================================ */

/* Zero-init the ctx, copy the spec slice + derive cfg + build C16_DIST. On a
 * validation/dtype/arch failure sets b's sticky error and returns false. `kind`
 * picks which spec pointer is consulted (the other stays NULL). arch NULL ==
 * "gfx950". */
bool rocke_gfx950_attention_tiled_3d_ctx_init(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
    rocke_ir_builder_t* b,
    rocke_gfx950_attn_tiled_3d_kind_t kind,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const rocke_unified_attention_reduce_tiled_spec_t* reduce_spec,
    const char* arch);

/* ============================================================ *
 * Inner IR helpers (Python module-level / nested closures)
 * ============================================================ */

/* _mfma_16x16_c_row(b, lane, reg) (lines 81-96): MFMA-local output row for a
 * 16x16 C element reg (0..3). Drives ctx->C16_DIST.calculate_x with
 * ys=[0, reg], ps=[[lane//16, lane%16]] and returns the row X-coord. reg
 * outside 0..3 is a Python ValueError -> ckc::Error (ROCKE_ERR_VALUE), recorded
 * on b by the segment build's ckc::guard_builder boundary. */
rocke_value_t* rocke_gfx950_attention_tiled_3d_mfma_16x16_c_row(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* lane, int reg);

/* The three KV load issuers (closures over the descriptor + LDS bases). Each
 * takes the tile-index + double-buffer-index Values. _issue_k/_issue_v dispatch
 * by KV mode (fp8 sync dequant vs 4-DWORD async). is_value selects K vs V via
 * the ctx K/V handles + the K/V scale (fp8 path). */
/* page_ids: the tile's N_BLOCKS_PER_TILE wave-uniform page ids (cfg.PAGE_IDS,
 * fp16/bf16), else NULL (fp8 sync loader). */
/* _kv_col(row, col): LDS column of K/V element (row, col); its 16-byte chunk
 * is permuted by the row under KV_SWZ (col itself otherwise). */
rocke_value_t* rocke_gfx950_attention_tiled_3d_kv_col(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* row, rocke_value_t* col);

/* _kv_src_linear(linear_half): the source element an async copy lane fetches
 * for its LDS position (the chunk permuted under KV_SWZ; linear_half itself
 * otherwise). */
rocke_value_t*
    rocke_gfx950_attention_tiled_3d_kv_src_linear(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                                  rocke_value_t* linear_half);

/* _load_page_id_window(rel_page): lane l loads the id of the segment's page
 * rel_page + l (0 past the sequence's last page). */
rocke_value_t* rocke_gfx950_attention_tiled_3d_load_page_id_window(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* rel_page);

/* _window_tile_ids(page_id_window, kv_tile_idx): the tile's page ids, read from
 * the window with v_readlane; dead pages reuse the tile's first id. */
void rocke_gfx950_attention_tiled_3d_window_tile_ids(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* page_id_window,
    rocke_value_t* kv_tile_idx,
    rocke_value_t** out);

/* _refill_page_id_window(page_id_window, kv_tile_idx): the window for the next
 * iteration; loads a new one when tile kv_tile_idx + 2 starts it. */
rocke_value_t* rocke_gfx950_attention_tiled_3d_refill_page_id_window(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* page_id_window,
    rocke_value_t* kv_tile_idx);

/* _tile_page_ids(kv_tile_idx): the tile's page ids, one guarded block-table load
 * each, made wave-uniform; writes cfg.N_BLOCKS_PER_TILE values to out. */
void rocke_gfx950_attention_tiled_3d_tile_page_ids(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                                   rocke_value_t* kv_tile_idx,
                                                   rocke_value_t** out);
/* _issue_fp8_dequant_loads(..., lds_token): is_value selects K/V + scale; sync
 * per-thread fp8 -> cvt_pk_f32_fp8x4 -> *scale (UNFUSED fmul) -> dtype -> LDS
 * via rocke_dequant_fp8x8_to_dtype. */
void rocke_gfx950_attention_tiled_3d_issue_fp8_dequant_loads(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
    bool is_value,
    rocke_value_t* kv_tile_idx,
    rocke_value_t* buf_idx); /* lines 645-701 */
void rocke_gfx950_attention_tiled_3d_issue_k(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                             rocke_value_t* tile_idx,
                                             rocke_value_t* buf_idx,
                                             rocke_value_t* const* page_ids);
void rocke_gfx950_attention_tiled_3d_issue_v(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                             rocke_value_t* tile_idx,
                                             rocke_value_t* buf_idx,
                                             rocke_value_t* const* page_ids);

/* ============================================================ *
 * Segment-kernel phase functions (Python execution order)
 * ============================================================ */

/* Declare the ~21 params in the load-bearing AITER order (segm_* workspace ptrs
 * FIRST, lines 310-358), filling ctx->segm_output_ptr ... ctx->qq_bias_stride0_p,
 * plus the kernel attrs (max_workgroup_size, optional waves_per_eu). */
void rocke_gfx950_attention_tiled_3d_declare_params(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Prologue (lines 360-534): grid ids, binary-search seq_idx, cu_q bounds /
 * geometry, the early qb_start_pos>=q_len return guard (lines 382-383), tps /
 * descriptors / LDS allocs / pv_tr_reader bind / SSA constants / qk_scale /
 * Q->LDS feed / per-segment tile range / lane decode. Fills the corresponding
 * ctx fields. (The seg_start_tile_pos>=seq_len neutral-fill early-out is emitted
 * by rocke_..._emit_early_zero_fill, called from here in Python order at line 416.) */
void rocke_gfx950_attention_tiled_3d_emit_prologue(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Early-out neutral-fill block (lines 416-461): under seg_start_tile_pos>=seq_len,
 * write neg_inf/0 into segm_max/expsum and 0 into segm_output (m=-inf zeros the
 * reduce contribution; acc=0, l=0 stay finite), then ret(). */
void rocke_gfx950_attention_tiled_3d_emit_early_zero_fill(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Q -> LDS feed (lines 482-512): vec8 masked global loads into Q_lds, then
 * sync(). */
void rocke_gfx950_attention_tiled_3d_emit_q_to_lds(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Build the loop-carry init (m/l/acc/cur_buf, lines 536-562, 717-718), including
 * the sinks-conditioned m_inits (lines 536-549). Fills
 * ctx->m_inits/l_inits/acc_inits/cur_buf_init. Also emits the async DMA infra +
 * paged-KV descriptor and issues the first K load (_issue_k(tile_start, 0),
 * line 715). */
void rocke_gfx950_attention_tiled_3d_emit_loop_init(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Emit the async DMA infra (buffer rsrc, lds addrs, lane_half_base, seq_base) +
 * paged-KV descriptor (Python lines 564-601). Called by emit_loop_init right
 * after acc_zero so the SSA op order matches Python's single linear build. */
void rocke_gfx950_attention_tiled_3d_emit_async_infra(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* The online-softmax scf.for over [tile_start, tile_end) (lines 720-898): per-
 * iter buffer swap, s_waitcnt + sync, QK wide MFMA (16x16x32), V/next-K
 * prefetch, alibi/softcap/qq_bias + causal/prefix/sliding-window mask, online
 * (m,l) update (in-lane, then ds_swizzle xor 16 + permlane32_swap), PV MFMA
 * (16x16x16, A = V^T via ds_read_tr16_b64, B = P^T from registers), and the
 * carry yield. Stashes final (m,l,acc) into
 * ctx->m_final/l_final/acc_final. */
void rocke_gfx950_attention_tiled_3d_emit_softmax_loop(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Guarded segment-workspace epilogue: under row_ok, store each O^T tile into
 * segm_output as one 4-wide vector; under (lane // 16 == 0 && row_ok) store
 * m/l into segm_max/segm_expsum.
 * Returns the kernel (ctx->kernel == b->kernel). */
void rocke_gfx950_attention_tiled_3d_emit_epilogue(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* ============================================================ *
 * Reduce-kernel phase functions (arch-neutral)
 * ============================================================ */

/* Declare reduce params (lines 1019-1027) + grid ids + SSA constants +
 * descriptors + base_ml + factor_lds (lines 1029-1080) + kernel attrs. */
void rocke_gfx950_attention_tiled_3d_reduce_declare_and_prologue(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 1 (lines 1082-1105): per-lane partial max over the SEG_PER_LANE-strided
 * owned segments, cache (sv,in_rng,sv_safe) + seg_max/seg_l per lane-slot, then
 * wave64_reduce_max -> ctx->overall_max. (The body .c owns the per-slot caches;
 * ctx exposes the cross-pass overall_max.) */
void rocke_gfx950_attention_tiled_3d_reduce_max_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 2 (lines 1107-1132): per-lane partial expsum + per-segment factor to
 * factor_lds (in-range-guarded store), wave64_reduce_sum -> overall_expsum,
 * inv_l guard, sync(). */
void rocke_gfx950_attention_tiled_3d_reduce_combine_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 3 (lines 1134-1162): per-element scf.for accumulate over segments using
 * the cached factor_lds factor, normalize by inv_l, cast to dtype, store to out. */
void rocke_gfx950_attention_tiled_3d_reduce_normalize_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_GFX950_ATTENTION_TILED_3D_INTERNAL_H */
