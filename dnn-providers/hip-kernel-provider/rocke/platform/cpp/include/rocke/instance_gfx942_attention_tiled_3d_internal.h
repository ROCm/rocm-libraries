/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gfx942_attention_tiled_3d_internal.h -- PRIVATE shared state +
 * phase-function contract for the C99 port of the gfx942 narrow-atom tiled
 * split-KV 3D attention kernels (library/kernels/gfx942/attention_tiled_3d.py):
 *
 *   build_unified_attention_3d_tiled       lines 234-969  (segment kernel)
 *   build_unified_attention_reduce_tiled   lines 1002-1133 (reduce kernel)
 *   _mfma_16x16_c_row(b, lane, reg)        lines 79-88     (C-accum row decode)
 *   _strided_v_b_operand(k_iter, ...)      lines 886-896   (PV B reconstruction)
 *   plus the closured load issuers threaded inside the body:
 *     _issue_k_load / _issue_v_load        lines 604-632   (1-DWORD async DMA)
 *     _issue_wide_load                     lines 645-658   (opt b128 sync feed)
 *     _fp8_chunk_offsets .. _zero_fp8_v_rows_past_sequence   (fp8 -> dtype -> LDS)
 *     _issue_k / _issue_v                  lines 705-719   (dispatch by KV mode)
 *
 * WHY THIS HEADER EXISTS.
 *   build_unified_attention_3d_tiled is one long body that (a) declares ~16
 *   params in a load-bearing spec-dependent order, (b) computes a prologue stack
 *   of grid ids / binary-search seq-idx / cu_q bounds / kv geometry / SSA
 *   constants / LDS allocs / paged-KV descriptor, (c) closes over a pile of
 *   geometry + the K/V LDS bases + the paged-KV descriptor inside FOUR nested
 *   load-issuer closures (_issue_k_load / _issue_wide_load /
 *   the fp8 K/V helpers + the _issue_k/_issue_v dispatchers) and the
 *   per-N _strided_v_b_operand closure, (d) runs the online-softmax scf.for over
 *   [tile_start, tile_end) threading those closures, and (e) emits the early-out
 *   zero-fill block + the guarded segment-workspace epilogue.
 *
 *   In C there is no closure capture. The faithful port turns each Python
 *   closure / phase into a free function taking a POINTER to one shared context
 *   struct, rocke_gfx942_attention_tiled_3d_build_ctx_t, which holds EXACTLY the
 *   set of compile-time geometry + SSA Values + descriptors + LDS handles those
 *   closures and the loop body share. The glue driver zero-inits a ctx,
 *   populates spec/config + ABI params + prologue in Python order, then calls
 *   the phase functions in Python execution order. The reduce kernel is small
 *   and self-contained; it reuses the same ctx (its own field subset) so the
 *   driver and lower-convenience have one ctx type.
 *
 * CONTRACT STABILITY (bucket note).
 *   This is the ONE shared surface every body-implementing .c binds to. It is
 *   DESIGNED TO BE COMPLETE: every local/shared/closured variable the Python
 *   body passes around is a field here. A body agent implementing a phase MUST
 *   read/write only ctx fields and call the prototypes below WITHOUT editing
 *   this header. A genuinely missing value is a header design bug to fix once,
 *   deliberately, not patch per-phase.
 *
 *   Naming: ctx fields mirror the Python local names 1:1 (Python `cu_q_start` ->
 *   `ctx->cu_q_start`; Python `qk_scale` -> `ctx->qk_scale`). The all-caps
 *   compile-time config constants keep their Python ALL-CAPS names. Phase
 *   functions mirror the Python closure / build-fn names with the
 *   `rocke_gfx942_attention_tiled_3d_` prefix.
 *
 * THIS HEADER EMITS NO IR AND DECLARES NO PUBLIC API. It is included only by the
 * instance_gfx942_attention_tiled_3d_*.c translation units. Public callers use
 * rocke/instance_gfx942_attention_tiled_3d.h.
 */
#ifndef ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_INTERNAL_H
#define ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_INTERNAL_H

/* Bound of fp8_chunks_per_thread: the fp8 loader keeps a tile's loads in arrays of this size. */
#define ROCKE_GFX942_ATTN_3D_FP8_MAX_CHUNKS 64

#include <stdbool.h>
#include <stddef.h>

#include "rocke/arena.h"
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom_t                  */
#include "rocke/helper_rocke.helpers.distribution.h" /* rocke_tile_distribution_t          */
#include "rocke/helper_rocke.helpers.transforms.h" /* rocke_tensor_descriptor_t          */
#include "rocke/instance_attention_additive_bias_internal.h"
#include "rocke/instance_attention_strided_kv_internal.h"
#include "rocke/instance_attention_tiled_common_internal.h" /* KvLdsSwizzle */
#include "rocke/instance_gfx942_attention_tiled_3d.h"
#include "rocke/ir.h"
/* The five "new helper" symbols this kernel threads (already ported). */
#include "rocke/helper_helper_rocke.helpers.attention.h"
/* warp_xor_reduce_max/sum + masks. */
#include "rocke/helper_rocke.helpers.attention.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================ *
 * Which kernel a ctx is being populated for.
 * ============================================================ */
typedef enum rocke_gfx942_attn_tiled_3d_kind
{
    ROCKE_GFX942_ATTN_TILED_3D_SEGMENT = 0, /* build_unified_attention_3d_tiled     */
    ROCKE_GFX942_ATTN_TILED_3D_REDUCE /* build_unified_attention_reduce_tiled */
} rocke_gfx942_attn_tiled_3d_kind_t;

/* ===================================================================== *
 *  Compile-time config (Python ALL-CAPS locals derived from the spec).
 *
 *  All host-side ints; NO IR. Faithful port of the config block at the head
 *  of build_unified_attention_3d_tiled (lines 246-273) plus the reduce
 *  kernel's HALFS_PER_THREAD (line 1014).
 * ===================================================================== */
typedef struct rocke_gfx942_attn_tiled_3d_config
{
    int HD; /* spec.head_size                                       */
    int T; /* spec.tile_size                                      */
    int BS; /* spec.block_size                                     */
    int BLOCK_M; /* spec.block_m (== 16)                               */
    int BLOCK_Q; /* spec.block_q                                       */
    int NQK; /* spec.num_queries_per_kv                            */
    int NUM_KV; /* spec.num_kv_heads                                  */
    int NUM_QH; /* spec.num_query_heads                              */
    int NUM_SEG; /* spec.num_segments                                 */
    int SLIDING_WINDOW; /* spec.sliding_window                               */
    bool USE_SOFTCAP; /* spec.has_softcap                                   */
    bool USE_SINKS; /* spec.use_sinks                                     */
    bool USE_ALIBI; /* spec.use_alibi                                     */
    bool USE_QQ_BIAS; /* spec.use_qq_bias                                  */
    bool USE_ADDITIVE_BIAS; /* spec.use_additive_bias                            */
    bool KV_FP8; /* kv_storage_dtype == "fp8e4m3"                     */
    int KV_BYTES; /* 1 if KV_FP8 else 2                                */

    /* narrow-atom loop trip counts (lines 266-271) */
    int QK_K_STEP; /* 16 */
    int PV_K_STEP; /* 16 */
    int QK_K_ITERS; /* HD // QK_K_STEP */
    int QK_N_TILES; /* T // MFMA_N */
    int PV_K_ITERS; /* T // PV_K_STEP */
    int PV_N_TILES; /* HD // MFMA_N */
    bool Q_IN_V_SLOT; /* HD == 192 && T >= BLOCK_M: stage Q through V_lds */

    int THREADS; /* 64 */

    /* ---- async / wide / fp8 KV feed geometry (lines 549-667) ---- */
    int ASYNC_LDS_DWORDS; /* 1 */
    int HALVES_PER_LANE; /* ASYNC_LDS_DWORDS * 2 */
    int KV_HALVES_PER_CALL; /* THREADS * HALVES_PER_LANE */
    int kv_calls_per_tile; /* (T*HD) // KV_HALVES_PER_CALL */
    int bytes_per_call; /* KV_HALVES_PER_CALL * 2 */
    int kv_stride_blk_b; /* BS*NUM_KV*HD*KV_BYTES */
    int kv_stride_tok_b; /* NUM_KV*HD*KV_BYTES */
    int kv_stride_h_b; /* HD*KV_BYTES */
    int bytes_per_buf; /* T*HD*2 */
    int WIDE_ELEMS; /* 8 */
    bool WIDE_OK; /* (T*HD) % (THREADS*WIDE_ELEMS) == 0 */
    int wide_chunks_per_thread;
    int fp8_elems_per_chunk; /* 8 */
    int fp8_total_chunks; /* (T*HD)//8 */
    int fp8_chunks_per_thread; /* fp8_total_chunks // THREADS */
    bool WIDE_KV; /* use_wide_kv_load && !KV_FP8 && WIDE_OK */
    int KV_CACHE_BITS; /* cache_policy_from_name(spec.kv_cache_policy): the async K/V copies */
    bool KV_SWZ; /* spec.use_kv_lds_swizzle                              */
    int KV_CHUNKS_PER_ROW; /* HD / 8: 16-byte chunks per K/V LDS row        */
    bool WAVE_PAGE_ID_LOAD; /* spec.use_wave_page_id_load (64-page id window) */
    int TILES_PER_PAGE; /* BS / T (tiles never straddle pages)               */
    bool KV_STREAM; /* kv_cache_policy == "stream": the wide K/V loads are non-temporal */
    bool DECODE_GRID; /* spec.use_decode_grid (seq_idx = block_id_x, no search) */

    /* Q -> LDS feed (lines 438-439) */
    int Q_VECS_PER_ROW; /* HD // 8 */
    int Q_VECS_PER_THREAD; /* (BLOCK_M*Q_VECS_PER_ROW)//THREADS */
    int bm1_div_nqk; /* (BLOCK_M-1)//NQK */

    const rocke_type_t* dtype; /* F16 / BF16                                 */
    const rocke_type_t* kv_io_dtype; /* FP8E4M3 if KV_FP8 else dtype               */

    /* ---- reduce kernel (lines 1013-1057) ---- */
    int HALFS_PER_THREAD; /* HD // THREADS */
    int SEG_PER_LANE; /* (NUM_SEG+THREADS-1)//THREADS */
} rocke_gfx942_attn_tiled_3d_config_t;

/* Fill *out from spec (segment kernel). Validates spec + arch, dtype-gates
 * fp16/bf16, and derives every constant above incl. the load-feed asserts
 * (Python asserts -> sticky error + false on violation). arch NULL == "gfx942".
 * Returns true on success. */
bool rocke_gfx942_attn_tiled_3d_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const char* arch,
    rocke_gfx942_attn_tiled_3d_config_t* out);

/* Fill *out from the reduce spec (HD/NUM_SEG/NUM_QH/dtype/THREADS/
 * HALFS_PER_THREAD/SEG_PER_LANE). arch is accepted but ignored (arch-neutral).
 * Asserts HALFS_PER_THREAD*THREADS == HD (line 1015). Returns true on success. */
bool rocke_gfx942_attn_tiled_3d_reduce_config_from_spec(
    rocke_ir_builder_t* b,
    const rocke_unified_attention_reduce_tiled_spec_t* spec,
    rocke_gfx942_attn_tiled_3d_config_t* out);

/* ===================================================================== *
 *  rocke_gfx942_attention_tiled_3d_build_ctx_t
 *
 *  Single shared state. Every Value / descriptor / LDS handle the Python
 *  body + its closures pass around. Grouped by the Python prologue phases.
 * ===================================================================== */
typedef struct rocke_gfx942_attention_tiled_3d_build_ctx
{
    bool strided_kv;
    rocke_additive_bias_params_t additive_bias; /* set only when USE_ADDITIVE_BIAS */
    rocke_strided_kv_params_t k_strides;
    rocke_strided_kv_params_t v_strides;
    /* ---------- inputs / configuration ---------- */
    rocke_ir_builder_t* b; /* the IRBuilder (Python `b`)           */
    rocke_gfx942_attn_tiled_3d_kind_t kind; /* segment or reduce                    */
    const rocke_unified_attention_3d_tiled_spec_t* spec; /* segment spec     */
    const rocke_unified_attention_reduce_tiled_spec_t* reduce_spec; /* reduce spec  */
    rocke_gfx942_attn_tiled_3d_config_t cfg; /* derived compile-time config          */
    rocke_kernel_def_t* kernel; /* == b->kernel; returned by the driver */

    /* C-accumulator warp distribution for the 16x16x16 atom (_C16_DIST, line 74).
     * Built once (make_static_tile_distribution of make_c_warp_dstr_encoding(
     * MfmaAtom.f16_16x16x16())); read by _mfma_16x16_c_row. */
    const rocke_tile_distribution_t* C16_DIST;

    /* ========================= SEGMENT KERNEL ========================= */

    /* ---------- params (lines 281-329, load-bearing order) ---------- */
    rocke_value_t* segm_output_ptr; /* F32* writeonly                              */
    rocke_value_t* segm_max_ptr; /* F32* writeonly                              */
    rocke_value_t* segm_expsum_ptr; /* F32* writeonly                              */
    rocke_value_t* query; /* dtype* readonly                             */
    rocke_value_t* key; /* kv_io_dtype* readonly                       */
    rocke_value_t* value; /* kv_io_dtype* readonly                       */
    rocke_value_t* sinks; /* dtype* readonly                             */
    rocke_value_t* block_tables; /* I32* readonly                               */
    rocke_value_t* seq_lens; /* I32* readonly                               */
    rocke_value_t* alibi_slopes_ptr; /* F32* readonly                              */
    rocke_value_t* qq_bias_ptr; /* F32* readonly                              */
    rocke_value_t* cu_q; /* I32* readonly (query_start_len_ptr)        */
    rocke_value_t* scale_p; /* F32 scale                                   */
    rocke_value_t* k_scale_p; /* F32 k_scale                                 */
    rocke_value_t* v_scale_p; /* F32 v_scale                                 */
    rocke_value_t* softcap_p; /* F32 softcap                                 */
    rocke_value_t* num_seqs_p; /* I32 num_seqs                                */
    rocke_value_t* bt_stride_p; /* I32 block_table_stride                      */
    rocke_value_t* qq_bias_stride0_p; /* I32 qq_bias_stride_0                        */
    /* RUNTIME_KERNARG_FIELDS params, in declaration order. */
    rocke_value_t* num_qh_p; /* I32 num_query_heads                         */
    rocke_value_t* num_kv_p; /* I32 num_kv_heads                            */
    rocke_value_t* sliding_window_p; /* I32 sliding_window                    */

    /* ---------- grid ids + thread (lines 331-334) ---------- */
    rocke_value_t* q_block_global_idx; /* block_id_x()                              */
    rocke_value_t* kv_head_idx; /* block_id_y()                              */
    rocke_value_t* seg_idx; /* block_id_z()                              */
    rocke_value_t* tid; /* thread_id_x()                             */

    /* ---------- per-sequence geometry (lines 336-357) ---------- */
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
    rocke_value_t* seg_start_tile_pos; /* seg_idx*tps*T                            */

    /* ---------- per-segment tile range (lines 470-477) ---------- */
    rocke_value_t* max_seq_prefix_len; /* min(context_len+qb_start_pos+bm1+1, seq_len)*/
    rocke_value_t* num_tiles; /* cdiv(max_seq_prefix_len, T)               */
    rocke_value_t* tile_start; /* seg_idx*tps                               */
    rocke_value_t* tile_end; /* min((seg_idx+1)*tps, num_tiles)           */

    /* ---------- SSA constants (lines 429-435) ---------- */
    rocke_value_t* neg_inf; /* const_f32(-inf)                           */
    rocke_value_t* zero_f; /* const_f32(0.0)                            */
    rocke_value_t* one_f; /* const_f32(1.0)                            */
    rocke_value_t* rcp_ln2; /* const_f32(1.4426950408889634)             */
    rocke_value_t* qk_scale; /* scale_p * rcp_ln2                         */
    rocke_value_t* sw_const; /* sliding_window_p                          */
    rocke_value_t* z8; /* zero_vec(dtype, 8)                        */

    /* ---------- lane decode (lines 482-483) ---------- */
    rocke_value_t* lane_rg; /* tid // 16                                 */
    rocke_value_t* lane_col; /* tid % 16                                  */

    /* ---------- descriptors (lines 359-373, 570-602) ---------- */
    rocke_tensor_descriptor_t* ml_desc; /* segm_ml (token, head, seg)          */
    rocke_tensor_descriptor_t* seg_acc_desc; /* segm_output (token, head, seg, dim)  */
    rocke_tensor_descriptor_t* q_desc; /* Q (token, head, dim)                 */
    rocke_tensor_descriptor_t* kv_base_desc; /* _kv_base byte-stride paged base      */
    rocke_tensor_descriptor_t* paged_kv_desc; /* T==BS or BS%T==0 transformed form    */

    /* ---------- LDS allocations (lines 424-427) ---------- */
    rocke_value_t* Q_lds; /* [BLOCK_M, HD]                             */
    rocke_value_t* K_lds; /* [2, T, HD]                                */
    rocke_value_t* V_lds; /* [2, T, HD]                                */

    /* ---------- async DMA infra (lines 551-567) ---------- */
    rocke_value_t* big_bytes; /* const_i32(0x7FFF0000)                     */
    rocke_value_t* key_rsrc; /* buffer_rsrc(key, big_bytes)               */
    rocke_value_t* value_rsrc; /* buffer_rsrc(value, big_bytes)             */
    rocke_value_t* kv_stride_tok_b; /* num_kv_p * HD * KV_BYTES                */
    rocke_value_t* kv_stride_blk_b; /* kv_stride_tok_b * BS                    */
    rocke_value_t* lane_half_base; /* tid * HALVES_PER_LANE                     */
    rocke_value_t* K_lds_addr; /* smem_addr_of(K_lds)                       */
    rocke_value_t* V_lds_addr; /* smem_addr_of(V_lds)                       */
    rocke_value_t* zero_soff; /* const_i32(0)                             */
    rocke_value_t* seq_base; /* seq_idx * bt_stride_p                    */

    /* ---------- wave page-id window (WAVE_PAGE_ID_LOAD) ---------- */
    rocke_value_t* seq_pages; /* cdiv(seq_len, BS)                         */
    rocke_value_t* seg_first_page; /* _tile_page(tile_start)                    */
    rocke_value_t* first_page_id_window; /* the first 64-page id window          */
    rocke_value_t* first_page_id; /* tile_start's page id                      */

    /* ---------- online-softmax loop init carry ---------- *
     * The QK MFMA computes S^T = K Q^T: lane l owns query row l % 16, so the
     * online softmax keeps one (m, l) per lane. acc_inits: PV_N_TILES entries
     * (fixed cap: the legal max, HD=256 -> PV_N_TILES = 16). cur_buf_init = 0. */
    rocke_value_t* m_init;
    rocke_value_t* acc_inits[16]; /* PV_N_TILES <= 16                          */
    rocke_value_t* cur_buf_init; /* const_i32(0)                              */

    /* ---------- the lane's query-row loop invariants ---------- */
    rocke_value_t* row_qp; /* qb_start_pos + lane_col // NQK            */
    rocke_value_t* row_qh; /* kv_head * NQK + lane_col % NQK            */
    rocke_value_t* row_ok;
    rocke_value_t* row_causal_lim; /* context_len + row_qp                 */
    rocke_value_t* row_alibi; /* ALiBi slope of row_qh (NULL when off)    */

    /* ---------- loop results (epilogue inputs) ---------- */
    rocke_value_t* m_final;
    rocke_value_t* l_final;
    rocke_value_t* acc_final[16]; /* PV_N_TILES <= 16                          */

    /* ========================= REDUCE KERNEL ========================= */

    /* ---------- params (lines 1022-1030) ---------- */
    rocke_value_t* out; /* dtype* writeonly                          */
    rocke_value_t* seg_out; /* F32* readonly (segm_output)               */
    rocke_value_t* seg_max; /* F32* readonly                             */
    rocke_value_t* seg_l; /* F32* readonly (segm_expsum)               */
    rocke_value_t* red_seq_lens; /* I32* readonly (_seq_lens, unused body)    */
    rocke_value_t* red_num_qh_p; /* I32 num_query_heads (RUNTIME_KERNARG_FIELDS) */
    rocke_value_t* red_lse; /* F32* noalias writeonly (lse_ptr); NULL unless emit_lse */

    /* ---------- grid ids (lines 1032-1034) ---------- */
    rocke_value_t* q_token; /* block_id_x()                              */
    rocke_value_t* q_head; /* block_id_y()                              */
    /* (reduce tid reuses ctx->tid) */

    /* ---------- reduce descriptors (lines 1039-1053) ---------- */
    rocke_tensor_descriptor_t* ml_desc_red; /* segm_ml                         */
    rocke_tensor_descriptor_t* seg_acc_desc_red; /* segm_output                     */
    rocke_tensor_descriptor_t* out_desc_red; /* out (token, head, dim)          */

    /* ---------- reduce state (lines 1055-1102) ---------- */
    rocke_value_t* base_ml; /* ml_desc_red.offset(q_token,q_head,0)      */
    rocke_value_t* factor_lds; /* smem_alloc_f32([NUM_SEG])                 */
    rocke_value_t* overall_max; /* wave64_reduce_max(local_max)              */
    rocke_value_t* overall_expsum; /* wave64_reduce_sum(local_den)              */
    rocke_value_t* inv_l; /* safe reciprocal of overall_expsum         */
} rocke_gfx942_attention_tiled_3d_build_ctx_t;

/* Fill the shared KvLdsSwizzle view of this ctx (no IR). */
static inline rocke_attn_tiled_kv_swizzle_t rocke_gfx942_attention_tiled_3d_kv_swizzle(
    const rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx)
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
 * "gfx942". */
bool rocke_gfx942_attention_tiled_3d_ctx_init(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    rocke_ir_builder_t* b,
    rocke_gfx942_attn_tiled_3d_kind_t kind,
    const rocke_unified_attention_3d_tiled_spec_t* spec,
    const rocke_unified_attention_reduce_tiled_spec_t* reduce_spec,
    const char* arch);

/* ============================================================ *
 * Inner IR helpers (Python module-level / nested closures)
 * ============================================================ */

/* _mfma_16x16_c_row(b, lane, reg) (lines 79-88): MFMA-local output row for a
 * 16x16 C element reg (0..3). Drives ctx->C16_DIST.calculate_x with
 * ys=[0, reg], ps=[[lane//16, lane%16]] and returns the row X-coord. reg
 * outside 0..3 is a Python ValueError -> ckc::Error (ROCKE_ERR_VALUE), recorded
 * on b by the segment build's ckc::guard_builder boundary. */
rocke_value_t* rocke_gfx942_attention_tiled_3d_mfma_16x16_c_row(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* lane, int reg);

/* _strided_v_b_operand(ctx, k_iter, v_n_col, v_k_chunk_base) (lines 886-896):
 * build the <4 x dtype> PV B-operand from 4 strided V_lds loads reproducing the
 * per-lane (row, col) a 16x16x16 transpose read would deliver. v_buf is the V
 * slot index Value (always 0: one V slot). Returns the packed vector. */
/* _kv_col(row, col): LDS column of K/V element (row, col); its 16-byte chunk
 * is permuted by the row under KV_SWZ (col itself otherwise). */
rocke_value_t* rocke_gfx942_attention_tiled_3d_kv_col(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* row, rocke_value_t* col);

/* _kv_src_linear(linear_half): the source element an async copy lane fetches
 * for its LDS position (the chunk permuted under KV_SWZ; linear_half itself
 * otherwise). */
rocke_value_t*
    rocke_gfx942_attention_tiled_3d_kv_src_linear(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                                  rocke_value_t* linear_half);

rocke_value_t* rocke_gfx942_attention_tiled_3d_strided_v_b_operand(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    int k_iter,
    rocke_value_t* v_buf,
    rocke_value_t* v_n_col,
    rocke_value_t* v_k_chunk_base);

/* _tile_page(kv_tile_idx): the page index of a tile (kv_tile_idx itself when
 * a tile is one page). */
rocke_value_t*
    rocke_gfx942_attention_tiled_3d_tile_page(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                              rocke_value_t* kv_tile_idx);

/* _tile_base(page_id, kv_tile_idx, page_stride, token_stride): offset of a
 * tile's first token, the page's plus the tile's rows before it in the page. */
rocke_value_t*
    rocke_gfx942_attention_tiled_3d_tile_base(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                              rocke_value_t* page_id,
                                              rocke_value_t* kv_tile_idx,
                                              rocke_value_t* page_stride,
                                              rocke_value_t* token_stride);

/* _load_page_id_window(rel_page): lane l loads the id of the segment's page
 * rel_page + l (0 past the sequence's last page). */
rocke_value_t* rocke_gfx942_attention_tiled_3d_load_page_id_window(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx, rocke_value_t* rel_page);

/* _window_tile_page_id(page_id_window, kv_tile_idx): the tile's page id, read
 * from the window with v_readlane. */
rocke_value_t* rocke_gfx942_attention_tiled_3d_window_tile_page_id(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* page_id_window,
    rocke_value_t* kv_tile_idx);

/* _refill_page_id_window(page_id_window, kv_tile_idx): the window for the next
 * iteration (the next window when tile kv_tile_idx + 2 starts one). */
rocke_value_t* rocke_gfx942_attention_tiled_3d_refill_page_id_window(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* page_id_window,
    rocke_value_t* kv_tile_idx);

/* The four KV load issuers (closures over the descriptor + LDS bases). Each
 * takes the tile-index + double-buffer-index Values. _issue_k/_issue_v dispatch
 * by KV mode (fp8 -> wide -> 1-DWORD async). lds_token in _issue_fp8 / generic
 * issuers selects K vs V via the ctx K/V handles. page_id: the tile's page id
 * (WAVE_PAGE_ID_LOAD; the copies are then addressed from it), else NULL. */
void rocke_gfx942_attention_tiled_3d_issue_k_load(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                                  rocke_value_t* kv_tile_idx,
                                                  rocke_value_t* buf_idx,
                                                  rocke_value_t* page_id); /* lines 604-617 */
void rocke_gfx942_attention_tiled_3d_issue_v_load(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                                  rocke_value_t* kv_tile_idx,
                                                  rocke_value_t* buf_idx,
                                                  rocke_value_t* page_id); /* lines 619-632 */
/* _issue_wide_load(src, lds, ...): is_value selects src/lds (false=K, true=V). */
void rocke_gfx942_attention_tiled_3d_issue_wide_load(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    bool is_value,
    rocke_value_t* kv_tile_idx,
    rocke_value_t* buf_idx,
    rocke_value_t* page_id); /* 645-658 */
/* fp8 K/V, split so the KV loop can place each part: _fp8_chunk_offsets (incl.
 * the page lookup), _issue_fp8_loads, _store_fp8_dequant (is_value selects
 * K/V + scale), _zero_fp8_v_rows_past_sequence. Arrays hold
 * fp8_chunks_per_thread (<= ROCKE_GFX942_ATTN_3D_FP8_MAX_CHUNKS) entries.      */
void rocke_gfx942_attention_tiled_3d_fp8_chunk_offsets(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* kv_tile_idx,
    rocke_value_t** voff,
    rocke_value_t** row,
    rocke_value_t** col);
void rocke_gfx942_attention_tiled_3d_issue_fp8_loads(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    bool is_value,
    rocke_value_t* const* voff,
    rocke_value_t** loaded);
void rocke_gfx942_attention_tiled_3d_store_fp8_dequant(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    bool is_value,
    rocke_value_t* const* loaded,
    rocke_value_t* const* loaded_row,
    rocke_value_t* const* loaded_col,
    rocke_value_t* buf_idx);
void rocke_gfx942_attention_tiled_3d_zero_fp8_v_rows_past_sequence(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
    rocke_value_t* const* row,
    rocke_value_t* const* col,
    rocke_value_t* buf_idx,
    rocke_value_t* kv_tile_idx);
void rocke_gfx942_attention_tiled_3d_issue_k(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                             rocke_value_t* tile_idx,
                                             rocke_value_t* buf_idx,
                                             rocke_value_t* page_id); /* lines 705-711 */
void rocke_gfx942_attention_tiled_3d_issue_v(rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx,
                                             rocke_value_t* tile_idx,
                                             rocke_value_t* buf_idx,
                                             rocke_value_t* page_id); /* lines 713-719 */

/* ============================================================ *
 * Segment-kernel phase functions (Python execution order)
 * ============================================================ */

/* Declare the ~16 params in the load-bearing spec-dependent order (lines
 * 281-329), filling ctx->segm_output_ptr ... ctx->qq_bias_stride0_p. */
void rocke_gfx942_attention_tiled_3d_declare_params(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Prologue (lines 331-483): grid ids, binary-search seq_idx, cu_q bounds /
 * geometry, the early qb_start_pos>=q_len return guard, tps / descriptors / SSA
 * constants / qk_scale / lane decode / per-segment tile range. Fills the
 * corresponding ctx fields. (The seg_start_tile_pos>=seq_len zero-fill early-out
 * is emitted by rocke_..._emit_early_zero_fill below, called from here in order.) */
void rocke_gfx942_attention_tiled_3d_emit_prologue(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Early-out zero-fill block (lines 376-419): under seg_start_tile_pos>=seq_len,
 * write neg_inf/0 into segm_max/expsum and 0 into segm_output, then ret(). */
void rocke_gfx942_attention_tiled_3d_emit_early_zero_fill(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Q -> LDS feed (lines 437-467): vec8 masked global loads into Q_lds, then
 * sync(). */
void rocke_gfx942_attention_tiled_3d_emit_q_to_lds(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Build the loop-carry init: the sinks-conditioned per-lane m_init, acc_inits
 * and cur_buf_init (+ the first page-id window and page id under
 * WAVE_PAGE_ID_LOAD). Also issues the first K load (_issue_k(tile_start, 0)). */
void rocke_gfx942_attention_tiled_3d_emit_loop_init(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Emit the async DMA infra (buffer rsrc, lds addrs) + paged-KV descriptor
 * (Python lines 538-602). Called by emit_loop_init right after acc_zero so the
 * SSA op order matches Python's single linear build. */
void rocke_gfx942_attention_tiled_3d_emit_async_infra(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* The online-softmax scf.for over [tile_start, tile_end), after the lane's
 * query-row invariants and its Q^T operand (read once): per-iter buffer swap,
 * QK^T (S^T = K Q^T, 16x16x16) + V/next-K prefetch, alibi/softcap/qq_bias/mask,
 * per-lane online (m,l) update with a 4-lane row reduce, PV (O^T = V^T P^T: V^T
 * from strided LDS loads, P^T from registers), and the carry yield. Stashes
 * final (m,l,acc) into ctx->m_final/l_final/acc_final. */
void rocke_gfx942_attention_tiled_3d_emit_softmax_loop(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Guarded segment-workspace epilogue (lines 914-967): store acc into
 * segm_output under row_ok; under (lane%16==0 && row_ok) store m/l into
 * segm_max/segm_expsum. */
void rocke_gfx942_attention_tiled_3d_emit_epilogue(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* ============================================================ *
 * Reduce-kernel phase functions (arch-neutral)
 * ============================================================ */

/* Declare reduce params (lines 1022-1030) + grid ids + SSA constants +
 * descriptors + base_ml + factor_lds (lines 1032-1058). */
void rocke_gfx942_attention_tiled_3d_reduce_declare_and_prologue(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 1 (lines 1060-1083): per-lane partial max over owned segments, cache
 * (sv,in_rng,sv_safe) + seg_max/seg_l per lane-slot, then wave64_reduce_max ->
 * ctx->overall_max. (The body .c owns the per-slot caches; ctx exposes the
 * cross-pass overall_max.) */
void rocke_gfx942_attention_tiled_3d_reduce_max_pass(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 2 (lines 1085-1104): per-lane partial expsum + per-segment factor to
 * factor_lds, wave64_reduce_sum -> overall_expsum, inv_l guard, sync(). */
void rocke_gfx942_attention_tiled_3d_reduce_combine_pass(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

/* Pass 3 (lines 1106-1131): per-element scf.for accumulate over segments,
 * normalize by inv_l, cast to dtype, store to out. */
void rocke_gfx942_attention_tiled_3d_reduce_normalize_pass(
    rocke_gfx942_attention_tiled_3d_build_ctx_t* ctx);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_GFX942_ATTENTION_TILED_3D_INTERNAL_H */
