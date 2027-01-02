/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_gemm_internal.h -- PRIVATE shared state + phase-function
 * contract for the C99 port of build_universal_gemm
 * (rocke/instances/common/gemm_universal.py).
 *
 * WHY THIS HEADER EXISTS.
 *   build_universal_gemm() in Python is a ~1100-line function whose body is a
 *   stack of NESTED CLOSURES (emit_load_phase, _emit_frag_smem_load,
 *   _emit_wmma_phase, emit_mfma_phase, emit_compute_and_epilogue,
 *   _emit_kloop_db / _simple / _prefetch, _emit_epilogue and their inner
 *   helpers). Every closure captures the SAME enclosing-function locals: the
 *   builder, the resolved MMA op, the param Values (A/B/C/M/N/K/strides),
 *   every derived geometry constant, the SSA constants (c0, c_block_m, ...),
 *   the LDS-plan flags + smem handles, the accumulator iter-args, the swizzle
 *   parameters, the DirectToLDS plumbing, and the K-loop result vector.
 *
 *   In C there is no closure capture. The faithful port turns each Python
 *   closure into a free function that takes a POINTER to one shared context
 *   struct, rocke_gemm_build_ctx_t, which holds EXACTLY the set of variables the
 *   closures shared. The driver (rocke_build_universal_gemm in
 *   rocke/instance_gemm_universal.h) populates the ctx in the same order the
 *   Python prologue computes its locals, then calls the phase functions.
 *
 * CONTRACT STABILITY (bucket note).
 *   This header is the ONE shared surface every body-implementing agent binds
 *   to. It is DESIGNED TO BE COMPLETE: every local/closured variable the
 *   Python body shares across phases is a field here. A body agent implementing
 *   a phase .c file MUST be able to read/write only ctx fields and call the
 *   prototypes below WITHOUT editing this header -- adding a field here forces
 *   every other body TU to recompile and risks a merge conflict on the shared
 *   surface. If a phase genuinely needs a value not present, that is a design
 *   bug in this header to be fixed once, deliberately, not patched per-phase.
 *
 *   Naming: ctx fields mirror the Python local names 1:1 (Python `block_m_off`
 *   -> `ctx->block_m_off`; Python `_db` -> `ctx->db`; the leading-underscore
 *   Python "private local" prefix is dropped since C has no such convention).
 *   Phase functions mirror the Python closure / module-helper names with a
 *   `rocke_gemm_` prefix.
 *
 * THIS HEADER EMITS NO IR AND DECLARES NO PUBLIC API. It is included only by
 * the instance_gemm_*.c translation units. Public callers use
 * rocke/instance_gemm_universal.h.
 */
#ifndef ROCKE_INSTANCE_GEMM_INTERNAL_H
#define ROCKE_INSTANCE_GEMM_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/helper_rocke.core.arch.h" /* rocke_mmaop_t, rocke_archtarget_t */
#include "rocke/helper_rocke.helpers.global_read.h" /* prepared global read cursors */
#include "rocke/helper_rocke.helpers.schedule.h" /* rocke_hotloop_inst_list_t, policy */
#include "rocke/helper_rocke.helpers.tensor_view.h" /* rocke_tensor_view_t, descriptors */
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The per-warp accumulator iter-arg count is bounded: mfmas_per_warp_m *
 * mfmas_per_warp_n. For the covered tile space (<=256/(warp*warp_tile)) this
 * never exceeds a small constant; 64 is generous (e.g. 256x256 / (1*16) =
 * 16x16 = 256 is rejected by block-size cap, real configs are <=16). We size
 * the inline arrays to cover every buildable config plus headroom. */
#define ROCKE_GEMM_MAX_ACCS 256

/* DTLA pass arrays: chunks_total / block_size is small (a handful of passes);
 * 64 covers every legal tile. */
#define ROCKE_GEMM_MAX_DTL_PASSES 64

/* Maximum TDM ring depth. Mirrors Python _TDM_MAX_DEPTH = 4. */
#define ROCKE_GEMM_TDM_MAX_DEPTH 4

/* gfx1201's LDS limit admits at most 128 f16 eight-element A/B vectors per
 * thread at the minimum 32-thread workgroup. Reject any configuration that
 * exceeds this shared inline storage rather than allocating per-vector state. */
#define ROCKE_GEMM_MAX_GLOBAL_READS 128

typedef struct rocke_gemm_global_read
{
    rocke_global_read_cursor_t cursor;
    rocke_value_t* row;
    rocke_value_t* col;
} rocke_gemm_global_read_t;

/* ===================================================================== *
 *  rocke_gemm_build_ctx_t
 *
 *  The single shared state object. Holds every enclosing-function local that
 *  the Python closures capture. Grouped by the Python prologue's phases; field
 *  order follows the order the Python computes them so the populate routine
 *  reads top-to-bottom against the source.
 * ===================================================================== */
typedef struct rocke_gemm_build_ctx
{
    /* ---- inputs / resolved environment (build_universal_gemm args + setup) -- */
    rocke_ir_builder_t* b; /* the IRBuilder `b`                */
    const rocke_gemm_universal_spec_t* spec; /* the UniversalGemmSpec `spec`     */
    const char* arch; /* `arch` (NULL-normalised "gfx950")*/
    const rocke_archtarget_t* target; /* ArchTarget.from_gfx(arch)        */
    const rocke_mmaop_t* op; /* _resolve_mma_op(spec, arch)      */
    const rocke_type_t* storage_dtype; /* _storage_dtype(spec)   -- A/B    */
    const rocke_type_t* c_storage_dtype; /* _c_storage_dtype(spec) -- C      */
    bool is_wmma; /* op->family == "wmma"             */

    /* ---- kernel params (Values) -- */
    rocke_value_t* A;
    rocke_value_t* Bp;
    rocke_value_t* C;
    rocke_value_t* M;
    rocke_value_t* N;
    rocke_value_t* K;
    /* batched=True only (NULL otherwise) */
    rocke_value_t* stride_a;
    rocke_value_t* stride_b;
    rocke_value_t* stride_c;
    /* batched && active_tile_skip only (NULL otherwise) */
    rocke_value_t* sorted_token_ids;
    rocke_value_t* slot_size_p;

    /* ---- per-lane MMA fragment widths (_atom_frag_lengths(op)) -- */
    int a_per_lane;
    int b_per_lane;
    int c_per_lane;

    /* ---- block tile dims (aliases of spec->tile) -- */
    int block_m; /* t.tile_m */
    int block_n; /* t.tile_n */
    int block_k; /* t.tile_k */

    /* ---- common geometry constants (SSA) -- */
    rocke_value_t* c0; /* const_i32(0)             */
    /* ---- split-K K-slice bounds (_split_k / _is_split_k / k_lo / k_hi) -- *
     * Python computes these right after c0 and before c_wave; the C populate
     * follows the same order so the SSA value ids line up. */
    int split_k; /* spec->trait.split_k                              */
    bool is_split_k; /* split_k > 1                                      */
    rocke_value_t* k_lo; /* slice base: c0 (non-split) or sgpr(z*ks)         */
    rocke_value_t* k_upper; /* slice end: K (non-split, Python k_hi==None) or   */
    /* sgpr(k_lo+ks). Python `_k_upper`.                */
    rocke_value_t* c_wave; /* const_i32(wave_size)     */
    rocke_value_t* c_warps_n; /* const_i32(t.warp_n)      */
    rocke_value_t* c_block_m; /* const_i32(block_m)       */
    rocke_value_t* c_block_n; /* const_i32(block_n)       */
    rocke_value_t* c_block_k; /* const_i32(block_k)       */

    /* ---- thread / warp / lane decode (SSA) -- */
    rocke_value_t* tid; /* thread_id_x()            */
    rocke_value_t* warp_id; /* tid / wave               */
    rocke_value_t* warp_m_idx; /* warp_id / warp_n         */
    rocke_value_t* warp_n_idx; /* warp_id % warp_n         */
    rocke_value_t* lane; /* tid % wave               */

    /* ---- compv4/compv3 schedule-hint policy (_sched_hints) -- */
    /* spec.trait.emit_sched_hints if set, else (arch != "gfx950").
     * Gates the per-cluster s_setprio/sched_barrier fences AND the
     * two-stage sched_group_barrier HotLoop interleave. */
    bool sched_hints;

    /* ---- LDS XOR swizzle (lds_swizzle) -- */
    bool swz; /* _SWZ = spec.trait.lds_swizzle             */
    int swz_r; /* CK_SWZ_R   (resolved)                     */
    int swz_w; /* CK_SWZ_W                                  */
    int swz_l; /* CK_SWZ_L                                  */
    rocke_value_t* c_swr; /* const_i32(swz_r)         (_c_swr)         */
    rocke_value_t* c_swmod; /* const_i32(1 << swz_w)    (_c_swmod)       */
    rocke_value_t* c_swl; /* const_i32(swz_l)         (_c_swl)         */

    /* ---- batch-axis pointer offsets (SSA; c0 in non-batched mode) -- */
    rocke_value_t* batch_idx; /* to_sgpr_u32(block_id_z())  (batched only) */
    rocke_value_t* batch_off_a;
    rocke_value_t* batch_off_b;
    rocke_value_t* batch_off_c;
    /* TDM fills: one i64 batch offset per operand when trait.tdm (zext(batch_idx) *
     * zext(stride) when batched, an i64 zero otherwise); NULL without TDM. */
    rocke_value_t* tdm_batch_a;
    rocke_value_t* tdm_batch_b;

    /* ---- per-CTA tile origins (SGPR-pinned SSA) -- */
    rocke_value_t* block_m_off; /* row tile base (chiplet-swizzle aware)     */
    rocke_value_t* block_n_off; /* col tile base                             */

    /* ---- AB LDS double-buffer plan (_ab_lds_plan) -- */
    bool prefetch; /* _prefetch = trait.dtl_prefetch            */
    bool db; /* _db   (compv4 software-pipelined DB)       */
    bool two_buf; /* _two_buf = prefetch || db                 */
    int A_LDS_M; /* _A_LDS_M = (two_buf?2:1)*block_m          */
    int B_LDS_N; /* _B_LDS_N = (two_buf?2:1)*block_n          */
    int lds_pad; /* _lds_pad (non-DTL lds_k_pad else 0)       */
    int lds_k; /* _lds_k = block_k + lds_pad                */
    rocke_value_t* A_smem; /* smem_alloc A_smem                         */
    rocke_value_t* B_smem; /* smem_alloc B_smem                         */

    /* ---- per-warp MFMA tile counts -- */
    int mfmas_m; /* t.mfmas_per_warp_m                        */
    int mfmas_n; /* t.mfmas_per_warp_n                        */
    int k_atoms; /* t.k_atoms_per_tile_k                      */

    /* ---- accumulators -- */
    rocke_value_t* acc_init; /* _emit_zero_acc_op(b, op)          */
    /* The `accs` list: one zero-acc iter-arg per (mi, ni) warp MFMA tile.
     * Names "acc_m{mi}_n{ni}" + the shared acc_init init Value. */
    const char* acc_names[ROCKE_GEMM_MAX_ACCS];
    rocke_value_t* acc_inits[ROCKE_GEMM_MAX_ACCS]; /* all == acc_init           */
    int num_accs; /* mfmas_m * mfmas_n                 */

    /* ---- global -> LDS coalesced copy plan -- */
    int threads; /* spec.block_size                           */
    int load_vec; /* _choose_load_vec(spec)                    */
    int a_total; /* block_m * block_k                         */
    int b_total; /* block_n * block_k                         */
    int a_vec_total; /* a_total / load_vec                        */
    int b_vec_total; /* b_total / load_vec                        */
    int a_vecs_per_thread; /* a_vec_total / threads                     */
    int b_vecs_per_thread; /* b_vec_total / threads                     */
    rocke_value_t* c_threads; /* const_i32(threads)                */
    rocke_value_t* c_load_vec; /* const_i32(load_vec)               */
    rocke_value_t* c_block_k_div_vec; /* const_i32(block_k / load_vec)     */

    /* ---- CK-Tile data views (host-side; hold SSA bases) -- */
    rocke_tensor_view_t a_view; /* make_global_view(A, (1,K,1))      */
    rocke_tensor_view_t b_view; /* make_global_view(Bp,(1,K,1))      */
    rocke_tv_tensor_descriptor_t a_lds_desc; /* packed or with_strides         */
    rocke_tv_tensor_descriptor_t b_lds_desc;
    rocke_tensor_view_t a_lds_view; /* LDS view over A_smem              */
    rocke_tensor_view_t b_lds_view; /* LDS view over B_smem              */

    /* ---- prepared A/B reads (non-legacy global_addressing only) -- */
    bool global_reads;
    bool wide_c_offsets; /* set per addressing path by the read callback */
    /* A entries precede B entries; all cursors are bound in the selected
     * helper callback and consumed before its resolved plans leave scope. */
    rocke_gemm_global_read_t global_read[ROCKE_GEMM_MAX_GLOBAL_READS];

    /* ---- DirectToLDS (DTLA/DTLB) plumbing (direct_to_lds only) -- */
    bool dtl; /* spec.trait.direct_to_lds                  */
    int dtl_dwords; /* _DTL_DWORDS = 4                           */
    int dtl_halves; /* _DTL_HALVES (0 when a chunk is under one element) */
    int dtl_bytes_per_lane; /* _DTL_BYTES_PER_LANE = dtl_dwords*4        */
    int dtl_elem_bytes; /* _dtl_elem_bytes                           */
    int dtl_elem_log2; /* log2(dtl_elem_bytes)                      */
    bool dtl_sub_elem; /* _dtl_sub_elem: chunk smaller than an element */
    int dtl_a_chunks; /* (block_m*block_k*elem_bytes)/bytes_per_lane */
    int dtl_b_chunks; /* (block_n*block_k*elem_bytes)/bytes_per_lane */
    int dtl_a_passes; /* ceil(dtl_a_chunks / block_size)          */
    int dtl_b_passes; /* ceil(dtl_b_chunks / block_size)          */
    int dtl_pass_bytes; /* block_size * dtl_bytes_per_lane           */
    int dtl_chunks_per_row; /* block_k*elem_bytes / bytes_per_lane       */
    rocke_value_t* dtl_big_bytes; /* const_i32(0x7FFF0000)        */
    rocke_value_t* dtl_a_rsrc; /* buffer_rsrc(A, big_bytes)    */
    rocke_value_t* dtl_b_rsrc; /* buffer_rsrc(Bp, big_bytes)   */
    rocke_value_t* dtl_a_lds_base; /* smem_addr_of(A_smem)         */
    rocke_value_t* dtl_b_lds_base; /* smem_addr_of(B_smem)         */
    rocke_value_t* dtl_zero_soff; /* const_i32(0)                 */
    rocke_value_t* dtl_c_chunks_per_row; /* const_i32(dtl_chunks_per_row)*/
    rocke_value_t* dtl_c_cols_per_chunk; /* const_i32(elems or bytes)    */
    rocke_value_t* dtl_c_block_size; /* const_i32(block_size)        */

    /* ---- TDM plumbing (spec.trait.tdm) ---- */
    int tdm_ring; /* _tdm_ring_depth: ring size when >= 3, 0 otherwise */
    int tdm_elem_bytes; /* bytes per A/B element                    */
    int tdm_pad_enable; /* from tdm_padding_for_tile                */
    int tdm_pad_interval; /* from tdm_padding_for_tile                */
    int tdm_pad_amount; /* from tdm_padding_for_tile                */
    rocke_value_t* tdm_a_lds_base; /* smem_addr_of(A_smem)          */
    rocke_value_t* tdm_b_lds_base; /* smem_addr_of(B_smem)          */
    int tdm_a_buf_bytes; /* block_m * lds_k * tdm_elem_bytes         */
    int tdm_b_buf_bytes; /* block_n * lds_k * tdm_elem_bytes         */
    int tdm_waves; /* launched waves: block_size / wave_size    */
    rocke_value_t* tdm_wave_id; /* readfirstlane(tid/wave_size) or 0  */

    /* ---- active-tile gate (batched && active_tile_skip) -- */
    rocke_value_t* do_work_cond; /* NULL when the gate is off        */

    /* ---- K-loop result accumulators (nonlocal _for_results) -- */
    /* The compv4/prefetch K-loops compute their final-tile MFMA accs after the
     * scf.for; the simple loop yields straight from the loop. Either way the
     * epilogue reads _for_results. */
    rocke_value_t* for_results[ROCKE_GEMM_MAX_ACCS];
    int num_for_results;
} rocke_gemm_build_ctx_t;

/* ===================================================================== *
 *  PHASE FUNCTIONS -- one per Python closure / module-level helper.
 *
 *  Each phase reads/writes only ctx (and the builder it carries). They emit IR
 *  in the byte-identical Python order. The names track the Python source so a
 *  reviewer can diff each .c against its closure.
 * ===================================================================== */

/* ----- module-level pure helpers (no closure capture; spec/op-driven). These
 * mirror the file-scope Python functions of the same name. They take a ctx for
 * uniformity even when they only read spec/op, so a body TU never re-derives
 * state already on the ctx. ----- */

/* _atom_frag_lengths(op) -> (src0, src1, dst) fragment lengths. Pure; fills out-params. */
void rocke_gemm_atom_frag_lengths(const rocke_mmaop_t* op, int* a_frag, int* b_frag, int* c_frag);

/* gemm_direct_a.py: the VGPRs a direct_a tile's accumulators and fragments
 * hold at once, whether its B fragments are read one K atom ahead, and whether
 * a one-wave group reads B straight into registers instead of through LDS. */
int rocke_gemm_direct_a_fragment_vgprs(const rocke_gemm_universal_spec_t* spec,
                                       bool local_prefetch);
int rocke_gemm_direct_a_held_vgprs(const rocke_gemm_universal_spec_t* spec, bool local_prefetch);
bool rocke_gemm_direct_a_local_prefetch(const rocke_gemm_universal_spec_t* spec);
bool rocke_gemm_direct_a_direct_b(const rocke_gemm_universal_spec_t* spec);

/* gemm_universal.py :: wmma_lds_swizzle_row_shift: the row shift of the LDS
 * XOR swizzle key for 16-byte accesses on gfx1201. */
int rocke_gemm_wmma_lds_swizzle_row_shift(int row_bytes);

/* _emit_zero_acc_op(b, op): zero_vec(srcs[2].dtype, srcs[2].frag_len). Used to build
 * acc_init. (The MFMA-only _emit_zero_acc / _mfma_atom_widths variants are not
 * reached by the contract-driven body; kept here for parity with the Python
 * module surface.) */
rocke_value_t* rocke_gemm_emit_zero_acc_op(rocke_ir_builder_t* b, const rocke_mmaop_t* op);

/* _emit_mma(b, op, a, bb, c): target-neutral D = a*bb + c via rocke_b_mma. */
rocke_value_t* rocke_gemm_emit_mma(rocke_ir_builder_t* b,
                                   const rocke_mmaop_t* op,
                                   rocke_value_t* a,
                                   rocke_value_t* bb,
                                   rocke_value_t* c);

/* _emit_mfma(b, spec, a, bb, c): ISA-named MFMA dispatch (MFMA-only callers).
 * Present for module-surface parity; the unified body routes through
 * rocke_gemm_emit_mma. */
rocke_value_t* rocke_gemm_emit_mfma(rocke_ir_builder_t* b,
                                    const rocke_gemm_universal_spec_t* spec,
                                    rocke_value_t* a,
                                    rocke_value_t* bb,
                                    rocke_value_t* c);

/* _emit_zero_acc(b, spec): zero_vec_f32 sized from spec geometry (MFMA-only). */
rocke_value_t* rocke_gemm_emit_zero_acc(rocke_ir_builder_t* b,
                                        const rocke_gemm_universal_spec_t* spec);

/* _elem_bytes(spec): bytes per A/B storage element: 2 for f16/bf16, 8 for
 * fp64, 1 for the fp8/bf8 operands (whose C stays 16-bit). */
int rocke_gemm_elem_bytes(const rocke_gemm_universal_spec_t* spec);

/* _FP8_AB_DTYPES membership: whether `name` is an 8-bit float A/B storage
 * dtype (fp8e4m3, bf8e5m2). Defined in gemm_spec.cpp. */
bool rocke_gemm_is_fp8_ab(const char* name);

/* _dtype_ir(name): a GEMM storage dtype string to its IR scalar type (fp64,
 * fp8/bf8, else io_ir_type). NULL for an unsupported dtype; no builder is
 * involved, so a caller that holds one sets its error. Defined in
 * gemm_spec.cpp. */
const rocke_type_t* rocke_gemm_dtype_ir(const char* name);

/* _validate_storage(spec): the GEMM storage-dtype rule. A/B/C are homogeneous
 * f16 / bf16 (f32 acc) or fp64 (fp64 acc), except fp8/bf8 A/B, which need
 * matching A/B and an f16/bf16 C; the layout is RCR. Returns true when the spec
 * passes; otherwise false, with the Python ValueError text in `reason` when it
 * is non-NULL. Defined in gemm_spec.cpp; the validator, the emitter and the
 * epilogue all use it. */
bool rocke_gemm_check_storage(const rocke_gemm_universal_spec_t* spec,
                              char* reason,
                              size_t reason_cap);

/* _tdm_padding_for_tile(elem_bytes, row_elems, pad_elems) -> (pad_enable,
 * pad_interval, pad_amount); pad_elems == 0 disables padding. Defined in
 * gemm_spec.cpp. */
rocke_status_t rocke_gemm_tdm_padding_for_tile(int64_t elem_bytes,
                                               int64_t row_elems,
                                               int64_t pad_elems,
                                               int* out_pad_enable,
                                               int* out_pad_interval,
                                               int* out_pad_amount,
                                               char* reason,
                                               size_t reason_cap);

/* _dtype_bytes(dtype_str) -> bytes per element for a named dtype string.
 * Mirrors Python _dtype_bytes. */
int rocke_gemm_dtype_bytes(const char* dtype);

/* _tdm_pipelined(trait) -> true when tdm=true and tdm_depth >= 2.
 * Mirrors Python _tdm_pipelined. */
bool rocke_gemm_tdm_pipelined(const rocke_gemm_trait_spec_t* trait);

/* _tdm_ring_depth(trait) -> ring size when >= 3, else 0.
 * Mirrors Python _tdm_ring_depth. */
int rocke_gemm_tdm_ring_depth(const rocke_gemm_trait_spec_t* trait);

/* _choose_load_vec(spec) -> width in elements. Thin adapter over
 * rocke_choose_load_vec; resolves the element width from dtype_a unless
 * trait.ab_load_elem_bytes overrides it. */
int rocke_gemm_choose_load_vec(const rocke_gemm_universal_spec_t* spec);

/* _emit_smem_load(b, smem, row, col, n, dtype): f16/n==4 fast path else vN;
 * a one-element fragment is returned as a scalar. */
rocke_value_t* rocke_gemm_emit_smem_load(rocke_ir_builder_t* b,
                                         rocke_value_t* smem,
                                         rocke_value_t* row,
                                         rocke_value_t* col,
                                         int n,
                                         const rocke_type_t* dtype);

/* _swz_col(ctx, col, row): the LDS XOR-swizzle column rewrite. Returns `col`
 * unchanged when ctx->swz is false. (Python inner closure `_swz_col`.) */
rocke_value_t*
    rocke_gemm_swz_col(rocke_gemm_build_ctx_t* ctx, rocke_value_t* col, rocke_value_t* row);

/* hotloop_* family (module-level). The well-formed guard + per-tile schedule
 * emission used by emit_mfma_phase for compv3/compv4. */
/* _hotloop_inst_list(spec, load_vec). */
rocke_hotloop_inst_list_t rocke_gemm_hotloop_inst_list(rocke_ir_builder_t* b,
                                                       const rocke_gemm_universal_spec_t* spec,
                                                       int load_vec);
/* _hotloop_well_formed(il, pipeline). */
bool rocke_gemm_hotloop_well_formed(const rocke_hotloop_inst_list_t* il, const char* pipeline);
/* _emit_hotloop_schedule(b, spec, load_vec): emit compv3/compv4 schedule once,
 * with the degenerate-tile flat-hint fallback. */
void rocke_gemm_emit_hotloop_schedule(rocke_ir_builder_t* b,
                                      const rocke_gemm_universal_spec_t* spec,
                                      int load_vec);

/* ----- the load / compute closures (ctx-driven) ----- */

/* emit_load_phase(ctx, A_dst, B_dst, k_off, lds_parity). One K-tile's coalesced
 * global->LDS copy. Covers the DTLA path, the canonical strided B path, and the
 * preshuffle_b path. `lds_parity` is split into a compile-time int OR a runtime
 * Value (Python `int | Value`): pass parity_v != NULL for the runtime form,
 * else parity_v == NULL and parity_imm carries the 0/1 compile-time parity. */
void rocke_gemm_emit_load_phase(rocke_gemm_build_ctx_t* ctx,
                                rocke_value_t* A_dst,
                                rocke_value_t* B_dst,
                                rocke_value_t* k_off,
                                int parity_imm,
                                rocke_value_t* parity_v);

/* An emission hook: the C form of the Python Optional[Callable[[], None]]
 * arguments of emit_load_phase / _emit_wmma_phase. NULL fn == Python None. */
typedef struct rocke_gemm_emit_hook
{
    void (*fn)(rocke_gemm_build_ctx_t* ctx, void* user);
    void* user;
} rocke_gemm_emit_hook_t;

/* One LDS store of the VGPR-staged load phase, captured instead of emitted
 * (trait.lds_store_after_mma). The tile window is copied by value: its view
 * points at ctx->a_lds_view / b_lds_view, which outlive the K loop. */
typedef struct rocke_gemm_lds_store
{
    rocke_tile_window_t win;
    rocke_value_t* idx[2];
    rocke_value_t* val;
    int n; /* vector width; 0 = scalar store */
} rocke_gemm_lds_store_t;

/* Per-thread A + B vectors of one K tile: each is at most
 * 256 * 256 / (8 * 32) = 256 for every buildable tile. */
#define ROCKE_GEMM_MAX_LDS_STORES 512

/* The C form of Python emit_load_phase's ``defer_stores`` list. */
typedef struct rocke_gemm_lds_store_queue
{
    rocke_gemm_lds_store_t items[ROCKE_GEMM_MAX_LDS_STORES];
    int count;
} rocke_gemm_lds_store_queue_t;

/* emit_load_phase with before_issue: on the TDM path, emitted after each
 * descriptor is built and right before its tensor_load_to_lds. defer_stores
 * (VGPR-staged path): NULL stores each tile right after its load; otherwise
 * every LDS store is appended to the queue for rocke_gemm_flush_lds_stores. */
void rocke_gemm_emit_load_phase_ex(rocke_gemm_build_ctx_t* ctx,
                                   rocke_value_t* A_dst,
                                   rocke_value_t* B_dst,
                                   rocke_value_t* k_off,
                                   int parity_imm,
                                   rocke_value_t* parity_v,
                                   rocke_gemm_emit_hook_t before_issue,
                                   rocke_gemm_lds_store_queue_t* defer_stores);

/* Emit every queued LDS store in order and empty the queue. */
void rocke_gemm_flush_lds_stores(rocke_gemm_build_ctx_t* ctx, rocke_gemm_lds_store_queue_t* q);

/* _emit_frag_smem_load(ctx, src, mn_in_atom, k_in_atom, atom_mn_base,
 * k_tile_base, frag_len, swz_row): one frag_len-wide operand fragment from a
 * row-major LDS tile (8-wide chunked + vec_concat for wide WMMA frags).
 * swz_row is the parity-free row lds_swizzle was keyed on at the store, or
 * NULL when the swizzle is off. */
rocke_value_t* rocke_gemm_emit_frag_smem_load(rocke_gemm_build_ctx_t* ctx,
                                              rocke_value_t* src,
                                              rocke_value_t* mn_in_atom,
                                              rocke_value_t* k_in_atom,
                                              rocke_value_t* atom_mn_base,
                                              rocke_value_t* k_tile_base,
                                              int frag_len,
                                              rocke_value_t* swz_row);

/* _emit_wmma_phase(ctx, A_src, B_src, iter_vars[n], out_accs[n]): one K-tile of
 * WMMA atoms, fully contract-driven. Reads iter_vars (length ctx->num_accs),
 * writes the new accs into out_accs. */
void rocke_gemm_emit_wmma_phase(rocke_gemm_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                int parity_imm,
                                rocke_value_t* parity_v,
                                rocke_value_t** out_accs);

/* _emit_wmma_phase with its two hooks. after_last_reads is emitted once the
 * last k-atom's fragment loads are issued and before its WMMAs; after_first_row
 * after that k-atom's first row (mi == 0) of WMMAs. */
void rocke_gemm_emit_wmma_phase_ex(rocke_gemm_build_ctx_t* ctx,
                                   rocke_value_t* A_src,
                                   rocke_value_t* B_src,
                                   rocke_value_t* const* iter_vars,
                                   int num_iter_vars,
                                   int parity_imm,
                                   rocke_value_t* parity_v,
                                   rocke_value_t** out_accs,
                                   rocke_gemm_emit_hook_t after_last_reads,
                                   rocke_gemm_emit_hook_t after_first_row);

/* emit_mfma_phase(ctx, A_src, B_src, iter_vars[n], parity_imm, parity_v,
 * out_accs[n]): one K-tile of MMAs across every per-warp atom position + K
 * step. Delegates to rocke_gemm_emit_wmma_phase on RDNA. Emits the compv3/compv4
 * hotloop schedule at the tail. lds_parity is int|Value as in emit_load_phase. */
void rocke_gemm_emit_mfma_phase(rocke_gemm_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                int parity_imm,
                                rocke_value_t* parity_v,
                                rocke_value_t** out_accs);

/* emit_compute_and_epilogue(ctx): the tdm/prefetch/db/simple K-loop selector +
 * _emit_epilogue. */
void rocke_gemm_emit_compute_and_epilogue(rocke_gemm_build_ctx_t* ctx);

/* _emit_kloop_db(ctx): compv4 double-buffered (VGPR-staged) K-loop. Writes
 * ctx->for_results / ctx->num_for_results. */
void rocke_gemm_emit_kloop_db(rocke_gemm_build_ctx_t* ctx);

/* _emit_kloop_simple(ctx): single-buffer load-then-compute K-loop. */
void rocke_gemm_emit_kloop_simple(rocke_gemm_build_ctx_t* ctx);

/* _emit_kloop_prefetch(ctx): DTLA ping-pong software-pipelined K-loop (falls
 * back to _simple when loads_per_tile > 63). */
void rocke_gemm_emit_kloop_prefetch(rocke_gemm_build_ctx_t* ctx);

/* The K-loop of a tdm spec (gemm_build_kloop_tdm.cpp; Python TdmKLoop.emit):
 * unpipelined, ping-pong, early refill or ring, by tdm_depth. Writes
 * ctx->for_results / ctx->num_for_results. */
void rocke_gemm_emit_kloop_tdm(rocke_gemm_build_ctx_t* ctx);

/* _emit_epilogue(ctx): dispatch to the cshuffle or default epilogue using
 * ctx->for_results and the captured warp/lane/offset Values. */
void rocke_gemm_emit_epilogue(rocke_gemm_build_ctx_t* ctx);

/* ===================================================================== *
 *  EPILOGUE helpers (module-level free functions in Python; they take an
 *  explicit argument list rather than the ctx because the Python signatures
 *  are already flat parameter lists. A body TU passes the captured ctx fields).
 * ===================================================================== */

/* per-cell store callback used by the accumulator scatter. The default
 * epilogue's _store_cell and the cshuffle epilogue's _smem_cell are passed as
 * (fn, user) so the scatter stays a single shared walker. */
typedef void (*rocke_gemm_per_cell_fn)(rocke_ir_builder_t* b,
                                       rocke_value_t* c_m,
                                       rocke_value_t* c_n,
                                       rocke_value_t* acc_h,
                                       int i,
                                       void* user);

/* _emit_mfma_acc_scatter(...): the shared MFMA accumulator -> (row,col) walk
 * (CWarpDstrEncoding-driven). n_base_first selects the column grouping. */
void rocke_gemm_emit_mfma_acc_scatter(rocke_ir_builder_t* b,
                                      const rocke_gemm_universal_spec_t* spec,
                                      rocke_value_t* lane,
                                      rocke_value_t* const* accs,
                                      int num_accs,
                                      rocke_value_t* m_base_off,
                                      rocke_value_t* n_base_off,
                                      int c_per_lane,
                                      const rocke_type_t* storage_dtype,
                                      rocke_gemm_per_cell_fn per_cell,
                                      void* user,
                                      bool n_base_first);

/* _emit_wmma_acc_scatter(...): the WMMA sibling of the walk above. Each result
 * slot's (row, col) comes from the op's dst_layout() map instead of lane math.
 * The default epilogue uses this walk with its global-store callback and the
 * cshuffle epilogue with its LDS staging callback. */
void rocke_gemm_emit_wmma_acc_scatter(rocke_ir_builder_t* b,
                                      const rocke_gemm_universal_spec_t* spec,
                                      const rocke_mmaop_t* op,
                                      rocke_value_t* lane,
                                      rocke_value_t* const* accs,
                                      int num_accs,
                                      rocke_value_t* m_base_off,
                                      rocke_value_t* n_base_off,
                                      int c_per_lane,
                                      const rocke_type_t* storage_dtype,
                                      rocke_gemm_per_cell_fn per_cell,
                                      void* user);

/* _emit_epilogue_default(...): direct vector-store epilogue. fused_epilogue is
 * opaque (NULL = matmul-only). */
void rocke_gemm_emit_epilogue_default(rocke_ir_builder_t* b,
                                      const rocke_gemm_universal_spec_t* spec,
                                      const rocke_mmaop_t* op,
                                      rocke_value_t* const* accs,
                                      int num_accs,
                                      rocke_value_t* warp_m_idx,
                                      rocke_value_t* warp_n_idx,
                                      rocke_value_t* lane,
                                      rocke_value_t* block_m_off,
                                      rocke_value_t* block_n_off,
                                      rocke_value_t* M,
                                      rocke_value_t* N,
                                      rocke_value_t* C,
                                      int c_per_lane,
                                      rocke_value_t* batch_off_c,
                                      void* fused_epilogue,
                                      bool fused_is_mde,
                                      bool wide_c);

/* _emit_epilogue_split_k(...): split-K atomic-add epilogue. Scatters each
 * warp's per-lane f32 accumulator to its output (c_m, c_n) (the canonical MFMA
 * CWarpDstrEncoding layout, identical to the default epilogue) and atomic-adds
 * the raw f32 value into Cf32[c_m, c_n] (atomicrmw fadd), guarded by c_m<M /
 * c_n<N when pad_m / pad_n is set. */
void rocke_gemm_emit_epilogue_split_k(rocke_ir_builder_t* b,
                                      const rocke_gemm_universal_spec_t* spec,
                                      rocke_value_t* const* accs,
                                      int num_accs,
                                      rocke_value_t* warp_m_idx,
                                      rocke_value_t* warp_n_idx,
                                      rocke_value_t* lane,
                                      rocke_value_t* block_m_off,
                                      rocke_value_t* block_n_off,
                                      rocke_value_t* M,
                                      rocke_value_t* N,
                                      rocke_value_t* Cf32,
                                      int c_per_lane);

/* _emit_epilogue_cshuffle(...): LDS-staged cshuffle epilogue. */
void rocke_gemm_emit_epilogue_cshuffle(rocke_ir_builder_t* b,
                                       const rocke_gemm_universal_spec_t* spec,
                                       const rocke_mmaop_t* op,
                                       rocke_value_t* const* accs,
                                       int num_accs,
                                       rocke_value_t* warp_m_idx,
                                       rocke_value_t* warp_n_idx,
                                       rocke_value_t* lane,
                                       rocke_value_t* block_m_off,
                                       rocke_value_t* block_n_off,
                                       rocke_value_t* M,
                                       rocke_value_t* N,
                                       rocke_value_t* C,
                                       int a_per_lane,
                                       int b_per_lane,
                                       int c_per_lane,
                                       rocke_value_t* batch_off_c,
                                       void* fused_epilogue,
                                       bool fused_is_mde);

/* _load_smem_scalar(b, smem, row, col, dtype): 2-half load + extract[0]. */
rocke_value_t* rocke_gemm_load_smem_scalar(rocke_ir_builder_t* b,
                                           rocke_value_t* smem,
                                           rocke_value_t* row,
                                           rocke_value_t* col,
                                           const rocke_type_t* dtype);

/* _load_smem_vec(b, smem, row, col, n, dtype): f16/n==4 fast path else vN. */
rocke_value_t* rocke_gemm_load_smem_vec(rocke_ir_builder_t* b,
                                        rocke_value_t* smem,
                                        rocke_value_t* row,
                                        rocke_value_t* col,
                                        int n,
                                        const rocke_type_t* dtype);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_GEMM_INTERNAL_H */
