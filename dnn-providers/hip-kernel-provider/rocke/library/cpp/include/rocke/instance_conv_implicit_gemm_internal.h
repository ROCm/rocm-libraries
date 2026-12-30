/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_implicit_gemm_internal.h -- PRIVATE shared state + phase-
 * function contract for the C99 port of build_implicit_gemm_conv
 * (rocke/instances/common/conv_implicit_gemm.py).
 *
 * WHY THIS HEADER EXISTS.
 *   build_implicit_gemm_conv() in Python is a ~750-line function whose body is a
 *   stack of NESTED CLOSURES (a_descriptor, b_descriptor, emit_load_phase,
 *   emit_wmma_phase, emit_mfma_phase, plus the three inline K-loop drivers and
 *   the issue_load/compute lambdas for the async pipeline). Every closure
 *   captures the SAME enclosing-function locals: the builder, the resolved MMA
 *   op + legacy MfmaAtom, the param Values (A/B/D + *_bytes), every derived
 *   geometry constant, the SSA constants (c0, c_block_k, c_K_gemm), the
 *   block/warp/lane decomposition (the bound WarpGrid), the per-CTA tile
 *   origins, the LDS plan + smem handles, the buffer resources + the three
 *   coordinate-transform descriptors, the loader objects (sync OR async), the
 *   schedule policy, the accumulator iter-args, and the mutable `k_off_capture`
 *   cell the descriptor closures read.
 *
 *   In C there is no closure capture. The faithful port turns each Python
 *   closure into a free function that takes a POINTER to one shared context
 *   struct, rocke_conv_build_ctx_t, which holds EXACTLY the set of variables the
 *   closures shared. The driver (rocke_build_implicit_gemm_conv in
 *   rocke/instance_conv_implicit_gemm.h) populates the ctx in the same order the
 *   Python prologue computes its locals, then calls the phase functions in the
 *   Python K-loop / epilogue order.
 *
 * CONTRACT STABILITY (bucket note).
 *   This header is the ONE shared surface every body-implementing agent binds
 *   to. It is DESIGNED TO BE COMPLETE: every local/closured variable the Python
 *   body shares across phases is a field here. A body agent implementing a phase
 *   .c file MUST be able to read/write only ctx fields and call the prototypes
 *   below WITHOUT editing this header -- adding a field forces every other body
 *   TU to recompile and risks a merge conflict on the shared surface. If a phase
 *   genuinely needs a value not present, that is a design bug in this header to
 *   be fixed once, deliberately, not patched per-phase.
 *
 *   Naming: ctx fields mirror the Python local names 1:1 (Python `block_m_off_v`
 *   -> `ctx->block_m_off_v`; Python `A_smem2` -> `ctx->A_smem2`). Phase
 *   functions mirror the Python closure / module-helper names with a `rocke_conv_`
 *   prefix.
 *
 * THIS HEADER EMITS NO IR AND DECLARES NO PUBLIC API. It is included only by
 * the instance_conv_implicit_gemm_*.c translation units. Public callers use
 * rocke/instance_conv_implicit_gemm.h.
 */
#ifndef ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_INTERNAL_H
#define ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>

#include "rocke/helper_rocke.core.arch.h" /* rocke_mmaop_t, rocke_archtarget_t */
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom_t */
#include "rocke/helper_rocke.helpers.epilogues.h" /* rocke_warp_grid_t */
#include "rocke/helper_rocke.helpers.loads.h" /* loaders + descriptor fn */
#include "rocke/helper_rocke.helpers.schedule.h" /* rocke_schedule_policy_t */
#include "rocke/helper_rocke.helpers.transforms.h" /* rocke_tensor_descriptor_t */
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The per-warp accumulator iter-arg count is mfmas_per_warp_m *
 * mfmas_per_warp_n. For the buildable conv tile space this is small; 64 is
 * generous headroom (e.g. 128x128 / (2*32) = 2x2 = 4 accs). */
#define ROCKE_CONV_MAX_ACCS 64

/* K-loop unroll / async ping-pong iteration count = ceil(K_gemm / block_k). For
 * the bake-off shape this is 9 (576/64); 4096 covers any buildable shape. */
#define ROCKE_CONV_MAX_K_ITERS 4096

/* ============================================================ *
 * LdsLayout (value-type slice)
 * ============================================================ *
 *
 * The LdsLayout C port (rocke/helpers/layouts.py) is a peer that is not yet a
 * standalone header. The conv body needs exactly this slice, mirroring
 * effective_lds_layout()'s result + storage_shape()/validate_for_async():
 *   logical_cols   : tile_k
 *   k_pad          : padded_k's +8 (sync, block_k>=16) / +0 (async/packed)
 *   row_stride     : logical_cols + k_pad
 *   swizzle        : NULL (None) | "xor" | "cyclic"
 * storage_shape(rows) -> (rows, row_stride). When the LdsLayout peer port lands
 * this struct is replaced by an include; the field set is the part the conv body
 * reads, so the populate routine fills it from spec.effective_lds_layout(). */
typedef struct rocke_conv_lds_layout
{
    int logical_cols; /* tile_k                          */
    int k_pad; /* +8 / +0 per effective policy    */
    int row_stride; /* logical_cols + k_pad            */
    const char* swizzle; /* NULL | "xor" | "cyclic"        */
    bool requires_packed_async; /* LdsLayout.requires_packed_async (async path) */
} rocke_conv_lds_layout_t;

/* LdsLayout port (rocke/helpers/layouts.py) -- the slice the conv body / spec
 * validation needs. All three mirror the Python methods 1:1 and write the
 * structured ValueError message (verbatim) into reason on rejection.
 *
 *   rocke_conv_lds_layout_validate            <- LdsLayout.validate()
 *   rocke_conv_lds_layout_validate_for_async  <- LdsLayout.validate_for_async()
 *   ..._effective_lds_layout                <- ImplicitGemmConvSpec.effective_lds_layout()
 *
 * Each returns true on success, false on failure (reason filled if non-NULL).
 * effective_lds_layout fills *out with the derived layout (and runs validate());
 * the lds_layout override branch (spec.lds_layout != NULL) is a peer port -- it
 * is unreachable through the current C spec (lds_layout is an opaque void* with
 * no C constructor) and is reported as such rather than guessed. */
bool rocke_conv_lds_layout_validate(const rocke_conv_lds_layout_t* l,
                                    char* reason,
                                    size_t reason_cap);
bool rocke_conv_lds_layout_validate_for_async(const rocke_conv_lds_layout_t* l,
                                              char* reason,
                                              size_t reason_cap);
bool rocke_implicit_gemm_conv_spec_effective_lds_layout(const rocke_implicit_gemm_conv_spec_t* s,
                                                        rocke_conv_lds_layout_t* out,
                                                        char* reason,
                                                        size_t reason_cap);

/* ============================================================ *
 * BufferResource (value-type slice)
 * ============================================================ *
 *
 * make_buffer_resource(b, ptr, num_bytes) (helpers/tensor_view.py) wraps
 * b.buffer_rsrc(ptr, num_bytes) + a pre-bound zero soffset. The conv body only
 * reads `.rsrc` off the result; this slice holds that plus the inputs so the
 * populate routine can reproduce make_buffer_resource exactly. (Full
 * BufferResource is a peer port.) */
typedef struct rocke_conv_buffer_resource
{
    rocke_value_t* ptr; /* the global PtrType param Value     */
    rocke_value_t* num_bytes; /* the I32 *_bytes param Value        */
    rocke_value_t* rsrc; /* b.buffer_rsrc(ptr, num_bytes)      */
    rocke_value_t* soffset; /* pre-bound const_i32(0)             */
} rocke_conv_buffer_resource_t;

/* ===================================================================== *
 *  rocke_conv_build_ctx_t
 *
 *  The single shared state object. Holds every enclosing-function local that
 *  the Python closures capture, grouped by the Python prologue's phases; field
 *  order follows the order the Python computes them so the populate routine
 *  reads top-to-bottom against the source (lines 787-1378).
 * ===================================================================== */
typedef struct rocke_conv_build_ctx
{
    /* ---- inputs / resolved environment (build args + setup) ---------------- */
    rocke_ir_builder_t* b; /* the IRBuilder `b`             */
    const rocke_implicit_gemm_conv_spec_t* spec; /* the ImplicitGemmConvSpec      */
    const char* arch; /* `arch` (NULL-normalised)      */
    const rocke_conv_build_overrides_t* ov; /* override callbacks (may NULL) */
    const rocke_conv_problem_t* p; /* &spec->problem (alias `p`)    */
    /* ---- group merging (Gm) ---- *
     * `p` stays the TRUE per-group problem, and so do the AOT kernargs: the
     * host packs them from the tensors, which do not merge. `p_load` is the
     * problem the *tile* covers -- spec.merged_problem, i.e. `p` with groups
     * divided by group_merge -- and is only read host-side (store width).
     * Merging is depthwise-only, so the merged per-group channel run is
     * exactly Gm: the kernel folds it in as the build-time constants c_gm /
     * c_gm_mask / c_gm_shift. Mirrors the Python builder's `merged` block. */
    rocke_conv_problem_t merged_problem; /* spec.merged_problem (by value)    */
    const rocke_conv_problem_t* p_load; /* &merged_problem (alias `p_load`)  */
    int group_merge; /* spec.group_merge (>= 1)           */
    int group_merge_log2; /* log2(group_merge); 0 when Gm == 1 */
    bool merged; /* group_merge > 1                   */
    /* Python `grouped = p.groups > 1 or merged`: an AOT merged binary serves
     * every group count Gm divides, so the build-time count cannot elide the
     * block_id_z group decode even when Gm == groups. */
    bool grouped;
    rocke_value_t* c_gm; /* const_i32(Gm); NULL unmerged      */
    rocke_value_t* c_gm_mask; /* const_i32(Gm - 1); NULL unmerged  */
    rocke_value_t* c_gm_shift; /* const_i32(log2 Gm); NULL unmerged */
    const rocke_archtarget_t* target; /* ArchTarget.from_gfx(arch)     */
    const rocke_mmaop_t* op; /* _resolve_conv_op(spec, arch)  */
    const rocke_mfma_atom_t* atom; /* spec.atom (NULL on WMMA path) */
    bool is_wmma; /* op->family == "wmma"          */

    /* ---- kernel params (Values) ---- */
    rocke_value_t* A; /* param A (PtrType f16 global)              */
    rocke_value_t* Bp; /* param B (PtrType f16 global)              */
    rocke_value_t* D; /* param D (PtrType f16 global)              */
    void* extra_context; /* extra_params(b) return (opaque object)    */
    rocke_value_t* A_bytes; /* param A_bytes (I32)                       */
    rocke_value_t* B_bytes; /* param B_bytes (I32)                       */
    rocke_value_t* D_bytes; /* param D_bytes (I32)                       */

    /* ---- AOT runtime problem-dimension params (Value, not compile-time int) ----
     * Python: p_N = b.param("p_N", I32) … p_num_pid_n = b.param("p_num_pid_n", I32)
     * Every former b.const_i32(p.X) is replaced by the corresponding p_* Value.
     */
    rocke_value_t* p_N;
    rocke_value_t* p_Hi;
    rocke_value_t* p_Wi;
    rocke_value_t* p_C;
    rocke_value_t* p_K;
    rocke_value_t* p_Y;
    rocke_value_t* p_X;
    rocke_value_t* p_sH;
    rocke_value_t* p_sW;
    rocke_value_t* p_pH;
    rocke_value_t* p_pW;
    rocke_value_t* p_dH;
    rocke_value_t* p_dW;
    rocke_value_t* p_groups;
    rocke_value_t* p_Ho;
    rocke_value_t* p_Wo;
    rocke_value_t* p_cpg;
    rocke_value_t* p_kpg;
    /* 3-D depth extents. Emitted only when spec.problem.is_3d; the ABI
     * interleaves them with the 2-D dims (see conv_abi._dims), so the
     * shared emitter -- not each caller -- decides where they land. */
    /* Whether the AOT block carries the depth extents. wgrad/dgrad give
     * ctx->p a GEMM-shaped stub problem with no depth, so this is read from
     * the *real* spec problem and is the only thing the shared descriptor
     * builders may consult for the 3-D shape. */
    bool params_is_3d;
    rocke_value_t* p_Z;
    rocke_value_t* p_Di;
    rocke_value_t* p_sD;
    rocke_value_t* p_pD;
    rocke_value_t* p_dD;
    rocke_value_t* p_Do;
    rocke_value_t* p_K_gemm; /* [Z*]Y*X*cpg  (fwd reduction dim) */
    rocke_value_t* p_M; /* N*Ho*Wo  (fwd output spatial) */
    /* Strides (row-major, in elements) */
    rocke_value_t* p_A_stride_n;
    rocke_value_t* p_A_stride_di;
    rocke_value_t* p_A_stride_hi;
    rocke_value_t* p_A_stride_wi;
    rocke_value_t* p_B_stride_k;
    rocke_value_t* p_B_stride_z;
    rocke_value_t* p_B_stride_y;
    rocke_value_t* p_B_stride_x;
    rocke_value_t* p_D_stride_n;
    rocke_value_t* p_D_stride_do;
    rocke_value_t* p_D_stride_ho;
    rocke_value_t* p_D_stride_wo;
    /* Magic-number pairs for runtime unmerge */
    rocke_value_t* p_magic_m_Do_mult;
    rocke_value_t* p_magic_m_Do_shift;
    rocke_value_t* p_magic_m_Ho_mult;
    rocke_value_t* p_magic_m_Ho_shift;
    rocke_value_t* p_magic_m_Wo_mult;
    rocke_value_t* p_magic_m_Wo_shift;
    rocke_value_t* p_magic_k_Y_mult;
    rocke_value_t* p_magic_k_Y_shift;
    rocke_value_t* p_magic_k_X_mult;
    rocke_value_t* p_magic_k_X_shift;
    rocke_value_t* p_magic_k_cpg_mult;
    rocke_value_t* p_magic_k_cpg_shift;
    /* Grid info (chiplet swizzle) */
    rocke_value_t* p_num_pid_m;
    rocke_value_t* p_num_pid_n;

    /* ---- backward-direction AOT kernargs ----
     * The forward slots above are named for the forward tensors (A = NHWC
     * activation, B = KYXC filter, D = NHWK output). wgrad and dgrad bind
     * different tensors to the same operand positions, so they get their own
     * named slots rather than reusing the forward ones under a comment --
     * a descriptor builder reading "p_A_stride_hi" when the tensor is
     * actually NHWK is exactly the kind of mix-up byte-identity will not
     * catch until the numbers come out wrong. */
    rocke_value_t* p_wg_M;
    rocke_value_t* p_wg_N;
    rocke_value_t* p_wg_K;
    rocke_value_t* p_dg_M;
    rocke_value_t* p_dg_N;
    rocke_value_t* p_dg_K;
    rocke_value_t* p_dY_stride_n;
    rocke_value_t* p_dY_stride_do;
    rocke_value_t* p_dY_stride_ho;
    rocke_value_t* p_dY_stride_wo;
    rocke_value_t* p_X_stride_n;
    rocke_value_t* p_X_stride_di;
    rocke_value_t* p_X_stride_hi;
    rocke_value_t* p_X_stride_wi;
    rocke_value_t* p_dW_stride_k;
    rocke_value_t* p_dW_stride_z;
    rocke_value_t* p_dW_stride_y;
    rocke_value_t* p_dW_stride_x;
    rocke_value_t* p_W_stride_k;
    rocke_value_t* p_W_stride_y;
    rocke_value_t* p_W_stride_x;
    rocke_value_t* p_dX_stride_n;
    rocke_value_t* p_dX_stride_hi;
    rocke_value_t* p_dX_stride_wi;
    /* wgrad: k_wg -> (n, ho, wo) divides by Wo then Ho; n_wg -> (y, x, c)
     * divides by cpg then X. dgrad: m -> (n, hi, wi) divides by Wi then Hi. */
    rocke_value_t* p_magic_k_Do_mult;
    rocke_value_t* p_magic_k_Do_shift;
    rocke_value_t* p_magic_k_Ho_mult;
    rocke_value_t* p_magic_k_Ho_shift;
    rocke_value_t* p_magic_k_Wo_mult;
    rocke_value_t* p_magic_k_Wo_shift;
    rocke_value_t* p_magic_n_Y_mult;
    rocke_value_t* p_magic_n_Y_shift;
    rocke_value_t* p_magic_n_X_mult;
    rocke_value_t* p_magic_n_X_shift;
    rocke_value_t* p_magic_n_cpg_mult;
    rocke_value_t* p_magic_n_cpg_shift;
    rocke_value_t* p_magic_m_Hi_mult;
    rocke_value_t* p_magic_m_Hi_shift;
    rocke_value_t* p_magic_m_Wi_mult;
    rocke_value_t* p_magic_m_Wi_shift;

    /* D-side group base for the epilogue: g*kpg, folded into k_out.
     * Distinct from k_out_group_base above, which the A/B loaders use --
     * Python builds a second one next to the D descriptor, before the K-loop. */
    rocke_value_t* d_k_out_group_base;
    /* Pointwise D row pitch: p_kpg ungrouped (== K), p_K grouped, where a
     * group's kpg columns sit at g*kpg (d_k_out_group_base) in a row of K. */
    rocke_value_t* ir_d_pitch_pw;
    /* Negated offsets used by embed_dynamic (p_pH_neg = -p_pH, p_pW_neg = -p_pW) */
    rocke_value_t* p_pH_neg;
    rocke_value_t* p_pW_neg;
    rocke_value_t* p_pD_neg;

    /* ---- per-lane MMA fragment widths (off op) ---- */
    int a_per_lane; /* op.a_frag_len */
    int b_per_lane; /* op.b_frag_len */
    int c_per_lane; /* op.dst.frag_len (output partials and epilogues) */

    /* ---- block tile dims (aliases of spec geometry) ---- */
    int block_m; /* spec.tile_m */
    int block_n; /* spec.tile_n */
    int block_k; /* spec.tile_k */

    /* ---- block/warp/lane decomposition (the bound WarpGrid) ---- *
     * WarpGrid.from_atom(op, ...).bind(b, block_m_axis="y", block_n_axis="x").
     * The whole bound grid is held by value (its compile-time geometry + the SSA
     * tid/lane/warp_*_idx/block_*_off the epilogue helpers consume). The grid is
     * re-stamped (block_m_off/block_n_off) when chiplet_swizzle is on. */
    rocke_warp_grid_t grid;
    rocke_value_t* tid; /* grid.tid                                  */
    rocke_value_t* lane; /* grid.lane                                 */
    rocke_value_t* warp_id; /* grid.warp_id                              */
    rocke_value_t* warp_m_idx; /* grid.warp_m_idx                           */
    rocke_value_t* warp_n_idx; /* grid.warp_n_idx                           */

    /* ---- common geometry constants (SSA) ---- */
    rocke_value_t* c0; /* const_i32(0)         */
    rocke_value_t* c_block_k; /* const_i32(block_k)  */
    rocke_value_t* c_K_gemm; /* p_K_gemm, or p_K_gemm * c_gm under merge */

    /* ---- per-CTA tile origins (chiplet-swizzle aware) ---- */
    rocke_value_t* block_m_off_v; /* grid.block_m_off OR swizzled row*tile_m */
    rocke_value_t* block_n_off_v; /* grid.block_n_off OR swizzled col*tile_n */

    /* ---- grouped conv state (groups > 1; both NULL for groups == 1) ---- *
     * group_idx      = b.block_id_z()           (the CTA's group in [0, groups))
     * k_out_group_base = b.mul(group_idx, kpg)  (absolute output-filter base for B/D) */
    rocke_value_t* group_idx;
    rocke_value_t* k_out_group_base;

    /* ---- forward split-K state (spec.split_k > 1; all NULL / false off it) ----
     * The trailing ws_ptr / ws_bytes / ks / ks_count kernargs, the CTA's K
     * slice (z = group * ks_count + slice), and the slab base the epilogue adds
     * to every D offset. Mirrors the Python builder's `split` locals. */
    bool fwd_split;
    /* The atomic split-K forward (Python `_split`, fwd_split_k_atomic): the
     * slices atomic-add their partial tiles into the zeroed D; ks / ks_count
     * follow the problem block and there is no workspace. Exclusive with
     * fwd_split (the two-stage workspace split). */
    bool fwd_asplit;
    rocke_value_t* fwd_p_full_tiles; /* split_tail kernarg              */
    rocke_value_t* fwd_is_full; /* split_tail: tile runs unsplit         */
    rocke_value_t* fwd_p_sk_flags; /* split_det counters                */
    rocke_value_t* fwd_szf_idx; /* split_zero_first: the tile's flag word (NULL off) */
    rocke_value_t* fwd_p_sk_partials; /* split_det f32 partial slots    */
    rocke_value_t* fwd_skx_slice; /* split_xcd_remap: the remapped slice  */
    /* split_streamk / split_hybrid segment loop (open across the K loop and
     * the epilogue) and its per-segment state. */
    bool fsk_open;
    rocke_value_t* fsk_k_lo;
    rocke_value_t* fsk_k_hi;
    rocke_value_t* fsk_tile;
    rocke_value_t* shy_S;
    rocke_value_t* shy_H;
    rocke_value_t* shy_s;
    rocke_value_t* shy_prim;
    /* wgrad: the logical split-K slice (Python slice_id, after m_band). */
    rocke_value_t* wgrad_slice_id;
    /* wgrad sep_addr (1/2): the separable dY / X descriptors; wg_inc: the
     * sep_addr=2 carried-address state (wgrad.cpp), NULL off. */
    int wg_sep_addr;
    bool wg_is3d; /* the true (not stub) wgrad problem is 3-D */
    /* wgrad xwin: groups per workgroup, the group index (SGPR), the gn
     * virtual tile column, the logical slice for the workspace slab, the
     * per-group LDS tile rows, and the n_base of the workspace epilogue. */
    int wg_xg;
    rocke_value_t* wg_xg_idx;
    rocke_value_t* wg_gn_vx;
    rocke_value_t* wg_z_virtual;
    int wg_a_buf_rows;
    int wg_b_buf_rows;
    rocke_value_t* wg_xw_nb0;
    int wg_xw_nsub;
    /* rpf_fetch_late: called once after the MFMA phase's first fragment reads. */
    void (*after_first_reads)(void* user);
    void* after_first_reads_user;
    /* dgrad 3-D kernargs (Python params, is_3d). */
    rocke_value_t* p_W_stride_z;
    rocke_value_t* p_magic_m_Di_mult;
    rocke_value_t* p_magic_m_Di_shift;
    rocke_value_t* p_dX_stride_di;
    void* wg_inc;
    /* wgrad emit_mfma_phase a_row_off / b_row_off (prefetch_regs=2), NULL off. */
    rocke_value_t* wg_a_row_off;
    rocke_value_t* wg_b_row_off;
    rocke_value_t* fwd_p_ws;
    rocke_value_t* fwd_p_ws_bytes;
    rocke_value_t* fwd_p_ks;
    rocke_value_t* fwd_p_ks_count;
    rocke_value_t* fwd_slice_id;
    rocke_value_t* fwd_slab_base;

    /* ---- wgrad stream-K state (NULL off the stream-K path) ---- *
     * wgrad_c_kpg       = b.const_i32(kpg)  (grouped dY k_out fold, Python c_kpg)
     * wgrad_replica_sel = linear CTA index hashed into the workspace replica in
     *                     place of block_id_z (Python replica_sel). */
    rocke_value_t* wgrad_c_kpg;
    rocke_value_t* wgrad_replica_sel;

    /* ---- LDS plan + smem handles ---- */
    rocke_conv_lds_layout_t lds_layout; /* spec.effective_lds_layout()         */
    bool double_buffer; /* async_dma || unroll_k               */
    rocke_value_t* A_smem; /* smem_alloc A_smem                   */
    rocke_value_t* B_smem; /* smem_alloc B_smem                   */
    rocke_value_t* A_smem2; /* A_smem when single-buffer            */
    rocke_value_t* B_smem2; /* B_smem when single-buffer            */

    /* ---- per-warp MFMA tile counts ---- */
    int mfmas_m; /* spec.mfmas_per_warp_m   */
    int mfmas_n; /* spec.mfmas_per_warp_n   */
    int k_atoms; /* spec.k_atoms_per_tile_k */

    /* ---- accumulators ---- */
    rocke_value_t* acc_init; /* zero_vec_f32(op->srcs[2].frag_len) */
    /* The `accs` list: one zero-acc iter-arg per (mi, ni) warp MFMA tile, named
     * "acc_m{mi}_n{ni}" + the shared acc_init. */
    const char* acc_names[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* acc_inits[ROCKE_CONV_MAX_ACCS]; /* all == acc_init             */
    int num_accs; /* mfmas_m * mfmas_n           */

    /* ---- global -> LDS coalesced copy plan ---- */
    int threads; /* spec.block_size           */
    int load_vec; /* _choose_load_vec(spec)    */
    /* Python carries _def_vec_a and _def_vec_b separately; they are equal here
     * because default_vector_sizes derives both from cpg -- except under merge,
     * where B is forced scalar (the merged B tile is 1/Gm dense and the diagonal
     * mask is per-element, which a vector load cannot express). */
    int load_vec_b; /* load_vec, or 1 under merge */

    /* ---- coordinate-transform descriptors ---- */
    rocke_tensor_descriptor_t* A_desc; /* make_a_descriptor(p, decompose_m); NULL if pointwise */
    rocke_tensor_descriptor_t* B_desc; /* make_b_descriptor(p);              NULL if pointwise */
    /* D_desc is built lazily inside the epilogue phase (Python builds it per
     * epilogue fn); held here so an epilogue_override and the two stock
     * epilogues share one instance. NULL until the epilogue phase populates. */
    rocke_tensor_descriptor_t* D_desc;

    /* ---- pointwise fast-path (Python p.is_pointwise) ---- *
     * When true, A_desc / B_desc / D_desc are NULL and flat multiply+add
     * arithmetic is used instead of the coordinate-transform DAG.
     * Mirrors: if p.is_pointwise: A_desc = None; B_desc = None ...
     *
     * Forward conv: c_M_pw=p.M, c_C_pw=p.cpg, c_K_pw=p.kpg.
     * Wgrad:        c_M_pw=wg_M, c_C_pw=p.cpg, c_K_pw=p.kpg,
     *               c_wgK_pw=wg_K, c_wgN_pw=wg_N. */
    bool is_pointwise;
    int c_M_pw; /* forward: p.M;   wgrad: wg_M */
    int c_C_pw; /* forward: p.cpg; wgrad: p.cpg (input channels per group) */
    int c_K_pw; /* forward: p.kpg; wgrad: p.kpg (output channels per group) */
    int c_wgK_pw; /* wgrad only: wg_K (= N*Ho*Wo, reduction dim); 0 for forward */
    int c_wgN_pw; /* wgrad only: wg_N (= Y*X*C, N dim); 0 for forward */

    /* ---- pointwise IR constants (emitted before buffer resources, matching Python) ---- *
     * Python emits _c_C_ir, _c_K_ir, _c_M_ir, _always_valid (in that order)
     * before make_buffer_resource calls. We pre-emit and cache them so the
     * descriptor callbacks reuse rather than re-emit them. */
    rocke_value_t* ir_c_C_pw; /* const_i32(cpg)    — first  (fwd) / _c_K_ir=kpg (wgrad) */
    rocke_value_t* ir_c_K_pw; /* const_i32(kpg)    — second (fwd) / _c_C_ir=cpg (wgrad) */
    rocke_value_t* ir_c_M_pw; /* const_i32(M/wg_M) — third  (fwd) / _c_wgM_ir  (wgrad) */
    rocke_value_t* ir_always_valid; /* const_i32(1)  — fourth (fwd) / _c_wgN_ir  (wgrad) */
    /* Forward grouped pointwise only: g*cpg, the first input channel of the
     * group's slab in A's C-wide pixel row (Python _pw_a_chan_base). NULL when
     * ungrouped, where cpg == C and the flat A offset needs no base. */
    rocke_value_t* ir_pw_a_chan_base;
    rocke_value_t* ir_c_wgN_pw; /* wgrad only: const_i32(wg_N) — fifth */

    /* ---- optional B-descriptor override (wgrad only) ---- *
     * When non-NULL, rocke_conv_emit_load_phase calls this instead of
     * rocke_conv_b_descriptor. Used by wgrad to provide a different pointwise
     * formula for the X (input) B-tile descriptor. */
    rocke_loads_descriptor_fn b_descriptor_fn;

    /* ---- buffer resources (CK-Tile views over A/B/D) ---- */
    rocke_conv_buffer_resource_t a_buf_rsrc; /* make_buffer_resource(b, A, A_bytes) */
    rocke_conv_buffer_resource_t b_buf_rsrc; /* make_buffer_resource(b, Bp, B_bytes)*/
    rocke_conv_buffer_resource_t d_buf_rsrc; /* make_buffer_resource(b, D, D_bytes) */
    rocke_value_t* a_rsrc; /* a_buf_rsrc.rsrc                     */
    rocke_value_t* b_rsrc; /* b_buf_rsrc.rsrc                     */
    rocke_value_t* d_rsrc; /* d_buf_rsrc.rsrc                     */
    void* input_cache_context; /* input_cache_setup(...) return        */

    /* ---- loaders (exactly one family populated; the other side NULL) ---- *
     * async_dma=True  : a_loader/b_loader are AsyncTileLoader.from_tile(...).
     * async_dma=False : a_sync_loader/b_sync_loader are CoalescedTileLoader(...).
     * pipeline="wavelet": a_wavelet_loader/b_wavelet_loader are
     *   CoalescedTileLoader sized to num_load_waves * wave_size threads. */
    bool async_dma; /* spec.async_dma (cached)         */
    /* gfx1250 async K loop (wgrad only): the sync loaders' slot partition with
     * each chunk moved by global_load_async_to_lds from a_ptr / b_ptr instead of
     * a buffer load. Zeroed by the ctx memset, so fwd/dgrad are unaffected. */
    bool async_global_lds;
    rocke_value_t* a_ptr;
    rocke_value_t* b_ptr;
    /* spec.lds_k_outer (wgrad only). Zeroed by the ctx memset, so the forward
     * and dgrad drivers keep their exact previous behaviour. */
    bool lds_k_outer;
    /* Optional override for the A-operand descriptor on the ASYNC load path.
     * The sync path already has a_load_override; the async slot had no hook and
     * always called rocke_conv_a_descriptor, which is the forward descriptor.
     * NULL keeps that behaviour, so fwd/dgrad are unaffected. */
    rocke_loads_descriptor_fn a_descriptor_fn;
    /* Base added to every k offset the k-loop drivers hand to the load phase.
     * The forward conv passes a bare const_i32(it*block_k); wgrad's Python
     * emits b.add(k_lo, const_i32(...)) because its slice starts at the
     * split-K lower bound. NULL keeps the bare-const form, so fwd/dgrad emit
     * exactly what they emitted before. */
    rocke_value_t* kloop_k_lo;
    /* Iteration count for the unrolled / async k-loop drivers. 0 = derive from
     * the problem's full K_gemm, which is what the forward conv wants. wgrad
     * must override it: its stub problem carries the UNSLICED wg_K, while the
     * Python emitter sizes the loop from wg_K_padded()/split_k. They agree only
     * at split_k == 1, so without this the C engine emits a full-range
     * reduction under split-K atomics. */
    int kloop_num_iters;
    /* Runtime upper bound for the AOT k-loop drivers. NULL means "use
     * ctx->c_K_gemm", which is what the forward conv wants; wgrad/dgrad set it
     * to their split-K slice end. Together with kloop_k_lo this replaces the
     * old compile-time kloop_num_iters for every driver that now emits an
     * scf.for over a runtime extent. */
    rocke_value_t* kloop_k_hi;
    /* Offset whose tile is known to read as zero (the global reduction
     * extent). The ping-pong drivers compute a second tile per step and rely
     * on the one past an odd tile count reading zero; that only holds at the
     * real end of the tensor. When kloop_k_hi is a split-K slice end, set
     * this and the drivers redirect a prefetch at or past kloop_k_hi here, so
     * it cannot pull in the next slice's first tile. NULL = no redirect. */
    rocke_value_t* kloop_k_zero_fill;
    /* Atom edge + fragment length used by the K-outer transpose-read feed. */
    rocke_value_t* tr_lane_mod4;
    rocke_value_t* tr_grp16;
    /* Element type handed to the transpose read, mirroring Python's
     * _smem_dtype. Must not be left NULL: rocke_b_ds_read_tr16_b128 defaults a
     * NULL dtype to f16, and on gfx1250 that opcode is element-typed, so a bf16
     * kernel would select .v8f16 and feed half fragments to a bf16 WMMA. The
     * wave64 ds_read_b64_tr_b16 is type-agnostic, which is why gfx950 parity
     * never caught it. */
    const rocke_type_t* tr_dtype;
    /* _smem_dtype: the LDS element type of the operand tiles, keyed on the
     * *storage* dtype (rocke_conv_smem_dtype_for); NULL selects the f16 path.
     * Equal to the MMA operand type except under TF32 compute. */
    const rocke_type_t* smem_dtype;
    /* ir_dtype_a / ir_dtype_b: _ir_dtype(spec.data.dtype_a / dtype_b), the
     * storage element types of the A/B tensors, LDS tiles and tile loaders. */
    const rocke_type_t* ir_dtype_a;
    const rocke_type_t* ir_dtype_b;
    /* spec.data.is_tf32: each fp32 LDS fragment is reinterpreted as
     * vec<tf32xN> (rocke_conv_load_mma_operand). */
    bool is_tf32;
    /* Instruction-stream shape of one logical MMA step, for the compv3/compv4
     * scheduling hints: the ds_reads one fragment takes and the physical MFMAs
     * one atom issues. 1/1 for every non-TF32 atom; each builder sets both. */
    int ds_reads_per_frag;
    int mfmas_per_mma;
    rocke_async_tile_loader_t a_loader; /* async A loader (valid iff async)*/
    rocke_async_tile_loader_t b_loader; /* async B loader                  */
    bool have_async_loaders; /* true => a_loader/b_loader valid */
    rocke_coalesced_tile_loader_t a_sync_loader; /* sync A loader (valid iff sync)*/
    rocke_coalesced_tile_loader_t b_sync_loader; /* sync B loader                 */
    bool have_sync_loaders; /* true => *_sync_loader valid     */
    rocke_coalesced_tile_loader_t a_wavelet_loader; /* wavelet load-wave A loader     */
    rocke_coalesced_tile_loader_t b_wavelet_loader; /* wavelet load-wave B loader     */
    bool have_wavelet_loaders; /* true => *_wavelet_loader valid */

    /* ---- wavelet pipeline local state (populated when pipeline=="wavelet") ---- *
     * These mirror the variables the Python wavelet closure captures from the
     * enclosing build_implicit_gemm_conv scope.
     *
     *   load_tid   = b.sub(tid, b.const_i32(spec.block_size))
     *   is_math    = b.cmp_lt(warp_id, c_nmath)
     *   n_math_warps = spec.warp_m * spec.warp_n
     *   K_iters    = ceil(p.K_gemm / block_k) */
    rocke_value_t* wavelet_load_tid; /* load-wave-relative tid in [0, nloads*ws) */
    rocke_value_t* wavelet_is_math; /* i1: warp_id < n_math_warps             */
    int wavelet_n_math_warps;
    /* spec.block_size: the math waves' thread count, subtracted from tid to
     * get the load waves' local id. */
    int wavelet_math_block_size; /* warp_m * warp_n                        */
    int wavelet_K_iters; /* ceil(K_gemm / block_k)                 */
    int wavelet_epi_barriers; /* N_epi: extra barriers epilogue emits    */

    /* Set to true by rocke_conv_emit_kloop_wavelet to tell the build driver
     * that the epilogue has already been emitted inside the wavelet branches
     * (it cannot be deferred outside the scf_if_else / exec-mask sections). */
    bool epilogue_already_emitted;

    /* ---- schedule policy ---- */
    rocke_schedule_policy_t schedule; /* SchedulePolicy.for_pipeline(...)        */

    /* ---- mutable cell read by a_descriptor / b_descriptor ---- *
     * Python `k_off_capture = [None]`: emit_load_phase writes the current k0 so
     * the descriptor closures pick it up without recompiling the loaders. The
     * K-loop drivers also restore it (unroll_k path) to the consumed tile's
     * offset before the MFMA phase. */
    rocke_value_t* k_off_capture;

    /* ---- K-loop result accumulators ---- *
     * All three K-loop drivers write their final-tile accs here; the epilogue
     * phase reads final_accs. */
    rocke_value_t* final_accs[ROCKE_CONV_MAX_ACCS];
    int num_final_accs;

    /* ---- forward A/B addressing split into a K-invariant and a K-varying part ----
     * Python's split_ab block: when set, rocke_conv_a_descriptor /
     * rocke_conv_b_descriptor distribute the strides so LLVM can hoist the row
     * part out of the K loop. The constants are emitted by ctx_init before the
     * schedule prologue. */
    bool split_ab;
    rocke_value_t* split_neg_pH;
    rocke_value_t* split_neg_pW;
    rocke_value_t* split_ystep; /* dH * A_stride_hi */
    rocke_value_t* split_xstep; /* dW * A_stride_wi */
    rocke_value_t* split_group_base; /* group_idx * cpg (c_gm merged), NULL when ungrouped */

    /* spec.patch: the width-folded patch GEMM's A/B addressing (see
     * ImplicitGemmConvSpec.patch); patch_kgemm = Y * cpg, B's bound. */
    bool patch;
    rocke_value_t* patch_kgemm;

    /* spec.dtl: the DMA-staged two-stage K loop of the patch GEMM. dtl_cpr =
     * tile_k / 8 (16-byte chunks per tile row); dtl_mask = (min(cpr, 8) - 1)
     * << 3, the column XOR mask of the fragment reads. */
    bool dtl;
    int dtl_cpr;
    rocke_value_t* dtl_mask;
    /* 3-D split addressing (Python: the `if split_ab and p.is_3d:` block): the
     * depth origin's -pD and one filter-depth step dD * A_stride_di. NULL on 2-D. */
    rocke_value_t* split_neg_pD;
    rocke_value_t* split_zstep;
    /* _emit_fwd_kloops' c1 = b.const_i32(1) (the uniform-tap advance reads it). */
    rocke_value_t* uk_c1;
    /* emit_mfma_phase modes of the rpf_pingpong loop (all off by default):
     * pp_read collects the tile's fragments (no MFMA), pp_use runs MFMAs
     * [pp_i0, pp_i1) of collected fragments; _pp_part's b_only / b_from /
     * kk_from narrow the reads. vmi_pending: buffer_loads the next MFMA phase
     * spreads over its MFMAs (vmem_interleave). */
    struct rocke_conv_frag* pp_read;
    int pp_read_n;
    /* defer_mfma (Python _mfma_defer): while defer_on, emit_mfma_phase reads
     * the fragments of its last defer_n kk steps into defer_frags and leaves
     * their MFMAs to the caller. */
    bool defer_on;
    int defer_n;
    struct rocke_conv_frag* defer_frags;
    int defer_cnt;
    const struct rocke_conv_frag* pp_use;
    int pp_i0;
    int pp_i1;
    bool pp_b_only;
    int pp_b_from_p1; /* _pp_part["b_from"] + 1; 0 => None */
    int pp_kk_from;
    int vmi_pending;
    /* x-halo emit_mfma_phase arguments (NULL / 0 off): a_lds_rows, b_row_off,
     * a_shift_prev (the previous tap's A fragments per kk) and a_rec (this
     * tap's, recorded); xa_ring_off: the xh_yring region base row. */
    rocke_value_t** xh_a_rows;
    int xh_b_row_off;
    rocke_value_t* (*xh_prev)[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* (*xh_rec)[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* xa_ring_off;
    /* xh_stride_m: whether this workgroup ran the x-halo loop (epilogue map). */
    rocke_value_t* xsm_ok;
    /* _fetch_part (pp_split_fetch): skip an operand's global reads. */
    bool fetch_skip_a;
    bool fetch_skip_b;
    /* _fetch_part["hi"] (pp_end_guard): the uniform-tap fetch's end bound. */
    rocke_value_t* fetch_hi;
} rocke_conv_build_ctx_t;

/* One kk step's MFMA operands (Python load_frags' (a_rows, b_cols)). */
typedef struct rocke_conv_frag
{
    rocke_value_t* a[ROCKE_CONV_MAX_ACCS];
    int na;
    rocke_value_t* b[ROCKE_CONV_MAX_ACCS];
    int nb;
} rocke_conv_frag_t;

/* Python mul_u24: x * y with both operands masked to 24 bits so the backend
 * selects v_mul_u32_u24. Only for terms the host bounds (conv_args.MUL24_REDUCTION_LIMIT). */
rocke_value_t* rocke_conv_mul_u24(rocke_ir_builder_t* b, rocke_value_t* x, rocke_value_t* y);

/* Python magic_divmod with runtime Values: *quot = val // dim through the
 * magic pair, *rem = val - quot * dim (rocke_conv_mul_u24 when u24). */
void rocke_conv_magic_divmod(rocke_ir_builder_t* b,
                             rocke_value_t* val,
                             rocke_value_t* mult,
                             rocke_value_t* shift,
                             rocke_value_t* dim,
                             bool u24,
                             rocke_value_t** quot,
                             rocke_value_t** rem);

/* ===================================================================== *
 *  PHASE FUNCTIONS -- one per Python closure / module-level helper.
 *
 *  Each phase reads/writes only ctx (and the builder it carries). They emit IR
 *  in the byte-identical Python order. Names track the Python source so a
 *  reviewer can diff each .c against its closure.
 * ===================================================================== */

/* ----- module-level pure helpers (mirror the file-scope Python functions; they
 * take a ctx for uniformity even when they only read spec/op). ----- */

/* _conv_mma_family(arch) -> "wmma" (wave32) | "mma" (wave64). */
const char* rocke_conv_mma_family(const char* arch);

/* _resolve_conv_op(spec, arch) -> MmaOp. Sets the builder error on the
 * no-atom ValueError path and returns NULL. */
const rocke_mmaop_t* rocke_conv_resolve_op(rocke_ir_builder_t* b,
                                           const rocke_implicit_gemm_conv_spec_t* spec,
                                           const char* arch);

/* _choose_load_vec(spec) -> width. Thin adapter over rocke_choose_load_vec. */
int rocke_conv_choose_load_vec(const rocke_implicit_gemm_conv_spec_t* spec);

/* The default sync-path load width: rocke_conv_choose_load_vec clamped by the
 * per-group channel count (Python _sync_load_vecs without an explicit
 * vector_size_*). Reads the *merged* problem, so under group_merge the A run is
 * Gm wide. 0 when the tile admits no width. */
int rocke_conv_default_load_vec(const rocke_implicit_gemm_conv_spec_t* spec);

/* The B counterpart: rocke_conv_default_load_vec, except 1 under group_merge
 * (the merged B tile is 1/Gm dense and its diagonal mask is per-element, which
 * a vector load cannot express). */
int rocke_conv_default_load_vec_b(const rocke_implicit_gemm_conv_spec_t* spec);

/* Python _fwd_prefetch_global_regs_conflict: true (reason filled) when
 * spec->prefetch_global_regs cannot be honoured (async_dma, unroll_k, wavelet,
 * or more than ROCKE_CTL_MAX_VECS_PER_THREAD loads per thread per operand). */
/* Python is_fwd_patch_problem / _fwd_patch_conflict (ImplicitGemmConvSpec.patch). */
bool rocke_conv_is_fwd_patch_problem(const rocke_conv_problem_t* p);
bool rocke_conv_fwd_patch_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                 char* reason,
                                 size_t reason_cap);
/* Python _fwd_dtl_conflict: true (reason filled) when spec->dtl cannot be
 * honoured (on ``arch``, if non-NULL). */
bool rocke_conv_fwd_dtl_reason(const rocke_implicit_gemm_conv_spec_t* s,
                               const char* arch,
                               char* reason,
                               size_t reason_cap);
/* Python _fwd_out_nchw_reason: true (reason filled) when spec->out_nchw cannot
 * be built. family ("mma" / "wmma") NULL skips the arch gate. */
bool rocke_conv_fwd_out_nchw_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                    const char* family,
                                    char* reason,
                                    size_t reason_cap);
/* Python dtl_arch_reason: true (reason filled) when ``arch`` has no 16-byte
 * DRAM->LDS DMA for the dtl K loops. arch == NULL (the arch-free validate)
 * never refuses; an unknown arch is refused by the caller itself. */
bool rocke_conv_dtl_arch_reason(const char* arch, char* reason, size_t reason_cap);
bool rocke_conv_fwd_prefetch_global_regs_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                                char* reason,
                                                size_t reason_cap);

/* _emit_mfma(b, atom, a, bv, c): atom.emit MFMA dispatch. */
rocke_value_t* rocke_conv_emit_mfma(rocke_ir_builder_t* b,
                                    const rocke_mfma_atom_t* atom,
                                    rocke_value_t* a,
                                    rocke_value_t* bv,
                                    rocke_value_t* c);

/* fwd_split_k_atomic(spec): split_k > 1 on wave64 MFMA, on a 3-D problem or
 * with split_atomic -- the atomic split-K forward rather than the two-stage
 * workspace split. */
bool rocke_conv_fwd_split_k_atomic(const rocke_implicit_gemm_conv_spec_t* s);
/* The split_atomic rule of fwd_split_k_conflict: false with Python's reason when
 * split_atomic is set off a 2-D wave64 split. */
bool rocke_conv_fwd_split_atomic_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                    char* reason,
                                    size_t reason_cap);
/* Python _fxd_wave_rows / _xhalo_a_rows / _xhalo_b_rows. */
int rocke_conv_fxd_wave_rows(const rocke_implicit_gemm_conv_spec_t* s);
/* Python fwd_split_det_slab_m_chunks: split_det 3 stages its f32 partial tile
 * through LDS in this many row slabs (cshuffle_m_chunks, doubled while a slab
 * exceeds 32 KB and the warp's M atoms still divide). Shared by the epilogue
 * and the LDS budget. */
int rocke_conv_fwd_split_det_slab_m_chunks(const rocke_implicit_gemm_conv_spec_t* s);
int rocke_conv_xhalo_a_rows(const rocke_implicit_gemm_conv_spec_t* s);
int rocke_conv_xhalo_b_rows(const rocke_implicit_gemm_conv_spec_t* s);

/* fwd_split_k_conflict(spec) for the wave64 MFMA atomic split-K forward (the
 * knobs the C port carries): false with the reason when Python's returns a
 * non-empty string. */
bool rocke_conv_fwd_asplit_conflict_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                       char* reason,
                                       size_t reason_cap);
/* _fwd_kloop_conflict(spec) for the knobs the C port carries (xcd_remap,
 * m_band): false with the reason when Python's returns a non-empty string. */
bool rocke_conv_fwd_kloop_conflict_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                      char* reason,
                                      size_t reason_cap);

/* _ir_dtype(dtype): "fp16" -> f16, "bf16" -> bf16, "fp32" -> f32. Any other
 * spelling sets the builder's ValueError (a TF32 spelling with the "compute
 * mode, not a storage dtype" text) and returns NULL. */
const rocke_type_t* rocke_conv_ir_dtype(rocke_ir_builder_t* b, const char* dtype);

/* The _DTYPE_TO_IR lookup alone (no builder): NULL for an unsupported dtype,
 * where _ir_dtype would raise. NULL dtype is the "fp16" default. */
const rocke_type_t* rocke_conv_ir_dtype_lookup(const char* dtype);

/* _smem_dtype_for(dtype): the LDS element type for a *storage* dtype; NULL
 * selects the f16 path. Keyed on storage, never on the MMA dtype: a TF32
 * kernel keeps fp32 tiles in LDS and only reinterprets the fragment it reads. */
const rocke_type_t* rocke_conv_smem_dtype_for(const char* dtype);

/* _emit_smem_load(b, smem, row, col, n, smem_dtype=None): a non-f16
 * smem_dtype reads smem_load_vN of that type (an fp32 n == 1 read is
 * extracted to a scalar); NULL / f16 takes the f16 n == 4 fast path, else
 * smem_load_vN_f16. */
rocke_value_t* rocke_conv_emit_smem_load(rocke_ir_builder_t* b,
                                         rocke_value_t* smem,
                                         rocke_value_t* row,
                                         rocke_value_t* col,
                                         int n,
                                         const rocke_type_t* smem_dtype);

/* rocke_conv_emit_smem_load with an explicit LDS element type (NULL / f16: the
 * f16 path); the name the 3-D K-loop twins use. */
static inline rocke_value_t* rocke_conv_emit_smem_load_dt(rocke_ir_builder_t* b,
                                                          rocke_value_t* smem,
                                                          rocke_value_t* row,
                                                          rocke_value_t* col,
                                                          int n,
                                                          const rocke_type_t* dtype)
{
    return rocke_conv_emit_smem_load(b, smem, row, col, n, dtype);
}

/* _to_mma_operand(b, frag, data): hand an fp32 LDS fragment to a TF32 MMA as
 * vec<tf32xN> (a bitcast, no rounding). Every non-TF32 spec gets frag back. */
rocke_value_t* rocke_conv_to_mma_operand(rocke_ir_builder_t* b, rocke_value_t* frag, bool is_tf32);

/* _load_mma_operand(b, smem, row, col, n, smem_dtype=, data=): one MFMA
 * operand fragment from LDS, in the type the MMA consumes. Non-TF32 specs take
 * exactly rocke_conv_emit_smem_load; under TF32 the fp32 fragment is read in
 * loads of at most ROCKE_CONV_TF32_LDS_LOAD_MAX elements, concatenated, then
 * reinterpreted once as vec<tf32xN>. */
rocke_value_t* rocke_conv_load_mma_operand(rocke_ir_builder_t* b,
                                           rocke_value_t* smem,
                                           rocke_value_t* row,
                                           rocke_value_t* col,
                                           int n,
                                           const rocke_type_t* smem_dtype,
                                           bool is_tf32);

/* _mfma_issues_per_mma(op): the physical MFMAs one logical op issues (3 for
 * the gfx950 BF16x3 TF32 emulation, 1 for every native atom). */
int rocke_conv_mfma_issues_per_mma(const rocke_mmaop_t* op);

/* _emit_frag_smem_load(b, src, mn_in_atom, k_in_atom, atom_mn_base, k_tile_base,
 * frag_len): one frag_len-wide operand fragment from a row-major LDS tile
 * (8-wide chunked + vec_concat for wide WMMA frags). */
/* K-outer transpose-read fragment feed. Takes lane and the two hoisted lane
 * constants directly rather than a build ctx, so both the shared compute phase
 * (wgrad, A and B) and dgrad's own operand fetch (B only) can call it without
 * duplicating the lane mapping. See conv_implicit_gemm_conv_compute_phase.cpp. */
/* Operand dtype string -> element type for the K-outer transpose read.
 * Mirrors Python's _smem_dtype fallback to F16; never returns NULL. */
const rocke_type_t* rocke_conv_tr_elem_dtype(const char* a_dtype);

rocke_value_t* rocke_conv_tr_frag(rocke_ir_builder_t* b,
                                  rocke_value_t* lane,
                                  rocke_value_t* tr_lane_mod4,
                                  rocke_value_t* tr_grp16,
                                  rocke_value_t* smem,
                                  rocke_value_t* mn_base,
                                  rocke_value_t* k_base,
                                  int mn_atom,
                                  int n,
                                  int wave_size,
                                  const rocke_type_t* dtype);

rocke_value_t* rocke_conv_emit_frag_smem_load(rocke_ir_builder_t* b,
                                              rocke_value_t* src,
                                              rocke_value_t* mn_in_atom,
                                              rocke_value_t* k_in_atom,
                                              rocke_value_t* atom_mn_base,
                                              rocke_value_t* k_tile_base,
                                              int frag_len,
                                              const rocke_type_t* smem_dtype);

/* _apply_accumulator_epilogue(b, epilogue, accs[n], out_accs[n]): apply the
 * static fp32 ConvAccumulatorEpilogue per-lane then re-pack. Identity copies
 * through. Writes out_accs (length num_accs). */
void rocke_conv_apply_accumulator_epilogue(rocke_ir_builder_t* b,
                                           const rocke_conv_acc_epilogue_t* epilogue,
                                           rocke_value_t* const* accs,
                                           int num_accs,
                                           rocke_value_t** out_accs);

/* ----- descriptor address closures (ctx-driven; read ctx->k_off_capture) ----- */

/* a_descriptor(ctx, row, col) -> (off, valid). The conv-coord-transform DAG:
 * k = k_off_capture + col; m (or n/ho/wo via a_mhw_index_fn) from row. Writes
 * the valid predicate through *out_valid (NULL == always in-bounds). This is the
 * rocke_loads_descriptor_fn the loaders call; ctx is passed as `user`. */
rocke_value_t* rocke_conv_a_descriptor(rocke_ir_builder_t* b,
                                       rocke_value_t* row,
                                       rocke_value_t* col,
                                       rocke_value_t** out_valid,
                                       void* ctx_user);

/* b_descriptor(ctx, row, col) -> (off, valid). KYXC: k_out = block_n_off + row;
 * k_gemm = k_off_capture + col. Same rocke_loads_descriptor_fn contract. */
rocke_value_t* rocke_conv_b_descriptor(rocke_ir_builder_t* b,
                                       rocke_value_t* row,
                                       rocke_value_t* col,
                                       rocke_value_t** out_valid,
                                       void* ctx_user);

/* b_descriptor for group_merge > 1: splits k_gemm into (y, x, g_k) with g_k
 * innermost and ANDs the diagonal predicate g_k == g_n onto the load's valid.
 * Installed into ctx->b_descriptor_fn by the build glue, so both loader legs
 * pick it up. Same rocke_loads_descriptor_fn contract.
 *
 * Mirrors Python b_descriptor_merged (conv_implicit_gemm.py). Putting the mask
 * on the *weight* load rather than the store is what keeps the output store
 * dense: an invalid element takes the buffer descriptor's OOB sentinel and
 * reads back as hardware zero, so the redundant MAC is a no-op and no memory
 * traffic is issued. */
rocke_value_t* rocke_conv_b_descriptor_merged(rocke_ir_builder_t* b,
                                              rocke_value_t* row,
                                              rocke_value_t* col,
                                              rocke_value_t** out_valid,
                                              void* ctx_user);

/* ----- load / compute closures (ctx-driven) ----- */

/* emit_load_phase(ctx, k_off, A_dst, B_dst): one K-tile global->LDS copy. Sets
 * ctx->k_off_capture = k_off, then dispatches the async (AsyncTileLoader +
 * raw_ptr_buffer_load_lds) or sync (CoalescedTileLoader) path, honouring the
 * a_load_override hook on the sync path. */
void rocke_conv_emit_load_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* k_off,
                                rocke_value_t* A_dst,
                                rocke_value_t* B_dst);

/* emit_wmma_phase(ctx, A_src, B_src, iter_vars[n], out_accs[n]): one K-tile of
 * WMMA atoms, fully MMA-contract driven (gfx1151). Reads iter_vars (length
 * ctx->num_accs), writes the new accs into out_accs. */
void rocke_conv_emit_wmma_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                rocke_value_t** out_accs);

/* emit_mfma_phase(ctx, A_src, B_src, iter_vars[n], out_accs[n]): one K-tile of
 * MFMAs across every per-warp atom position + K step. Delegates to
 * rocke_conv_emit_wmma_phase on RDNA. Honours the a_operand_override hook and
 * emits the compv3/compv4 sched_group_barrier hints at each kk step's tail. */
void rocke_conv_emit_mfma_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                rocke_value_t** out_accs);

/* ----- K-loop drivers (ctx-driven; write ctx->final_accs) ----- *
 * Exactly one is called per build, chosen as Python does:
 *   unroll_k                -> rocke_conv_emit_kloop_unroll
 *   else not async_dma      -> rocke_conv_emit_kloop_simple  (mem/compv3/compv4/basic)
 *   else (async_dma)        -> rocke_conv_emit_kloop_async */

/* spec.unroll_k branch (lines 1276-1310): double-buffered Python-unrolled
 * software pipeline (ping-pong A_smem/A_smem2). */
void rocke_conv_emit_kloop_unroll(rocke_conv_build_ctx_t* ctx);

/* not-async branch (lines 1311-1319): single scf.for_iter load+sync+mfma+sync.
 * Covers mem, compv3, compv4, and basic (basic now uses the same runtime loop). */
void rocke_conv_emit_kloop_simple(rocke_conv_build_ctx_t* ctx);

/* prefetch_global_regs branch (forward and wgrad): the register-prefetch form
 * of the single-buffer synchronous loop. Tile k+1's global reads are issued
 * after the LDS-only barrier that publishes tile k and are carried in VGPRs
 * into the next iteration. Mirrors Python emit_prefetch_global_regs_kloop
 * (_conv_implicit_gemm_common.py), which both builders call. */
void rocke_conv_emit_kloop_prefetch_global_regs(rocke_conv_build_ctx_t* ctx);

/* dtl branch (forward patch GEMM): two LDS stages filled by 16-byte
 * DRAM->LDS DMAs, the loop unrolled 2x so each phase names its stage (wait,
 * barrier, refill the other stage, MFMAs). Mirrors Python's
 * ``elif spec.dtl:`` K-loop branch and emit_dtl_load. */
void rocke_conv_emit_kloop_dtl(rocke_conv_build_ctx_t* ctx);

/* dtl_col(row, col): the dtl fragment read's column, col ^ ((row << 3) &
 * dtl_mask); col unchanged when spec.dtl is off. */
rocke_value_t*
    rocke_conv_dtl_col(rocke_conv_build_ctx_t* ctx, rocke_value_t* row, rocke_value_t* col);

/* Python dma_lds_at: one 16-byte DRAM->LDS DMA per lane (inline asm
 * "s_add_u32 m0, $3, <imm>; buffer_load_dwordx4 $0, $1, $2 offen lds") into
 * LDS at the wave-uniform SGPR base plus imm. Shared with the dgrad dtl loop. */
void rocke_conv_dma_lds_at(rocke_ir_builder_t* b,
                           rocke_value_t* rsrc,
                           rocke_value_t* base,
                           int imm,
                           rocke_value_t* voff,
                           rocke_value_t* soff);
/* The reg_prefetch K loops (Python _emit_fwd_kloops, the plain "k" loop):
 * reg_prefetch 1 (one LDS buffer) and 2 (x2-unrolled ping-pong + tail), with
 * the lds_xor stores. Writes ctx->final_accs. */
void rocke_conv_emit_fwd_kloops(rocke_conv_build_ctx_t* ctx);

/* Python _eqx_chan: the B LDS row's output channel (epi_quad_xpose 2/3/4). */
rocke_value_t* rocke_conv_eqx_chan(rocke_conv_build_ctx_t* ctx, rocke_value_t* r);

/* lds_xor column of tile element (row, col) (Python lds_swz). */
rocke_value_t*
    rocke_conv_lds_swz(rocke_conv_build_ctx_t* ctx, rocke_value_t* row, rocke_value_t* col);
/* Python _xa (xh_stride_m): the LDS (row, col) of x-halo A element (row, col). */
void rocke_conv_xa(rocke_conv_build_ctx_t* ctx,
                   rocke_value_t* row,
                   rocke_value_t* col,
                   rocke_value_t** prow_out,
                   rocke_value_t** col_out);

/* async_dma branch (lines 1320-1347): SoftwarePipeline.run_ping_pong over the
 * AsyncTileLoader path. (SoftwarePipeline is a peer port; the driver reproduces
 * its run_ping_pong sequencing inline against ctx until that port lands.) */
void rocke_conv_emit_kloop_async(rocke_conv_build_ctx_t* ctx);

/* gfx1250 async branch (wgrad only, ctx->async_global_lds): one-barrier
 * ping-pong over global_load_async_to_lds copies drained by s_wait_asynccnt. */
void rocke_conv_emit_kloop_async_global_lds(rocke_conv_build_ctx_t* ctx);

/* pipeline=="wavelet" branch (Python lines 1539-1797): dedicated load-wave /
 * math-wave split. Requires ctx->have_wavelet_loaders and the wavelet_* fields
 * to be populated by rocke_conv_build_ctx_init. Dispatches the WMMA
 * (scf_if_else) or MFMA (exec-mask) sub-path based on ctx->is_wmma. */
void rocke_conv_emit_kloop_wavelet(rocke_conv_build_ctx_t* ctx);

/* ----- epilogue (ctx-driven; reads ctx->final_accs) ----- */

/* The epilogue phase (lines 1349-1377): apply the accumulator epilogue, then
 * dispatch epilogue_override / cshuffle / wmma-direct / mfma-direct exactly as
 * the Python if/elif chain. Builds ctx->D_desc as needed. */
void rocke_conv_emit_epilogue(rocke_conv_build_ctx_t* ctx);

/* _emit_direct_epilogue(b, spec, accs[n], grid, d_rsrc): MFMA per-lane scalar
 * dtype_d store via DirectEpilogue + the D descriptor addr_fn. D_desc,
 * k_out_group_base (NULL when ungrouped) and the bounds are the kernel's
 * runtime values, exactly as for the cshuffle epilogue. slab_base (split-K,
 * else NULL) is added to every D offset; the caller then passes the spec with
 * dtype_d = "fp32", as Python hands the epilogue _epi_spec. */
void rocke_conv_emit_direct_epilogue(rocke_ir_builder_t* b,
                                     const rocke_implicit_gemm_conv_spec_t* spec,
                                     rocke_value_t* const* accs,
                                     int num_accs,
                                     const rocke_warp_grid_t* grid,
                                     rocke_value_t* d_rsrc,
                                     rocke_value_t* ir_d_pitch_pw,
                                     const rocke_tensor_descriptor_t* D_desc,
                                     rocke_value_t* k_out_group_base,
                                     rocke_value_t* slab_base,
                                     rocke_value_t* bound_m,
                                     rocke_value_t* bound_n);

/* _emit_direct_epilogue_wmma(b, spec, op, accs[n], warp_m_idx, warp_n_idx, lane,
 * block_m_off, block_n_off, d_rsrc, c0, ir_d_pitch_pw): WMMA per-lane fp16 store. */
void rocke_conv_emit_direct_epilogue_wmma(rocke_ir_builder_t* b,
                                          const rocke_implicit_gemm_conv_spec_t* spec,
                                          const rocke_mmaop_t* op,
                                          rocke_value_t* const* accs,
                                          int num_accs,
                                          rocke_value_t* warp_m_idx,
                                          rocke_value_t* warp_n_idx,
                                          rocke_value_t* lane,
                                          rocke_value_t* block_m_off,
                                          rocke_value_t* block_n_off,
                                          rocke_value_t* d_rsrc,
                                          rocke_value_t* c0,
                                          rocke_value_t* ir_d_pitch_pw,
                                          const rocke_tensor_descriptor_t* D_desc,
                                          rocke_value_t* k_out_group_base,
                                          rocke_value_t* slab_base,
                                          rocke_value_t* bound_m,
                                          rocke_value_t* bound_n);

/* _emit_cshuffle_epilogue(b, spec, accs[n], grid, d_rsrc, ir_d_pitch_pw): LDS-staged
 * cshuffle store via CShuffleEpilogue.from_grid + the D descriptor addr_fn. */
/* split_zero_first: slice 0 zeroes its D tile and raises the tile's flag
 * (Python _szf_idx block, emitted before the K loops). */
void rocke_conv_emit_fwd_szf_zero(rocke_conv_build_ctx_t* ctx);

void rocke_conv_emit_cshuffle_epilogue(rocke_ir_builder_t* b,
                                       const rocke_implicit_gemm_conv_spec_t* spec,
                                       rocke_value_t* const* accs,
                                       int num_accs,
                                       const rocke_warp_grid_t* grid,
                                       rocke_value_t* d_rsrc,
                                       rocke_value_t* ir_d_pitch_pw,
                                       const rocke_mmaop_t* op,
                                       const rocke_tensor_descriptor_t* D_desc,
                                       rocke_value_t* k_out_group_base,
                                       rocke_value_t* slab_base,
                                       const char* out_dtype,
                                       rocke_value_t* bound_m,
                                       rocke_value_t* bound_n,
                                       /* atomic split: D and its row pitch (NULL => store) */
                                       rocke_value_t* atomic_d,
                                       rocke_value_t* atomic_row_pitch,
                                       struct rocke_conv_build_ctx* sctx);

/* ----- driver-internal ctx population (the build prologue, lines 787-1032) ----
 * Splitting the long prologue out of the public entry keeps the glue TU small;
 * the driver calls this then the K-loop + epilogue phases. On any ValueError /
 * is_valid_spec reject it sets the builder error and returns false. */
bool rocke_conv_build_ctx_init(rocke_conv_build_ctx_t* ctx,
                               rocke_ir_builder_t* b,
                               const rocke_implicit_gemm_conv_spec_t* spec,
                               const char* arch,
                               const rocke_conv_build_overrides_t* overrides);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_INSTANCE_CONV_IMPLICIT_GEMM_INTERNAL_H */
