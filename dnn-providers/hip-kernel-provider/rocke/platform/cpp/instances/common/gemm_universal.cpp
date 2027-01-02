// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gemm_universal.c -- PUBLIC entry chunk of the C99 port of
 * rocke/instances/common/gemm_universal.py :: build_universal_gemm.
 *
 * SCOPE (this translation unit):
 *   - rocke_build_universal_gemm        (the driver: alloc+init ctx, then invoke
 *                                      the phase functions in Python order)
 *   - rocke_build_universal_gemm_new    (init-from-spec convenience wrapper)
 *   - rocke_gemm_universal_lower_to_llvm (build + lower-to-.ll convenience)
 *   - all_dispatcher_configs          (host-side config enumerator; see note)
 *
 * The phase functions (emit_load_phase, emit_mfma_phase, the K-loop selectors,
 * the epilogues, ...) live in PEER translation units and are declared in
 * rocke/instance_gemm_internal.h. This file only sets up the shared
 * rocke_gemm_build_ctx_t exactly as the Python prologue computes its locals, then
 * dispatches into those peers. The populate order below tracks
 * build_universal_gemm() top-to-bottom so a reviewer can diff line by line.
 */

#include <stdio.h> /* snprintf (C++ build: not pulled in transitively) */
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#include "rocke/instance_gemm_internal.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h"
#include "rocke/helper_rocke.helpers.grid.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/helper_rocke.helpers.tensor_view.h"
#include "rocke/lower_llvm.h"

/* File-local integer formatter (used for arena-stable acc names). Defined at
 * the bottom of this TU; forward-declared here so the driver can call it. */
static int rocke_gemm_itoa(int v, char* out);

/* ===================================================================== *
 *  module-level pure helpers used by the driver prologue
 *
 *  These mirror the file-scope Python helpers _resolve_mma_op / _storage_dtype
 *  / _mma_family. They are local to this TU (not declared in the internal
 *  header), so they are static. They are the prologue's "resolve environment"
 *  step (build_universal_gemm lines 308-364 in the Python).
 * ===================================================================== */

/* _mma_family(arch): "wmma" on RDNA (gfx11xx/gfx12xx), else "mma". The
 * canonical decision lives in the arch port; here we only need the family the
 * catalog query expects. We mirror the Python: RDNA targets => "wmma". */
static const char* rocke_gemm_mma_family(const char* arch)
{
    if(arch != NULL && (strncmp(arch, "gfx11", 5) == 0 || strncmp(arch, "gfx12", 5) == 0))
    {
        return "wmma";
    }
    return "mma";
}

/* _resolve_mma_op(spec, arch): resolve the warp-tile atom from the target
 * catalog. Returns NULL when the target has no atom for the shape+dtype. */
static const rocke_mmaop_t* rocke_gemm_resolve_mma_op(const rocke_gemm_universal_spec_t* spec,
                                                      const char* arch,
                                                      const rocke_archtarget_t* target)
{
    const char* a_name; /* A/B storage dtype (validated in _storage_dtype) */
    const rocke_gemm_tile_spec_t* t;
    if(spec == NULL || target == NULL)
    {
        return NULL;
    }
    t = &spec->tile;
    a_name = spec->data.dtype_a;
    return rocke_archtarget_op_for_shape(target,
                                         rocke_gemm_mma_family(arch),
                                         a_name,
                                         a_name,
                                         (strcmp(a_name, "fp64") == 0) ? "fp64" : "fp32",
                                         t->warp_tile_m,
                                         t->warp_tile_n,
                                         t->warp_tile_k,
                                         nullptr);
}

/* _validate_storage(spec): validate the spec's storage dtypes, then map the A/B
 * storage dtype string to its IR type and write C's to `c_ty_out` (when
 * non-NULL). A/B/C are homogeneous (f32 acc, or fp64 acc for fp64 storage)
 * except on the gfx1250 fp8/bf8 WMMA path, where A/B are 8-bit floats and C
 * stays 16-bit (there is no fp8 accumulator).
 * On a Python ValueError path this returns NULL and sets the builder's sticky
 * error. */
static const rocke_type_t* rocke_gemm_storage_dtype(rocke_ir_builder_t* b,
                                                    const rocke_gemm_universal_spec_t* spec,
                                                    const rocke_type_t** c_ty_out)
{
    const rocke_gemm_data_spec_t* d = &spec->data;
    const rocke_type_t* ty;
    const rocke_type_t* c_ty;

    {
        /* Python ValueError: set the builder's sticky error to its text. */
        char reason[256] = {0};
        if(!rocke_gemm_check_storage(spec, reason, sizeof(reason)))
        {
            rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
            return NULL;
        }
    }
    ty = rocke_gemm_dtype_ir(d->dtype_a);
    c_ty = rocke_gemm_dtype_ir(d->dtype_c);
    if(ty == NULL || c_ty == NULL)
    {
        /* io_ir_type's ValueError, through the helper that sets it. */
        return rocke_b_io_ir_type(b, ty == NULL ? d->dtype_a : d->dtype_c);
    }
    if(c_ty_out != NULL)
    {
        *c_ty_out = c_ty;
    }
    return ty;
}

/* Mirrors Python _dtype_bytes(dtype). */
int rocke_gemm_dtype_bytes(const char* dtype)
{
    const rocke_dtype_info_t* info = rocke_dtype_info(dtype);
    return (info != NULL) ? (info->encoded_bits / 8) : 2;
}

/* Mirrors Python _tdm_pipelined(trait). */
bool rocke_gemm_tdm_pipelined(const rocke_gemm_trait_spec_t* trait)
{
    return trait->tdm && trait->tdm_depth >= 2;
}

/* Mirrors Python _tdm_ring_depth(trait). */
int rocke_gemm_tdm_ring_depth(const rocke_gemm_trait_spec_t* trait)
{
    return (trait->tdm && trait->tdm_depth >= 3) ? trait->tdm_depth : 0;
}

/* _ilog2(x): bit_length()-1 for powers of two, else -1 (Python returns None). */
static int rocke_gemm_ilog2(int x)
{
    int n;
    if(x <= 0 || (x & (x - 1)) != 0)
    {
        return -1;
    }
    n = 0;
    while((x >> n) > 1)
    {
        ++n;
    }
    return n;
}

/* getenv override that mirrors int(os.environ.get(name, str(dflt))). */
static int rocke_gemm_env_int(const char* name, int dflt)
{
    const char* v = getenv(name);
    if(v == NULL || v[0] == '\0')
    {
        return dflt;
    }
    return (int)strtol(v, NULL, 10);
}

/* getenv string-equals helper, mirroring os.environ.get(name, dflt) == "1". */
static int rocke_gemm_env_eq(const char* name, const char* dflt, const char* want)
{
    const char* v = getenv(name);
    if(v == NULL || v[0] == '\0')
    {
        v = dflt;
    }
    return strcmp(v, want) == 0;
}

/* ===================================================================== *
 *  rocke_build_wsp3_gemm -- C99 port of gemm_wsp3.py :: build_wsp3_gemm.
 *
 *  Warp-specialized producer/consumer 3-stage GEMM (gfx950-only, fp16-only).
 *  Mirrors the Python emitter 1:1 so the LLVM .ll is byte-identical. The
 *  routing point in rocke_build_universal_gemm forwards every pipeline=="wsp3"
 *  spec here (the universal entry, the grouped/batched delegations).
 * ===================================================================== */

/* NUM_PRODUCER_WARPS default (gemm_wsp3.py module constant). */
#define ROCKE_WSP3_NUM_PRODUCER_WARPS 2
#define ROCKE_WSP3_MAX_ACCS ROCKE_GEMM_MAX_ACCS

/* _pick_load_vec(elems_a, elems_b, threads). */
static int rocke_wsp3_pick_load_vec(int elems_a, int elems_b, int threads)
{
    static const int cand[4] = {8, 4, 2, 1};
    int i;
    for(i = 0; i < 4; ++i)
    {
        int v = cand[i];
        if(elems_a % (v * threads) == 0 && elems_b % (v * threads) == 0)
        {
            return v;
        }
    }
    return 1;
}

/* Shared state captured by the three nested closures in gemm_wsp3.py
 * (_producer_load, _producer_load_async, _consumer_mfma). Mirrors exactly the
 * enclosing-function locals those closures reference. */
typedef struct rocke_wsp3_ctx
{
    rocke_ir_builder_t* b;
    const rocke_gemm_universal_spec_t* spec;
    const rocke_mmaop_t* op;
    const rocke_type_t* storage_dtype;
    int block_m, block_n, block_k;
    int load_vec, a_vecs, b_vecs;
    int wtm, wtn, wtk;
    int mfmas_m, mfmas_n, k_atoms;
    int a_per_lane, b_per_lane;
    int prod_threads;
    int dtl_dwords, dtl_halves, dtl_bpl;
    int a_passes, b_passes;
    int sched;
    /* SSA values */
    rocke_value_t *c0, *c_lv, *c_kdv, *c_prod, *c_block_k;
    rocke_value_t *tid, *lane;
    rocke_value_t *block_m_off, *block_n_off, *K;
    rocke_value_t *A_smem, *B_smem;
    rocke_tensor_view_t *a_view, *b_view, *a_lds_view, *b_lds_view;
    rocke_value_t *warp_m_off, *warp_n_off, *k_blk_kbase;
    rocke_value_t *m_in_atom, *n_in_atom;
    /* async-only */
    rocke_value_t *a_rsrc, *b_rsrc, *a_lds0, *b_lds0, *zsoff, *warp_off, *c2;
    rocke_value_t *c_chunks_per_row, *c_halves_per_chunk;
} rocke_wsp3_ctx_t;

/* _rc(vec_idx) -> (row, col). */
static void rocke_wsp3_rc(rocke_wsp3_ctx_t* w,
                          rocke_value_t* vec_idx,
                          rocke_value_t** row,
                          rocke_value_t** col)
{
    rocke_ir_builder_t* b = w->b;
    *row = rocke_b_div(b, vec_idx, w->c_kdv);
    *col = rocke_b_mul(b, rocke_b_mod(b, vec_idx, w->c_kdv), w->c_lv);
}

/* _producer_load(k_off, a_buf_row, b_buf_row): coalesced global->LDS for one
 * K-tile (global->VGPR->LDS). */
static void rocke_wsp3_producer_load(rocke_wsp3_ctx_t* w,
                                     rocke_value_t* k_off,
                                     rocke_value_t* a_buf_row,
                                     rocke_value_t* b_buf_row)
{
    rocke_ir_builder_t* b = w->b;
    rocke_tile_window_t a_gt, b_gt, a_lt, b_lt;
    int e;
    {
        int a_glen[3] = {1, w->block_m, w->block_k};
        int b_glen[3] = {1, w->block_n, w->block_k};
        rocke_value_t* a_gorigin[3] = {w->c0, w->block_m_off, k_off};
        rocke_value_t* b_gorigin[3] = {w->c0, w->block_n_off, k_off};
        rocke_make_tile_window(&a_gt, w->a_view, a_glen, a_gorigin, 3);
        rocke_make_tile_window(&b_gt, w->b_view, b_glen, b_gorigin, 3);
        int a_llen[2] = {0, w->block_k}; /* depth*block_m filled below */
        int b_llen[2] = {0, w->block_k};
        a_llen[0] = w->a_lds_view->desc.shape[0];
        b_llen[0] = w->b_lds_view->desc.shape[0];
        rocke_value_t* a_lorigin[2] = {w->c0, w->c0};
        rocke_value_t* b_lorigin[2] = {w->c0, w->c0};
        rocke_make_tile_window(&a_lt, w->a_lds_view, a_llen, a_lorigin, 2);
        rocke_make_tile_window(&b_lt, w->b_lds_view, b_llen, b_lorigin, 2);
    }
    for(e = 0; e < w->a_vecs; ++e)
    {
        rocke_value_t *row, *col, *val;
        rocke_value_t* vi
            = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), w->c_prod), w->tid);
        rocke_wsp3_rc(w, vi, &row, &col);
        rocke_value_t* gidx[3] = {w->c0, row, col};
        val = rocke_tile_window_load_vec(b, &a_gt, gidx, 3, w->load_vec);
        rocke_value_t* lidx[2] = {rocke_b_add(b, a_buf_row, row), col};
        rocke_tile_window_store_vec(b, &a_lt, lidx, 2, val, w->load_vec);
    }
    for(e = 0; e < w->b_vecs; ++e)
    {
        rocke_value_t *row, *col, *val;
        rocke_value_t* vi
            = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), w->c_prod), w->tid);
        rocke_wsp3_rc(w, vi, &row, &col);
        rocke_value_t* gidx[3] = {w->c0, row, col};
        val = rocke_tile_window_load_vec(b, &b_gt, gidx, 3, w->load_vec);
        rocke_value_t* lidx[2] = {rocke_b_add(b, b_buf_row, row), col};
        rocke_tile_window_store_vec(b, &b_lt, lidx, 2, val, w->load_vec);
    }
}

/* _producer_load_async(k_off, a_buf, b_buf): direct-to-LDS async loads. */
static void rocke_wsp3_producer_load_async(rocke_wsp3_ctx_t* w,
                                           rocke_value_t* k_off,
                                           rocke_value_t* a_buf,
                                           rocke_value_t* b_buf)
{
    rocke_ir_builder_t* b = w->b;
    int p;
    rocke_value_t* a_base = rocke_b_smem_ptr_add(
        b, rocke_b_smem_ptr_add(b, w->a_lds0, rocke_b_zext(b, a_buf, rocke_i64())), w->warp_off);
    rocke_value_t* b_base = rocke_b_smem_ptr_add(
        b, rocke_b_smem_ptr_add(b, w->b_lds0, rocke_b_zext(b, b_buf, rocke_i64())), w->warp_off);
    for(p = 0; p < w->a_passes; ++p)
    {
        rocke_value_t* lds
            = (p == 0) ? a_base
                       : rocke_b_smem_ptr_add(
                             b,
                             a_base,
                             rocke_b_zext(b,
                                          rocke_b_const_i32(b, p * w->prod_threads * w->dtl_bpl),
                                          rocke_i64()));
        rocke_value_t* cidx = rocke_b_add(b, w->tid, rocke_b_const_i32(b, p * w->prod_threads));
        rocke_value_t* row = rocke_b_div(b, cidx, w->c_chunks_per_row);
        rocke_value_t* col
            = rocke_b_mul(b, rocke_b_mod(b, cidx, w->c_chunks_per_row), w->c_halves_per_chunk);
        rocke_value_t* off = rocke_b_add(b,
                                         rocke_b_mul(b, rocke_b_add(b, w->block_m_off, row), w->K),
                                         rocke_b_add(b, k_off, col));
        rocke_b_async_buffer_load_lds_addr(
            b, w->a_rsrc, lds, rocke_b_mul(b, off, w->c2), w->zsoff, w->dtl_dwords, 2);
    }
    for(p = 0; p < w->b_passes; ++p)
    {
        rocke_value_t* lds
            = (p == 0) ? b_base
                       : rocke_b_smem_ptr_add(
                             b,
                             b_base,
                             rocke_b_zext(b,
                                          rocke_b_const_i32(b, p * w->prod_threads * w->dtl_bpl),
                                          rocke_i64()));
        rocke_value_t* cidx = rocke_b_add(b, w->tid, rocke_b_const_i32(b, p * w->prod_threads));
        rocke_value_t* row = rocke_b_div(b, cidx, w->c_chunks_per_row);
        rocke_value_t* col
            = rocke_b_mul(b, rocke_b_mod(b, cidx, w->c_chunks_per_row), w->c_halves_per_chunk);
        rocke_value_t* off = rocke_b_add(b,
                                         rocke_b_mul(b, rocke_b_add(b, w->block_n_off, row), w->K),
                                         rocke_b_add(b, k_off, col));
        rocke_b_async_buffer_load_lds_addr(
            b, w->b_rsrc, lds, rocke_b_mul(b, off, w->c2), w->zsoff, w->dtl_dwords, 2);
    }
}

/* _consumer_mfma(accs, a_buf_row, b_buf_row, out_new[num_accs]): one K-tile of
 * MFMAs for this consumer warp. */
static void rocke_wsp3_consumer_mfma(rocke_wsp3_ctx_t* w,
                                     rocke_value_t* const* accs,
                                     rocke_value_t* a_buf_row,
                                     rocke_value_t* b_buf_row,
                                     rocke_value_t** out_new)
{
    rocke_ir_builder_t* b = w->b;
    int num_accs = w->mfmas_m * w->mfmas_n;
    int kk, mi, ni, i;
    rocke_value_t* a_base = rocke_b_add(b, a_buf_row, w->warp_m_off);
    rocke_value_t* b_base = rocke_b_add(b, b_buf_row, w->warp_n_off);
    for(i = 0; i < num_accs; ++i)
    {
        out_new[i] = accs[i];
    }
    for(kk = 0; kk < w->k_atoms; ++kk)
    {
        rocke_value_t* col_base = rocke_b_add(b, w->k_blk_kbase, rocke_b_const_i32(b, kk * w->wtk));
        rocke_value_t* a_rows[ROCKE_WSP3_MAX_ACCS];
        rocke_value_t* b_cols[ROCKE_WSP3_MAX_ACCS];
        if(w->sched)
        {
            for(mi = 0; mi < w->mfmas_m; ++mi)
                a_rows[mi] = NULL;
            for(ni = 0; ni < w->mfmas_n; ++ni)
                b_cols[ni] = NULL;
            a_rows[0] = rocke_gemm_emit_smem_load(
                b,
                w->A_smem,
                rocke_b_add(
                    b, a_base, rocke_b_add(b, rocke_b_const_i32(b, 0 * w->wtm), w->m_in_atom)),
                col_base,
                w->a_per_lane,
                w->storage_dtype);
            rocke_b_s_setprio(b, 1);
            for(mi = 0; mi < w->mfmas_m; ++mi)
            {
                if(mi + 1 < w->mfmas_m)
                {
                    a_rows[mi + 1] = rocke_gemm_emit_smem_load(
                        b,
                        w->A_smem,
                        rocke_b_add(
                            b,
                            a_base,
                            rocke_b_add(b, rocke_b_const_i32(b, (mi + 1) * w->wtm), w->m_in_atom)),
                        col_base,
                        w->a_per_lane,
                        w->storage_dtype);
                }
                for(ni = 0; ni < w->mfmas_n; ++ni)
                {
                    if(mi == 0)
                    {
                        b_cols[ni] = rocke_gemm_emit_smem_load(
                            b,
                            w->B_smem,
                            rocke_b_add(
                                b,
                                b_base,
                                rocke_b_add(b, rocke_b_const_i32(b, ni * w->wtn), w->n_in_atom)),
                            col_base,
                            w->b_per_lane,
                            w->storage_dtype);
                    }
                    int flat = mi * w->mfmas_n + ni;
                    out_new[flat]
                        = rocke_gemm_emit_mma(b, w->op, a_rows[mi], b_cols[ni], out_new[flat]);
                    rocke_b_sched_barrier(b, 0);
                }
            }
            rocke_b_s_setprio(b, 0);
        }
        else
        {
            for(mi = 0; mi < w->mfmas_m; ++mi)
            {
                a_rows[mi] = rocke_gemm_emit_smem_load(
                    b,
                    w->A_smem,
                    rocke_b_add(
                        b, a_base, rocke_b_add(b, rocke_b_const_i32(b, mi * w->wtm), w->m_in_atom)),
                    col_base,
                    w->a_per_lane,
                    w->storage_dtype);
            }
            for(ni = 0; ni < w->mfmas_n; ++ni)
            {
                b_cols[ni] = rocke_gemm_emit_smem_load(
                    b,
                    w->B_smem,
                    rocke_b_add(
                        b, b_base, rocke_b_add(b, rocke_b_const_i32(b, ni * w->wtn), w->n_in_atom)),
                    col_base,
                    w->b_per_lane,
                    w->storage_dtype);
            }
            int flat = 0;
            for(mi = 0; mi < w->mfmas_m; ++mi)
            {
                for(ni = 0; ni < w->mfmas_n; ++ni)
                {
                    out_new[flat]
                        = rocke_gemm_emit_mma(b, w->op, a_rows[mi], b_cols[ni], out_new[flat]);
                    flat += 1;
                }
            }
        }
    }
}

rocke_kernel_def_t* rocke_build_wsp3_gemm(rocke_ir_builder_t* b,
                                          const rocke_gemm_universal_spec_t* spec,
                                          const char* arch)
{
    const rocke_gemm_tile_spec_t* t;
    const rocke_mmaop_t* op;
    const rocke_archtarget_t* target;
    const rocke_type_t* storage_dtype;
    int a_per_lane, b_per_lane, c_per_lane;
    int block_m, block_n, block_k;
    int warp_m, warp_n, wtm, wtn, wtk;
    int mfmas_m, mfmas_n, k_atoms;
    int n_prod_warps, n_cons_warps, total_warps, wave, block_size, prod_threads;
    int a_total, b_total, load_vec, a_vecs, b_vecs, kdv;
    int depth, e;
    int sched, async_mode;
    int DTL_DWORDS = 4, DTL_HALVES = 8, DTL_BPL = 16;
    int async_ok, a_chunks, b_chunks, a_passes, b_passes, loads_per_tile;
    int a_buf_bytes, b_buf_bytes, prologue_tiles, keep_vmcnt;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    /* Python: gfx950-only; fp16 A/B only. */
    if(strcmp(arch, "gfx950") != 0)
    {
        return NULL;
    }
    if(strcmp(spec->data.dtype_a, "fp16") != 0 || strcmp(spec->data.dtype_b, "fp16") != 0)
    {
        return NULL;
    }

    target = rocke_archtarget_from_gfx(arch);
    op = rocke_gemm_resolve_mma_op(spec, arch, target);
    if(op == NULL)
    {
        return NULL;
    }
    rocke_gemm_atom_frag_lengths(op, &a_per_lane, &b_per_lane, &c_per_lane);
    /* Python gemm_wsp3.py calls _storage_dtype(spec) (= _validate_storage(spec)[0]);
     * A/B are fp16-only here (rejected above), so C never differs. */
    storage_dtype = rocke_gemm_storage_dtype(b, spec, NULL);
    if(storage_dtype == NULL)
    {
        return NULL;
    }

    t = &spec->tile;
    block_m = t->tile_m;
    block_n = t->tile_n;
    block_k = t->tile_k;
    warp_m = t->warp_m;
    warp_n = t->warp_n;
    wtm = t->warp_tile_m;
    wtn = t->warp_tile_n;
    wtk = t->warp_tile_k;
    mfmas_m = (block_m / warp_m) / wtm;
    mfmas_n = (block_n / warp_n) / wtn;
    k_atoms = block_k / wtk;

    n_prod_warps = rocke_gemm_env_int("CK_WSP3_PROD", ROCKE_WSP3_NUM_PRODUCER_WARPS);
    n_cons_warps = warp_m * warp_n;
    total_warps = n_prod_warps + n_cons_warps;
    wave = spec->wave_size;
    block_size = total_warps * wave;
    prod_threads = n_prod_warps * wave;

    a_total = block_m * block_k;
    b_total = block_n * block_k;
    load_vec = rocke_wsp3_pick_load_vec(a_total, b_total, prod_threads);
    a_vecs = a_total / load_vec / prod_threads;
    b_vecs = b_total / load_vec / prod_threads;
    kdv = block_k / load_vec;

    /* IRBuilder(spec.kernel_name()): set the kernel symbol. */
    {
        char uni_name[1024];
        if(rocke_gemm_universal_kernel_name(spec, uni_name, sizeof(uni_name)) != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "build_wsp3_gemm: kernel_name() overflow");
            return NULL;
        }
        b->kernel->name = rocke_arena_strdup(&b->arena, uni_name);
        if(b->kernel->name == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "build_wsp3_gemm: kernel name OOM");
            return NULL;
        }
    }
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", block_size);
    if(spec->trait.waves_per_eu_set)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->trait.waves_per_eu);
    }

    /* ---- params ---- */
    rocke_value_t *A, *Bp, *C, *M, *N, *K;
    {
        rocke_param_opts_t opts;
        const rocke_type_t* ptr_storage = rocke_ptr_type(b, storage_dtype, "global");
        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.readonly = true;
        opts.readonly_set = true;
        opts.align = 16;
        opts.align_set = true;
        A = rocke_b_param(b, "A", ptr_storage, &opts);
        Bp = rocke_b_param(b, "B", ptr_storage, &opts);
        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.writeonly = true;
        opts.writeonly_set = true;
        opts.align = 16;
        opts.align_set = true;
        C = rocke_b_param(b, "C", ptr_storage, &opts);
        M = rocke_b_param(b, "M", rocke_i32(), NULL);
        N = rocke_b_param(b, "N", rocke_i32(), NULL);
        K = rocke_b_param(b, "K", rocke_i32(), NULL);
    }
    (void)M;
    (void)N;

    /* ---- constants ---- */
    rocke_value_t* c0 = rocke_b_const_i32(b, 0);
    rocke_value_t* c_wave = rocke_b_const_i32(b, wave);
    rocke_value_t* c_block_k = rocke_b_const_i32(b, block_k);
    rocke_value_t* c_block_m = rocke_b_const_i32(b, block_m);
    rocke_value_t* c_block_n = rocke_b_const_i32(b, block_n);
    rocke_value_t* c_prod = rocke_b_const_i32(b, prod_threads);
    rocke_value_t* c_lv = rocke_b_const_i32(b, load_vec);
    rocke_value_t* c_kdv = rocke_b_const_i32(b, kdv);
    rocke_value_t* c_nprodw = rocke_b_const_i32(b, n_prod_warps);
    rocke_value_t* c_warpn = rocke_b_const_i32(b, warp_n);

    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* warp_id = rocke_b_div(b, tid, c_wave);
    rocke_value_t* lane = rocke_b_mod(b, tid, c_wave);
    rocke_value_t* is_producer = rocke_b_cmp_lt(b, warp_id, c_nprodw);
    rocke_value_t* is_consumer = rocke_b_cmp_ge(b, warp_id, c_nprodw);
    rocke_value_t* cwarp = rocke_b_sub(b, warp_id, c_nprodw);
    rocke_value_t* cwarp_m = rocke_b_div(b, cwarp, c_warpn);
    rocke_value_t* cwarp_n = rocke_b_mod(b, cwarp, c_warpn);

    /* Python evals b.block_id_*() BEFORE b.const_i32() (left-to-right call args);
     * bind each to a temp so the C right-to-left arg eval matches SSA ids. */
    rocke_value_t* bid_y = rocke_b_block_id_y(b);
    rocke_value_t* block_m_off = rocke_b_mul(b, bid_y, rocke_b_const_i32(b, block_m));
    rocke_value_t* bid_x = rocke_b_block_id_x(b);
    rocke_value_t* block_n_off = rocke_b_mul(b, bid_x, rocke_b_const_i32(b, block_n));

    depth = rocke_gemm_env_int("CK_WSP3_DEPTH", 2);
    rocke_value_t* cD = rocke_b_const_i32(b, depth);

    /* ---- LDS ring ---- */
    rocke_value_t* A_smem;
    rocke_value_t* B_smem;
    {
        int a_shape[2] = {depth * block_m, block_k};
        int b_shape[2] = {depth * block_n, block_k};
        A_smem = rocke_b_smem_alloc(b, storage_dtype, a_shape, 2, "A_smem");
        B_smem = rocke_b_smem_alloc(b, storage_dtype, b_shape, 2, "B_smem");
    }
    rocke_tensor_view_t a_lds_view, b_lds_view, a_view, b_view;
    {
        int al_shape[2] = {depth * block_m, block_k};
        int bl_shape[2] = {depth * block_n, block_k};
        rocke_make_global_view(&a_lds_view, A_smem, al_shape, 2, storage_dtype, NULL);
        a_lds_view.addr_space = ROCKE_ADDR_LDS;
        rocke_make_global_view(&b_lds_view, B_smem, bl_shape, 2, storage_dtype, NULL);
        b_lds_view.addr_space = ROCKE_ADDR_LDS;
        int g_shape[3] = {1, 1, 1};
        rocke_stride_t g_strides[3]
            = {rocke_stride_imm(1), rocke_stride_value(K), rocke_stride_imm(1)};
        rocke_make_global_view(&a_view, A, g_shape, 3, storage_dtype, g_strides);
        rocke_make_global_view(&b_view, Bp, g_shape, 3, storage_dtype, g_strides);
    }

    /* ---- async DTL plumbing (Phase 3) ---- */
    async_ok = (block_k % DTL_HALVES) == 0;
    a_chunks = (block_m * block_k) / DTL_HALVES;
    b_chunks = (block_n * block_k) / DTL_HALVES;
    a_passes = (a_chunks + prod_threads - 1) / prod_threads;
    b_passes = (b_chunks + prod_threads - 1) / prod_threads;
    loads_per_tile = a_passes + b_passes;
    a_buf_bytes = block_m * block_k * 2;
    b_buf_bytes = block_n * block_k * 2;

    rocke_value_t *c_chunks_per_row = NULL, *c_halves_per_chunk = NULL, *c2 = NULL;
    rocke_value_t *a_rsrc = NULL, *b_rsrc = NULL, *a_lds0 = NULL, *b_lds0 = NULL;
    rocke_value_t *zsoff = NULL, *warp_off = NULL;
    if(async_ok)
    {
        rocke_value_t* big;
        c_chunks_per_row = rocke_b_const_i32(b, block_k / DTL_HALVES);
        c_halves_per_chunk = rocke_b_const_i32(b, DTL_HALVES);
        c2 = rocke_b_const_i32(b, 2);
        big = rocke_b_const_i32(b, 0x7FFF0000);
        a_rsrc = rocke_b_buffer_rsrc(b, A, big);
        b_rsrc = rocke_b_buffer_rsrc(b, Bp, big);
        a_lds0 = rocke_b_smem_addr_of(b, A_smem);
        b_lds0 = rocke_b_smem_addr_of(b, B_smem);
        zsoff = rocke_b_const_i32(b, 0);
        warp_off = rocke_b_zext(
            b, rocke_b_mul(b, warp_id, rocke_b_const_i32(b, wave * DTL_BPL)), rocke_i64());
    }

    rocke_value_t* m_in_atom = rocke_b_mod(b, lane, rocke_b_const_i32(b, wtm));
    rocke_value_t* k_blk = rocke_b_div(b, lane, rocke_b_const_i32(b, wtm));
    rocke_value_t* n_in_atom = rocke_b_mod(b, lane, rocke_b_const_i32(b, wtn));
    rocke_value_t* warp_m_off = rocke_b_mul(b, cwarp_m, rocke_b_const_i32(b, mfmas_m * wtm));
    rocke_value_t* warp_n_off = rocke_b_mul(b, cwarp_n, rocke_b_const_i32(b, mfmas_n * wtn));
    rocke_value_t* k_blk_kbase = rocke_b_mul(b, k_blk, rocke_b_const_i32(b, a_per_lane));

    sched = rocke_gemm_env_eq("CK_WSP3_SCHED", "1", "1");

    int num_accs = mfmas_m * mfmas_n;

    /* Populate the closure-capture context once. */
    rocke_wsp3_ctx_t w;
    memset(&w, 0, sizeof(w));
    w.b = b;
    w.spec = spec;
    w.op = op;
    w.storage_dtype = storage_dtype;
    w.block_m = block_m;
    w.block_n = block_n;
    w.block_k = block_k;
    w.load_vec = load_vec;
    w.a_vecs = a_vecs;
    w.b_vecs = b_vecs;
    w.wtm = wtm;
    w.wtn = wtn;
    w.wtk = wtk;
    w.mfmas_m = mfmas_m;
    w.mfmas_n = mfmas_n;
    w.k_atoms = k_atoms;
    w.a_per_lane = a_per_lane;
    w.b_per_lane = b_per_lane;
    w.prod_threads = prod_threads;
    w.dtl_dwords = DTL_DWORDS;
    w.dtl_halves = DTL_HALVES;
    w.dtl_bpl = DTL_BPL;
    w.a_passes = a_passes;
    w.b_passes = b_passes;
    w.sched = sched;
    w.c0 = c0;
    w.c_lv = c_lv;
    w.c_kdv = c_kdv;
    w.c_prod = c_prod;
    w.c_block_k = c_block_k;
    w.tid = tid;
    w.lane = lane;
    w.block_m_off = block_m_off;
    w.block_n_off = block_n_off;
    w.K = K;
    w.A_smem = A_smem;
    w.B_smem = B_smem;
    w.a_view = &a_view;
    w.b_view = &b_view;
    w.a_lds_view = &a_lds_view;
    w.b_lds_view = &b_lds_view;
    w.warp_m_off = warp_m_off;
    w.warp_n_off = warp_n_off;
    w.k_blk_kbase = k_blk_kbase;
    w.m_in_atom = m_in_atom;
    w.n_in_atom = n_in_atom;
    w.a_rsrc = a_rsrc;
    w.b_rsrc = b_rsrc;
    w.a_lds0 = a_lds0;
    w.b_lds0 = b_lds0;
    w.zsoff = zsoff;
    w.warp_off = warp_off;
    w.c2 = c2;
    w.c_chunks_per_row = c_chunks_per_row;
    w.c_halves_per_chunk = c_halves_per_chunk;

    /* depth==1 serialized path. */
    if(depth == 1)
    {
        /* producer scf.if */
        rocke_if_t pif = rocke_b_scf_if(b, is_producer);
        rocke_b_region_enter(b, pif.then_region);
        {
            rocke_for_t pfor = rocke_b_scf_for(b, c0, K, c_block_k, "kp");
            rocke_b_region_enter(b, pfor.body);
            rocke_wsp3_producer_load(&w, pfor.iv, c0, c0);
            rocke_b_sync(b);
            rocke_b_sync(b);
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);

        /* consumer scf.if */
        rocke_if_t cif = rocke_b_scf_if(b, is_consumer);
        rocke_b_region_enter(b, cif.then_region);
        {
            rocke_iter_arg_t loop_args[ROCKE_WSP3_MAX_ACCS];
            char namebuf[ROCKE_WSP3_MAX_ACCS][24];
            int i;
            /* Python: accs0 = [_emit_zero_acc_op(b, op) for _ in range(N)] --
             * one DISTINCT zero-acc Value per accumulator. */
            for(i = 0; i < num_accs; ++i)
            {
                snprintf(namebuf[i], sizeof(namebuf[i]), "acc%d", i);
                loop_args[i].name = namebuf[i];
                loop_args[i].init = rocke_gemm_emit_zero_acc_op(b, op);
            }
            rocke_for_t cfor
                = rocke_b_scf_for_iter(b, c0, K, c_block_k, loop_args, num_accs, "kc", false, true);
            rocke_b_region_enter(b, cfor.body);
            {
                rocke_value_t* new_accs[ROCKE_WSP3_MAX_ACCS];
                rocke_b_sync(b);
                rocke_wsp3_consumer_mfma(&w, cfor.iter_vars, c0, c0, new_accs);
                rocke_b_sync(b);
                rocke_b_scf_yield(b, new_accs, num_accs);
            }
            rocke_b_region_leave(b);

            rocke_gemm_emit_epilogue_default(b,
                                             spec,
                                             op,
                                             cfor.op->results,
                                             num_accs,
                                             cwarp_m,
                                             cwarp_n,
                                             lane,
                                             block_m_off,
                                             block_n_off,
                                             M,
                                             N,
                                             C,
                                             c_per_lane,
                                             NULL,
                                             NULL,
                                             false,
                                             false);
        }
        rocke_b_region_leave(b);

        rocke_b_ret(b);
        return b->kernel;
    }

    /* depth>=2 ping-pong ring. */
    async_mode = rocke_gemm_env_eq("CK_WSP3_ASYNC", "0", "1") && async_ok;
    prologue_tiles = depth - 1;
    keep_vmcnt = (depth - 2) * loads_per_tile;
    if(rocke_gemm_env_eq("CK_WSP3_DRAIN", "", "1"))
    {
        keep_vmcnt = 0;
    }

    /* producer scf.if */
    {
        rocke_if_t pif = rocke_b_scf_if(b, is_producer);
        rocke_b_region_enter(b, pif.then_region);
        if(async_mode)
        {
            for(e = 0; e < prologue_tiles; ++e)
            {
                /* Python builds the 3 const args left-to-right. */
                rocke_value_t* k_arg = rocke_b_const_i32(b, e * block_k);
                rocke_value_t* a_arg = rocke_b_const_i32(b, e * a_buf_bytes);
                rocke_value_t* b_arg = rocke_b_const_i32(b, e * b_buf_bytes);
                rocke_wsp3_producer_load_async(&w, k_arg, a_arg, b_arg);
            }
        }
        else
        {
            for(e = 0; e < prologue_tiles; ++e)
            {
                /* Python builds the 3 const args left-to-right. */
                rocke_value_t* k_arg = rocke_b_const_i32(b, e * block_k);
                rocke_value_t* a_arg = rocke_b_const_i32(b, e * block_m);
                rocke_value_t* b_arg = rocke_b_const_i32(b, e * block_n);
                rocke_wsp3_producer_load(&w, k_arg, a_arg, b_arg);
            }
        }
        rocke_for_t pfor = rocke_b_scf_for(b, c0, K, c_block_k, "kp");
        rocke_b_region_enter(b, pfor.body);
        {
            rocke_value_t* knext
                = rocke_b_add(b, pfor.iv, rocke_b_const_i32(b, prologue_tiles * block_k));
            if(async_mode)
            {
                rocke_b_s_waitcnt(b, keep_vmcnt, -1, -1);
                rocke_b_s_barrier_bare(b);
                rocke_if_t nif = rocke_b_scf_if(b, rocke_b_cmp_lt(b, knext, K));
                rocke_b_region_enter(b, nif.then_region);
                {
                    rocke_value_t* tnext = rocke_b_div(b, knext, c_block_k);
                    rocke_value_t* wbuf = rocke_b_mod(b, tnext, cD);
                    /* Python evals the A buf-offset arg before the B one. */
                    rocke_value_t* a_arg = rocke_b_mul(b, wbuf, rocke_b_const_i32(b, a_buf_bytes));
                    rocke_value_t* b_arg = rocke_b_mul(b, wbuf, rocke_b_const_i32(b, b_buf_bytes));
                    rocke_wsp3_producer_load_async(&w, knext, a_arg, b_arg);
                }
                rocke_b_region_leave(b);
            }
            else
            {
                rocke_b_sync(b);
                rocke_if_t nif = rocke_b_scf_if(b, rocke_b_cmp_lt(b, knext, K));
                rocke_b_region_enter(b, nif.then_region);
                {
                    rocke_value_t* tnext = rocke_b_div(b, knext, c_block_k);
                    rocke_value_t* wbuf = rocke_b_mod(b, tnext, cD);
                    /* Python evals the A buf-row arg before the B one. */
                    rocke_value_t* a_arg = rocke_b_mul(b, wbuf, c_block_m);
                    rocke_value_t* b_arg = rocke_b_mul(b, wbuf, c_block_n);
                    rocke_wsp3_producer_load(&w, knext, a_arg, b_arg);
                }
                rocke_b_region_leave(b);
            }
        }
        rocke_b_region_leave(b);
        rocke_b_region_leave(b);
    }

    /* consumer scf.if */
    {
        rocke_if_t cif = rocke_b_scf_if(b, is_consumer);
        rocke_b_region_enter(b, cif.then_region);
        {
            rocke_iter_arg_t loop_args[ROCKE_WSP3_MAX_ACCS];
            char namebuf[ROCKE_WSP3_MAX_ACCS][24];
            int i;
            /* Python: one DISTINCT zero-acc Value per accumulator. */
            for(i = 0; i < num_accs; ++i)
            {
                snprintf(namebuf[i], sizeof(namebuf[i]), "acc%d", i);
                loop_args[i].name = namebuf[i];
                loop_args[i].init = rocke_gemm_emit_zero_acc_op(b, op);
            }
            rocke_for_t cfor
                = rocke_b_scf_for_iter(b, c0, K, c_block_k, loop_args, num_accs, "kc", false, true);
            rocke_b_region_enter(b, cfor.body);
            {
                rocke_value_t* new_accs[ROCKE_WSP3_MAX_ACCS];
                if(async_mode)
                {
                    rocke_b_s_barrier_bare(b);
                }
                else
                {
                    rocke_b_sync(b);
                }
                rocke_value_t* tcur = rocke_b_div(b, cfor.iv, c_block_k);
                rocke_value_t* rbuf = rocke_b_mod(b, tcur, cD);
                /* Python evals the A buf-row arg before the B one. */
                rocke_value_t* a_row = rocke_b_mul(b, rbuf, c_block_m);
                rocke_value_t* b_row = rocke_b_mul(b, rbuf, c_block_n);
                rocke_wsp3_consumer_mfma(&w, cfor.iter_vars, a_row, b_row, new_accs);
                rocke_b_scf_yield(b, new_accs, num_accs);
            }
            rocke_b_region_leave(b);

            rocke_gemm_emit_epilogue_default(b,
                                             spec,
                                             op,
                                             cfor.op->results,
                                             num_accs,
                                             cwarp_m,
                                             cwarp_n,
                                             lane,
                                             block_m_off,
                                             block_n_off,
                                             M,
                                             N,
                                             C,
                                             c_per_lane,
                                             NULL,
                                             NULL,
                                             false,
                                             false);
        }
        rocke_b_region_leave(b);
    }

    rocke_b_ret(b);
    return b->kernel;
}

/* ===================================================================== *
 *  rocke_build_direct_a_gemm -- port of gemm_direct_a.py ::
 *  build_direct_a_gemm. Every statement is in the Python's emission order;
 *  nested Python calls are bound to temporaries so C++ argument evaluation
 *  order cannot reorder the SSA ids.
 * ===================================================================== */
typedef struct rocke_direct_a_ctx
{
    rocke_ir_builder_t* b;
    const rocke_gemm_universal_spec_t* spec;
    const rocke_mmaop_t* op;
    int mm, nn, nk, slots, swizzle_shift, split;
    bool local_prefetch;
    /* B is read straight into registers: no B tile in LDS. */
    bool direct_b;
    bool c_f32;
    bool one_b_col;
    const rocke_type_t* ab_type;
    const rocke_type_t* c_type;
    rocke_value_t *zero, *two, *c_bytes, *far, *M, *N, *K, *lda, *ldb;
    rocke_value_t *a_rsrc, *b_rsrc, *c_rsrc, *b_smem;
    rocke_value_t *b_k, *b_col, *stagger, *k_wrap, *oob;
    /* Split-K: where K ends counted from the group's first element, the
     * group's B tile in LDS, and the shifts to its tail tile. NULL or K
     * without split-K. */
    rocke_value_t *k_limit, *lds_row, *first_shift, *tail_shift;
    std::vector<rocke_value_t*> a_base, b_frag_base, b_base, b_cols, b_dest_row, b_dest_col;
} rocke_direct_a_ctx_t;

static rocke_value_t*
    rocke_direct_a_swizzle(rocke_direct_a_ctx_t* c, rocke_value_t* col, rocke_value_t* row)
{
    rocke_ir_builder_t* b = c->b;
    if(!c->spec->trait.lds_swizzle)
    {
        return col;
    }
    rocke_value_t* key = row;
    if(c->swizzle_shift != 0)
    {
        rocke_value_t* c_shift = rocke_b_const_i32(b, c->swizzle_shift);
        key = rocke_b_lshr(b, row, c_shift);
    }
    rocke_value_t* c_slots = rocke_b_const_i32(b, c->slots);
    rocke_value_t* slot = rocke_b_mod(b, key, c_slots);
    rocke_value_t* c3 = rocke_b_const_i32(b, 3);
    rocke_value_t* shifted = rocke_b_shl(b, slot, c3);
    return rocke_b_xor(b, col, shifted);
}

static rocke_value_t* rocke_direct_a_k_tile(rocke_direct_a_ctx_t* c, rocke_value_t* k)
{
    rocke_ir_builder_t* b = c->b;
    if(c->stagger == NULL)
    {
        return k;
    }
    rocke_value_t* shifted = rocke_b_add(b, k, c->stagger);
    rocke_value_t* wraps = rocke_b_cmp_ge(b, shifted, c->k_wrap);
    rocke_value_t* wrapped = rocke_b_sub(b, shifted, c->k_wrap);
    return rocke_b_select(b, wraps, wrapped, shifted);
}

/* load_fragments(k, partial, shift): the tile's A fragments, followed by its
 * B fragments when B is read straight into registers. `partial` gives every
 * K atom after the first (every atom of a split-K tail tile) its own scalar
 * offset, out of range past K. */
static std::vector<rocke_value_t*> rocke_direct_a_load_fragments(rocke_direct_a_ctx_t* c,
                                                                 rocke_value_t* k,
                                                                 bool partial,
                                                                 rocke_value_t* shift)
{
    rocke_ir_builder_t* b = c->b;
    if(shift != NULL)
    {
        k = rocke_b_add(b, k, shift);
    }
    rocke_value_t* k_bytes = rocke_b_mul(b, k, c->two);
    std::vector<rocke_value_t*> offsets((size_t)c->nk, k_bytes);
    if(partial)
    {
        for(int kk = c->split > 1 ? 0 : 1; kk < c->nk; ++kk)
        {
            rocke_value_t* c_kk = rocke_b_const_i32(b, kk * c->spec->tile.warp_tile_k);
            rocke_value_t* atom_k = rocke_b_add(b, k, c_kk);
            rocke_value_t* inside = rocke_b_cmp_lt(b, atom_k, c->k_limit);
            offsets[(size_t)kk] = rocke_b_select(b, inside, k_bytes, c->far);
        }
    }
    std::vector<rocke_value_t*> out;
    for(size_t i = 0; i < c->a_base.size(); ++i)
    {
        out.push_back(rocke_b_buffer_load_vN(
            b, c->a_rsrc, c->a_base[i], offsets[i / (size_t)c->mm], c->ab_type, 8));
    }
    for(size_t i = 0; i < c->b_frag_base.size(); ++i)
    {
        out.push_back(rocke_b_buffer_load_vN(
            b, c->b_rsrc, c->b_frag_base[i], offsets[i / (size_t)c->nn], c->ab_type, 8));
    }
    return out;
}

/* load_b(k, partial, shift): `partial` sends the vectors at or past K out of
 * range. */
static std::vector<rocke_value_t*> rocke_direct_a_load_b(rocke_direct_a_ctx_t* c,
                                                         rocke_value_t* k,
                                                         bool partial,
                                                         rocke_value_t* shift)
{
    rocke_ir_builder_t* b = c->b;
    std::vector<rocke_value_t*> out;
    if(shift != NULL)
    {
        k = rocke_b_add(b, k, shift);
    }
    rocke_value_t* k_bytes = rocke_b_mul(b, k, c->two);
    if(!partial)
    {
        for(rocke_value_t* base : c->b_base)
        {
            out.push_back(rocke_b_buffer_load_vN(b, c->b_rsrc, base, k_bytes, c->ab_type, 8));
        }
        return out;
    }
    rocke_value_t* left = rocke_b_sub(b, c->k_limit, k);
    rocke_value_t* inside = c->one_b_col ? rocke_b_cmp_lt(b, c->b_cols[0], left) : NULL;
    for(size_t i = 0; i < c->b_base.size(); ++i)
    {
        rocke_value_t* keep = c->one_b_col ? inside : rocke_b_cmp_lt(b, c->b_cols[i], left);
        rocke_value_t* offset = rocke_b_select(b, keep, c->b_base[i], c->far);
        out.push_back(rocke_b_buffer_load_vN(b, c->b_rsrc, offset, k_bytes, c->ab_type, 8));
    }
    return out;
}

static void rocke_direct_a_store_b(rocke_direct_a_ctx_t* c,
                                   const std::vector<rocke_value_t*>& values)
{
    for(size_t i = 0; i < values.size(); ++i)
    {
        rocke_value_t* indices[2] = {c->b_dest_row[i], c->b_dest_col[i]};
        rocke_b_smem_store_vN(c->b, c->b_smem, indices, 2, values[i], 8);
    }
}

static std::vector<rocke_value_t*> rocke_direct_a_read_b(rocke_direct_a_ctx_t* c, int kk)
{
    rocke_ir_builder_t* b = c->b;
    const rocke_gemm_tile_spec_t* t = &c->spec->tile;
    std::vector<rocke_value_t*> out;
    for(int ni = 0; ni < c->nn; ++ni)
    {
        rocke_value_t* c_row = rocke_b_const_i32(b, ni * t->warp_tile_n);
        rocke_value_t* row = rocke_b_add(b, c_row, c->b_col);
        rocke_value_t* c_k = rocke_b_const_i32(b, kk * t->warp_tile_k);
        rocke_value_t* k = rocke_b_add(b, c->b_k, c_k);
        rocke_value_t* col = rocke_direct_a_swizzle(c, k, row);
        rocke_value_t* lds_row = c->lds_row != NULL ? rocke_b_add(b, row, c->lds_row) : row;
        rocke_value_t* indices[2] = {lds_row, col};
        out.push_back(rocke_b_smem_load_vN(b, c->b_smem, indices, 2, c->ab_type, 8));
    }
    return out;
}

/* compute(fragments, accs, overwrite): `pending` non-NULL is the Python
 * overwrite callback (sync, then store the next B tile). */
static std::vector<rocke_value_t*>
    rocke_direct_a_compute(rocke_direct_a_ctx_t* c,
                           rocke_value_t* const* fragments,
                           rocke_value_t* const* accs,
                           const std::vector<rocke_value_t*>* pending)
{
    rocke_ir_builder_t* b = c->b;
    std::vector<rocke_value_t*> out(accs, accs + c->mm * c->nn);
    if(c->direct_b)
    {
        rocke_value_t* const* b_fragments = fragments + c->nk * c->mm;
        for(int kk = 0; kk < c->nk; ++kk)
        {
            for(int mi = 0; mi < c->mm; ++mi)
            {
                for(int ni = 0; ni < c->nn; ++ni)
                {
                    const int index = mi * c->nn + ni;
                    out[index] = rocke_gemm_emit_mma(b,
                                                     c->op,
                                                     fragments[kk * c->mm + mi],
                                                     b_fragments[kk * c->nn + ni],
                                                     out[index]);
                }
            }
        }
        return out;
    }
    std::vector<rocke_value_t*> current, following;
    if(c->local_prefetch)
    {
        current = rocke_direct_a_read_b(c, 0);
    }
    for(int kk = 0; kk < c->nk; ++kk)
    {
        std::vector<rocke_value_t*> bb = c->local_prefetch ? current : rocke_direct_a_read_b(c, kk);
        following.clear();
        if(c->local_prefetch && kk + 1 < c->nk)
        {
            following = rocke_direct_a_read_b(c, kk + 1);
            rocke_b_sched_barrier(b, 0);
        }
        if(pending != NULL && kk == c->nk - 1)
        {
            rocke_b_sched_barrier(b, 0);
            rocke_b_sync_fence(b, "compiler");
            rocke_direct_a_store_b(c, *pending);
            rocke_b_sched_barrier(b, 0);
        }
        for(int mi = 0; mi < c->mm; ++mi)
        {
            for(int ni = 0; ni < c->nn; ++ni)
            {
                const int index = mi * c->nn + ni;
                out[index]
                    = rocke_gemm_emit_mma(b, c->op, fragments[kk * c->mm + mi], bb[ni], out[index]);
            }
        }
        if(c->local_prefetch)
        {
            rocke_b_sched_barrier(b, 0);
            current = following;
        }
    }
    return out;
}

/* The accumulator scatter: each slot's (row, col) comes from the op's C
 * layout; a cell outside C gets an out-of-range byte offset, which the buffer
 * store drops. `is_first` non-NULL drops every store but the first split-K
 * group's. */
static void rocke_direct_a_scatter(rocke_direct_a_ctx_t* c,
                                   rocke_value_t* lane,
                                   const std::vector<rocke_value_t*>& result,
                                   rocke_value_t* m_base,
                                   rocke_value_t* block_n,
                                   int c_len,
                                   rocke_value_t* is_first)
{
    rocke_ir_builder_t* b = c->b;
    const rocke_gemm_tile_spec_t* t = &c->spec->tile;
    const rocke_arch_layout_map_t* c_map = rocke_mmaop_c_layout(c->op, b);
    const bool bf16 = c->c_type == rocke_bf16();
    int flat = 0;
    for(int mi = 0; mi < c->mm; ++mi)
    {
        rocke_value_t* c_mi = rocke_b_const_i32(b, mi * t->warp_tile_m);
        rocke_value_t* atom_m = rocke_b_add(b, m_base, c_mi);
        for(int ni = 0; ni < c->nn; ++ni)
        {
            rocke_value_t* acc = result[(size_t)flat++];
            rocke_value_t* c_ni = rocke_b_const_i32(b, ni * t->warp_tile_n);
            rocke_value_t* atom_n = rocke_b_add(b, block_n, c_ni);
            rocke_value_t* values = c->c_f32 ? acc : rocke_b_vec_cast_f32_to(b, acc, c->c_type);
            for(int slot = 0; slot < c_len; ++slot)
            {
                rocke_value_t *row_in_atom, *col_in_atom;
                rocke_arch_layout_map_coord(c_map, b, lane, slot, &row_in_atom, &col_in_atom);
                rocke_value_t* row = rocke_b_add(b, atom_m, row_in_atom);
                rocke_value_t* col = rocke_b_add(b, atom_n, col_in_atom);
                rocke_value_t* row_in = rocke_b_cmp_lt(b, row, c->M);
                rocke_value_t* col_in = rocke_b_cmp_lt(b, col, c->N);
                rocke_value_t* inside = rocke_b_land(b, row_in, col_in);
                if(is_first != NULL)
                {
                    inside = rocke_b_land(b, inside, is_first);
                }
                rocke_value_t* row_off = rocke_b_mul(b, row, c->N);
                rocke_value_t* elem = rocke_b_add(b, row_off, col);
                rocke_value_t* offset = rocke_b_mul(b, elem, c->c_bytes);
                rocke_value_t* voffset = rocke_b_select(b, inside, offset, c->oob);
                rocke_value_t* value = rocke_b_vec_extract(b, values, slot);
                if(c->c_f32)
                {
                    rocke_b_buffer_store_f32(b, c->c_rsrc, voffset, c->zero, value);
                }
                else if(bf16)
                {
                    rocke_b_buffer_store_bf16(b, c->c_rsrc, voffset, c->zero, value);
                }
                else
                {
                    rocke_b_buffer_store_f16(b, c->c_rsrc, voffset, c->zero, value);
                }
            }
        }
    }
}

/* step(progress, current, accs, partial): one K tile -- fetch the next tile,
 * then compute the current one. */
static void rocke_direct_a_step(rocke_direct_a_ctx_t* c,
                                rocke_value_t* bk,
                                rocke_value_t* progress,
                                rocke_value_t* const* current,
                                rocke_value_t* const* accs,
                                bool partial,
                                std::vector<rocke_value_t*>* fetched,
                                std::vector<rocke_value_t*>* updated)
{
    rocke_ir_builder_t* b = c->b;
    rocke_value_t* following = rocke_b_add(b, progress, bk);
    rocke_value_t* next_k = partial ? following : rocke_direct_a_k_tile(c, following);
    rocke_value_t* shift = partial ? c->tail_shift : NULL;
    if(c->direct_b)
    {
        /* Nothing is shared between waves: no rendezvous in the loop. */
        *fetched = rocke_direct_a_load_fragments(c, next_k, partial, shift);
        rocke_b_sched_barrier(b, 0);
        *updated = rocke_direct_a_compute(c, current, accs, NULL);
        rocke_b_sched_barrier(b, 0);
        return;
    }
    /* Publish this tile's B before any wave reads it. */
    rocke_b_sync_fence(b, "compiler");
    *fetched = rocke_direct_a_load_fragments(c, next_k, partial, shift);
    std::vector<rocke_value_t*> pending = rocke_direct_a_load_b(c, next_k, partial, shift);
    rocke_b_sched_barrier(b, 0);
    *updated = rocke_direct_a_compute(c, current, accs, &pending);
    rocke_b_sched_barrier(b, 0);
}

/* fragment_names(tag): the loop-carried fragments' argument names, A's then
 * B's. */
static void rocke_direct_a_fragment_names(const rocke_direct_a_ctx_t* c,
                                          const char* tag,
                                          std::vector<std::string>* names)
{
    /* A name ending in '_<digits>' is the form the builder gives the values it
     * names, so the index follows the letters directly (a0, a_odd0). */
    const std::string lead_a = tag[0] != '\0' ? std::string("a_") + tag : std::string("a");
    const std::string lead_b = tag[0] != '\0' ? std::string("b_") + tag : std::string("b");
    for(size_t i = 0; i < c->a_base.size(); ++i)
    {
        names->push_back(lead_a + std::to_string(i));
    }
    for(size_t i = 0; i < c->b_frag_base.size(); ++i)
    {
        names->push_back(lead_b + std::to_string(i));
    }
}

/* one_tile_loop(start, stop, carried_in, tag, partial): a loop of single K
 * tiles. `names` keeps the argument and induction-variable names alive. */
static bool rocke_direct_a_one_tile_loop(rocke_direct_a_ctx_t* c,
                                         rocke_value_t* bk,
                                         rocke_value_t* start,
                                         rocke_value_t* stop,
                                         rocke_value_t* const* carried_in,
                                         int a_count,
                                         int acc_count,
                                         const char* tag,
                                         bool partial,
                                         std::vector<std::string>* names,
                                         rocke_for_t* loop)
{
    rocke_ir_builder_t* b = c->b;
    std::vector<rocke_iter_arg_t> args((size_t)(a_count + acc_count));
    const size_t first_name = names->size();
    rocke_direct_a_fragment_names(c, tag, names);
    for(int i = 0; i < a_count; ++i)
    {
        args[(size_t)i].name = (*names)[first_name + (size_t)i].c_str();
        args[(size_t)i].init = carried_in[i];
    }
    for(int i = 0; i < acc_count; ++i)
    {
        names->push_back(std::string("acc_") + tag + std::to_string(i));
        args[(size_t)(a_count + i)].name = names->back().c_str();
        args[(size_t)(a_count + i)].init = carried_in[a_count + i];
    }
    names->push_back(std::string("k_") + tag);
    *loop = rocke_b_scf_for_iter(
        b, start, stop, bk, args.data(), (int)args.size(), names->back().c_str(), false, false);
    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }
    rocke_b_region_enter(b, loop->body);
    {
        std::vector<rocke_value_t*> a_1, acc_1;
        rocke_direct_a_step(
            c, bk, loop->iv, loop->iter_vars, loop->iter_vars + a_count, partial, &a_1, &acc_1);
        std::vector<rocke_value_t*> yielded(a_1);
        yielded.insert(yielded.end(), acc_1.begin(), acc_1.end());
        rocke_b_scf_yield(b, yielded.data(), (int)yielded.size());
    }
    rocke_b_region_leave(b);
    return rocke_ir_builder_ok(b);
}

rocke_kernel_def_t* rocke_build_direct_a_gemm(rocke_ir_builder_t* b,
                                              const rocke_gemm_universal_spec_t* spec,
                                              const char* arch)
{
    char reason[ROCKE_ERR_MSG_CAP];
    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx1201";
    }
    if(!rocke_gemm_universal_is_valid_spec(spec, arch, reason, sizeof(reason)))
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
        return NULL;
    }
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    const rocke_gemm_trait_spec_t* tr = &spec->trait;
    rocke_direct_a_ctx_t c;
    c.b = b;
    c.spec = spec;
    c.op = rocke_gemm_resolve_mma_op(spec, arch, rocke_archtarget_from_gfx(arch));
    int a_len = 0, b_len = 0, c_len = 0;
    rocke_gemm_atom_frag_lengths(c.op, &a_len, &b_len, &c_len);
    c.mm = rocke_gemm_tile_mfmas_per_warp_m(t);
    c.nn = rocke_gemm_tile_mfmas_per_warp_n(t);
    c.nk = rocke_gemm_tile_k_atoms_per_tile_k(t);
    c.local_prefetch = rocke_gemm_direct_a_local_prefetch(spec);
    c.direct_b = rocke_gemm_direct_a_direct_b(spec);
    c.stagger = NULL;

    {
        char name[1024];
        if(rocke_gemm_universal_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "build_direct_a_gemm: kernel_name() overflow");
            return NULL;
        }
        b->kernel->name = rocke_arena_strdup(&b->arena, name);
        if(b->kernel->name == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "build_direct_a_gemm: kernel name OOM");
            return NULL;
        }
    }
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", spec->block_size);
    if(tr->waves_per_eu_set)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", tr->waves_per_eu);
    }

    c.ab_type = strcmp(spec->data.dtype_a, "bf16") == 0 ? rocke_bf16() : rocke_f16();
    c.c_f32 = strcmp(spec->data.dtype_c, "fp32") == 0 || strcmp(spec->data.dtype_c, "f32") == 0;
    c.c_type = c.c_f32 ? rocke_f32() : c.ab_type;
    rocke_value_t *A, *Bp, *C;
    {
        rocke_param_opts_t opts;
        const rocke_type_t* ptr_f16 = rocke_ptr_type(b, c.ab_type, "global");
        const rocke_type_t* ptr_c = rocke_ptr_type(b, c.c_type, "global");
        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.readonly = true;
        opts.readonly_set = true;
        opts.align = 16;
        opts.align_set = true;
        A = rocke_b_param(b, "A", ptr_f16, &opts);
        Bp = rocke_b_param(b, "B", ptr_f16, &opts);
        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.writeonly = true;
        opts.writeonly_set = true;
        opts.align = 16;
        opts.align_set = true;
        C = rocke_b_param(b, "C", ptr_c, &opts);
        c.M = rocke_b_param(b, "M", rocke_i32(), NULL);
        c.N = rocke_b_param(b, "N", rocke_i32(), NULL);
        c.K = rocke_b_param(b, "K", rocke_i32(), NULL);
        /* Row strides of A and B in elements; K when both are packed. */
        c.lda = tr->row_strides ? rocke_b_param(b, "lda", rocke_i32(), NULL) : c.K;
        c.ldb = tr->row_strides ? rocke_b_param(b, "ldb", rocke_i32(), NULL) : c.K;
    }

    c.zero = rocke_b_const_i32(b, 0);
    c.two = rocke_b_const_i32(b, 2);
    c.c_bytes = rocke_b_const_i32(b, c.c_f32 ? 4 : 2);
    rocke_value_t* bk = rocke_b_const_i32(b, t->tile_k);
    c.far = rocke_b_const_i32(b, 0x7FFFFFF0);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* c_wave = rocke_b_const_i32(b, spec->wave_size);
    rocke_value_t* wave = rocke_b_div(b, tid, c_wave);
    rocke_value_t* c_wave2 = rocke_b_const_i32(b, spec->wave_size);
    rocke_value_t* lane = rocke_b_mod(b, tid, c_wave2);
    /* Split-K: the block is split_k groups of warp_m waves. Every group
     * computes the same output tile over its own part of K, from its own B
     * tile in LDS; the groups after the first then pass their accumulators to
     * the first, which stores C. Each group runs the same count of whole
     * tiles, k_whole elements, and the elements they leave go one tile to
     * each group as its last, masked, tile. */
    c.split = tr->split_k;
    const int group_threads = t->warp_m * spec->wave_size;
    rocke_value_t* group = NULL;
    rocke_value_t* group_tid = tid;
    rocke_value_t* wave_in_group = wave;
    rocke_value_t* k_first = NULL;
    rocke_value_t* k_whole = c.K;
    c.lds_row = NULL;
    c.first_shift = NULL;
    c.tail_shift = NULL;
    c.k_limit = c.K;
    if(c.split > 1)
    {
        rocke_value_t* c_group_waves = rocke_b_const_i32(b, t->warp_m);
        group = rocke_b_div(b, wave, c_group_waves);
        rocke_value_t* c_group_threads = rocke_b_const_i32(b, group_threads);
        group_tid = rocke_b_mod(b, tid, c_group_threads);
        rocke_value_t* c_group_waves2 = rocke_b_const_i32(b, t->warp_m);
        wave_in_group = rocke_b_mod(b, wave, c_group_waves2);
        rocke_value_t* c_round = rocke_b_const_i32(b, c.split * t->tile_k);
        rocke_value_t* whole_tiles = rocke_b_div(b, c.K, c_round);
        k_whole = rocke_b_mul(b, whole_tiles, bk);
        rocke_value_t* first_raw = rocke_b_mul(b, group, k_whole);
        k_first = rocke_b_to_sgpr_u32(b, first_raw);
        rocke_value_t* before = rocke_b_mul(b, group, k_whole);
        rocke_value_t* limit_raw = rocke_b_sub(b, c.K, before);
        c.k_limit = rocke_b_to_sgpr_u32(b, limit_raw);
        rocke_value_t* group_tile = rocke_b_mul(b, group, bk);
        rocke_value_t* c_last = rocke_b_const_i32(b, c.split - 1);
        rocke_value_t* groups_after = rocke_b_sub(b, c_last, group);
        rocke_value_t* whole_after = rocke_b_mul(b, groups_after, k_whole);
        rocke_value_t* tail_raw = rocke_b_add(b, whole_after, group_tile);
        c.tail_shift = rocke_b_to_sgpr_u32(b, tail_raw);
        rocke_value_t* no_whole = rocke_b_cmp_eq(b, k_whole, c.zero);
        rocke_value_t* first_shift_raw = rocke_b_select(b, no_whole, group_tile, c.zero);
        c.first_shift = rocke_b_to_sgpr_u32(b, first_shift_raw);
        rocke_value_t* c_group_rows = rocke_b_const_i32(b, t->tile_n);
        c.lds_row = rocke_b_mul(b, group, c_group_rows);
    }
    rocke_value_t* c_warp_rows = rocke_b_const_i32(b, c.mm * t->warp_tile_m);
    rocke_value_t* warp_m = rocke_b_mul(b, wave_in_group, c_warp_rows);

    /* Whole and partial tiles: the grid is ceil(extent / tile). */
    rocke_value_t* c_tn1 = rocke_b_const_i32(b, t->tile_n - 1);
    rocke_value_t* n_up = rocke_b_add(b, c.N, c_tn1);
    rocke_value_t* c_tn = rocke_b_const_i32(b, t->tile_n);
    rocke_value_t* n_tiles = rocke_b_div(b, n_up, c_tn);
    rocke_value_t* bid_y = rocke_b_block_id_y(b);
    rocke_value_t* wg_row = rocke_b_mul(b, bid_y, n_tiles);
    rocke_value_t* bid_x = rocke_b_block_id_x(b);
    rocke_value_t* flat_wg = rocke_b_add(b, wg_row, bid_x);
    rocke_value_t *pid_m, *pid_n;
    if(tr->group_m != 0)
    {
        rocke_value_t* c_tm1 = rocke_b_const_i32(b, t->tile_m - 1);
        rocke_value_t* m_up = rocke_b_add(b, c.M, c_tm1);
        rocke_value_t* c_tm = rocke_b_const_i32(b, t->tile_m);
        rocke_value_t* m_tiles = rocke_b_div(b, m_up, c_tm);
        rocke_super_tile_swizzle_result_t raster
            = rocke_super_tile_swizzle_dynamic(b, flat_wg, m_tiles, n_tiles, tr->group_m);
        pid_m = raster.row;
        pid_n = raster.col;
    }
    else
    {
        pid_m = rocke_b_block_id_y(b);
        pid_n = rocke_b_block_id_x(b);
    }
    rocke_value_t* c_tile_m = rocke_b_const_i32(b, t->tile_m);
    rocke_value_t* block_m_raw = rocke_b_mul(b, pid_m, c_tile_m);
    rocke_value_t* block_m = rocke_b_to_sgpr_u32(b, block_m_raw);
    rocke_value_t* c_tile_n = rocke_b_const_i32(b, t->tile_n);
    rocke_value_t* block_n_raw = rocke_b_mul(b, pid_n, c_tile_n);
    rocke_value_t* block_n = rocke_b_to_sgpr_u32(b, block_n_raw);

    /* Bounded resources. The launch contract keeps every byte count in i32.
     * A strided operand ends with its last row's K elements. */
    rocke_value_t *a_bytes, *b_bytes;
    if(tr->row_strides)
    {
        rocke_value_t* c1_a = rocke_b_const_i32(b, 1);
        rocke_value_t* a_rows = rocke_b_sub(b, c.M, c1_a);
        rocke_value_t* a_last = rocke_b_mul(b, a_rows, c.lda);
        rocke_value_t* a_elems = rocke_b_add(b, a_last, c.K);
        a_bytes = rocke_b_mul(b, a_elems, c.two);
    }
    else
    {
        rocke_value_t* a_elems = rocke_b_mul(b, c.M, c.K);
        a_bytes = rocke_b_mul(b, a_elems, c.two);
    }
    c.a_rsrc = rocke_b_buffer_rsrc(b, A, a_bytes);
    if(tr->row_strides)
    {
        rocke_value_t* c1_b = rocke_b_const_i32(b, 1);
        rocke_value_t* b_rows = rocke_b_sub(b, c.N, c1_b);
        rocke_value_t* b_last = rocke_b_mul(b, b_rows, c.ldb);
        rocke_value_t* b_elems = rocke_b_add(b, b_last, c.K);
        b_bytes = rocke_b_mul(b, b_elems, c.two);
    }
    else
    {
        rocke_value_t* b_elems = rocke_b_mul(b, c.N, c.K);
        b_bytes = rocke_b_mul(b, b_elems, c.two);
    }
    c.b_rsrc = rocke_b_buffer_rsrc(b, Bp, b_bytes);
    rocke_value_t* c_elems = rocke_b_mul(b, c.M, c.N);
    rocke_value_t* c_span = rocke_b_mul(b, c_elems, c.c_bytes);
    c.c_rsrc = rocke_b_buffer_rsrc(b, C, c_span);

    rocke_value_t *a_row, *a_k;
    rocke_arch_layout_map_coord(rocke_mmaop_a_layout(c.op, b), b, lane, 0, &a_row, &a_k);
    rocke_arch_layout_map_coord(rocke_mmaop_b_layout(c.op, b), b, lane, 0, &c.b_k, &c.b_col);

    /* Loop-invariant byte offsets of this lane's A fragments. */
    for(int kk = 0; kk < c.nk; ++kk)
    {
        for(int mi = 0; mi < c.mm; ++mi)
        {
            rocke_value_t* wave_row = rocke_b_add(b, block_m, warp_m);
            rocke_value_t* c_mi = rocke_b_const_i32(b, mi * t->warp_tile_m);
            rocke_value_t* atom_row = rocke_b_add(b, wave_row, c_mi);
            rocke_value_t* row = rocke_b_add(b, atom_row, a_row);
            rocke_value_t* c_kk = rocke_b_const_i32(b, kk * t->warp_tile_k);
            rocke_value_t* col = rocke_b_add(b, a_k, c_kk);
            if(k_first != NULL)
            {
                col = rocke_b_add(b, col, k_first);
            }
            rocke_value_t* row_off = rocke_b_mul(b, row, c.lda);
            rocke_value_t* elem = rocke_b_add(b, row_off, col);
            c.a_base.push_back(rocke_b_mul(b, elem, c.two));
        }
    }

    /* A one-wave group reads its B fragments the same way. */
    if(c.direct_b)
    {
        for(int kk = 0; kk < c.nk; ++kk)
        {
            for(int ni = 0; ni < c.nn; ++ni)
            {
                rocke_value_t* c_ni = rocke_b_const_i32(b, ni * t->warp_tile_n);
                rocke_value_t* atom_row = rocke_b_add(b, block_n, c_ni);
                rocke_value_t* row = rocke_b_add(b, atom_row, c.b_col);
                rocke_value_t* c_kk = rocke_b_const_i32(b, kk * t->warp_tile_k);
                rocke_value_t* col = rocke_b_add(b, c.b_k, c_kk);
                if(k_first != NULL)
                {
                    col = rocke_b_add(b, col, k_first);
                }
                rocke_value_t* row_off = rocke_b_mul(b, row, c.ldb);
                rocke_value_t* elem = rocke_b_add(b, row_off, col);
                c.b_frag_base.push_back(rocke_b_mul(b, elem, c.two));
            }
        }
    }

    /* Otherwise B goes through LDS. This thread's share of the B tile copy:
     * 8-element vectors, row-major. */
    c.slots = t->tile_k / 8;
    c.b_smem = NULL;
    c.swizzle_shift = rocke_gemm_wmma_lds_swizzle_row_shift(2 * t->tile_k);
    /* When the block holds whole rows of vectors, a thread's vectors all sit
     * at one K column, so one comparison per tile masks all of them. */
    c.one_b_col = group_threads % c.slots == 0;
    if(!c.direct_b)
    {
        int shape[2] = {c.split * t->tile_n, t->tile_k};
        c.b_smem = rocke_b_smem_alloc(b, c.ab_type, shape, 2, "B_smem");
        const int b_vectors = t->tile_n * t->tile_k / (8 * group_threads);
        for(int e = 0; e < b_vectors; ++e)
        {
            rocke_value_t* c_e = rocke_b_const_i32(b, e * group_threads);
            rocke_value_t* vi = rocke_b_add(b, c_e, group_tid);
            rocke_value_t* c_slots = rocke_b_const_i32(b, c.slots);
            rocke_value_t* row = rocke_b_div(b, vi, c_slots);
            rocke_value_t* c_slots2 = rocke_b_const_i32(b, c.slots);
            rocke_value_t* slot = rocke_b_mod(b, vi, c_slots2);
            rocke_value_t* c8 = rocke_b_const_i32(b, 8);
            rocke_value_t* col = rocke_b_mul(b, slot, c8);
            rocke_value_t* global_row = rocke_b_add(b, block_n, row);
            rocke_value_t* row_off = rocke_b_mul(b, global_row, c.ldb);
            rocke_value_t* elem = rocke_b_add(b, row_off, col);
            if(k_first != NULL)
            {
                elem = rocke_b_add(b, elem, k_first);
            }
            c.b_base.push_back(rocke_b_mul(b, elem, c.two));
            c.b_cols.push_back(col);
            c.b_dest_row.push_back(c.lds_row != NULL ? rocke_b_add(b, row, c.lds_row) : row);
            c.b_dest_col.push_back(rocke_direct_a_swizzle(&c, col, row));
        }
    }

    /* K as whole tiles. The whole tiles run first, in the stagger's order,
     * and a partial last tile after them. k_wrap is the whole-tile range the
     * stagger walks, one tile when K has none. With split-K these are one
     * group's bounds. */
    rocke_value_t *k_ceil, *k_floor;
    if(c.split > 1)
    {
        rocke_value_t* c_split = rocke_b_const_i32(b, c.split);
        rocke_value_t* whole_all = rocke_b_mul(b, k_whole, c_split);
        rocke_value_t* leftover = rocke_b_sub(b, c.K, whole_all);
        k_floor = k_whole;
        rocke_value_t* has_tail = rocke_b_cmp_gt(b, leftover, c.zero);
        rocke_value_t* tail_tile = rocke_b_select(b, has_tail, bk, c.zero);
        k_ceil = rocke_b_add(b, k_whole, tail_tile);
    }
    else
    {
        rocke_value_t* c_tk1 = rocke_b_const_i32(b, t->tile_k - 1);
        rocke_value_t* k_up = rocke_b_add(b, c.K, c_tk1);
        rocke_value_t* k_up_tiles = rocke_b_div(b, k_up, bk);
        k_ceil = rocke_b_mul(b, k_up_tiles, bk);
        rocke_value_t* k_tiles = rocke_b_div(b, c.K, bk);
        k_floor = rocke_b_mul(b, k_tiles, bk);
    }
    rocke_value_t* no_tile = rocke_b_cmp_lt(b, k_floor, bk);
    c.k_wrap = rocke_b_select(b, no_tile, bk, k_floor);

    if(tr->k_stagger != 0)
    {
        rocke_value_t* c_kst = rocke_b_const_i32(b, tr->k_stagger);
        rocke_value_t* phase = rocke_b_mod(b, flat_wg, c_kst);
        rocke_value_t* c_step = rocke_b_const_i32(b, tr->k_stagger_step * t->tile_k);
        rocke_value_t* shift = rocke_b_mul(b, phase, c_step);
        rocke_value_t* wrapped = rocke_b_mod(b, shift, c.k_wrap);
        c.stagger = rocke_b_to_sgpr_u32(b, wrapped);
    }

    /* The first tile is the partial one when K is shorter than a tile. */
    rocke_value_t* first_k = rocke_direct_a_k_tile(&c, c.zero);
    std::vector<rocke_value_t*> first_a
        = rocke_direct_a_load_fragments(&c, first_k, true, c.first_shift);
    if(!c.direct_b)
    {
        std::vector<rocke_value_t*> first_b
            = rocke_direct_a_load_b(&c, first_k, true, c.first_shift);
        rocke_direct_a_store_b(&c, first_b);
    }
    rocke_value_t* acc_init = rocke_gemm_emit_zero_acc_op(b, c.op);
    const int a_count = (int)first_a.size();
    const int acc_count = c.mm * c.nn;
    std::vector<std::string> names;
    std::vector<rocke_iter_arg_t> args((size_t)(a_count + acc_count));
    names.reserve(3 * args.size() + 2);
    rocke_direct_a_fragment_names(&c, "", &names);
    for(int i = 0; i < a_count; ++i)
    {
        args[(size_t)i].name = names[(size_t)i].c_str();
        args[(size_t)i].init = first_a[(size_t)i];
    }
    for(int i = 0; i < acc_count; ++i)
    {
        names.push_back("acc" + std::to_string(i));
        args[(size_t)(a_count + i)].name = names.back().c_str();
        args[(size_t)(a_count + i)].init = acc_init;
    }

    /* Two K tiles per iteration, so the back edge needs no register copies;
     * a one-tile loop covers an odd remainder and another fetches a partial
     * last tile (at most one trip each). */
    rocke_value_t* two_bk = rocke_b_const_i32(b, 2 * t->tile_k);
    rocke_value_t* span = rocke_b_sub(b, c.k_wrap, bk);
    rocke_value_t* pairs = rocke_b_div(b, span, two_bk);
    rocke_value_t* paired = rocke_b_mul(b, pairs, two_bk);
    rocke_for_t loop = rocke_b_scf_for_iter(
        b, c.zero, paired, two_bk, args.data(), (int)args.size(), "k_progress", false, false);
    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    rocke_b_region_enter(b, loop.body);
    {
        std::vector<rocke_value_t*> a_1, acc_1, a_2, acc_2;
        rocke_direct_a_step(
            &c, bk, loop.iv, loop.iter_vars, loop.iter_vars + a_count, false, &a_1, &acc_1);
        rocke_value_t* second = rocke_b_add(b, loop.iv, bk);
        rocke_direct_a_step(&c, bk, second, a_1.data(), acc_1.data(), false, &a_2, &acc_2);
        std::vector<rocke_value_t*> yielded(a_2);
        yielded.insert(yielded.end(), acc_2.begin(), acc_2.end());
        rocke_b_scf_yield(b, yielded.data(), (int)yielded.size());
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    rocke_for_t odd;
    if(!rocke_direct_a_one_tile_loop(
           &c, bk, paired, span, loop.op->results, a_count, acc_count, "odd", false, &names, &odd))
    {
        return NULL;
    }
    rocke_value_t* tail_stop = rocke_b_sub(b, k_ceil, bk);
    if(!rocke_direct_a_one_tile_loop(&c,
                                     bk,
                                     span,
                                     tail_stop,
                                     odd.op->results,
                                     a_count,
                                     acc_count,
                                     "tail",
                                     true,
                                     &names,
                                     &loop))
    {
        return NULL;
    }
    if(!c.direct_b)
    {
        rocke_b_sync_fence(b, "compiler");
    }
    std::vector<rocke_value_t*> result
        = rocke_direct_a_compute(&c, loop.op->results, loop.op->results + a_count, NULL);

    rocke_value_t* is_first = NULL;
    if(c.split > 1)
    {
        /* One row per sending wave's accumulator, 8 floats per lane. */
        const int accs_per_wave = c.mm * c.nn;
        int shape[2] = {(c.split - 1) * t->warp_m * accs_per_wave, spec->wave_size * c_len};
        rocke_value_t* exchange = rocke_b_smem_alloc_f32(b, shape, 2, "splitk_acc");
        const int four = c_len / 2;
        rocke_value_t* c_lane_floats = rocke_b_const_i32(b, c_len);
        rocke_value_t* lane_col = rocke_b_mul(b, lane, c_lane_floats);
        is_first = rocke_b_cmp_eq(b, group, c.zero);
        /* The LDS pool hands the exchange the bytes of the B tiles: every
         * wave must have drained its last B reads before a sender overwrites
         * them. */
        if(!c.direct_b)
        {
            rocke_b_sync_fence(b, "compiler");
        }
        rocke_value_t* is_sender = rocke_b_cmp_gt(b, group, c.zero);
        rocke_if_t send = rocke_b_scf_if(b, is_sender);
        rocke_b_region_enter(b, send.then_region);
        {
            rocke_value_t* c_one = rocke_b_const_i32(b, 1);
            rocke_value_t* groups_before = rocke_b_sub(b, group, c_one);
            rocke_value_t* c_group_waves = rocke_b_const_i32(b, t->warp_m);
            rocke_value_t* first_wave = rocke_b_mul(b, groups_before, c_group_waves);
            rocke_value_t* sender = rocke_b_add(b, first_wave, wave_in_group);
            for(int index = 0; index < accs_per_wave; ++index)
            {
                rocke_value_t* c_accs = rocke_b_const_i32(b, accs_per_wave);
                rocke_value_t* sender_row = rocke_b_mul(b, sender, c_accs);
                rocke_value_t* c_index = rocke_b_const_i32(b, index);
                rocke_value_t* row = rocke_b_add(b, sender_row, c_index);
                for(int half = 0; half < 2; ++half)
                {
                    std::vector<rocke_value_t*> parts;
                    for(int i = 0; i < four; ++i)
                    {
                        parts.push_back(
                            rocke_b_vec_extract(b, result[(size_t)index], half * four + i));
                    }
                    rocke_value_t* part = rocke_b_vec_pack(b, parts.data(), four, rocke_f32());
                    rocke_value_t* c_half = rocke_b_const_i32(b, half * four);
                    rocke_value_t* col = rocke_b_add(b, lane_col, c_half);
                    rocke_value_t* indices[2] = {row, col};
                    rocke_b_smem_store_vN_f32(b, exchange, indices, 2, part, four);
                }
            }
        }
        rocke_b_region_leave(b);
        rocke_b_sync_fence(b, "compiler");
        /* Every group adds; only the first group's sums are stored. */
        for(int index = 0; index < accs_per_wave; ++index)
        {
            rocke_value_t* acc = result[(size_t)index];
            for(int g = 0; g < c.split - 1; ++g)
            {
                rocke_value_t* c_group = rocke_b_const_i32(b, g * t->warp_m);
                rocke_value_t* wave_row = rocke_b_add(b, c_group, wave_in_group);
                rocke_value_t* c_accs = rocke_b_const_i32(b, accs_per_wave);
                rocke_value_t* acc_row = rocke_b_mul(b, wave_row, c_accs);
                rocke_value_t* c_index = rocke_b_const_i32(b, index);
                rocke_value_t* row = rocke_b_add(b, acc_row, c_index);
                rocke_value_t* halves[2];
                for(int half = 0; half < 2; ++half)
                {
                    rocke_value_t* c_half = rocke_b_const_i32(b, half * four);
                    rocke_value_t* col = rocke_b_add(b, lane_col, c_half);
                    rocke_value_t* indices[2] = {row, col};
                    halves[half] = rocke_b_smem_load_vN_f32(b, exchange, indices, 2, four);
                }
                rocke_value_t* partial_sum = rocke_b_vec_concat(b, halves[0], halves[1]);
                acc = rocke_b_fadd(b, acc, partial_sum);
            }
            result[(size_t)index] = acc;
        }
    }

    c.oob = rocke_b_const_i32(b, -1);
    rocke_value_t* m_base = rocke_b_add(b, block_m, warp_m);
    rocke_direct_a_scatter(&c, lane, result, m_base, block_n, c_len, is_first);
    return b->kernel;
}

/* The resolved helper plans remain alive throughout this callback. Bind each
 * invariant lane/vector origin before the K loop, then emit the entire body
 * (including its publication barriers and epilogue) in the selected path. */
static void rocke_gemm_emit_global_read_body(rocke_ir_builder_t* b,
                                             const rocke_global_read_plan_t* plans,
                                             int count,
                                             void* user)
{
    rocke_gemm_build_ctx_t* ctx = (rocke_gemm_build_ctx_t*)user;
    int offset = 0;
    (void)count; /* the caller always supplies the A and B specs */
    for(int operand = 0; operand < 2; ++operand)
    {
        const int vectors = operand == 0 ? ctx->a_vecs_per_thread : ctx->b_vecs_per_thread;
        rocke_value_t* block_off = operand == 0 ? ctx->block_m_off : ctx->block_n_off;
        for(int e = 0; e < vectors; ++e)
        {
            rocke_gemm_global_read_t* read = &ctx->global_read[offset + e];
            rocke_value_t* c_e = rocke_b_const_i32(b, e);
            rocke_value_t* vec_base = rocke_b_mul(b, c_e, ctx->c_threads);
            rocke_value_t* vec_idx = rocke_b_add(b, vec_base, ctx->tid);
            read->row = rocke_b_div(b, vec_idx, ctx->c_block_k_div_vec);
            rocke_value_t* col_v = rocke_b_mod(b, vec_idx, ctx->c_block_k_div_vec);
            read->col = ctx->load_vec > 1 ? rocke_b_mul(b, col_v, ctx->c_load_vec) : col_v;
            rocke_value_t* global_row = rocke_b_add(b, block_off, read->row);
            rocke_value_t* indices[3] = {ctx->c0, global_row, read->col};
            if(rocke_global_read_bind(b, &read->cursor, &plans[operand], indices, 3) != ROCKE_OK)
                return;
        }
        offset += vectors;
    }
    /* C's span is part of the guard, so the buffer path may keep 32-bit C
     * offsets; only the full-width path pays for wide ones. */
    ctx->wide_c_offsets = strcmp(plans[2].addressing, "buffer") != 0;
    ctx->num_for_results = 0;
    rocke_gemm_emit_compute_and_epilogue(ctx);
}

/* ===================================================================== *
 *  rocke_build_universal_gemm -- THE DRIVER
 *
 *  Populates ctx in the exact order of the Python prologue (lines 737-1110),
 *  sets up the active-tile gate (1609-1618), then calls
 *  rocke_gemm_emit_compute_and_epilogue either directly or under an scf.if gate
 *  (1825-1829), and returns b->kernel.
 * ===================================================================== */
rocke_kernel_def_t* rocke_build_universal_gemm(rocke_ir_builder_t* b,
                                               const rocke_gemm_universal_spec_t* spec,
                                               const char* arch)
{
    rocke_gemm_build_ctx_t ctx;
    const rocke_gemm_tile_spec_t* t;
    char reason[ROCKE_ERR_MSG_CAP];

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    const bool global_reads = spec->trait.global_addressing != NULL
                              && strcmp(spec->trait.global_addressing, "legacy") != 0;
    if(global_reads && !rocke_gemm_universal_is_valid_spec(spec, arch, reason, sizeof(reason)))
    {
        rocke_i_set_err_msg(b, ROCKE_ERR_VALUE, reason);
        return NULL;
    }

    /* wsp3 lives in a separate emitter (gemm_wsp3.py). The C port of that
     * emitter is a peer module; route to it here for parity. */
    if(spec->trait.pipeline != NULL && strcmp(spec->trait.pipeline, "wsp3") == 0)
    {
        return rocke_build_wsp3_gemm(b, spec, arch);
    }

    /* gemm_direct_a.py: the gfx1201 direct-A WMMA pipeline. */
    if(spec->trait.pipeline != NULL && strcmp(spec->trait.pipeline, "direct_a") == 0)
    {
        return rocke_build_direct_a_gemm(b, spec, arch);
    }

    /* is_valid_spec(spec, arch). Python raises ValueError on reject. */
    if(!global_reads && !rocke_gemm_universal_is_valid_spec(spec, arch, reason, sizeof(reason)))
    {
        return NULL;
    }

    memset(&ctx, 0, sizeof(ctx));
    ctx.b = b;
    ctx.spec = spec;
    ctx.arch = arch;
    ctx.target = rocke_archtarget_from_gfx(arch);
    ctx.global_reads = global_reads;

    ctx.op = rocke_gemm_resolve_mma_op(spec, arch, ctx.target);
    if(ctx.op == NULL)
    {
        /* is_valid_spec already rejects this; mirror the Python guard. */
        return NULL;
    }
    ctx.is_wmma = (ctx.op->family != NULL && strcmp(ctx.op->family, "wmma") == 0);

    /* Python build_universal_gemm opens with `b = IRBuilder(spec.kernel_name())`,
     * so the emitted kernel symbol is ALWAYS spec.kernel_name() -- derived from
     * spec.name here, not whatever name the caller pre-initialised the builder
     * with. For the plain-GEMM entry the caller already used this exact name (a
     * no-op rename); for the multi-D / multi-ABD delegation the base spec was
     * renamed to the multi-D/ABD kernel_name(), so re-deriving here appends the
     * universal suffix on top -- reproducing the doubled symbol Python emits. */
    {
        char uni_name[1024];
        if(rocke_gemm_universal_kernel_name(spec, uni_name, sizeof(uni_name)) != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "build_universal_gemm: kernel_name() overflow");
            return NULL;
        }
        b->kernel->name = rocke_arena_strdup(&b->arena, uni_name);
        if(b->kernel->name == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "build_universal_gemm: kernel name OOM");
            return NULL;
        }
    }

    /* Set the kernel descriptor attrs the Python prologue bakes in. */
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", spec->block_size);
    if(spec->trait.waves_per_eu_set)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->trait.waves_per_eu);
    }

    ctx.storage_dtype = rocke_gemm_storage_dtype(b, spec, &ctx.c_storage_dtype);
    if(ctx.storage_dtype == NULL)
    {
        return NULL;
    }

    /* ---- kernel params (Values) -- */
    {
        rocke_param_opts_t opts;
        const rocke_type_t* ptr_storage = rocke_ptr_type(b, ctx.storage_dtype, "global");

        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.readonly = true;
        opts.readonly_set = true;
        opts.align = 16;
        opts.align_set = true;
        ctx.A = rocke_b_param(b, "A", ptr_storage, &opts);
        ctx.Bp = rocke_b_param(b, "B", ptr_storage, &opts);

        /* In split-K mode the output is the f32 accumulation workspace the
         * epilogue atomic-adds into (the caller casts it afterwards). It is
         * read+write (atomicrmw), so drop writeonly. Outside split-K the C
         * param is byte-identical to before. */
        if(spec->trait.split_k > 1)
        {
            memset(&opts, 0, sizeof(opts));
            opts.noalias = true;
            opts.noalias_set = true;
            opts.align = 4;
            opts.align_set = true;
            ctx.C = rocke_b_param(b, "Cf32", rocke_ptr_type(b, rocke_f32(), "global"), &opts);
        }
        else
        {
            memset(&opts, 0, sizeof(opts));
            opts.noalias = true;
            opts.noalias_set = true;
            opts.writeonly = true;
            opts.writeonly_set = true;
            opts.align = 16;
            opts.align_set = true;
            ctx.C = rocke_b_param(b, "C", rocke_ptr_type(b, ctx.c_storage_dtype, "global"), &opts);
        }

        ctx.M = rocke_b_param(b, "M", rocke_i32(), NULL);
        ctx.N = rocke_b_param(b, "N", rocke_i32(), NULL);
        ctx.K = rocke_b_param(b, "K", rocke_i32(), NULL);

        if(spec->batched)
        {
            ctx.stride_a = rocke_b_param(b, "stride_a", rocke_i32(), NULL);
            ctx.stride_b = rocke_b_param(b, "stride_b", rocke_i32(), NULL);
            ctx.stride_c = rocke_b_param(b, "stride_c", rocke_i32(), NULL);
        }
        if(spec->batched && spec->trait.active_tile_skip)
        {
            rocke_param_opts_t sopts;
            memset(&sopts, 0, sizeof(sopts));
            sopts.noalias = true;
            sopts.noalias_set = true;
            sopts.readonly = true;
            sopts.readonly_set = true;
            sopts.align = 4;
            sopts.align_set = true;
            ctx.sorted_token_ids = rocke_b_param(
                b, "SortedTokenIds", rocke_ptr_type(b, rocke_i32(), "global"), &sopts);
            ctx.slot_size_p = rocke_b_param(b, "slot_size", rocke_i32(), NULL);
        }
    }

    t = &spec->tile;

    /* ---- per-lane MMA fragment widths -- */
    rocke_gemm_atom_frag_lengths(ctx.op, &ctx.a_per_lane, &ctx.b_per_lane, &ctx.c_per_lane);

    /* ---- block tile dims (aliases) -- */
    ctx.block_m = t->tile_m;
    ctx.block_n = t->tile_n;
    ctx.block_k = t->tile_k;

    /* ---- common geometry constants (SSA) -- */
    ctx.c0 = rocke_b_const_i32(b, 0);

    /* ---- split-K K-slice bounds -- *
     * Each CTA along block_id_z owns the slice [z*ks, (z+1)*ks) where
     * ks = K // split_k; the K-loop runs over that slice instead of [0, K).
     * For split_k == 1 these collapse to k_lo = c0 / k_upper = K so the
     * non-split body stays byte-identical (Python: k_hi None -> _k_upper = K). */
    ctx.split_k = spec->trait.split_k;
    ctx.is_split_k = ctx.split_k > 1;
    if(ctx.is_split_k)
    {
        rocke_value_t* ks = rocke_b_div(b, ctx.K, rocke_b_const_i32(b, ctx.split_k));
        ctx.k_lo = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_b_block_id_z(b), ks));
        ctx.k_upper = rocke_b_to_sgpr_u32(b, rocke_b_add(b, ctx.k_lo, ks));
    }
    else
    {
        ctx.k_lo = ctx.c0;
        ctx.k_upper = ctx.K;
    }

    ctx.c_wave = rocke_b_const_i32(b, spec->wave_size);
    ctx.c_warps_n = rocke_b_const_i32(b, t->warp_n);
    ctx.c_block_m = rocke_b_const_i32(b, ctx.block_m);
    ctx.c_block_n = rocke_b_const_i32(b, ctx.block_n);
    ctx.c_block_k = rocke_b_const_i32(b, ctx.block_k);

    /* ---- thread / warp / lane decode (SSA) -- */
    ctx.tid = rocke_b_thread_id_x(b);
    ctx.warp_id = rocke_b_div(b, ctx.tid, ctx.c_wave);
    ctx.warp_m_idx = rocke_b_div(b, ctx.warp_id, ctx.c_warps_n);
    ctx.warp_n_idx = rocke_b_mod(b, ctx.warp_id, ctx.c_warps_n);
    ctx.lane = rocke_b_mod(b, ctx.tid, ctx.c_wave);

    /* ---- compv4/compv3 schedule-hint policy (_sched_hints) -- *
     * explicit trait override wins; the default (None / not-set) takes the
     * measured gfx950 uplift (hints OFF) and preserves the historical
     * emission on every other arch. */
    ctx.sched_hints = spec->trait.emit_sched_hints_set
                          ? spec->trait.emit_sched_hints
                          : (ctx.arch == NULL || strcmp(ctx.arch, "gfx950") != 0);

    /* ---- LDS XOR swizzle parameters -- */
    ctx.swz = spec->trait.lds_swizzle;
    ctx.load_vec = rocke_gemm_choose_load_vec(spec);
    {
        int swz_vec = ctx.swz ? ctx.load_vec : 0;
        int swz_elem = (ctx.a_per_lane == ctx.b_per_lane)
                           ? (ctx.a_per_lane > swz_vec ? ctx.a_per_lane : swz_vec)
                           : 0;
        int swz_slots = (swz_elem && (ctx.block_k % swz_elem == 0)) ? (ctx.block_k / swz_elem) : 0;
        int auto_l = rocke_gemm_ilog2(swz_elem);
        int auto_w = rocke_gemm_ilog2(swz_slots);
        int def_r, def_w, def_l;
        if(auto_l >= 0 && auto_w >= 0)
        {
            def_r = 0;
            def_w = auto_w;
            def_l = auto_l;
            const char* dtype_a = spec->data.dtype_a;
            if(ctx.swz && ctx.arch != NULL && strcmp(ctx.arch, "gfx1201") == 0 && swz_elem == 8
               && dtype_a != NULL
               && (strcmp(dtype_a, "fp16") == 0 || strcmp(dtype_a, "f16") == 0
                   || strcmp(dtype_a, "bf16") == 0))
            {
                /* 16-byte chunks on gfx1201: key on the 128-byte window, not the row. */
                const int row_elems
                    = ctx.block_k + (spec->trait.direct_to_lds ? 0 : spec->trait.lds_k_pad);
                def_r = rocke_gemm_wmma_lds_swizzle_row_shift(2 * row_elems);
            }
        }
        else
        {
            def_r = 3;
            def_w = 1;
            def_l = 4;
        }
        ctx.swz_r = rocke_gemm_env_int("CK_SWZ_R", def_r);
        ctx.swz_w = rocke_gemm_env_int("CK_SWZ_W", def_w);
        ctx.swz_l = rocke_gemm_env_int("CK_SWZ_L", def_l);
        ctx.c_swr = rocke_b_const_i32(b, ctx.swz_r);
        ctx.c_swmod = rocke_b_const_i32(b, (int64_t)1 << ctx.swz_w);
        ctx.c_swl = rocke_b_const_i32(b, ctx.swz_l);
    }

    /* ---- batch-axis pointer offsets (SSA) -- */
    if(spec->batched)
    {
        ctx.batch_idx = rocke_b_to_sgpr_u32(b, rocke_b_block_id_z(b));
        ctx.batch_off_a = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, ctx.batch_idx, ctx.stride_a));
        ctx.batch_off_b = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, ctx.batch_idx, ctx.stride_b));
        ctx.batch_off_c = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, ctx.batch_idx, ctx.stride_c));
    }
    else
    {
        ctx.batch_off_a = ctx.c0;
        ctx.batch_off_b = ctx.c0;
        ctx.batch_off_c = ctx.c0;
    }
    /* The TDM fills' batch offsets, decided once here and only here: one i64
     * per operand, which rocke_gemm_tdm_issue adds as it is. The fills address
     * in i64, and an i32 batch offset would wrap first once a batch passes
     * 2^31 elements. Every term is non-negative, so each widens with zext.
     * Python's order. */
    ctx.tdm_batch_a = NULL;
    ctx.tdm_batch_b = NULL;
    if(spec->trait.tdm)
    {
        if(spec->batched)
        {
            rocke_value_t* batch64 = rocke_b_zext(b, ctx.batch_idx, rocke_i64());
            rocke_value_t* stride_a64 = rocke_b_zext(b, ctx.stride_a, rocke_i64());
            ctx.tdm_batch_a = rocke_b_mul(b, batch64, stride_a64);
            rocke_value_t* stride_b64 = rocke_b_zext(b, ctx.stride_b, rocke_i64());
            ctx.tdm_batch_b = rocke_b_mul(b, batch64, stride_b64);
        }
        else
        {
            ctx.tdm_batch_a = rocke_b_const_i64(b, 0);
            ctx.tdm_batch_b = ctx.tdm_batch_a;
        }
    }

    /* ---- per-CTA tile origins (SGPR-pinned) -- */
    if(spec->trait.chiplet_swizzle)
    {
        rocke_value_t* n_pid_m = rocke_b_div(
            b, rocke_b_add(b, ctx.M, rocke_b_const_i32(b, ctx.block_m - 1)), ctx.c_block_m);
        rocke_value_t* n_pid_n = rocke_b_div(
            b, rocke_b_add(b, ctx.N, rocke_b_const_i32(b, ctx.block_n - 1)), ctx.c_block_n);
        /* Python: b.add(b.mul(b.block_id_y(), n_pid_n), b.block_id_x()).
         * Python evaluates the add's first arg (block_id_y -> mul) fully before
         * its second arg (block_id_x), so the SSA order is y, mul, x, add. C's
         * argument evaluation order is unspecified, so pin the order with
         * explicit temporaries to match the Python emission. */
        rocke_value_t* wgid_mul = rocke_b_mul(b, rocke_b_block_id_y(b), n_pid_n);
        rocke_value_t* wgid_bx = rocke_b_block_id_x(b);
        rocke_value_t* wgid_flat = rocke_b_add(b, wgid_mul, wgid_bx);
        rocke_super_tile_swizzle_result_t swz
            = rocke_chiplet_aware_super_tile_dynamic(b,
                                                     wgid_flat,
                                                     n_pid_m,
                                                     n_pid_n,
                                                     spec->trait.chiplet_wgm,
                                                     spec->trait.chiplet_num_xcds,
                                                     spec->trait.chiplet_chunk_size);
        ctx.block_m_off = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, swz.row, ctx.c_block_m));
        ctx.block_n_off = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, swz.col, ctx.c_block_n));
    }
    else if(spec->trait.group_m > 0)
    {
        /* GROUP_M raster (trait.group_m): the super-tile walk without the XCD
         * remap. Same SSA order as the chiplet branch above. */
        rocke_value_t* n_pid_m = rocke_b_div(
            b, rocke_b_add(b, ctx.M, rocke_b_const_i32(b, ctx.block_m - 1)), ctx.c_block_m);
        rocke_value_t* n_pid_n = rocke_b_div(
            b, rocke_b_add(b, ctx.N, rocke_b_const_i32(b, ctx.block_n - 1)), ctx.c_block_n);
        rocke_value_t* wgid_mul = rocke_b_mul(b, rocke_b_block_id_y(b), n_pid_n);
        rocke_value_t* wgid_bx = rocke_b_block_id_x(b);
        rocke_value_t* wgid_flat = rocke_b_add(b, wgid_mul, wgid_bx);
        rocke_super_tile_swizzle_result_t swz
            = rocke_super_tile_swizzle_dynamic(b, wgid_flat, n_pid_m, n_pid_n, spec->trait.group_m);
        ctx.block_m_off = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, swz.row, ctx.c_block_m));
        ctx.block_n_off = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, swz.col, ctx.c_block_n));
    }
    else
    {
        ctx.block_m_off
            = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_b_block_id_y(b), ctx.c_block_m));
        ctx.block_n_off
            = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_b_block_id_x(b), ctx.c_block_n));
    }

    /* ---- AB LDS double-buffer plan (_ab_lds_plan) -- */
    ctx.prefetch = spec->trait.dtl_prefetch || rocke_gemm_tdm_pipelined(&spec->trait);
    if(spec->trait.dtl_prefetch && !spec->trait.direct_to_lds)
    {
        /* "dtl_prefetch requires direct_to_lds=True" -- ValueError path. */
        return NULL;
    }
    {
        /* _ab_lds_plan(spec, arch) -> (ab_single, db, two_buf). Pure host
         * arithmetic, ported inline to mirror gemm_universal.py:_ab_lds_plan:
         *
         *   ab_single   = (tile_m + tile_n) * (tile_k + lds_pad) * elem_bytes
         *   db_fits     = (2*ab_single)*resident_wgs <= lds_capacity_bytes
         *   db          = compv4 && epilogue!=cshuffle && !direct_to_lds
         *                 && db_fits
         *   two_buf     = dtl_prefetch || db
         *
         * The default reserves two resident workgroups; the gfx1201 WMMA
         * opt-in reserves one. Charge the padded row bytes in either case,
         * matching the validity planner in gemm_spec.cpp. */
        long lds_pad = spec->trait.direct_to_lds ? 0 : spec->trait.lds_k_pad;
        long ab_single
            = ((long)t->tile_m + t->tile_n) * (t->tile_k + lds_pad) * rocke_gemm_elem_bytes(spec);
        const int resident_wgs = spec->trait.lds_db_allow_1wg ? 1 : 2;
        bool db_fits = false;
        bool db = false;
        bool two_buf = false;
        if(ctx.target != NULL)
        {
            db_fits = rocke_archtarget_fits_lds(ctx.target, (2 * ab_single) * resident_wgs);
        }
        db = spec->trait.pipeline != NULL && strcmp(spec->trait.pipeline, "compv4") == 0
             && spec->trait.epilogue != NULL && strcmp(spec->trait.epilogue, "cshuffle") != 0
             && !spec->trait.direct_to_lds && db_fits;
        two_buf = (spec->trait.dtl_prefetch ? true : false) || db
                  || rocke_gemm_tdm_pipelined(&spec->trait);
        ctx.db = db;
        ctx.two_buf = two_buf;
    }
    ctx.tdm_ring = rocke_gemm_tdm_ring_depth(&spec->trait);
    {
        int nbuf = ctx.tdm_ring ? ctx.tdm_ring : (ctx.two_buf ? 2 : 1);
        ctx.A_LDS_M = nbuf * ctx.block_m;
        ctx.B_LDS_N = nbuf * ctx.block_n;
    }
    ctx.lds_pad = spec->trait.direct_to_lds ? 0 : spec->trait.lds_k_pad;
    ctx.lds_k = ctx.block_k + ctx.lds_pad;
    {
        int a_shape[2] = {ctx.A_LDS_M, ctx.lds_k};
        int b_shape[2] = {ctx.B_LDS_N, ctx.lds_k};
        ctx.A_smem = rocke_b_smem_alloc(b, ctx.storage_dtype, a_shape, 2, "A_smem");
        ctx.B_smem = rocke_b_smem_alloc(b, ctx.storage_dtype, b_shape, 2, "B_smem");
    }

    /* ---- per-warp MFMA tile counts -- */
    ctx.mfmas_m = rocke_gemm_tile_mfmas_per_warp_m(t);
    ctx.mfmas_n = rocke_gemm_tile_mfmas_per_warp_n(t);
    ctx.k_atoms = rocke_gemm_tile_k_atoms_per_tile_k(t);

    /* ---- accumulators -- */
    ctx.acc_init = rocke_gemm_emit_zero_acc_op(b, ctx.op);
    ctx.num_accs = ctx.mfmas_m * ctx.mfmas_n;
    {
        int idx = 0;
        int mi, ni;
        for(mi = 0; mi < ctx.mfmas_m; ++mi)
        {
            for(ni = 0; ni < ctx.mfmas_n; ++ni)
            {
                char* nm;
                if(idx >= ROCKE_GEMM_MAX_ACCS)
                {
                    return NULL; /* config exceeds the bounded acc array */
                }
                /* "acc_m{mi}_n{ni}" -- arena-stable name. */
                nm = (char*)rocke_arena_alloc(&b->arena, 24);
                if(nm == NULL)
                {
                    return NULL;
                }
                /* snprintf-free formatting to keep the dependency surface tiny. */
                {
                    int p = 0;
                    const char* pre = "acc_m";
                    while(*pre)
                    {
                        nm[p++] = *pre++;
                    }
                    p += rocke_gemm_itoa(mi, nm + p);
                    nm[p++] = '_';
                    nm[p++] = 'n';
                    p += rocke_gemm_itoa(ni, nm + p);
                    nm[p] = '\0';
                }
                ctx.acc_names[idx] = nm;
                ctx.acc_inits[idx] = ctx.acc_init;
                ++idx;
            }
        }
    }

    /* ---- global -> LDS coalesced copy plan -- */
    ctx.threads = spec->block_size;
    if(ctx.load_vec == 0)
    {
        /* choose_load_vec found no usable width: Python raises
         * ValueError("no usable load_vec for tile_m=.. tile_n=.. tile_k=..
         * block_size=.."). Reproduce the same rejection (no IR, sticky error)
         * instead of dividing by zero below. */
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "no usable load_vec for tile_m=%d tile_n=%d tile_k=%d block_size=%d",
                        spec->tile.tile_m,
                        spec->tile.tile_n,
                        spec->tile.tile_k,
                        spec->block_size);
        return NULL;
    }
    ctx.a_total = ctx.block_m * ctx.block_k;
    ctx.b_total = ctx.block_n * ctx.block_k;
    ctx.a_vec_total = ctx.a_total / ctx.load_vec;
    ctx.b_vec_total = ctx.b_total / ctx.load_vec;
    ctx.a_vecs_per_thread = ctx.a_vec_total / ctx.threads;
    ctx.b_vecs_per_thread = ctx.b_vec_total / ctx.threads;
    if(ctx.global_reads
       && ctx.a_vecs_per_thread + ctx.b_vecs_per_thread > ROCKE_GEMM_MAX_GLOBAL_READS)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "global_addressing exceeds %d prepared vectors per thread",
                        ROCKE_GEMM_MAX_GLOBAL_READS);
        return NULL;
    }
    ctx.c_threads = rocke_b_const_i32(b, ctx.threads);
    ctx.c_load_vec = rocke_b_const_i32(b, ctx.load_vec);
    ctx.c_block_k_div_vec = rocke_b_const_i32(b, ctx.block_k / ctx.load_vec);

    /* ---- CK-Tile data views (host-side; hold SSA bases) -- */
    {
        int gshape[3] = {1, 1, 1};
        rocke_stride_t gstride[3];
        gstride[0] = rocke_stride_imm(1);
        gstride[1] = rocke_stride_value(ctx.K);
        gstride[2] = rocke_stride_imm(1);
        rocke_make_global_view(&ctx.a_view, ctx.A, gshape, 3, ctx.storage_dtype, gstride);
        rocke_make_global_view(&ctx.b_view, ctx.Bp, gshape, 3, ctx.storage_dtype, gstride);
    }
    {
        int a2[2] = {ctx.block_m, ctx.block_k};
        int b2[2] = {ctx.block_n, ctx.block_k};
        if(ctx.lds_pad)
        {
            rocke_stride_t as[2];
            rocke_stride_t bs[2];
            as[0] = rocke_stride_imm(ctx.lds_k);
            as[1] = rocke_stride_imm(1);
            bs[0] = rocke_stride_imm(ctx.lds_k);
            bs[1] = rocke_stride_imm(1);
            rocke_tv_tensor_descriptor_with_strides(&ctx.a_lds_desc, a2, as, 2, ctx.storage_dtype);
            rocke_tv_tensor_descriptor_with_strides(&ctx.b_lds_desc, b2, bs, 2, ctx.storage_dtype);
        }
        else
        {
            rocke_tv_tensor_descriptor_packed(&ctx.a_lds_desc, a2, 2, ctx.storage_dtype);
            rocke_tv_tensor_descriptor_packed(&ctx.b_lds_desc, b2, 2, ctx.storage_dtype);
        }
        ctx.a_lds_view.base = ctx.A_smem;
        ctx.a_lds_view.desc = ctx.a_lds_desc;
        ctx.a_lds_view.addr_space = ROCKE_ADDR_LDS;
        ctx.b_lds_view.base = ctx.B_smem;
        ctx.b_lds_view.desc = ctx.b_lds_desc;
        ctx.b_lds_view.addr_space = ROCKE_ADDR_LDS;
    }

    /* ---- DirectToLDS plumbing -- */
    ctx.dtl = spec->trait.direct_to_lds;
    if(ctx.dtl)
    {
        /* Capped at the arch's own buffer_load_lds width (is_valid_spec has
         * already checked tile_k divides it): CDNA4 (gfx950) has the full
         * dword=4 form, CDNA3 (gfx942) only dword=1. */
        ctx.dtl_dwords = rocke_archtarget_async_lds_max_dwords(ctx.target);
        if(ctx.dtl_dwords > 4)
        {
            ctx.dtl_dwords = 4;
        }
        ctx.dtl_bytes_per_lane = ctx.dtl_dwords * 4;
        ctx.dtl_elem_bytes = rocke_gemm_elem_bytes(spec);
        ctx.dtl_elem_log2 = 0;
        while((1 << ctx.dtl_elem_log2) < ctx.dtl_elem_bytes)
        {
            ++ctx.dtl_elem_log2;
        }
        ctx.dtl_sub_elem = ctx.dtl_elem_bytes > ctx.dtl_bytes_per_lane;
        ctx.dtl_halves = ctx.dtl_sub_elem ? 0 : ctx.dtl_bytes_per_lane / ctx.dtl_elem_bytes;
        if(!ctx.dtl_sub_elem && (ctx.block_k % ctx.dtl_halves) != 0)
        {
            /* "direct_to_lds requires block_k % 8 == 0" -- ValueError path. */
            return NULL;
        }
        ctx.dtl_a_chunks
            = (ctx.block_m * ctx.block_k * ctx.dtl_elem_bytes) / ctx.dtl_bytes_per_lane;
        ctx.dtl_b_chunks
            = (ctx.block_n * ctx.block_k * ctx.dtl_elem_bytes) / ctx.dtl_bytes_per_lane;
        ctx.dtl_a_passes = (ctx.dtl_a_chunks + spec->block_size - 1) / spec->block_size;
        ctx.dtl_b_passes = (ctx.dtl_b_chunks + spec->block_size - 1) / spec->block_size;
        ctx.dtl_pass_bytes = spec->block_size * ctx.dtl_bytes_per_lane;
        ctx.dtl_chunks_per_row = ctx.block_k * ctx.dtl_elem_bytes / ctx.dtl_bytes_per_lane;

        ctx.dtl_big_bytes = rocke_b_const_i32(b, 0x7FFF0000);
        ctx.dtl_a_rsrc = rocke_b_buffer_rsrc(b, ctx.A, ctx.dtl_big_bytes);
        ctx.dtl_b_rsrc = rocke_b_buffer_rsrc(b, ctx.Bp, ctx.dtl_big_bytes);
        ctx.dtl_a_lds_base = rocke_b_smem_addr_of(b, ctx.A_smem);
        ctx.dtl_b_lds_base = rocke_b_smem_addr_of(b, ctx.B_smem);
        ctx.dtl_zero_soff = rocke_b_const_i32(b, 0);
        ctx.dtl_c_chunks_per_row = rocke_b_const_i32(b, ctx.dtl_chunks_per_row);
        ctx.dtl_c_cols_per_chunk
            = rocke_b_const_i32(b, ctx.dtl_sub_elem ? ctx.dtl_bytes_per_lane : ctx.dtl_halves);
        ctx.dtl_c_block_size = rocke_b_const_i32(b, spec->block_size);
    }

    /* ---- TDM plumbing. Mirrors Python's `if spec.trait.tdm:` prologue. ---- */
    if(spec->trait.tdm)
    {
        ctx.tdm_elem_bytes = rocke_gemm_elem_bytes(spec);
        rocke_gemm_tdm_padding_for_tile(ctx.tdm_elem_bytes,
                                        ctx.block_k,
                                        spec->trait.lds_k_pad,
                                        &ctx.tdm_pad_enable,
                                        &ctx.tdm_pad_interval,
                                        &ctx.tdm_pad_amount,
                                        NULL,
                                        0);
        ctx.tdm_a_lds_base = rocke_b_smem_addr_of(b, ctx.A_smem);
        ctx.tdm_b_lds_base = rocke_b_smem_addr_of(b, ctx.B_smem);
        ctx.tdm_a_buf_bytes = ctx.block_m * ctx.lds_k * ctx.tdm_elem_bytes;
        ctx.tdm_b_buf_bytes = ctx.block_n * ctx.lds_k * ctx.tdm_elem_bytes;
        /* The waves the kernel launches. Not warp_m * warp_n * warp_k: with
         * warp_k > 1 that counts waves a block_size of warp_m * warp_n waves
         * never launches, and a fill gated on one of them never happens. */
        ctx.tdm_waves = spec->block_size / spec->wave_size;
        if(ctx.tdm_waves > 1)
        {
            ctx.tdm_wave_id = rocke_b_readfirstlane(b, rocke_b_div(b, ctx.tid, ctx.c_wave));
        }
        else
        {
            ctx.tdm_wave_id = rocke_b_const_i32(b, 0);
        }
    }

    /* ---- active-tile gate (batched && active_tile_skip) -- */
    ctx.do_work_cond = NULL;
    if(spec->batched && spec->trait.active_tile_skip)
    {
        rocke_value_t* bucket_head = rocke_b_add(
            b, rocke_b_mul(b, rocke_b_block_id_z(b), ctx.slot_size_p), ctx.block_m_off);
        rocke_value_t* first_token
            = rocke_b_global_load_i32(b, ctx.sorted_token_ids, bucket_head, 0);
        ctx.do_work_cond = rocke_b_cmp_ge(b, first_token, ctx.c0);
    }

    /* ---- K-loop result accumulators init -- */
    ctx.num_for_results = 0;

    /* ---- dispatch: emit_compute_and_epilogue, optionally under the gate -- */
    if(ctx.global_reads)
    {
        rocke_stride_t a_extents[3]
            = {rocke_stride_imm(1), rocke_stride_value(ctx.M), rocke_stride_value(ctx.K)};
        rocke_stride_t b_extents[3]
            = {rocke_stride_imm(1), rocke_stride_value(ctx.N), rocke_stride_value(ctx.K)};
        int c_shape[3] = {1, 1, 1};
        rocke_stride_t c_strides[3]
            = {rocke_stride_imm(1), rocke_stride_value(ctx.N), rocke_stride_imm(1)};
        rocke_stride_t c_extents[3]
            = {rocke_stride_imm(1), rocke_stride_value(ctx.M), rocke_stride_value(ctx.N)};
        rocke_tensor_view_t c_view;
        rocke_make_global_view(&c_view, ctx.C, c_shape, 3, ctx.storage_dtype, c_strides);
        rocke_global_read_spec_t reads[3]
            = {{&ctx.a_view, a_extents, 3}, {&ctx.b_view, b_extents, 3}, {&c_view, c_extents, 3}};
        rocke_emit_global_read_paths(
            b, reads, 3, rocke_gemm_emit_global_read_body, &ctx, spec->trait.global_addressing);
    }
    else if(ctx.do_work_cond == NULL)
    {
        rocke_gemm_emit_compute_and_epilogue(&ctx);
    }
    else
    {
        rocke_if_t gate = rocke_b_scf_if(b, ctx.do_work_cond);
        rocke_b_region_enter(b, gate.then_region);
        rocke_gemm_emit_compute_and_epilogue(&ctx);
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

/* ===================================================================== *
 *  rocke_build_universal_gemm_new -- init the builder with spec.kernel_name()
 *  then build. (public convenience.)
 * ===================================================================== */
rocke_kernel_def_t* rocke_build_universal_gemm_new(rocke_ir_builder_t* b,
                                                   const rocke_gemm_universal_spec_t* spec,
                                                   const char* arch)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];
        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_gemm_universal_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_universal_gemm(b, spec, arch);
    });
}

/* ===================================================================== *
 *  rocke_gemm_universal_lower_to_llvm -- build + lower to .ll convenience.
 *  Owns and frees its own IRBuilder.
 * ===================================================================== */
rocke_status_t rocke_gemm_universal_lower_to_llvm(const rocke_gemm_universal_spec_t* spec,
                                                  const char* arch,
                                                  rocke_llvm_flavor_t flavor,
                                                  char** out_ll,
                                                  char* err,
                                                  size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    rocke_status_t st;

    if(out_ll != NULL)
    {
        *out_ll = NULL;
    }
    if(spec == NULL || out_ll == NULL)
    {
        if(err != NULL && err_cap > 0)
        {
            const char* m = "lower_to_llvm: null spec/out";
            size_t n = strlen(m);
            if(n >= err_cap)
            {
                n = err_cap - 1;
            }
            memcpy(err, m, n);
            err[n] = '\0';
        }
        return ROCKE_ERR_VALUE;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    kernel = rocke_build_universal_gemm_new(&b, spec, arch);
    if(kernel == NULL)
    {
        st = rocke_ir_builder_status(&b);
        if(err != NULL && err_cap > 0)
        {
            const char* m = rocke_ir_builder_error(&b);
            size_t n;
            if(m == NULL)
            {
                m = "build_universal_gemm failed";
            }
            n = strlen(m);
            if(n >= err_cap)
            {
                n = err_cap - 1;
            }
            memcpy(err, m, n);
            err[n] = '\0';
        }
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}

/* ===================================================================== *
 *  all_dispatcher_configs
 *
 *  The Python ``all_dispatcher_configs(...)`` is a *generator* that yields every
 *  valid UniversalGemmSpec over the dispatcher's config-space product. It is a
 *  host-side enumerator -- it emits NO IR and is not part of the kernel-build
 *  API. The public C header (rocke/instance_gemm_universal.h) does NOT declare a C
 *  signature for it (a streaming generator does not translate to a single C
 *  call), so there is no contract to bind to in this chunk.
 *
 *  NAMED GAP (blocked on a public-header symbol): when the dispatcher front-end
 *  needs this in C, the natural shape is a callback-driven walker:
 *
 *      typedef void (*rocke_gemm_config_fn)(const rocke_gemm_universal_spec_t*, void*);
 *      void rocke_gemm_all_dispatcher_configs(<axis arrays...>,
 *                                           const char* arch,
 *                                           rocke_gemm_config_fn cb, void* user);
 *
 *  enumerating the same nested product (tile_m x tile_n x tile_k x warp_m x
 *  warp_n x warp_k x warp_tile x pipeline x scheduler x epilogue x pad x
 *  persistent), finalising each spec and invoking the callback only for specs
 *  that pass rocke_gemm_universal_is_valid_spec. That entry point must be added to
 *  the PUBLIC header first (rocke/instance_gemm_universal.h), so it is left as a
 *  documented gap here rather than introducing an unheadered symbol. This is a
 *  host-side enumerator that emits NO IR, so it is off the byte-identity path.
 */

/* Self-contained file-local helper used by the acc-name formatting above.
 * Returns the number of chars written (excluding the NUL, which it does not
 * write). */
static int rocke_gemm_itoa(int v, char* out)
{
    char tmp[16];
    int n = 0;
    int p = 0;
    if(v == 0)
    {
        out[0] = '0';
        return 1;
    }
    if(v < 0)
    {
        out[p++] = '-';
        v = -v;
    }
    while(v > 0)
    {
        tmp[n++] = (char)('0' + (v % 10));
        v /= 10;
    }
    while(n > 0)
    {
        out[p++] = tmp[--n];
    }
    return p;
}
