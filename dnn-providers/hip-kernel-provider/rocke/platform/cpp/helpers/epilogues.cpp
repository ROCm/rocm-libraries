// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * C99 port of DirectEpilogue and CShuffleEpilogue from
 * rocke/helpers/epilogues.py. See the header for the scope and the AddrFn /
 * WarpGrid translation notes.
 *
 * Builder-call fidelity: every IR op is emitted in the same order as the
 * Python, with the same operands. The Python `raise` paths map to
 * rocke_i_set_err (the sticky-error spelling used across the C port).
 */
#include "rocke/helper_rocke.helpers.epilogues.h"
#include "rocke/helper_rocke.helpers.tensor_view.h" /* make_lds_view, rocke_tensor_view_t */
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include <string.h>

/* (1 << 31) - 1, the Python OOB sentinel byte offset. Kept as int64 so the
 * const_i32 argument is exact regardless of int width. */
#define ROCKE_EPI_OOB_SENTINEL ((int64_t)(((int64_t)1 << 31) - 1))

/* ============================ WarpGrid helpers ============================ */

bool rocke_warp_grid_is_bound(const rocke_warp_grid_t* grid)
{
    return grid != NULL && grid->tid != NULL;
}

int rocke_warp_grid_block_size(const rocke_warp_grid_t* grid)
{
    /* warp_m * warp_n * warp_k * wave_size */
    return grid->warp_m * grid->warp_n * grid->warp_k * grid->wave_size;
}

int rocke_warp_grid_mfmas_per_warp_m(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid)
{
    int div = grid->warp_m * grid->warp_tile_m;
    if(div == 0 || (grid->tile_m % div) != 0)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "tile_m %d not divisible by warp_m * warp_tile_m = %d",
                        grid->tile_m,
                        div);
        return -1;
    }
    return grid->tile_m / div;
}

int rocke_warp_grid_mfmas_per_warp_n(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid)
{
    int div = grid->warp_n * grid->warp_tile_n;
    if(div == 0 || (grid->tile_n % div) != 0)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "tile_n %d not divisible by warp_n * warp_tile_n = %d",
                        grid->tile_n,
                        div);
        return -1;
    }
    return grid->tile_n / div;
}

rocke_value_t* rocke_warp_grid_warp_m_off(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid)
{
    int mfmas_m;
    if(!rocke_warp_grid_is_bound(grid))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "WarpGrid is not bound; call .bind(b) first");
        return NULL;
    }
    mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    if(mfmas_m < 0)
        return NULL;
    return rocke_b_mul(
        b, grid->warp_m_idx, rocke_b_const_i32(b, (int64_t)mfmas_m * grid->warp_tile_m));
}

rocke_value_t* rocke_warp_grid_warp_n_off(rocke_ir_builder_t* b, const rocke_warp_grid_t* grid)
{
    int mfmas_n;
    if(!rocke_warp_grid_is_bound(grid))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "WarpGrid is not bound; call .bind(b) first");
        return NULL;
    }
    mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_n < 0)
        return NULL;
    return rocke_b_mul(
        b, grid->warp_n_idx, rocke_b_const_i32(b, (int64_t)mfmas_n * grid->warp_tile_n));
}

/* ============================ DirectEpilogue ============================ */

int rocke_direct_epilogue_row_stride_per_slot(const rocke_direct_epilogue_t* epi)
{
    const rocke_mfma_atom_t* atom = epi->atom;
    if(atom->m == 16 && atom->n == 16)
        return 4; /* 4 consecutive M rows per lane */
    if(atom->m == 4 && atom->n == 4)
        return 4; /* 4 consecutive M rows per lane */
    return 0; /* 32x32: scattered */
}

bool rocke_direct_epilogue_is_col_contiguous(const rocke_direct_epilogue_t* epi)
{
    (void)epi;
    return false; /* Python keeps the helper simple */
}

rocke_value_t* rocke_direct_epilogue_bounds_check(rocke_ir_builder_t* b,
                                                  rocke_value_t* m,
                                                  rocke_value_t* n,
                                                  rocke_value_t* bounds_m,
                                                  rocke_value_t* bounds_n,
                                                  int vec_n)
{
    rocke_value_t* m_ok;
    rocke_value_t* n_ok;
    if(bounds_m == NULL || bounds_n == NULL)
        return NULL; /* Python bounds is None */
    m_ok = rocke_b_cmp_lt(b, m, bounds_m);
    if(vec_n > 1)
    {
        rocke_value_t* n_end = rocke_b_add(b, n, rocke_b_const_i32(b, vec_n));
        n_ok = rocke_b_cmp_le(b, n_end, bounds_n);
    }
    else
    {
        n_ok = rocke_b_cmp_lt(b, n, bounds_n);
    }
    return rocke_b_land(b, m_ok, n_ok);
}

void rocke_direct_epilogue_store(rocke_ir_builder_t* b,
                                 const rocke_direct_epilogue_t* epi,
                                 rocke_value_t* const* accs,
                                 int num_accs,
                                 rocke_epilogue_addr_fn addr_fn,
                                 void* addr_user,
                                 rocke_value_t* d_rsrc,
                                 rocke_value_t* bounds_m,
                                 rocke_value_t* bounds_n,
                                 bool vec_in_acc)
{
    const rocke_mfma_atom_t* atom = epi->atom;
    const rocke_warp_grid_t* grid = &epi->grid;
    int mfmas_m, mfmas_n, mi, ni;
    rocke_value_t* warp_m_off;
    rocke_value_t* warp_n_off;
    rocke_value_t* c_elem_bytes;
    rocke_value_t* oob_sentinel;
    bool _fp32_out;
    bool _bf16_out;

    if(!rocke_warp_grid_is_bound(grid))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "DirectEpilogue: grid must be bound first");
        return;
    }

    mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_m < 0 || mfmas_n < 0)
        return;
    if(num_accs != mfmas_m * mfmas_n)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "DirectEpilogue: expected %d accs, got %d",
                        mfmas_m * mfmas_n,
                        num_accs);
        return;
    }

    _fp32_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'f' && epi->out_dtype[1] == 'p' && epi->out_dtype[2] == '3'
                    && epi->out_dtype[3] == '2');
    _bf16_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'b' && epi->out_dtype[1] == 'f' && epi->out_dtype[2] == '1'
                    && epi->out_dtype[3] == '6');

    warp_m_off = rocke_warp_grid_warp_m_off(b, grid);
    warp_n_off = rocke_warp_grid_warp_n_off(b, grid);
    if(warp_m_off == NULL || warp_n_off == NULL)
        return;
    c_elem_bytes = rocke_b_const_i32(b, _fp32_out ? 4 : 2);
    oob_sentinel = rocke_b_const_i32(b, ROCKE_EPI_OOB_SENTINEL);

    for(mi = 0; mi < mfmas_m; ++mi)
    {
        for(ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = accs[mi * mfmas_n + ni];
            /* Python (epilogues.py:189-196):
             *   atom_m_off = b.add(b.add(block_m_off, warp_m_off),
             *                      b.const_i32(mi * atom.m))
             *   atom_n_off = b.add(b.add(block_n_off, warp_n_off),
             *                      b.const_i32(ni * atom.n))
             * The inner b.add() runs (consuming an SSA id) before the
             * b.const_i32() second operand. C argument evaluation order is
             * unspecified, so sequence the inner add and the const into
             * temporaries to keep the SSA numbering byte-identical. */
            rocke_value_t* m_inner = rocke_b_add(b, grid->block_m_off, warp_m_off);
            rocke_value_t* m_const = rocke_b_const_i32(b, (int64_t)mi * atom->m);
            rocke_value_t* atom_m_off = rocke_b_add(b, m_inner, m_const);
            rocke_value_t* n_inner = rocke_b_add(b, grid->block_n_off, warp_n_off);
            rocke_value_t* n_const = rocke_b_const_i32(b, (int64_t)ni * atom->n);
            rocke_value_t* atom_n_off = rocke_b_add(b, n_inner, n_const);

            if(vec_in_acc)
            {
                /* one wide vec store per lane (c_per_lane elements per atom). */
                rocke_value_t* row_off;
                rocke_value_t* col_off;
                rocke_value_t* m_val;
                rocke_value_t* n_val;
                rocke_value_t* ok;
                rocke_value_t* valid = NULL;
                rocke_value_t* off_elems;
                rocke_value_t* off_bytes;
                rocke_value_t* safe;
                rocke_mfma_atom_lane_to_output(b, atom, grid->lane, 0, &row_off, &col_off);
                m_val = rocke_b_add(b, atom_m_off, row_off);
                n_val = rocke_b_add(b, atom_n_off, col_off);
                ok = rocke_direct_epilogue_bounds_check(
                    b, m_val, n_val, bounds_m, bounds_n, atom->c_per_lane);
                off_elems = addr_fn(b, m_val, n_val, &valid, addr_user);
                if(ok != NULL)
                    ok = (valid != NULL) ? rocke_b_land(b, ok, valid) : ok;
                else
                    ok = valid;
                off_bytes = rocke_b_mul(b, off_elems, c_elem_bytes);
                safe = (ok != NULL) ? rocke_b_select(b, ok, off_bytes, oob_sentinel) : off_bytes;
                if(_fp32_out)
                {
                    int n_elems = atom->c_per_lane;
                    if(n_elems != 1 && n_elems != 2 && n_elems != 4)
                    {
                        rocke_i_set_err(b,
                                        ROCKE_ERR_VALUE,
                                        "vec_in_acc=True fp32 with c_per_lane=%d unsupported",
                                        n_elems);
                        return;
                    }
                    rocke_b_buffer_store_vN_f32(
                        b, d_rsrc, safe, rocke_b_const_i32(b, 0), acc, n_elems);
                }
                else if(_bf16_out)
                {
                    rocke_value_t* acc_bf = rocke_b_vec_trunc_f32_to_bf16(b, acc);
                    if(atom->c_per_lane == 4)
                        rocke_b_buffer_store_vN_bf16(
                            b, d_rsrc, safe, rocke_b_const_i32(b, 0), acc_bf, 2);
                    else if(atom->c_per_lane == 8)
                        rocke_b_buffer_store_vN_bf16(
                            b, d_rsrc, safe, rocke_b_const_i32(b, 0), acc_bf, 4);
                    else
                    {
                        rocke_i_set_err(b,
                                        ROCKE_ERR_VALUE,
                                        "vec_in_acc=True bf16 with c_per_lane=%d unsupported",
                                        atom->c_per_lane);
                        return;
                    }
                }
                else
                {
                    rocke_value_t* acc_h = rocke_b_vec_trunc_f32_to_f16(b, acc);
                    /* dword width from c_per_lane: 4 halves -> 2 dwords; 8 -> 4. */
                    if(atom->c_per_lane == 4)
                        rocke_b_buffer_store_vN_f16(
                            b, d_rsrc, safe, rocke_b_const_i32(b, 0), acc_h, 2);
                    else if(atom->c_per_lane == 8)
                        rocke_b_buffer_store_vN_f16(
                            b, d_rsrc, safe, rocke_b_const_i32(b, 0), acc_h, 4);
                    else
                    {
                        rocke_i_set_err(b,
                                        ROCKE_ERR_VALUE,
                                        "vec_in_acc=True with c_per_lane=%d unsupported",
                                        atom->c_per_lane);
                        return;
                    }
                }
            }
            else
            {
                int i;
                for(i = 0; i < atom->c_per_lane; ++i)
                {
                    rocke_value_t* row_off;
                    rocke_value_t* col_off;
                    rocke_value_t* m_val;
                    rocke_value_t* n_val;
                    rocke_value_t* ok;
                    rocke_value_t* valid = NULL;
                    rocke_value_t* v_f32;
                    rocke_value_t* off_elems;
                    rocke_value_t* off_bytes;
                    rocke_value_t* safe;
                    rocke_mfma_atom_lane_to_output(b, atom, grid->lane, i, &row_off, &col_off);
                    m_val = rocke_b_add(b, atom_m_off, row_off);
                    n_val = rocke_b_add(b, atom_n_off, col_off);
                    ok = rocke_direct_epilogue_bounds_check(b, m_val, n_val, bounds_m, bounds_n, 1);
                    off_elems = addr_fn(b, m_val, n_val, &valid, addr_user);
                    if(ok != NULL)
                        ok = (valid != NULL) ? rocke_b_land(b, ok, valid) : ok;
                    else
                        ok = valid;
                    v_f32 = rocke_b_vec_extract(b, acc, i);
                    off_bytes = rocke_b_mul(b, off_elems, c_elem_bytes);
                    safe
                        = (ok != NULL) ? rocke_b_select(b, ok, off_bytes, oob_sentinel) : off_bytes;
                    if(_fp32_out)
                    {
                        rocke_b_buffer_store_f32(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v_f32);
                    }
                    else if(_bf16_out)
                    {
                        rocke_value_t* v_bf16 = rocke_b_trunc_f32_to_bf16(b, v_f32);
                        rocke_b_buffer_store_bf16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v_bf16);
                    }
                    else
                    {
                        rocke_value_t* v_f16 = rocke_b_trunc_f32_to_f16(b, v_f32);
                        rocke_b_buffer_store_f16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v_f16);
                    }
                }
            }
        }
    }
}

/* CShuffleEpilogue._sync: sync_lds_only under lds_barriers, else sync. */
static void epi_sync(rocke_ir_builder_t* b, const rocke_cshuffle_epilogue_t* epi)
{
    if(epi->lds_barriers)
        rocke_b_sync_lds_only(b);
    else
        rocke_b_sync(b);
}

/* CShuffleEpilogue._store_m_chunked: store() (atomic_d == NULL) or
 * atomic_store() through a tile_m / m_chunks-row LDS slab. */
/* Python CShuffleEpilogue._atomic_pairs_batched. g_slab != NULL: the
 * m-chunked staging's g_row_fn (slab c of cm * am rows per warp row). */
typedef struct
{
    rocke_value_t* c_slab;
    rocke_value_t* c_wrows;
    int c0_rows; /* c * cm * am */
} epi_g_row_t;

static rocke_value_t* epi_g_row(rocke_ir_builder_t* b, const epi_g_row_t* g, rocke_value_t* row)
{
    if(g == NULL)
        return row;
    rocke_value_t* w1 = rocke_b_div(b, row, g->c_slab);
    rocke_value_t* m1 = rocke_b_mul(b, w1, g->c_wrows);
    rocke_value_t* a1 = rocke_b_add(b, m1, rocke_b_const_i32(b, g->c0_rows));
    rocke_value_t* w2 = rocke_b_div(b, row, g->c_slab);
    rocke_value_t* m2 = rocke_b_mul(b, w2, g->c_slab);
    rocke_value_t* r2 = rocke_b_sub(b, row, m2);
    return rocke_b_add(b, a1, r2);
}

static void epi_atomic_pairs_batched(rocke_ir_builder_t* b,
                                     const rocke_cshuffle_epilogue_t* epi,
                                     rocke_value_t* c_smem,
                                     rocke_value_t* dw_ptr,
                                     rocke_value_t* wg_N,
                                     rocke_value_t* col_offset,
                                     rocke_value_t* M_bound,
                                     rocke_value_t* N_bound,
                                     int n_iter,
                                     const epi_g_row_t* g)
{
    const rocke_warp_grid_t* grid = &epi->grid;
    const int threads = rocke_warp_grid_block_size(grid);
    const int ppr = grid->tile_n / 2;
    rocke_value_t* c_threads = rocke_b_const_i32(b, threads);
    rocke_value_t* c_ppr = rocke_b_const_i32(b, ppr);
    auto coords = [&](rocke_value_t* e_val,
                      rocke_value_t** row_o,
                      rocke_value_t** col_o,
                      rocke_value_t** m_o,
                      rocke_value_t** n_o) {
        rocke_value_t* pidx = rocke_b_add(b, rocke_b_mul(b, e_val, c_threads), grid->tid);
        rocke_value_t* row = rocke_b_div(b, pidx, c_ppr);
        rocke_value_t* cm = rocke_b_mod(b, pidx, c_ppr);
        rocke_value_t* col = rocke_b_mul(b, cm, rocke_b_const_i32(b, 2));
        rocke_value_t* g_row = epi_g_row(b, g, row);
        *row_o = row;
        *col_o = col;
        *m_o = rocke_b_add(b, grid->block_m_off, g_row);
        *n_o = rocke_b_add(b, grid->block_n_off, col);
    };
    const bool uniform = ppr % grid->wave_size == 0;
    rocke_value_t* pre = NULL;
    if(epi->atomic_row_map != NULL && uniform && n_iter <= grid->wave_size)
    {
        rocke_value_t* cw = rocke_b_const_i32(b, grid->wave_size);
        rocke_value_t* lm = rocke_b_mod(b, grid->tid, cw);
        rocke_value_t* lane_e = rocke_b_smin(b, lm, rocke_b_const_i32(b, n_iter - 1));
        rocke_value_t *r_, *c_, *m_, *n_;
        coords(lane_e, &r_, &c_, &m_, &n_);
        pre = epi->atomic_row_map(b, m_, epi->atomic_row_map_user);
    }
    rocke_value_t* it_m[64];
    rocke_value_t* it_n[64];
    rocke_value_t* it_v[64];
    if(n_iter > 64)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "atomic_row_batch: more than 64 iterations");
        return;
    }
    for(int e = 0; e < n_iter; ++e)
    {
        rocke_value_t *row, *col;
        coords(rocke_b_const_i32(b, e), &row, &col, &it_m[e], &it_n[e]);
        rocke_value_t* idx[2] = {row, col};
        it_v[e] = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), 2);
    }
    for(int e = 0; e < n_iter; ++e)
    {
        rocke_value_t* m_val = it_m[e];
        rocke_value_t* n_even = it_n[e];
        rocke_value_t* m_ok = M_bound ? rocke_b_cmp_lt(b, m_val, M_bound) : NULL;
        rocke_value_t* n_ok = NULL;
        if(N_bound)
        {
            rocke_value_t* n1 = rocke_b_add(b, n_even, rocke_b_const_i32(b, 1));
            n_ok = rocke_b_cmp_lt(b, n1, N_bound);
        }
        rocke_value_t* ok = (m_ok && n_ok) ? rocke_b_land(b, m_ok, n_ok) : (m_ok ? m_ok : n_ok);
        rocke_value_t* mapped;
        if(pre != NULL)
            mapped = rocke_b_readlane(b, pre, rocke_b_const_i32(b, e));
        else if(epi->atomic_row_map != NULL)
            mapped = epi->atomic_row_map(
                b, uniform ? rocke_b_readfirstlane(b, m_val) : m_val, epi->atomic_row_map_user);
        else
            mapped = m_val;
        rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, mapped, wg_N), n_even);
        if(col_offset != NULL)
            c_off = rocke_b_add(b, c_off, col_offset);
        if(ok != NULL)
        {
            rocke_if_t ifo = rocke_b_scf_if(b, ok);
            rocke_b_region_enter(b, ifo.then_region);
        }
        rocke_b_global_atomic_add_pk_bf16_ex(
            b, dw_ptr, c_off, it_v[e], NULL, epi->atomic_syncscope);
        if(ok != NULL)
            rocke_b_region_leave(b);
    }
}

static void epi_store_m_chunked(rocke_ir_builder_t* b,
                                const rocke_cshuffle_epilogue_t* epi,
                                rocke_value_t* const* accs,
                                rocke_epilogue_addr_fn addr_fn,
                                void* addr_user,
                                rocke_value_t* d_rsrc,
                                rocke_value_t* bounds_m,
                                rocke_value_t* bounds_n,
                                const rocke_type_t* lds_dtype,
                                bool bf16_out,
                                bool fp32_out,
                                rocke_value_t* warp_n_off,
                                rocke_value_t* dw_ptr,
                                rocke_value_t* wg_N,
                                rocke_value_t* col_offset)
{
    const rocke_mfma_atom_t* atom = epi->atom;
    const rocke_warp_grid_t* grid = &epi->grid;
    const bool atomic = dw_ptr != NULL;
    if(atom == NULL || (fp32_out && atomic) || !(bf16_out || fp32_out))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "m_chunks > 1: MFMA bf16 (or fp32 buffer-store) output only");
        return;
    }
    const int mc = epi->m_chunks;
    const int mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    const int mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_m % mc)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "m_chunks %d does not divide mfmas_per_warp_m %d", mc, mfmas_m);
        return;
    }
    const int cm = mfmas_m / mc;
    const int am = atom->m;
    const int rows_c = grid->tile_m / mc;
    const int threads = rocke_warp_grid_block_size(grid);
    const int sv = epi->store_vec;
    if((rows_c * grid->tile_n / sv) % threads || rows_c * grid->tile_n / sv < threads)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "m_chunks: slab does not distribute over the block");
        return;
    }
    rocke_tensor_view_t c_view;
    int lds_shape[2] = {rows_c, grid->tile_n};
    if(rocke_make_lds_view_ex(
           b, &c_view, lds_dtype, lds_shape, 2, epi->smem_name_hint, NULL, epi->no_alias ? 1 : 0)
       != ROCKE_OK)
        return;
    rocke_value_t* c_smem = c_view.base;
    (void)rocke_b_const_i32(b, 0);
    (void)rocke_b_const_i32(b, 0);
    rocke_value_t* warp_m_off_c = rocke_b_mul(b, grid->warp_m_idx, rocke_b_const_i32(b, cm * am));
    rocke_value_t* c_threads = rocke_b_const_i32(b, threads);
    rocke_value_t* c_tile_n_div_vec = rocke_b_const_i32(b, grid->tile_n / sv);
    rocke_value_t* c_elem_bytes = rocke_b_const_i32(b, fp32_out ? 4 : 2);
    rocke_value_t* oob_sentinel = rocke_b_const_i32(b, ROCKE_EPI_OOB_SENTINEL);
    rocke_value_t* c_slab = rocke_b_const_i32(b, cm * am);
    rocke_value_t* c_wrows = rocke_b_const_i32(b, mfmas_m * am);
    const int vecs_per_thread = (rows_c * grid->tile_n / sv) / threads;
    for(int c = 0; c < mc; ++c)
    {
        if(c > 0 || !epi->no_alias)
            for(int w = 0; w < (c == 0 ? epi->war_barriers : 1); ++w)
                epi_sync(b, epi);
        for(int mi_l = 0; mi_l < cm; ++mi_l)
        {
            const int mi = c * cm + mi_l;
            for(int ni = 0; ni < mfmas_n; ++ni)
            {
                rocke_value_t* acc = accs[mi * mfmas_n + ni];
                rocke_value_t* acc_staged = fp32_out ? acc : rocke_b_vec_trunc_f32_to_bf16(b, acc);
                rocke_value_t* elems[64];
                for(int i = 0; i < atom->c_per_lane; ++i)
                    elems[i] = rocke_b_vec_extract(b, acc_staged, i);
                rocke_value_t* tile_m_base
                    = rocke_b_add(b, warp_m_off_c, rocke_b_const_i32(b, mi_l * am));
                rocke_value_t* tile_n_base
                    = rocke_b_add(b, warp_n_off, rocke_b_const_i32(b, ni * atom->n));
                for(int i = 0; i < atom->c_per_lane; ++i)
                {
                    rocke_value_t *r_in = NULL, *c_in = NULL;
                    rocke_mfma_atom_lane_to_output(b, atom, grid->lane, i, &r_in, &c_in);
                    rocke_value_t* idx[2]
                        = {rocke_b_add(b, tile_m_base, r_in), rocke_b_add(b, tile_n_base, c_in)};
                    if(fp32_out)
                        rocke_b_smem_store_vN_f32(b, c_smem, idx, 2, elems[i], 1);
                    else
                        rocke_b_smem_store_vN(b, c_smem, idx, 2, elems[i], 1);
                }
            }
        }
        epi_sync(b, epi);
        if(atomic && epi->atomic_pair_lanes)
        {
            /* One bf16 pair per lane, lanes contiguous along N. */
            rocke_value_t* c_ppr = rocke_b_const_i32(b, grid->tile_n / 2);
            const int n_pairs = rows_c * grid->tile_n / 2;
            if(n_pairs % threads)
            {
                rocke_i_set_err(
                    b, ROCKE_ERR_VALUE, "m_chunks: pairs do not distribute over the block");
                return;
            }
            if(epi->atomic_row_batch)
            {
                epi_g_row_t g = {c_slab, c_wrows, c * cm * am};
                epi_atomic_pairs_batched(b,
                                         epi,
                                         c_smem,
                                         dw_ptr,
                                         wg_N,
                                         col_offset,
                                         bounds_m,
                                         bounds_n,
                                         n_pairs / threads,
                                         &g);
                continue;
            }
            for(int e = 0; e < n_pairs / threads; ++e)
            {
                rocke_value_t* pidx
                    = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_threads), grid->tid);
                rocke_value_t* row = rocke_b_div(b, pidx, c_ppr);
                rocke_value_t* cmod = rocke_b_mod(b, pidx, c_ppr);
                rocke_value_t* col = rocke_b_mul(b, cmod, rocke_b_const_i32(b, 2));
                rocke_value_t* w = rocke_b_div(b, row, c_slab);
                rocke_value_t* r_in = rocke_b_sub(b, row, rocke_b_mul(b, w, c_slab));
                rocke_value_t* wr = rocke_b_mul(b, w, c_wrows);
                rocke_value_t* g0 = rocke_b_add(b, wr, rocke_b_const_i32(b, c * cm * am));
                rocke_value_t* g_row = rocke_b_add(b, g0, r_in);
                rocke_value_t* m_val = rocke_b_add(b, grid->block_m_off, g_row);
                rocke_value_t* n_even = rocke_b_add(b, grid->block_n_off, col);
                rocke_value_t* m_ok = bounds_m ? rocke_b_cmp_lt(b, m_val, bounds_m) : NULL;
                rocke_value_t* n_ok = NULL;
                if(bounds_n)
                {
                    rocke_value_t* n1 = rocke_b_add(b, n_even, rocke_b_const_i32(b, 1));
                    n_ok = rocke_b_cmp_lt(b, n1, bounds_n);
                }
                rocke_value_t* okp
                    = (m_ok && n_ok) ? rocke_b_land(b, m_ok, n_ok) : (m_ok ? m_ok : n_ok);
                rocke_value_t* m_dst = m_val;
                if(epi->atomic_row_map != NULL)
                    m_dst = epi->atomic_row_map(b,
                                                (grid->tile_n / 2) % grid->wave_size == 0
                                                    ? rocke_b_readfirstlane(b, m_val)
                                                    : m_val,
                                                epi->atomic_row_map_user);
                rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, m_dst, wg_N), n_even);
                if(col_offset != NULL)
                    c_off = rocke_b_add(b, c_off, col_offset);
                if(okp != NULL)
                {
                    rocke_if_t ifo = rocke_b_scf_if(b, okp);
                    rocke_b_region_enter(b, ifo.then_region);
                }
                rocke_value_t* sidx[2] = {row, col};
                rocke_value_t* vec = rocke_b_smem_load_vN(b, c_smem, sidx, 2, rocke_bf16(), 2);
                rocke_b_global_atomic_add_pk_bf16_ex(
                    b, dw_ptr, c_off, vec, NULL, epi->atomic_syncscope);
                if(okp != NULL)
                    rocke_b_region_leave(b);
            }
            continue;
        }
        for(int e = 0; e < vecs_per_thread; ++e)
        {
            rocke_value_t* vec_idx
                = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_threads), grid->tid);
            rocke_value_t* row = rocke_b_div(b, vec_idx, c_tile_n_div_vec);
            rocke_value_t* col_v = rocke_b_mod(b, vec_idx, c_tile_n_div_vec);
            rocke_value_t* col = (sv > 1) ? rocke_b_mul(b, col_v, rocke_b_const_i32(b, sv)) : col_v;
            rocke_value_t* w = rocke_b_div(b, row, c_slab);
            rocke_value_t* r_in = rocke_b_sub(b, row, rocke_b_mul(b, w, c_slab));
            rocke_value_t* wr = rocke_b_mul(b, w, c_wrows);
            rocke_value_t* g0 = rocke_b_add(b, wr, rocke_b_const_i32(b, c * cm * am));
            rocke_value_t* g_row = rocke_b_add(b, g0, r_in);
            rocke_value_t* m_val = rocke_b_add(b, grid->block_m_off, g_row);
            rocke_value_t* n_val = rocke_b_add(b, grid->block_n_off, col);
            if(atomic)
            {
                rocke_value_t* m_row = epi->atomic_row_map != NULL
                                           ? epi->atomic_row_map(b, m_val, epi->atomic_row_map_user)
                                           : m_val;
                for(int pr = 0; pr < sv / 2; ++pr)
                {
                    rocke_value_t* n_even = rocke_b_add(b, n_val, rocke_b_const_i32(b, 2 * pr));
                    rocke_value_t* m_ok = bounds_m ? rocke_b_cmp_lt(b, m_val, bounds_m) : NULL;
                    rocke_value_t* n_ok = NULL;
                    if(bounds_n)
                    {
                        rocke_value_t* n1 = rocke_b_add(b, n_even, rocke_b_const_i32(b, 1));
                        n_ok = rocke_b_cmp_lt(b, n1, bounds_n);
                    }
                    rocke_value_t* okp
                        = (m_ok && n_ok) ? rocke_b_land(b, m_ok, n_ok) : (m_ok ? m_ok : n_ok);
                    rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, m_row, wg_N), n_even);
                    if(col_offset != NULL)
                        c_off = rocke_b_add(b, c_off, col_offset);
                    rocke_value_t* cc = rocke_b_add(b, col, rocke_b_const_i32(b, 2 * pr));
                    if(okp != NULL)
                    {
                        rocke_if_t ifo = rocke_b_scf_if(b, okp);
                        rocke_b_region_enter(b, ifo.then_region);
                    }
                    rocke_value_t* ie[2] = {row, cc};
                    rocke_value_t* v_e = rocke_b_vec_extract(
                        b, rocke_b_smem_load_vN(b, c_smem, ie, 2, rocke_bf16(), 1), 0);
                    rocke_value_t* io[2] = {row, rocke_b_add(b, cc, rocke_b_const_i32(b, 1))};
                    rocke_value_t* v_o = rocke_b_vec_extract(
                        b, rocke_b_smem_load_vN(b, c_smem, io, 2, rocke_bf16(), 1), 0);
                    rocke_value_t* el2[2] = {v_e, v_o};
                    rocke_b_global_atomic_add_pk_bf16_ex(b,
                                                         dw_ptr,
                                                         c_off,
                                                         rocke_b_vec_pack(b, el2, 2, v_e->type),
                                                         NULL,
                                                         epi->atomic_syncscope);
                    if(okp != NULL)
                        rocke_b_region_leave(b);
                }
                continue;
            }
            rocke_value_t* ok
                = rocke_direct_epilogue_bounds_check(b, m_val, n_val, bounds_m, bounds_n, sv);
            rocke_value_t* valid = NULL;
            rocke_value_t* off_elems = addr_fn(b, m_val, n_val, &valid, addr_user);
            if(ok != NULL && valid != NULL)
                ok = rocke_b_land(b, ok, valid);
            else if(ok == NULL)
                ok = valid;
            rocke_value_t* off_bytes = rocke_b_mul(b, off_elems, c_elem_bytes);
            rocke_value_t* safe = ok ? rocke_b_select(b, ok, off_bytes, oob_sentinel) : off_bytes;
            rocke_value_t* idx[2] = {row, col};
            if(fp32_out)
            {
                rocke_value_t* vf = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_f32(), sv);
                rocke_b_buffer_store_vN_f32(b, d_rsrc, safe, rocke_b_const_i32(b, 0), vf, sv);
                continue;
            }
            rocke_value_t* vbf = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), sv);
            rocke_b_buffer_store_vN_bf16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), vbf, sv / 2);
        }
    }
}

/* ============================ CShuffleEpilogue ============================ */

rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_make(const rocke_mfma_atom_t* atom,
                                                       const rocke_warp_grid_t* grid)
{
    rocke_cshuffle_epilogue_t epi;
    epi.atom = atom;
    epi.mma_op = NULL;
    epi.grid = *grid;
    epi.store_vec = 8; /* Python default */
    epi.smem_name_hint = "C_smem";
    epi.out_dtype = "f16";
    epi.war_barriers = 1; /* Python default */
    epi.no_alias = false; /* Python default */
    epi.m_major_vec = 0; /* Python default */
    epi.m_major_x = 0; /* Python default */
    epi.atomic_pair_lanes = false;
    epi.m_chunks = 1;
    epi.lds_barriers = false;
    epi.atomic_row_batch = false;
    epi.atomic_fast_full = false;
    epi.fast_ok = NULL;
    epi.fast_row_pitch = NULL;
    epi.fast_col_base = NULL;
    epi.atomic_syncscope = NULL;
    epi.atomic_row_map = NULL;
    epi.atomic_row_map_user = NULL;
    return epi;
}

int rocke_cshuffle_pick_store_vec(
    int tile_m, int tile_n, int block_size, int max_store_vec, bool fp32_out)
{
    /* Mirrors Python: cap at 8; for fp32 output store_vec counts f32 elements,
     * so cap at 4 (=16 bytes hw limit). */
    const int cap = fp32_out ? 4 : 8;
    int v = max_store_vec < cap ? max_store_vec : cap;
    while(v > 1)
    {
        bool ok = (tile_n % v == 0) && ((tile_m * tile_n) / v >= block_size)
                  && (((tile_m * tile_n) / v) % block_size == 0);
        if(ok)
            break;
        v /= 2;
    }
    return v;
}

rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_from_grid(const rocke_mfma_atom_t* atom,
                                                            const rocke_warp_grid_t* grid,
                                                            int max_store_vec)
{
    rocke_cshuffle_epilogue_t epi = rocke_cshuffle_epilogue_make(atom, grid);
    /* epi.out_dtype is the f16 default here; the caller sets it afterwards. */
    epi.store_vec = rocke_cshuffle_pick_store_vec(
        grid->tile_m, grid->tile_n, rocke_warp_grid_block_size(grid), max_store_vec, false);
    return epi;
}

rocke_cshuffle_epilogue_t rocke_cshuffle_epilogue_from_grid_op(const rocke_mmaop_t* op,
                                                               const rocke_warp_grid_t* grid,
                                                               int max_store_vec)
{
    rocke_cshuffle_epilogue_t epi;
    epi.atom = NULL;
    epi.mma_op = op;
    epi.grid = *grid;
    epi.smem_name_hint = "C_smem";
    epi.out_dtype = "f16";
    epi.war_barriers = 1;
    epi.no_alias = false;
    epi.m_major_vec = 0;
    epi.m_major_x = 0;
    epi.atomic_pair_lanes = false;
    epi.m_chunks = 1;
    epi.lds_barriers = false;
    epi.atomic_row_batch = false;
    epi.atomic_fast_full = false;
    epi.fast_ok = NULL;
    epi.fast_row_pitch = NULL;
    epi.fast_col_base = NULL;
    epi.atomic_syncscope = NULL;
    epi.atomic_row_map = NULL;
    epi.atomic_row_map_user = NULL;
    /* fp32_out cap: caller sets epi.out_dtype after construction; default f16 */
    epi.store_vec = rocke_cshuffle_pick_store_vec(
        grid->tile_m, grid->tile_n, rocke_warp_grid_block_size(grid), max_store_vec, false);
    return epi;
}

/* CShuffleEpilogue._store_m_major: store() with the tile staged [N][M] and
 * M-contiguous stores (see m_major_vec / m_major_x). */
static void cshuffle_epilogue_store_m_major(rocke_ir_builder_t* b,
                                            const rocke_cshuffle_epilogue_t* epi,
                                            rocke_value_t* const* accs,
                                            int num_accs,
                                            rocke_epilogue_addr_fn addr_fn,
                                            void* addr_user,
                                            rocke_value_t* d_rsrc,
                                            rocke_value_t* bounds_m,
                                            rocke_value_t* bounds_n)
{
    const rocke_mfma_atom_t* atom = epi->atom;
    const rocke_warp_grid_t* grid = &epi->grid;
    int mfmas_m, mfmas_n, mi, ni, sv, sx, q, m_vecs, total, threads, vecs_per_thread, e;
    int row_stride;
    bool _bf16_out;
    const rocke_type_t* _lds_dtype;
    rocke_value_t* warp_m_off;
    rocke_value_t* warp_n_off;
    rocke_tensor_view_t c_view;
    rocke_value_t* c_smem;
    int lds_shape[2];
    rocke_value_t* c_threads;
    rocke_value_t* c_m_vecs;
    rocke_value_t* c_total;
    rocke_value_t* c_elem_bytes;
    rocke_value_t* oob_sentinel;

    if(atom == NULL || epi->mma_op != NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "CShuffleEpilogue: m_major_vec is MFMA-only");
        return;
    }
    _bf16_out = epi->out_dtype != NULL && strcmp(epi->out_dtype, "bf16") == 0;
    if(epi->out_dtype == NULL
       || !(strcmp(epi->out_dtype, "f16") == 0 || strcmp(epi->out_dtype, "fp16") == 0 || _bf16_out))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "CShuffleEpilogue: m_major_vec needs a 16-bit output");
        return;
    }
    sv = epi->m_major_vec;
    if(!(sv == 1 || sv == 2 || sv == 4 || sv == 8) || (grid->tile_m % sv))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "m_major_vec %d does not divide tile_m %d", sv, grid->tile_m);
        return;
    }
    mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_m < 0 || mfmas_n < 0)
        return;
    if(num_accs != mfmas_m * mfmas_n)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "CShuffleEpilogue: expected %d accs, got %d",
                        mfmas_m * mfmas_n,
                        num_accs);
        return;
    }
    _lds_dtype = _bf16_out ? rocke_bf16() : rocke_f16();
    warp_m_off = rocke_warp_grid_warp_m_off(b, grid);
    warp_n_off = rocke_warp_grid_warp_n_off(b, grid);
    if(warp_m_off == NULL || warp_n_off == NULL)
        return;
    row_stride = grid->tile_m + ROCKE_CSHUFFLE_M_MAJOR_LDS_PAD;
    lds_shape[0] = grid->tile_n;
    lds_shape[1] = row_stride;
    if(rocke_make_lds_view_ex(
           b, &c_view, _lds_dtype, lds_shape, 2, epi->smem_name_hint, NULL, epi->no_alias ? 1 : 0)
       != ROCKE_OK)
        return;
    c_smem = c_view.base;
    /* c_view.tile([tile_n, row_stride], [b.const_i32(0), b.const_i32(0)]) */
    (void)rocke_b_const_i32(b, 0);
    (void)rocke_b_const_i32(b, 0);
    if(!epi->no_alias)
    {
        int wb;
        for(wb = 0; wb < epi->war_barriers; ++wb)
            rocke_b_sync(b);
    }
    for(mi = 0; mi < mfmas_m; ++mi)
    {
        for(ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = accs[mi * mfmas_n + ni];
            rocke_value_t* acc_staged = _bf16_out ? rocke_b_vec_trunc_f32_to_bf16(b, acc)
                                                  : rocke_b_vec_trunc_f32_to_f16(b, acc);
            rocke_value_t* elems[64];
            rocke_value_t* tile_m_base;
            rocke_value_t* tile_n_base;
            int i;
            for(i = 0; i < atom->c_per_lane; ++i)
                elems[i] = rocke_b_vec_extract(b, acc_staged, i);
            tile_m_base = rocke_b_add(b, warp_m_off, rocke_b_const_i32(b, (int64_t)mi * atom->m));
            tile_n_base = rocke_b_add(b, warp_n_off, rocke_b_const_i32(b, (int64_t)ni * atom->n));
            for(i = 0; i < atom->c_per_lane; ++i)
            {
                rocke_value_t* row_in_atom = NULL;
                rocke_value_t* col_in_atom = NULL;
                rocke_value_t* idx[2];
                rocke_mfma_atom_lane_to_output(b, atom, grid->lane, i, &row_in_atom, &col_in_atom);
                /* Transposed: LDS row = GEMM-N, column = GEMM-M. */
                idx[0] = rocke_b_add(b, tile_n_base, col_in_atom);
                idx[1] = rocke_b_add(b, tile_m_base, row_in_atom);
                rocke_b_smem_store_vN(b, c_smem, idx, 2, elems[i], 1);
            }
        }
    }
    rocke_b_sync(b);

    threads = rocke_warp_grid_block_size(grid);
    sx = epi->m_major_x ? epi->m_major_x : 1;
    if(sx > 1 && ((sv % sx) || (grid->tile_n % sx)))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "m_major_x %d must divide m_major_vec %d and tile_n %d",
                        sx,
                        sv,
                        grid->tile_n);
        return;
    }
    q = sv / sx; /* GEMM-M positions per stored vector */
    if(grid->tile_m % q)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "%d positions per vector do not divide tile_m %d", q, grid->tile_m);
        return;
    }
    m_vecs = grid->tile_m / q;
    total = (grid->tile_n / sx) * m_vecs;
    vecs_per_thread = (total + threads - 1) / threads;
    c_threads = rocke_b_const_i32(b, threads);
    c_m_vecs = rocke_b_const_i32(b, m_vecs);
    c_total = rocke_b_const_i32(b, total);
    c_elem_bytes = rocke_b_const_i32(b, 2);
    oob_sentinel = rocke_b_const_i32(b, ROCKE_EPI_OOB_SENTINEL);
    for(e = 0; e < vecs_per_thread; ++e)
    {
        rocke_value_t* vec_idx
            = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_threads), grid->tid);
        rocke_value_t* in_tile = NULL;
        rocke_value_t* row;
        rocke_value_t* col_v;
        rocke_value_t* col;
        rocke_value_t* m_val;
        rocke_value_t* n_val;
        rocke_value_t* ok;
        rocke_value_t* valid = NULL;
        rocke_value_t* off_elems;
        rocke_value_t* off_bytes;
        rocke_value_t* safe;
        rocke_value_t* v;
        if(total % threads)
        {
            /* Clamp the LDS index of a thread past the tile's last vector (its
             * store is masked below) so its read stays inside the tile. */
            in_tile = rocke_b_cmp_lt(b, vec_idx, c_total);
            vec_idx = rocke_b_select(b, in_tile, vec_idx, rocke_b_const_i32(b, 0));
        }
        row = rocke_b_div(b, vec_idx, c_m_vecs);
        if(sx > 1)
            row = rocke_b_mul(b, row, rocke_b_const_i32(b, sx));
        col_v = rocke_b_mod(b, vec_idx, c_m_vecs);
        col = (q > 1) ? rocke_b_mul(b, col_v, rocke_b_const_i32(b, q)) : col_v;
        m_val = rocke_b_add(b, grid->block_m_off, col);
        n_val = rocke_b_add(b, grid->block_n_off, row);
        ok = rocke_direct_epilogue_bounds_check(b, m_val, n_val, bounds_m, bounds_n, 1);
        if(in_tile != NULL)
            ok = (ok != NULL) ? rocke_b_land(b, ok, in_tile) : in_tile;
        off_elems = addr_fn(b, m_val, n_val, &valid, addr_user);
        if(ok != NULL && valid != NULL)
            ok = rocke_b_land(b, ok, valid);
        else if(ok == NULL)
            ok = valid;
        off_bytes = rocke_b_mul(b, off_elems, c_elem_bytes);
        safe = (ok != NULL) ? rocke_b_select(b, ok, off_bytes, oob_sentinel) : off_bytes;
        if(sx > 1)
        {
            rocke_value_t* runs[8];
            rocke_value_t* comps[8];
            int x, i, nc = 0;
            for(x = 0; x < sx; ++x)
            {
                rocke_value_t* idx[2];
                idx[0] = rocke_b_add(b, row, rocke_b_const_i32(b, x));
                idx[1] = col;
                runs[x] = rocke_b_smem_load_vN(b, c_smem, idx, 2, _lds_dtype, q);
            }
            for(i = 0; i < q; ++i)
                for(x = 0; x < sx; ++x)
                    comps[nc++] = rocke_b_vec_extract(b, runs[x], i);
            v = rocke_b_vec_pack(b, comps, nc, _lds_dtype);
        }
        else
        {
            rocke_value_t* idx[2];
            idx[0] = row;
            idx[1] = col;
            v = rocke_b_smem_load_vN(b, c_smem, idx, 2, _lds_dtype, sv);
        }
        if(sv == 1)
        {
            rocke_value_t* h = rocke_b_vec_extract(b, v, 0);
            if(_bf16_out)
                rocke_b_buffer_store_bf16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), h);
            else
                rocke_b_buffer_store_f16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), h);
        }
        else if(_bf16_out)
            rocke_b_buffer_store_vN_bf16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v, sv / 2);
        else
            rocke_b_buffer_store_vN_f16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v, sv / 2);
    }
}

void rocke_cshuffle_epilogue_store(rocke_ir_builder_t* b,
                                   const rocke_cshuffle_epilogue_t* epi,
                                   rocke_value_t* const* accs,
                                   int num_accs,
                                   rocke_epilogue_addr_fn addr_fn,
                                   void* addr_user,
                                   rocke_value_t* d_rsrc,
                                   rocke_value_t* bounds_m,
                                   rocke_value_t* bounds_n)
{
    const rocke_mfma_atom_t* atom = epi->atom;
    const rocke_warp_grid_t* grid = &epi->grid;
    int mfmas_m, mfmas_n, mi, ni;
    rocke_value_t* warp_m_off;
    rocke_value_t* warp_n_off;
    rocke_tensor_view_t c_view;
    rocke_value_t* c_smem;
    int lds_shape[2];
    int threads, sv, vecs_per_thread, e;
    rocke_value_t* c_threads;
    rocke_value_t* c_tile_n_div_vec;
    rocke_value_t* c_elem_bytes;
    rocke_value_t* oob_sentinel;
    bool _fp32_out;
    bool _bf16_out;
    const rocke_type_t* _lds_dtype;

    if(!rocke_warp_grid_is_bound(grid))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "CShuffleEpilogue: grid must be bound first");
        return;
    }
    if(epi->atom == NULL && epi->mma_op == NULL)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "CShuffleEpilogue: must set either atom (MFMA) or mma_op (WMMA)");
        return;
    }
    if(epi->m_major_vec)
    {
        cshuffle_epilogue_store_m_major(
            b, epi, accs, num_accs, addr_fn, addr_user, d_rsrc, bounds_m, bounds_n);
        return;
    }

    mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_m < 0 || mfmas_n < 0)
        return;
    if(num_accs != mfmas_m * mfmas_n)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "CShuffleEpilogue: expected %d accs, got %d",
                        mfmas_m * mfmas_n,
                        num_accs);
        return;
    }

    _fp32_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'f' && epi->out_dtype[1] == 'p' && epi->out_dtype[2] == '3'
                    && epi->out_dtype[3] == '2');
    _bf16_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'b' && epi->out_dtype[1] == 'f' && epi->out_dtype[2] == '1'
                    && epi->out_dtype[3] == '6');
    _lds_dtype = _fp32_out ? rocke_f32() : (_bf16_out ? rocke_bf16() : rocke_f16());

    warp_m_off = rocke_warp_grid_warp_m_off(b, grid);
    warp_n_off = rocke_warp_grid_warp_n_off(b, grid);
    if(warp_m_off == NULL || warp_n_off == NULL)
        return;
    if(epi->m_chunks > 1)
    {
        epi_store_m_chunked(b,
                            epi,
                            accs,
                            addr_fn,
                            addr_user,
                            d_rsrc,
                            bounds_m,
                            bounds_n,
                            _lds_dtype,
                            _bf16_out,
                            _fp32_out,
                            warp_n_off,
                            NULL,
                            NULL,
                            NULL);
        return;
    }

    /* ---- step 1: publish accs to LDS at the MFMA output layout. ---- */
    lds_shape[0] = grid->tile_m; /* storage_shape(tile_m) == (tile_m, tile_n) */
    lds_shape[1] = grid->tile_n;
    if(rocke_make_lds_view_ex(
           b, &c_view, _lds_dtype, lds_shape, 2, epi->smem_name_hint, NULL, epi->no_alias ? 1 : 0)
       != ROCKE_OK)
        return;
    c_smem = c_view.base;

    /* Python (epilogues.py:399-402) builds the full-extent LDS window:
     *   c_window = c_view.tile(storage_shape(tile_m),
     *                          [b.const_i32(0), b.const_i32(0)])
     * The TileWindow itself carries no IR, but the two b.const_i32(0) origin
     * values ARE emitted here. */
    (void)rocke_b_const_i32(b, 0);
    (void)rocke_b_const_i32(b, 0);

    /* ---- step 0: reuse barrier(s).
     * war_barriers controls how many: 1 (default single-role pipelines) or
     * 2 (wavelet split-role). With no_alias all are elided. */
    if(!epi->no_alias)
    {
        int wb;
        for(wb = 0; wb < epi->war_barriers; ++wb)
            epi_sync(b, epi);
    }

    /* ---- step 1: publish accs to LDS. ----
     * WMMA path: use the op's result layout for the scatter.
     * MFMA path: use atom->lane_to_output(). */
    for(mi = 0; mi < mfmas_m; ++mi)
    {
        for(ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = accs[mi * mfmas_n + ni];
            rocke_value_t* acc_staged;
            int c_per_lane;
            int atom_m, atom_n;
            int i;
            rocke_value_t* elems[64]; /* c_per_lane up to 16 for 16x16x32 WMMA */

            if(_fp32_out)
                acc_staged = acc;
            else if(_bf16_out)
                acc_staged = rocke_b_vec_trunc_f32_to_bf16(b, acc);
            else
                acc_staged = rocke_b_vec_trunc_f32_to_f16(b, acc);

            if(epi->mma_op != NULL)
            {
                c_per_lane = epi->mma_op->dst.frag_len;
                atom_m = epi->mma_op->m;
                atom_n = epi->mma_op->n;
            }
            else
            {
                c_per_lane = atom->c_per_lane;
                atom_m = atom->m;
                atom_n = atom->n;
            }

            for(i = 0; i < c_per_lane; ++i)
                elems[i] = rocke_b_vec_extract(b, acc_staged, i);

            {
                rocke_value_t* tile_m_base
                    = rocke_b_add(b, warp_m_off, rocke_b_const_i32(b, (int64_t)mi * atom_m));
                rocke_value_t* tile_n_base
                    = rocke_b_add(b, warp_n_off, rocke_b_const_i32(b, (int64_t)ni * atom_n));
                for(i = 0; i < c_per_lane; ++i)
                {
                    rocke_value_t* row_in_atom = NULL;
                    rocke_value_t* col_in_atom = NULL;
                    rocke_value_t* ld_m;
                    rocke_value_t* ld_n;
                    rocke_value_t* idx[2];
                    if(epi->mma_op != NULL)
                    {
                        const rocke_arch_layout_map_t* c_map
                            = rocke_mma_op_dst_layout(epi->mma_op, b);
                        rocke_arch_layout_map_coord(
                            c_map, b, grid->lane, i, &row_in_atom, &col_in_atom);
                    }
                    else
                    {
                        rocke_mfma_atom_lane_to_output(
                            b, atom, grid->lane, i, &row_in_atom, &col_in_atom);
                    }
                    ld_m = rocke_b_add(b, tile_m_base, row_in_atom);
                    ld_n = rocke_b_add(b, tile_n_base, col_in_atom);
                    idx[0] = ld_m;
                    idx[1] = ld_n;
                    /* store_tile_cshuffle: b.smem_store_vN(base, coords, scalar, 1)
                     * for every output dtype. */
                    rocke_b_smem_store_vN(b, c_smem, idx, 2, elems[i], 1);
                }
            }
        }
    }

    /* ---- step 2: barrier. ---- */
    epi_sync(b, epi);

    /* ---- step 3: wide global stores from LDS. ---- */
    threads = rocke_warp_grid_block_size(grid);
    sv = epi->store_vec;
    if((grid->tile_n % sv) || ((grid->tile_m * grid->tile_n) / sv < threads)
       || (((grid->tile_m * grid->tile_n) / sv) % threads))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "store_vec %d does not distribute over tile %dx%d and block_size %d",
                        sv,
                        grid->tile_m,
                        grid->tile_n,
                        threads);
        return;
    }
    vecs_per_thread = (grid->tile_m * grid->tile_n / sv) / threads;
    const int vpr_ = grid->tile_n / sv;
    const bool fast_ = epi->fast_ok != NULL && _bf16_out && sv > 1 && threads % vpr_ == 0;
    if(fast_)
    {
        /* fast_ok: the in-bounds packed tile at a constant row step. */
        rocke_value_t* c_tnv = rocke_b_const_i32(b, vpr_);
        rocke_value_t* c_eb2 = rocke_b_const_i32(b, 2);
        rocke_if_else_t fie = rocke_b_scf_if_else(b, epi->fast_ok);
        rocke_b_region_enter(b, fie.then_region);
        {
            const int rpe = threads / vpr_;
            rocke_value_t* r0 = rocke_b_div(b, grid->tid, c_tnv);
            rocke_value_t* cm0 = rocke_b_mod(b, grid->tid, c_tnv);
            rocke_value_t* col0 = rocke_b_mul(b, cm0, rocke_b_const_i32(b, sv));
            rocke_value_t* mr = rocke_b_add(b, grid->block_m_off, r0);
            rocke_value_t* mp = rocke_b_mul(b, mr, epi->fast_row_pitch);
            rocke_value_t* nc = rocke_b_add(b, grid->block_n_off, col0);
            rocke_value_t* base = rocke_b_add(b, mp, nc);
            if(epi->fast_col_base != NULL)
                base = rocke_b_add(b, base, epi->fast_col_base);
            rocke_value_t* base_b = rocke_b_mul(b, base, c_eb2);
            rocke_value_t* step_b
                = rocke_b_mul(b, epi->fast_row_pitch, rocke_b_const_i32(b, 2 * rpe));
            for(int e2 = 0; e2 < vecs_per_thread; ++e2)
            {
                rocke_value_t* row = e2 ? rocke_b_add(b, r0, rocke_b_const_i32(b, e2 * rpe)) : r0;
                rocke_value_t* off_b
                    = e2 ? rocke_b_add(b, base_b, rocke_b_mul(b, step_b, rocke_b_const_i32(b, e2)))
                         : base_b;
                rocke_value_t* li[2] = {row, col0};
                rocke_value_t* vbf = rocke_b_smem_load_vN(b, c_smem, li, 2, rocke_bf16(), sv);
                rocke_b_buffer_store_vN_bf16(
                    b, d_rsrc, off_b, rocke_b_const_i32(b, 0), vbf, sv / 2);
            }
        }
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, fie.else_region);
    }
    c_threads = rocke_b_const_i32(b, threads);
    c_tile_n_div_vec = rocke_b_const_i32(b, grid->tile_n / sv);
    c_elem_bytes = rocke_b_const_i32(b, _fp32_out ? 4 : 2);
    oob_sentinel = rocke_b_const_i32(b, ROCKE_EPI_OOB_SENTINEL);

    for(e = 0; e < vecs_per_thread; ++e)
    {
        rocke_value_t* vec_idx
            = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_threads), grid->tid);
        rocke_value_t* row = rocke_b_div(b, vec_idx, c_tile_n_div_vec);
        rocke_value_t* col_v = rocke_b_mod(b, vec_idx, c_tile_n_div_vec);
        rocke_value_t* col = (sv > 1) ? rocke_b_mul(b, col_v, rocke_b_const_i32(b, sv)) : col_v;
        rocke_value_t* m_val = rocke_b_add(b, grid->block_m_off, row);
        rocke_value_t* n_val = rocke_b_add(b, grid->block_n_off, col);
        rocke_value_t* ok
            = rocke_direct_epilogue_bounds_check(b, m_val, n_val, bounds_m, bounds_n, sv);
        rocke_value_t* valid = NULL;
        rocke_value_t* off_elems = addr_fn(b, m_val, n_val, &valid, addr_user);
        rocke_value_t* off_bytes;
        rocke_value_t* safe;
        rocke_value_t* idx[2];

        if(ok != NULL && valid != NULL)
            ok = rocke_b_land(b, ok, valid);
        else if(ok == NULL)
            ok = valid;

        off_bytes = rocke_b_mul(b, off_elems, c_elem_bytes);
        safe = (ok != NULL) ? rocke_b_select(b, ok, off_bytes, oob_sentinel) : off_bytes;

        idx[0] = row;
        idx[1] = col;

        if(_fp32_out)
        {
            /* Python: b.smem_load_vN(c_smem, row, col, dtype=F32, n=...) -- the
             * generic vector load, not smem_load_vN_f32 (whose result name
             * differs), so the f32 tile reads mirror it. */
            if(sv == 1)
            {
                rocke_value_t* vf32 = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_f32(), 1);
                rocke_b_buffer_store_f32(
                    b, d_rsrc, safe, rocke_b_const_i32(b, 0), rocke_b_vec_extract(b, vf32, 0));
            }
            else
            {
                rocke_value_t* vf32 = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_f32(), sv);
                rocke_b_buffer_store_vN_f32(b, d_rsrc, safe, rocke_b_const_i32(b, 0), vf32, sv);
            }
        }
        else if(_bf16_out)
        {
            if(sv == 1)
            {
                /* One element, as Python: a 2-wide load at the last column
                 * reads past the end of the C tile row. */
                rocke_value_t* vbf = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), 1);
                rocke_b_buffer_store_bf16(
                    b, d_rsrc, safe, rocke_b_const_i32(b, 0), rocke_b_vec_extract(b, vbf, 0));
            }
            else
            {
                rocke_value_t* vbf = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), sv);
                int dwords = sv / 2;
                rocke_b_buffer_store_vN_bf16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), vbf, dwords);
            }
        }
        else
        {
            if(sv == 1)
            {
                rocke_value_t* v = rocke_b_smem_load_vN_f16(b, c_smem, idx, 2, 1);
                rocke_value_t* h = rocke_b_vec_extract(b, v, 0);
                rocke_b_buffer_store_f16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), h);
            }
            else
            {
                rocke_value_t* v;
                int dwords;
                if(sv == 4)
                    v = rocke_b_smem_load_v4_f16(b, c_smem, row, col);
                else
                    v = rocke_b_smem_load_vN_f16(b, c_smem, idx, 2, sv);
                dwords = sv / 2;
                rocke_b_buffer_store_vN_f16(b, d_rsrc, safe, rocke_b_const_i32(b, 0), v, dwords);
            }
        }
    }
    if(fast_)
        rocke_b_region_leave(b);
}

void rocke_cshuffle_epilogue_atomic_store(rocke_ir_builder_t* b,
                                          const rocke_cshuffle_epilogue_t* epi,
                                          rocke_value_t* const* accs,
                                          int num_accs,
                                          rocke_value_t* dw_ptr,
                                          rocke_value_t* wg_N,
                                          rocke_value_t* bounds_m,
                                          rocke_value_t* bounds_n)
{
    rocke_cshuffle_epilogue_atomic_store_addr(
        b, epi, accs, num_accs, dw_ptr, wg_N, NULL, NULL, bounds_m, bounds_n);
}

static void cshuffle_epilogue_atomic_store_impl(rocke_ir_builder_t* b,
                                                const rocke_cshuffle_epilogue_t* epi,
                                                rocke_value_t* const* accs,
                                                int num_accs,
                                                rocke_value_t* dw_ptr,
                                                rocke_value_t* wg_N,
                                                rocke_epilogue_addr_fn addr_fn,
                                                void* addr_user,
                                                rocke_value_t* bounds_m,
                                                rocke_value_t* bounds_n,
                                                rocke_value_t* col_offset);

void rocke_cshuffle_epilogue_atomic_store_ex(rocke_ir_builder_t* b,
                                             const rocke_cshuffle_epilogue_t* epi,
                                             rocke_value_t* const* accs,
                                             int num_accs,
                                             rocke_value_t* dw_ptr,
                                             rocke_value_t* wg_N,
                                             rocke_value_t* bounds_m,
                                             rocke_value_t* bounds_n,
                                             rocke_value_t* col_offset)
{
    cshuffle_epilogue_atomic_store_impl(
        b, epi, accs, num_accs, dw_ptr, wg_N, NULL, NULL, bounds_m, bounds_n, col_offset);
}

void rocke_cshuffle_epilogue_atomic_store_addr(rocke_ir_builder_t* b,
                                               const rocke_cshuffle_epilogue_t* epi,
                                               rocke_value_t* const* accs,
                                               int num_accs,
                                               rocke_value_t* dw_ptr,
                                               rocke_value_t* wg_N,
                                               rocke_epilogue_addr_fn addr_fn,
                                               void* addr_user,
                                               rocke_value_t* bounds_m,
                                               rocke_value_t* bounds_n)
{
    cshuffle_epilogue_atomic_store_impl(
        b, epi, accs, num_accs, dw_ptr, wg_N, addr_fn, addr_user, bounds_m, bounds_n, NULL);
}

/* Python _and(x, y) in CShuffleEpilogue.atomic_store: a NULL operand is
 * "no condition"; two conditions are and-ed. */
static rocke_value_t* cshuffle_atomic_and(rocke_ir_builder_t* b, rocke_value_t* x, rocke_value_t* y)
{
    if(x == NULL)
        return y;
    return (y == NULL) ? x : rocke_b_land(b, x, y);
}

/* CShuffleEpilogue.atomic_store(addr_fn=, col_offset=): col_offset (NULL =>
 * none) is added to the destination offset of either address form. */
static void cshuffle_epilogue_atomic_store_impl(rocke_ir_builder_t* b,
                                                const rocke_cshuffle_epilogue_t* epi,
                                                rocke_value_t* const* accs,
                                                int num_accs,
                                                rocke_value_t* dw_ptr,
                                                rocke_value_t* wg_N,
                                                rocke_epilogue_addr_fn addr_fn,
                                                void* addr_user,
                                                rocke_value_t* bounds_m,
                                                rocke_value_t* bounds_n,
                                                rocke_value_t* col_offset)
{
    /* Steps 1+2 are identical to rocke_cshuffle_epilogue_store (scatter accs
     * to LDS then barrier).  Step 3 replaces wide buffer_store with atomic-adds:
     *   fp32 -> global_atomic_add per element in the sv chunk.
     *   bf16 -> global_atomic_add_pk_bf16 per adjacent (even,odd) pair.
     *   fp16 -> global_atomic_add_pk_f16  per adjacent (even,odd) pair.
     * For bf16/fp16: sv must be even (validated below); adjacent pairs in the
     * sv-wide chunk share a row and are consecutive in N after the shuffle, so
     * they form a genuine <2 x dtype> pair without zero-fill. */
    const rocke_mfma_atom_t* atom = epi->atom;
    const rocke_warp_grid_t* grid = &epi->grid;
    int mfmas_m, mfmas_n, mi, ni;
    rocke_value_t* warp_m_off;
    rocke_value_t* warp_n_off;
    rocke_tensor_view_t c_view;
    rocke_value_t* c_smem;
    int lds_shape[2];
    int threads, sv, vecs_per_thread, e;
    rocke_value_t* c_threads;
    rocke_value_t* c_tile_n_div_vec;
    bool _fp32_out;
    bool _bf16_out;
    const rocke_type_t* _lds_dtype;

    if(!rocke_warp_grid_is_bound(grid))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "CShuffleEpilogue.atomic_store: grid must be bound first");
        return;
    }
    if(epi->atom == NULL && epi->mma_op == NULL)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "CShuffleEpilogue.atomic_store: must set atom or mma_op");
        return;
    }

    mfmas_m = rocke_warp_grid_mfmas_per_warp_m(b, grid);
    mfmas_n = rocke_warp_grid_mfmas_per_warp_n(b, grid);
    if(mfmas_m < 0 || mfmas_n < 0)
        return;
    if(num_accs != mfmas_m * mfmas_n)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "CShuffleEpilogue.atomic_store: expected %d accs, got %d",
                        mfmas_m * mfmas_n,
                        num_accs);
        return;
    }

    _fp32_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'f' && epi->out_dtype[1] == 'p' && epi->out_dtype[2] == '3'
                    && epi->out_dtype[3] == '2');
    _bf16_out = epi->out_dtype != NULL
                && (epi->out_dtype[0] == 'b' && epi->out_dtype[1] == 'f' && epi->out_dtype[2] == '1'
                    && epi->out_dtype[3] == '6');
    _lds_dtype = _fp32_out ? rocke_f32() : (_bf16_out ? rocke_bf16() : rocke_f16());

    warp_m_off = rocke_warp_grid_warp_m_off(b, grid);
    warp_n_off = rocke_warp_grid_warp_n_off(b, grid);
    if(warp_m_off == NULL || warp_n_off == NULL)
        return;
    if(epi->m_chunks > 1)
    {
        epi_store_m_chunked(b,
                            epi,
                            accs,
                            NULL,
                            NULL,
                            NULL,
                            bounds_m,
                            bounds_n,
                            _lds_dtype,
                            _bf16_out,
                            _fp32_out,
                            warp_n_off,
                            dw_ptr,
                            wg_N,
                            col_offset);
        return;
    }

    /* ---- step 1: scatter accs to LDS (identical to store). ---- */
    lds_shape[0] = grid->tile_m;
    lds_shape[1] = grid->tile_n;
    if(rocke_make_lds_view_ex(
           b, &c_view, _lds_dtype, lds_shape, 2, epi->smem_name_hint, NULL, epi->no_alias ? 1 : 0)
       != ROCKE_OK)
        return;
    c_smem = c_view.base;

    (void)rocke_b_const_i32(b, 0);
    (void)rocke_b_const_i32(b, 0);

    if(!epi->no_alias)
    {
        int wb;
        for(wb = 0; wb < epi->war_barriers; ++wb)
            epi_sync(b, epi);
    }

    for(mi = 0; mi < mfmas_m; ++mi)
    {
        for(ni = 0; ni < mfmas_n; ++ni)
        {
            rocke_value_t* acc = accs[mi * mfmas_n + ni];
            rocke_value_t* acc_staged;
            int c_per_lane;
            int atom_m, atom_n;
            int i;
            rocke_value_t* elems[64];

            if(_fp32_out)
                acc_staged = acc;
            else if(_bf16_out)
                acc_staged = rocke_b_vec_trunc_f32_to_bf16(b, acc);
            else
                acc_staged = rocke_b_vec_trunc_f32_to_f16(b, acc);

            if(epi->mma_op != NULL)
            {
                c_per_lane = epi->mma_op->dst.frag_len;
                atom_m = epi->mma_op->m;
                atom_n = epi->mma_op->n;
            }
            else
            {
                c_per_lane = atom->c_per_lane;
                atom_m = atom->m;
                atom_n = atom->n;
            }

            for(i = 0; i < c_per_lane; ++i)
                elems[i] = rocke_b_vec_extract(b, acc_staged, i);

            {
                rocke_value_t* tile_m_base
                    = rocke_b_add(b, warp_m_off, rocke_b_const_i32(b, (int64_t)mi * atom_m));
                rocke_value_t* tile_n_base
                    = rocke_b_add(b, warp_n_off, rocke_b_const_i32(b, (int64_t)ni * atom_n));
                for(i = 0; i < c_per_lane; ++i)
                {
                    rocke_value_t* row_in_atom = NULL;
                    rocke_value_t* col_in_atom = NULL;
                    rocke_value_t* ld_m;
                    rocke_value_t* ld_n;
                    rocke_value_t* idx[2];
                    if(epi->mma_op != NULL)
                    {
                        const rocke_arch_layout_map_t* c_map
                            = rocke_mma_op_dst_layout(epi->mma_op, b);
                        rocke_arch_layout_map_coord(
                            c_map, b, grid->lane, i, &row_in_atom, &col_in_atom);
                    }
                    else
                    {
                        rocke_mfma_atom_lane_to_output(
                            b, atom, grid->lane, i, &row_in_atom, &col_in_atom);
                    }
                    ld_m = rocke_b_add(b, tile_m_base, row_in_atom);
                    ld_n = rocke_b_add(b, tile_n_base, col_in_atom);
                    idx[0] = ld_m;
                    idx[1] = ld_n;
                    /* store_tile_cshuffle: b.smem_store_vN(base, coords, scalar, 1)
                     * for every output dtype. */
                    rocke_b_smem_store_vN(b, c_smem, idx, 2, elems[i], 1);
                }
            }
        }
    }

    /* ---- step 2: barrier. ---- */
    epi_sync(b, epi);

    /* ---- step 3: atomic-adds from LDS. ---- */
    if(epi->atomic_pair_lanes && _bf16_out)
    {
        /* Python _atomic_pairs -> _atomic_pairs_checked: bf16 pairs,
         * lane-contiguous along N (one 4-byte LDS read per pair). */
        const int thr = rocke_warp_grid_block_size(grid);
        const int ppr = grid->tile_n / 2;
        const int total = grid->tile_m * ppr;
        if(grid->tile_n % 2 || total % thr)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "atomic_pair_lanes: tile does not distribute");
            return;
        }
        /* _atomic_pairs binds c_threads / c_ppr, then _atomic_pairs_checked
         * binds its own pair. */
        (void)rocke_b_const_i32(b, thr);
        rocke_value_t* c_ppr0 = rocke_b_const_i32(b, ppr);
        rocke_if_else_t ff_ie;
        const bool fast_full = epi->atomic_fast_full && thr % ppr == 0 && bounds_m != NULL
                               && bounds_n != NULL && epi->atomic_row_map == NULL;
        if(fast_full)
        {
            /* atomic_fast_full: a wholly in-bounds tile walks its pairs at a
             * constant row step without checks; the edge tiles check. */
            rocke_value_t* me
                = rocke_b_add(b, grid->block_m_off, rocke_b_const_i32(b, grid->tile_m));
            rocke_value_t* f1 = rocke_b_cmp_le(b, me, bounds_m);
            rocke_value_t* ne
                = rocke_b_add(b, grid->block_n_off, rocke_b_const_i32(b, grid->tile_n));
            rocke_value_t* f2 = rocke_b_cmp_le(b, ne, bounds_n);
            rocke_value_t* full = rocke_b_land(b, f1, f2);
            ff_ie = rocke_b_scf_if_else(b, full);
            rocke_b_region_enter(b, ff_ie.then_region);
            {
                const int rpe = thr / ppr;
                rocke_value_t* r0 = rocke_b_div(b, grid->tid, c_ppr0);
                rocke_value_t* cm0 = rocke_b_mod(b, grid->tid, c_ppr0);
                rocke_value_t* col0 = rocke_b_mul(b, cm0, rocke_b_const_i32(b, 2));
                rocke_value_t* mr = rocke_b_add(b, grid->block_m_off, r0);
                rocke_value_t* mw = rocke_b_mul(b, mr, wg_N);
                rocke_value_t* nc = rocke_b_add(b, grid->block_n_off, col0);
                rocke_value_t* base = rocke_b_add(b, mw, nc);
                if(col_offset != NULL)
                    base = rocke_b_add(b, base, col_offset);
                rocke_value_t* step = rocke_b_mul(b, wg_N, rocke_b_const_i32(b, rpe));
                for(int e = 0; e < total / thr; ++e)
                {
                    rocke_value_t* row = e ? rocke_b_add(b, r0, rocke_b_const_i32(b, e * rpe)) : r0;
                    rocke_value_t* off
                        = e ? rocke_b_add(b, base, rocke_b_mul(b, step, rocke_b_const_i32(b, e)))
                            : base;
                    rocke_value_t* idx[2] = {row, col0};
                    rocke_value_t* vec = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), 2);
                    rocke_b_global_atomic_add_pk_bf16_ex(
                        b, dw_ptr, off, vec, NULL, epi->atomic_syncscope);
                }
            }
            rocke_b_region_leave(b);
            rocke_b_region_enter(b, ff_ie.else_region);
        }
        rocke_value_t* c_thr = rocke_b_const_i32(b, thr);
        rocke_value_t* c_ppr = rocke_b_const_i32(b, ppr);
        if(epi->atomic_row_batch)
        {
            epi_atomic_pairs_batched(
                b, epi, c_smem, dw_ptr, wg_N, col_offset, bounds_m, bounds_n, total / thr, NULL);
            if(fast_full)
                rocke_b_region_leave(b);
            return;
        }
        if(epi->atomic_row_map != NULL)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "atomic_pair_lanes: row_map needs atomic_row_batch");
            return;
        }
        for(int e = 0; e < total / thr; ++e)
        {
            rocke_value_t* pidx
                = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_thr), grid->tid);
            rocke_value_t* row = rocke_b_div(b, pidx, c_ppr);
            rocke_value_t* cm = rocke_b_mod(b, pidx, c_ppr);
            rocke_value_t* col = rocke_b_mul(b, cm, rocke_b_const_i32(b, 2));
            rocke_value_t* m_val = rocke_b_add(b, grid->block_m_off, row);
            rocke_value_t* n_even = rocke_b_add(b, grid->block_n_off, col);
            rocke_value_t* m_ok = bounds_m ? rocke_b_cmp_lt(b, m_val, bounds_m) : NULL;
            rocke_value_t* n_ok = NULL;
            if(bounds_n)
            {
                rocke_value_t* n1 = rocke_b_add(b, n_even, rocke_b_const_i32(b, 1));
                n_ok = rocke_b_cmp_lt(b, n1, bounds_n);
            }
            rocke_value_t* ok = (m_ok && n_ok) ? rocke_b_land(b, m_ok, n_ok) : (m_ok ? m_ok : n_ok);
            rocke_value_t* c_off = rocke_b_add(b, rocke_b_mul(b, m_val, wg_N), n_even);
            if(col_offset != NULL)
                c_off = rocke_b_add(b, c_off, col_offset);
            if(ok != NULL)
            {
                rocke_if_t if_op = rocke_b_scf_if(b, ok);
                rocke_b_region_enter(b, if_op.then_region);
            }
            rocke_value_t* idx[2] = {row, col};
            rocke_value_t* vec = rocke_b_smem_load_vN(b, c_smem, idx, 2, rocke_bf16(), 2);
            rocke_b_global_atomic_add_pk_bf16_ex(
                b, dw_ptr, c_off, vec, NULL, epi->atomic_syncscope);
            if(ok != NULL)
                rocke_b_region_leave(b);
        }
        if(fast_full)
            rocke_b_region_leave(b);
        return;
    }
    threads = rocke_warp_grid_block_size(grid);
    sv = epi->store_vec;
    if((grid->tile_n % sv) || ((grid->tile_m * grid->tile_n) / sv < threads)
       || (((grid->tile_m * grid->tile_n) / sv) % threads))
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "atomic_store: store_vec %d does not distribute over tile %dx%d "
                        "and block_size %d",
                        sv,
                        grid->tile_m,
                        grid->tile_n,
                        threads);
        return;
    }
    if(!_fp32_out && sv % 2 != 0)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "atomic_store: bf16/fp16 requires even store_vec (got %d)", sv);
        return;
    }

    vecs_per_thread = (grid->tile_m * grid->tile_n / sv) / threads;
    c_threads = rocke_b_const_i32(b, threads);
    c_tile_n_div_vec = rocke_b_const_i32(b, grid->tile_n / sv);
    if(addr_fn == NULL && wg_N == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "CShuffleEpilogue.atomic_store: pass wg_N or addr_fn");
        return;
    }

    for(e = 0; e < vecs_per_thread; ++e)
    {
        rocke_value_t* vec_idx
            = rocke_b_add(b, rocke_b_mul(b, rocke_b_const_i32(b, e), c_threads), grid->tid);
        rocke_value_t* row = rocke_b_div(b, vec_idx, c_tile_n_div_vec);
        rocke_value_t* col_v = rocke_b_mod(b, vec_idx, c_tile_n_div_vec);
        rocke_value_t* col = (sv > 1) ? rocke_b_mul(b, col_v, rocke_b_const_i32(b, sv)) : col_v;
        rocke_value_t* m_val = rocke_b_add(b, grid->block_m_off, row);

        /* Python re-evaluates m_ok per element / pair (after the n coords) and
         * builds every LDS column with an add, the "+0" included; mirror that
         * order exactly -- the emitted IR is byte-compared. */
        if(_fp32_out)
        {
            int s;
            for(s = 0; s < sv; ++s)
            {
                /* Bind the inner add first: C++ leaves argument evaluation order
                 * unspecified, and Python emits it before the constant. */
                rocke_value_t* n_base = rocke_b_add(b, grid->block_n_off, col);
                rocke_value_t* n_val = rocke_b_add(b, n_base, rocke_b_const_i32(b, s));
                rocke_value_t* m_ok
                    = (bounds_m != NULL) ? rocke_b_cmp_lt(b, m_val, bounds_m) : NULL;
                rocke_value_t* n_ok
                    = (bounds_n != NULL) ? rocke_b_cmp_lt(b, n_val, bounds_n) : NULL;
                rocke_value_t* ok = NULL;
                rocke_value_t* c_off = NULL;
                /* addr_fn: the offset and its validity come right after the
                 * bounds compares; the validity joins m_ok (Python _and). */
                if(addr_fn != NULL)
                {
                    rocke_value_t* a_ok = NULL;
                    c_off = addr_fn(b, m_val, n_val, &a_ok, addr_user);
                    m_ok = cshuffle_atomic_and(b, m_ok, a_ok);
                }
                if(m_ok != NULL && n_ok != NULL)
                    ok = rocke_b_land(b, m_ok, n_ok);
                else if(m_ok != NULL)
                    ok = m_ok;
                else
                    ok = n_ok;

                /* Python emits the LDS read and the address inside the if. */
                if(ok != NULL)
                {
                    rocke_if_t if_op = rocke_b_scf_if(b, ok);
                    rocke_b_region_enter(b, if_op.then_region);
                }
                {
                    rocke_value_t* smem_col = rocke_b_add(b, col, rocke_b_const_i32(b, s));
                    rocke_value_t* smem_idx[2] = {row, smem_col};
                    /* Python: b.smem_load_vN(c_smem, row, c_smem_col, dtype=F32, n=1) --
                     * the generic vector load (result name av1), not smem_load_vN_f32
                     * (av1f32), exactly as the plain store path above. */
                    rocke_value_t* vf32
                        = rocke_b_smem_load_vN(b, c_smem, smem_idx, 2, rocke_f32(), 1);
                    rocke_value_t* v = rocke_b_vec_extract(b, vf32, 0);
                    if(addr_fn == NULL)
                        c_off = rocke_b_add(b, rocke_b_mul(b, m_val, wg_N), n_val);
                    if(col_offset != NULL)
                        c_off = rocke_b_add(b, c_off, col_offset);
                    rocke_b_global_atomic_add(b, dw_ptr, c_off, v, NULL);
                }
                if(ok != NULL)
                    rocke_b_region_leave(b);
            }
        }
        else
        {
            /* sv/2 pairs per thread.  pair p: columns col+2p and col+2p+1. */
            int p;
            for(p = 0; p < sv / 2; ++p)
            {
                rocke_value_t* n_base = rocke_b_add(b, grid->block_n_off, col);
                rocke_value_t* n_even = rocke_b_add(b, n_base, rocke_b_const_i32(b, 2 * p));
                rocke_value_t* n_odd = rocke_b_add(b, n_even, rocke_b_const_i32(b, 1));
                rocke_value_t* m_ok
                    = (bounds_m != NULL) ? rocke_b_cmp_lt(b, m_val, bounds_m) : NULL;
                rocke_value_t* n_ok
                    = (bounds_n != NULL) ? rocke_b_cmp_lt(b, n_odd, bounds_n) : NULL;
                rocke_value_t* ok = NULL;
                if(m_ok != NULL && n_ok != NULL)
                    ok = rocke_b_land(b, m_ok, n_ok);
                else if(m_ok != NULL)
                    ok = m_ok;
                else
                    ok = n_ok;

                {
                    rocke_value_t* sce = rocke_b_add(b, col, rocke_b_const_i32(b, 2 * p));
                    rocke_value_t* sco = rocke_b_add(b, col, rocke_b_const_i32(b, 2 * p + 1));
                    rocke_value_t* c_off_even;
                    rocke_value_t* smem_idx_e[2];
                    rocke_value_t* smem_idx_o[2];
                    rocke_value_t* v_e;
                    rocke_value_t* v_o;
                    rocke_value_t* vec;
                    rocke_value_t* elems2[2];
                    smem_idx_e[0] = row;
                    smem_idx_e[1] = sce;
                    smem_idx_o[0] = row;
                    smem_idx_o[1] = sco;
                    /* The pair is addressed (and validated) at its even element;
                     * the odd one is offset + 1. */
                    if(addr_fn == NULL)
                    {
                        rocke_value_t* m_dst
                            = epi->atomic_row_map != NULL
                                  ? epi->atomic_row_map(b, m_val, epi->atomic_row_map_user)
                                  : m_val;
                        c_off_even = rocke_b_add(b, rocke_b_mul(b, m_dst, wg_N), n_even);
                    }
                    else
                    {
                        rocke_value_t* a_ok = NULL;
                        c_off_even = addr_fn(b, m_val, n_even, &a_ok, addr_user);
                        ok = cshuffle_atomic_and(b, ok, a_ok);
                    }
                    if(col_offset != NULL)
                        c_off_even = rocke_b_add(b, c_off_even, col_offset);

                    if(ok != NULL)
                    {
                        rocke_if_t if_op = rocke_b_scf_if(b, ok);
                        rocke_b_region_enter(b, if_op.then_region);
                    }

                    if(_bf16_out)
                    {
                        v_e = rocke_b_vec_extract(
                            b, rocke_b_smem_load_vN(b, c_smem, smem_idx_e, 2, rocke_bf16(), 1), 0);
                        v_o = rocke_b_vec_extract(
                            b, rocke_b_smem_load_vN(b, c_smem, smem_idx_o, 2, rocke_bf16(), 1), 0);
                        elems2[0] = v_e;
                        elems2[1] = v_o;
                        vec = rocke_b_vec_pack(b, elems2, 2, v_e->type);
                        rocke_b_global_atomic_add_pk_bf16_ex(
                            b, dw_ptr, c_off_even, vec, NULL, epi->atomic_syncscope);
                    }
                    else
                    {
                        v_e = rocke_b_vec_extract(
                            b, rocke_b_smem_load_vN_f16(b, c_smem, smem_idx_e, 2, 1), 0);
                        v_o = rocke_b_vec_extract(
                            b, rocke_b_smem_load_vN_f16(b, c_smem, smem_idx_o, 2, 1), 0);
                        elems2[0] = v_e;
                        elems2[1] = v_o;
                        vec = rocke_b_vec_pack(b, elems2, 2, v_e->type);
                        rocke_b_global_atomic_add_pk_f16(b, dw_ptr, c_off_even, vec, NULL);
                    }

                    if(ok != NULL)
                        rocke_b_region_leave(b);
                }
            }
        }
    }
}
