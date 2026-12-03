// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/* gemm_build_staged.cpp -- C++ mirror of gemm_universal.py `_emit_kloop_staged`:
 * the alias-scoped DTL LDS ring (trait.dtl_stages >= 2), its
 * in-stream barrier / fragment prefetch / DTL issue-spread / iglp_opt levers
 * and the persistent overlapped-epilogue tile loop (trait.persistent_ctas).
 *
 * Every IR op is emitted in the Python order (the byte-identity contract).
 * Python closures that defer emission (the per-instruction DTL issue closures
 * `_dtl_issues` returns) are mirrored by an issue-set record plus
 * staged_issue_one(), called at the same points the Python calls the closures.
 * Nested builder calls with more than one emitting argument are split into
 * explicit temporaries so the C++ evaluation order matches Python's
 * left-to-right order. */

#include <stdio.h> /* snprintf */
#include <string.h>

#include "rocke/arena.h"
#include "rocke/helper_rocke.helpers.grid.h"
#include "rocke/helper_rocke.helpers.streamk.h"
#include "rocke/instance_gemm_gett_hooks.h" /* the _gett side channel */
#include "rocke/instance_gemm_internal.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

#include <algorithm>
#include <map>
#include <vector>

#define STG_MAX_STAGES 4
#define STG_MAX_FRAGS 64
#define STG_MAX_ISSUES (2 * ROCKE_GEMM_MAX_DTL_PASSES) /* A passes + B passes */

typedef struct staged_state
{
    rocke_gemm_build_ctx_t* ctx;
    rocke_ir_builder_t* b;
    int S; /* stages                                   */
    int L; /* DTL loads per tile per wave              */
    int keep; /* (S-2)*L                                  */
    bool fprf; /* dtl_frag_prefetch                        */
    bool instream; /* fprf || dtl_stream_barrier               */
    bool spread; /* dtl_issue_spread                         */
    bool ilv; /* mfma_interleave                          */
    bool iglp_set;
    int iglp;
    int pers; /* persistent_ctas                          */
    rocke_value_t* k_up;
    rocke_value_t* c2s;
    rocke_value_t* wpo; /* per-wave LDS byte offset (i64) or NULL   */
    rocke_value_t* a_wbase[STG_MAX_STAGES];
    rocke_value_t* b_wbase[STG_MAX_STAGES];
    rocke_value_t* a_voff[ROCKE_GEMM_MAX_DTL_PASSES];
    rocke_value_t* b_voff[ROCKE_GEMM_MAX_DTL_PASSES];
    rocke_value_t* a_tile0;
    rocke_value_t* b_tile0;
    rocke_value_t* c_big;
    rocke_value_t* c_zero_rec;
    /* fragment addressing */
    rocke_value_t* m_in_atom;
    rocke_value_t* k_blk;
    rocke_value_t* n_in_atom;
    rocke_value_t* warp_m_off;
    rocke_value_t* warp_n_off;
    rocke_value_t* k_blk_kbase;
    rocke_value_t* a_row[ROCKE_GEMM_MAX_ACCS];
    rocke_value_t* b_row[ROCKE_GEMM_MAX_ACCS];
    bool lane_key;
    int offs_a[STG_MAX_STAGES];
    int offs_b[STG_MAX_STAGES];
    int row_bytes;
    /* opaque rows keyed by (operand, shift): at most S distinct shifts each */
    int opq_shift_a[STG_MAX_STAGES];
    rocke_value_t* opq_a[STG_MAX_STAGES];
    int n_opq_a;
    int opq_shift_b[STG_MAX_STAGES];
    rocke_value_t* opq_b[STG_MAX_STAGES];
    int n_opq_b;
    int n_mfma_tile;
    /* driver */
    rocke_value_t* T;
    rocke_value_t* n_main;
    int n_pro;
    /* dtl_tight_rsrc operand bytes; the K bound of the stream-K item
     * being emitted (NULL = k_up), Python's `kup` argument */
    bool tight;
    rocke_value_t* a_bytes;
    rocke_value_t* b_bytes;
    rocke_value_t* cur_kup;
    /* DTL bytes of one pass (rilv: + rilv_pad per wave) */
    int pass_bytes;
    /* wide_addr: 64-bit per-operand base at the output tile's origin (_fold) */
    bool wide;
    rocke_value_t* fold[2];
    /* lds_row_interleave fragment rows (_rbase): per operand, keyed by shift */
    int rb; /* LDS alloc row bytes */
    int roffs_a[STG_MAX_STAGES];
    int roffs_b[STG_MAX_STAGES];
    int rbase_shift[2][STG_MAX_STAGES];
    rocke_value_t* rbase[2][STG_MAX_STAGES];
    int n_rbase[2];
    /* MN-contiguous operands (gemm_mn_operand) and the tensor GETT hook */
    rocke_value_t* wv; /* to_sgpr_u32(warp_id) (more than one wave), else NULL */
    int op_pass_bytes[2]; /* Python _op_pass_bytes: DTL bytes of one pass per operand */
    rocke_value_t* g_t0[2 * ROCKE_GEMM_MAX_DTL_PASSES]; /* GETT: A voffs, then B voffs */
    rocke_value_t* mn_fbase[2][STG_MAX_STAGES]; /* Python _mn_fbase: lane base per stage */
    int mn_fsh[2][STG_MAX_STAGES]; /* ... and its folded 64 KiB shift (elements) */
    /* kloop_unroll: U = kloop_unroll * S tiles per main-loop trip */
    int U;
    /* hb_sched: the (release, acquire) MFMA slots of a K tile (hb_slots) and
     * the MFMA-slot shift of the reads / DTL issues of the loop copy being
     * emitted (hb_skew: 1 for the odd copy, else 0) */
    int hb_rel;
    int hb_acq;
    int hb_shift;
} staged_state_t;

/* The deferred issue closures of one `_dtl_issues(stage, k_ld, tile0s, valid)`
 * call: index 0.._dtl_a_passes-1 are the A loads, then the B loads. */
typedef struct staged_issue_set
{
    int stage;
    rocke_value_t* k_ld;
    rocke_value_t* ok;
    rocke_value_t* nrec;
    rocke_value_t* ta0;
    rocke_value_t* tb0;
    int count;
    /* dtl_hoist: per-operand resource / soffset built with the set */
    rocke_value_t* h_rsrc[2];
    rocke_value_t* h_soff[2];
    /* tensor GETT: the per-pass voffs (A then B), per operand resource and
     * soffset (the K tile's mode offset) */
    rocke_value_t* const* gt0;
    rocke_value_t* g_rs[2];
    rocke_value_t* g_so[2];
} staged_issue_set_t;

/* Python _org(nm, tile0, k): element offset of the operand tile at K offset
 * k: tile0 + k (K-contiguous) or tile0 + k * ld (MN-contiguous). */
static rocke_value_t*
    staged_org(staged_state_t* st, bool is_a, rocke_value_t* tile0, rocke_value_t* k)
{
    rocke_ir_builder_t* b = st->b;
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    if(!(is_a ? ctx->has_mn_a : ctx->has_mn_b))
        return rocke_b_add(b, tile0, k);
    rocke_value_t* kl = rocke_b_mul(b, k, is_a ? ctx->M : ctx->N);
    return rocke_b_add(b, tile0, kl);
}

/* the number of GETT passes of operand A / B (hook geometry) */
static int staged_gpasses(const staged_state_t* st, bool is_a)
{
    return st->ctx->gett->passes(is_a ? 'A' : 'B');
}

/* _tight_rs(ptr, tile0, k_ld, ok, nbytes): a resource based at the tile origin
 * whose range ends at the operand's last byte, soffset 0 (dtl_tight_rsrc). */
static void staged_tight_rs(staged_state_t* st,
                            int o,
                            rocke_value_t* ptr,
                            rocke_value_t* tile0,
                            rocke_value_t* k_ld,
                            rocke_value_t* ok,
                            rocke_value_t* nbytes,
                            rocke_value_t** rs,
                            rocke_value_t** soff)
{
    rocke_ir_builder_t* b = st->b;
    if(st->wide)
    {
        /* wide_addr: the tile origin is in the 64-bit base, `nbytes` the bytes
         * left from it */
        rocke_value_t* by = rocke_b_mul(b, k_ld, st->c2s);
        rocke_value_t* org = rocke_b_to_sgpr_u32(b, by);
        rocke_value_t* df = rocke_b_sub(b, nbytes, org);
        rocke_value_t* left = rocke_b_smax(b, df, st->c_zero_rec);
        rocke_value_t* gp = rocke_b_global_ptr_add(b, st->fold[o], org);
        rocke_value_t* sel = rocke_b_select(b, ok, left, st->c_zero_rec);
        *rs = rocke_b_buffer_rsrc(b, gp, sel);
        *soff = st->c_zero_rec;
        return;
    }
    rocke_value_t* sum = staged_org(st, o == 0, tile0, k_ld);
    rocke_value_t* by = rocke_b_mul(b, sum, st->c2s);
    rocke_value_t* org = rocke_b_to_sgpr_u32(b, by);
    rocke_value_t* df = rocke_b_sub(b, nbytes, org);
    rocke_value_t* left = rocke_b_smax(b, df, st->c_zero_rec);
    rocke_value_t* gp = rocke_b_global_ptr_add(b, ptr, org);
    rocke_value_t* sel = rocke_b_select(b, ok, left, st->c_zero_rec);
    *rs = rocke_b_buffer_rsrc(b, gp, sel);
    *soff = st->c_zero_rec;
}

static staged_issue_set_t staged_dtl_issues(staged_state_t* st,
                                            int stage,
                                            rocke_value_t* k_ld,
                                            rocke_value_t* const* tile0s,
                                            rocke_value_t* valid)
{
    rocke_ir_builder_t* b = st->b;
    staged_issue_set_t s;
    s.stage = stage;
    s.k_ld = k_ld;
    s.ta0 = tile0s != NULL ? tile0s[0] : st->a_tile0;
    s.tb0 = tile0s != NULL ? tile0s[1] : st->b_tile0;
    s.ok = rocke_b_cmp_lt(b, k_ld, st->cur_kup != NULL ? st->cur_kup : st->k_up);
    if(valid != NULL)
        s.ok = rocke_b_land(b, s.ok, valid);
    s.nrec = rocke_b_select(b, s.ok, st->c_big, st->c_zero_rec);
    s.count = st->ctx->dtl_a_passes + st->ctx->dtl_b_passes;
    s.h_rsrc[0] = s.h_rsrc[1] = NULL;
    s.h_soff[0] = s.h_soff[1] = NULL;
    s.gt0 = NULL;
    s.g_rs[0] = s.g_rs[1] = NULL;
    s.g_so[0] = s.g_so[1] = NULL;
    if(st->ctx->gett_addr)
    {
        /* GETT: one resource + soffset (= the K tile's mode offset) per
         * operand; tiles past K: zero-size resource, soffset 0 */
        s.gt0 = tile0s != NULL ? tile0s : st->g_t0;
        s.count = staged_gpasses(st, true) + staged_gpasses(st, false);
        for(int o = 0; o < 2; ++o)
        {
            rocke_value_t* ptr = o == 0 ? st->ctx->A : st->ctx->Bp;
            s.g_rs[o] = rocke_b_buffer_rsrc(b, ptr, s.nrec);
            rocke_value_t* kt = st->ctx->gett->ktile_off_bytes(b, o == 0 ? 'A' : 'B', k_ld);
            rocke_value_t* sel = rocke_b_select(b, s.ok, kt, st->c_zero_rec);
            s.g_so[o] = rocke_b_to_sgpr_u32(b, sel);
        }
        return s;
    }
    if(st->ctx->spec->trait.dtl_hoist)
    {
        int o;
        for(o = 0; o < 2; ++o)
        {
            rocke_value_t* ptr = o == 0 ? st->ctx->A : st->ctx->Bp;
            rocke_value_t* tile0 = o == 0 ? s.ta0 : s.tb0;
            rocke_value_t* sum;
            rocke_value_t* by;
            rocke_value_t* sel;
            /* _tight_ops: dtl_tight_ragged_only bounds only the operand whose row
             * dimension is padded */
            bool rag = st->ctx->spec->trait.dtl_tight_ragged_only
                           ? (o == 0 ? st->ctx->spec->trait.pad_m : st->ctx->spec->trait.pad_n)
                           : true;
            if(st->tight && rag)
            {
                staged_tight_rs(st,
                                o,
                                ptr,
                                tile0,
                                k_ld,
                                s.ok,
                                o == 0 ? st->a_bytes : st->b_bytes,
                                &s.h_rsrc[o],
                                &s.h_soff[o]);
                continue;
            }
            if(st->ctx->spec->trait.dtl_soff0 || st->tight)
            {
                /* origin in the resource base, inline soffset 0 */
                rocke_value_t* org;
                rocke_value_t* gp;
                if(st->fold[o] != NULL && tile0s == NULL)
                {
                    by = rocke_b_mul(b, k_ld, st->c2s);
                    org = rocke_b_to_sgpr_u32(b, by);
                    gp = rocke_b_global_ptr_add(b, st->fold[o], org);
                }
                else
                {
                    sum = staged_org(st, o == 0, tile0, k_ld);
                    by = rocke_b_mul(b, sum, st->c2s);
                    org = rocke_b_to_sgpr_u32(b, by);
                    gp = rocke_b_global_ptr_add(b, ptr, org);
                }
                s.h_rsrc[o] = rocke_b_buffer_rsrc(b, gp, s.nrec);
                s.h_soff[o] = st->c_zero_rec;
                continue;
            }
            s.h_rsrc[o] = rocke_b_buffer_rsrc(b, ptr, s.nrec);
            sum = staged_org(st, o == 0, tile0, k_ld);
            by = rocke_b_mul(b, sum, st->c2s);
            sel = rocke_b_select(b, s.ok, by, st->c_zero_rec);
            s.h_soff[o] = rocke_b_to_sgpr_u32(b, sel);
        }
    }
    return s;
}

static void staged_issue_one(staged_state_t* st, const staged_issue_set_t* s, int idx)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    if(s->gt0 != NULL)
    {
        /* GETT issue closure _one_g */
        int na = staged_gpasses(st, true);
        bool ga = idx < na;
        int gp_ = ga ? idx : idx - na;
        char nm = ga ? 'A' : 'B';
        rocke_value_t* lds = ga ? st->a_wbase[s->stage] : st->b_wbase[s->stage];
        rocke_value_t* so = s->g_so[ga ? 0 : 1];
        int ps = ctx->gett->pass_soff_bytes(nm, gp_);
        if(ps)
        {
            rocke_value_t* cps = rocke_b_const_i32(b, ps);
            rocke_value_t* ad = rocke_b_add(b, so, cps);
            so = rocke_b_to_sgpr_u32(b, ad);
        }
        if(gp_)
        {
            rocke_value_t* cst = rocke_b_const_i32(b, gp_ * ctx->gett->pass_bytes(nm));
            rocke_value_t* z = rocke_b_zext(b, cst, rocke_i64());
            lds = rocke_b_smem_ptr_add(b, lds, z);
        }
        rocke_value_t* vo = s->gt0[ga ? gp_ : na + gp_];
        int coh = ga ? ctx->spec->trait.dtl_cache_a : ctx->spec->trait.dtl_cache_b;
        rocke_b_async_buffer_load_lds_addr(
            b, s->g_rs[ga ? 0 : 1], lds, vo, so, ctx->gett->lane_bytes(nm) / 4, coh);
        return;
    }
    bool is_a = idx < ctx->dtl_a_passes;
    int p = is_a ? idx : idx - ctx->dtl_a_passes;
    rocke_value_t* ptr = is_a ? ctx->A : ctx->Bp;
    rocke_value_t* tile0 = is_a ? s->ta0 : s->tb0;
    rocke_value_t* const* voffs = is_a ? st->a_voff : st->b_voff;
    rocke_value_t* const* wbase = is_a ? st->a_wbase : st->b_wbase;
    int coh = is_a ? ctx->spec->trait.dtl_cache_a : ctx->spec->trait.dtl_cache_b;
    rocke_value_t* rsrc;
    rocke_value_t* soff;
    rocke_value_t* lds;

    if(s->h_rsrc[is_a ? 0 : 1] != NULL)
    {
        rsrc = s->h_rsrc[is_a ? 0 : 1];
        soff = s->h_soff[is_a ? 0 : 1];
    }
    else if(st->tight)
    {
        staged_tight_rs(st,
                        is_a ? 0 : 1,
                        ptr,
                        tile0,
                        s->k_ld,
                        s->ok,
                        is_a ? st->a_bytes : st->b_bytes,
                        &rsrc,
                        &soff);
    }
    else
    {
        rsrc = rocke_b_buffer_rsrc(b, ptr, s->nrec);
        {
            rocke_value_t* sum = staged_org(st, is_a, tile0, s->k_ld);
            rocke_value_t* by = rocke_b_mul(b, sum, st->c2s);
            rocke_value_t* sel = rocke_b_select(b, s->ok, by, st->c_zero_rec);
            soff = rocke_b_to_sgpr_u32(b, sel);
        }
    }
    lds = wbase[s->stage];
    if(p)
    {
        rocke_value_t* cst = rocke_b_const_i32(b, p * st->op_pass_bytes[is_a ? 0 : 1]);
        rocke_value_t* z = rocke_b_zext(b, cst, rocke_i64());
        lds = rocke_b_smem_ptr_add(b, lds, z);
    }
    rocke_b_async_buffer_load_lds_addr(b, rsrc, lds, voffs[p], soff, ctx->dtl_dwords, coh);
}

static void staged_issue_all(staged_state_t* st, const staged_issue_set_t* s)
{
    int i;
    for(i = 0; i < s->count; ++i)
        staged_issue_one(st, s, i);
}

/* _spread_pos(issues, first, span): issue j at MFMA index first + (j*span)//n.
 * rel[j] is issue j's MFMA index relative to first. The table is indexed by
 * issue, not by MFMA index: span (an MFMA count of a K atom or a whole tile)
 * has no bound of its own, the issue count does. rel is non-decreasing in j,
 * so the issues at one MFMA index are visited in j order. */
typedef struct staged_pos
{
    int rel[STG_MAX_ISSUES];
    int n;
    int first;
    int span;
    bool on;
} staged_pos_t;

static void staged_spread_pos(staged_state_t* st, staged_pos_t* pos, int n, int first, int span)
{
    int j;
    if(n > STG_MAX_ISSUES)
        rocke_i_set_err(st->b,
                        ROCKE_ERR_VALUE,
                        "dtl_issue_spread: %d DTL issues exceed the %d the spread can place",
                        n,
                        STG_MAX_ISSUES);
    pos->n = n;
    pos->first = first;
    pos->span = span;
    pos->on = true;
    for(j = 0; j < n; ++j)
        pos->rel[j] = (j * span) / n;
}

static void staged_stage_bases(staged_state_t* st)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int j;
    for(j = 0; j < st->S; ++j)
    {
        rocke_value_t* base = rocke_b_smem_addr_of(b, ctx->A_stg[j]);
        st->a_wbase[j] = st->wpo != NULL ? rocke_b_smem_ptr_add(b, base, st->wpo) : base;
    }
    for(j = 0; j < st->S; ++j)
    {
        rocke_value_t* base = rocke_b_smem_addr_of(b, ctx->B_stg[j]);
        st->b_wbase[j] = st->wpo != NULL ? rocke_b_smem_ptr_add(b, base, st->wpo) : base;
    }
}

static void staged_lane_offs(staged_state_t* st, int n_pass, int mf, bool isb, rocke_value_t** offs)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int p;
    for(p = 0; p < n_pass; ++p)
    {
        rocke_value_t* chunk_idx
            = rocke_b_add(b, ctx->tid, rocke_b_const_i32(b, p * ctx->spec->block_size));
        rocke_value_t* row = rocke_b_div(b, chunk_idx, ctx->dtl_c_chunks_per_row);
        rocke_value_t* cmod = rocke_b_mod(b, chunk_idx, ctx->dtl_c_chunks_per_row);
        rocke_value_t* col = rocke_b_mul(b, cmod, ctx->dtl_c_cols_per_chunk);
        if(ctx->rilv && ctx->spec->trait.rilv_vec_epilogue)
        {
            /* linear rows: the C mapping carries the interleave */
            rocke_value_t* rr = isb ? rocke_gemm_brow(ctx, row) : row;
            rocke_value_t* rk = rocke_b_mul(b, rr, ctx->K);
            rocke_value_t* sum = rocke_b_add(b, rk, col);
            offs[p] = rocke_b_mul(b, sum, st->c2s);
            continue;
        }
        if(ctx->rilv)
        {
            /* LDS row R of a warp block of 16*mf rows holds global row
             * (R % mf) * 16 + R // mf of that block (no column swizzle) */
            rocke_value_t* wblk = rocke_b_const_i32(b, 16 * mf);
            rocke_value_t* r_in = rocke_b_mod(b, row, wblk);
            rocke_value_t* q = rocke_b_div(b, row, wblk);
            rocke_value_t* base = rocke_b_mul(b, q, wblk);
            rocke_value_t* c_mf = rocke_b_const_i32(b, mf);
            rocke_value_t* rm = rocke_b_mod(b, r_in, c_mf);
            rocke_value_t* c16 = rocke_b_const_i32(b, 16);
            rocke_value_t* r16 = rocke_b_mul(b, rm, c16);
            rocke_value_t* c_mf2 = rocke_b_const_i32(b, mf);
            rocke_value_t* rd = rocke_b_div(b, r_in, c_mf2);
            rocke_value_t* in = rocke_b_add(b, r16, rd);
            rocke_value_t* row2 = rocke_b_add(b, base, in);
            rocke_value_t* rk = rocke_b_mul(b, row2, ctx->K);
            rocke_value_t* sum = rocke_b_add(b, rk, col);
            offs[p] = rocke_b_mul(b, sum, st->c2s);
            continue;
        }
        rocke_value_t* rr = isb ? rocke_gemm_brow(ctx, row) : row;
        rocke_value_t* rk = rocke_b_mul(b, rr, ctx->K);
        rocke_value_t* sc = rocke_gemm_swz_col(ctx, col, row);
        rocke_value_t* sum = rocke_b_add(b, rk, sc);
        offs[p] = rocke_b_mul(b, sum, st->c2s);
    }
}

static int staged_shift_rows(const staged_state_t* st, bool is_a, int j)
{
    int off = is_a ? st->offs_a[j] : st->offs_b[j];
    return ((off / 65536) * 65536) / st->row_bytes;
}

static rocke_value_t* staged_opq_get(staged_state_t* st, bool is_a, int sh)
{
    int i;
    int n = is_a ? st->n_opq_a : st->n_opq_b;
    for(i = 0; i < n; ++i)
    {
        if((is_a ? st->opq_shift_a[i] : st->opq_shift_b[i]) == sh)
            return is_a ? st->opq_a[i] : st->opq_b[i];
    }
    return NULL;
}

static rocke_value_t* staged_row_for(staged_state_t* st, bool is_a, int j, int idx)
{
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &st->ctx->spec->tile;
    int sh = staged_shift_rows(st, is_a, j);
    int wt;
    if(sh == 0 || !st->lane_key)
        return is_a ? st->a_row[idx] : st->b_row[idx];
    wt = is_a ? t->warp_tile_m : t->warp_tile_n;
    {
        rocke_value_t* opq = staged_opq_get(st, is_a, sh);
        rocke_value_t* cst = rocke_b_const_i32(b, idx * wt - sh);
        return rocke_b_add(b, opq, cst);
    }
}

/* _rsh(nm, j): the row shift of an interleaved operand's stage j */
static int staged_rsh(const staged_state_t* st, bool is_a, int j)
{
    int off = is_a ? st->roffs_a[j] : st->roffs_b[j];
    return ((off / 65536) * 65536) / st->rb;
}

static rocke_value_t* staged_rbase_get(staged_state_t* st, bool is_a, int sh)
{
    int o = is_a ? 0 : 1;
    for(int i = 0; i < st->n_rbase[o]; ++i)
        if(st->rbase_shift[o][i] == sh)
            return st->rbase[o][i];
    return NULL;
}

/* _mn_frag(nm, stage, idx, kk): an MN-contiguous operand's fragment (two
 * ds_read_b64_tr_b16 at the stage's lane base plus an immediate) */
static rocke_value_t* staged_mn_frag(staged_state_t* st, bool is_a, int stage, int idx, int kk)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    int o = is_a ? 0 : 1;
    return rocke_gemm_mn_emit_tr_fragment(st->b,
                                          is_a ? ctx->A_stg[stage] : ctx->B_stg[stage],
                                          is_a ? &ctx->mn_lay_a : &ctx->mn_lay_b,
                                          st->mn_fbase[o][stage],
                                          idx,
                                          kk,
                                          ctx->storage_dtype,
                                          st->mn_fsh[o][stage]);
}

/* _rilv_ld(nm, stage, idx, kk): one fragment of the row-interleaved LDS layout */
static rocke_value_t* staged_rilv_ld(staged_state_t* st, bool is_a, int stage, int idx, int kk)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &ctx->spec->tile;
    if(is_a ? ctx->has_mn_a : ctx->has_mn_b)
        return staged_mn_frag(st, is_a, stage, idx, kk);
    int sh = staged_rsh(st, is_a, stage);
    rocke_value_t* row = staged_rbase_get(st, is_a, sh);
    if(sh || idx / 8)
    {
        rocke_value_t* c = rocke_b_const_i32(b, idx / 8 - sh);
        row = rocke_b_add(b, row, c);
    }
    rocke_value_t* cc
        = rocke_b_const_i32(b, (idx % 8) * ctx->block_k + kk * t->warp_tile_k * ctx->kmul);
    rocke_value_t* col = rocke_b_add(b, st->k_blk_kbase, cc);
    if(is_a)
        return rocke_gemm_frag_ld(
            ctx, ctx->A_stg[stage], row, col, NULL, ctx->a_per_lane, 'A', false);
    return rocke_gemm_frag_ld(ctx, ctx->B_stg[stage], row, col, NULL, ctx->b_per_lane, 'B', false);
}

/* _frags(stage, kk) -> fa (mfmas_m) + fb (mfmas_n) */
static int staged_frags(staged_state_t* st, int stage, int kk, rocke_value_t** out)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &ctx->spec->tile;
    int mi, ni, n = 0;
    if(ctx->gett_own_lds)
    {
        for(mi = 0; mi < ctx->mfmas_m; ++mi)
            out[n++] = ctx->gett->frag(b, ctx->A_stg[stage], 'A', stage, mi, kk);
        for(ni = 0; ni < ctx->mfmas_n; ++ni)
            out[n++] = ctx->gett->frag(b, ctx->B_stg[stage], 'B', stage, ni, kk);
        return n;
    }
    if(ctx->rilv)
    {
        for(mi = 0; mi < ctx->mfmas_m; ++mi)
            out[n++] = staged_rilv_ld(st, true, stage, mi, kk);
        for(ni = 0; ni < ctx->mfmas_n; ++ni)
            out[n++] = staged_rilv_ld(st, false, stage, ni, kk);
        return n;
    }
    if(ctx->has_mn_a || ctx->has_mn_b)
    {
        /* MN-contiguous operands: transpose fragments; a K-contiguous operand
         * of the same body: _emit_smem_load at its swizzled column */
        for(mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            if(ctx->has_mn_a)
            {
                out[n++] = staged_mn_frag(st, true, stage, mi, kk);
                continue;
            }
            rocke_value_t* row = staged_row_for(st, true, stage, mi);
            rocke_value_t* ck = rocke_b_const_i32(b, kk * t->warp_tile_k);
            rocke_value_t* col = rocke_b_add(b, st->k_blk_kbase, ck);
            rocke_value_t* key = st->lane_key ? st->m_in_atom : st->a_row[mi];
            rocke_value_t* sc = rocke_gemm_swz_col(ctx, col, key);
            out[n++] = rocke_gemm_emit_smem_load(
                b, ctx->A_stg[stage], row, sc, ctx->a_per_lane, ctx->storage_dtype);
        }
        for(ni = 0; ni < ctx->mfmas_n; ++ni)
        {
            if(ctx->has_mn_b)
            {
                out[n++] = staged_mn_frag(st, false, stage, ni, kk);
                continue;
            }
            rocke_value_t* row = staged_row_for(st, false, stage, ni);
            rocke_value_t* ck = rocke_b_const_i32(b, kk * t->warp_tile_k);
            rocke_value_t* col = rocke_b_add(b, st->k_blk_kbase, ck);
            rocke_value_t* key = st->lane_key ? st->n_in_atom : st->b_row[ni];
            rocke_value_t* sc = rocke_gemm_swz_col(ctx, col, key);
            out[n++] = rocke_gemm_emit_smem_load(
                b, ctx->B_stg[stage], row, sc, ctx->b_per_lane, ctx->storage_dtype);
        }
        return n;
    }
    rocke_value_t* col_base
        = rocke_b_add(b, st->k_blk_kbase, rocke_b_const_i32(b, kk * t->warp_tile_k * ctx->kmul));
    for(mi = 0; mi < ctx->mfmas_m; ++mi)
    {
        rocke_value_t* row = staged_row_for(st, true, stage, mi);
        rocke_value_t* key = st->lane_key ? st->m_in_atom : st->a_row[mi];
        out[n++] = rocke_gemm_frag_ld(
            ctx, ctx->A_stg[stage], row, col_base, key, ctx->a_per_lane, 'A', true);
    }
    for(ni = 0; ni < ctx->mfmas_n; ++ni)
    {
        rocke_value_t* row = staged_row_for(st, false, stage, ni);
        rocke_value_t* key = st->lane_key ? st->n_in_atom : st->b_row[ni];
        out[n++] = rocke_gemm_frag_ld(
            ctx, ctx->B_stg[stage], row, col_base, key, ctx->b_per_lane, 'B', true);
    }
    return n;
}

static rocke_value_t* staged_mma_ab(
    staged_state_t* st, rocke_value_t* a_frag, rocke_value_t* b_frag, rocke_value_t* acc, int ni)
{
    return rocke_gemm_mma_ab(st->ctx, a_frag, b_frag, acc, ni);
}

/* _cluster(acc, fr, kk, pos) */
static void staged_cluster(staged_state_t* st,
                           rocke_value_t** acc,
                           rocke_value_t* const* fr,
                           int kk,
                           const staged_pos_t* pos,
                           const staged_issue_set_t* iss)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int mfmas_m = ctx->mfmas_m, mfmas_n = ctx->mfmas_n;
    rocke_value_t* const* fa = fr;
    rocke_value_t* const* fb = fr + mfmas_m;
    int mi, ni;
    if(ctx->interwave)
    {
        rocke_b_sched_barrier(b, 0);
        rocke_b_s_setprio(b, 1);
    }
    for(mi = 0; mi < mfmas_m; ++mi)
    {
        if(ctx->swz && ctx->sched_hints && !ctx->interwave)
            rocke_b_s_setprio(b, 1);
        for(ni = 0; ni < mfmas_n; ++ni)
        {
            int flat = mi * mfmas_n + ni;
            int idx = kk * mfmas_m * mfmas_n + flat;
            if(pos != NULL && pos->on)
            {
                int rel = idx - pos->first;
                if(rel >= 0 && rel < pos->span)
                {
                    int q;
                    for(q = 0; q < pos->n; ++q)
                        if(pos->rel[q] == rel)
                            staged_issue_one(st, iss, q);
                }
            }
            acc[flat] = staged_mma_ab(st, fa[mi], fb[ni], acc[flat], ni);
        }
        if(ctx->swz && ctx->sched_hints && !ctx->interwave)
        {
            rocke_b_s_setprio(b, 0);
            rocke_b_sched_barrier(b, 0);
        }
    }
    if(ctx->interwave)
    {
        rocke_b_s_setprio(b, 0);
        rocke_b_sched_barrier(b, 0);
    }
}

/* _frag_loaders(stage, kk): the fragments of _frags(stage, kk) as one deferred
 * load each, in MFMA use order (fa0, fb0..fb[n-1], fa1..); each fills its slot
 * of `out` (fa then fb). col_base is emitted lazily by the first load, after
 * that load's row (Python evaluates _row_for before _col_base()). */
typedef struct staged_frag_loader
{
    int stage;
    int kk;
    rocke_value_t* col_base;
    rocke_value_t** out;
} staged_frag_loader_t;

/* order index q -> (is_a, i): q 0 = fa0, 1..n = fb, then fa1.. */
static void staged_frag_order(const rocke_gemm_build_ctx_t* ctx, int q, bool* is_a, int* i)
{
    if(q == 0)
    {
        *is_a = true;
        *i = 0;
    }
    else if(q <= ctx->mfmas_n)
    {
        *is_a = false;
        *i = q - 1;
    }
    else
    {
        *is_a = true;
        *i = q - ctx->mfmas_n;
    }
}

static void staged_frag_one(staged_state_t* st, staged_frag_loader_t* fl, int q)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &ctx->spec->tile;
    bool is_a;
    int i;
    rocke_value_t* row;
    rocke_value_t* key;
    rocke_value_t* col;
    staged_frag_order(ctx, q, &is_a, &i);
    if(ctx->gett_own_lds)
    {
        fl->out[is_a ? i : ctx->mfmas_m + i]
            = ctx->gett->frag(b,
                              is_a ? ctx->A_stg[fl->stage] : ctx->B_stg[fl->stage],
                              is_a ? 'A' : 'B',
                              fl->stage,
                              i,
                              fl->kk);
        return;
    }
    if(is_a ? ctx->has_mn_a : ctx->has_mn_b)
    {
        fl->out[is_a ? i : ctx->mfmas_m + i] = staged_mn_frag(st, is_a, fl->stage, i, fl->kk);
        return;
    }
    if(ctx->rilv)
    {
        fl->out[is_a ? i : ctx->mfmas_m + i] = staged_rilv_ld(st, is_a, fl->stage, i, fl->kk);
        return;
    }
    row = staged_row_for(st, is_a, fl->stage, i);
    if(fl->col_base == NULL)
        fl->col_base = rocke_b_add(
            b, st->k_blk_kbase, rocke_b_const_i32(b, fl->kk * t->warp_tile_k * ctx->kmul));
    (void)col;
    if(is_a)
    {
        key = st->lane_key ? st->m_in_atom : st->a_row[i];
        fl->out[i] = rocke_gemm_frag_ld(
            ctx, ctx->A_stg[fl->stage], row, fl->col_base, key, ctx->a_per_lane, 'A', true);
    }
    else
    {
        key = st->lane_key ? st->n_in_atom : st->b_row[i];
        fl->out[ctx->mfmas_m + i] = rocke_gemm_frag_ld(
            ctx, ctx->B_stg[fl->stage], row, fl->col_base, key, ctx->b_per_lane, 'B', true);
    }
}

/* ilv_barrier_after: what _at_barrier() emits once MFMA `pre` is reached. */
typedef struct staged_ilv_barrier
{
    int pre; /* 0: no in-cluster barrier                         */
    int s;
    int vm_wait;
    bool with_load;
    rocke_value_t* k_i;
    rocke_value_t* const* tile0s;
} staged_ilv_barrier_t;

/* _ilv_slots + _ilv_cluster(acc, fr, loads, issues, pre, at_barrier): every MFMA
 * followed by its share of the loads, then of the issues (each spread evenly over
 * MFMAs [lo, n): slot lo + (j * (n - lo)) // count, or lo + min(n - lo - 1,
 * j * every) for the issues with ilv_dtl_every), and a sched_barrier(0). With
 * bar->pre > 0 the wait + barrier + DTL issue set + next-stage loaders are
 * emitted right before MFMA `pre` and lo = pre. */
static void staged_ilv_cluster(staged_state_t* st,
                               rocke_value_t** acc,
                               rocke_value_t* const* fr,
                               staged_frag_loader_t* fl,
                               staged_issue_set_t* iss,
                               int n_issues,
                               const staged_ilv_barrier_t* bar)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int mfmas_m = ctx->mfmas_m, mfmas_n = ctx->mfmas_n;
    int n = mfmas_m * mfmas_n;
    int n_loads = mfmas_m + mfmas_n;
    int every = ctx->spec->trait.ilv_dtl_every;
    int lo = 0;
    bool deferred = bar != NULL && bar->pre > 0;
    rocke_value_t* const* fa = fr;
    rocke_value_t* const* fb = fr + mfmas_m;
    int mi, ni, j;
    if(deferred)
    {
        n_loads = 0; /* nothing is placed before the barrier */
        n_issues = 0;
    }
    if(ctx->interwave)
    {
        rocke_b_sched_barrier(b, 0);
        rocke_b_s_setprio(b, 1);
    }
    /* MFMA slot `pos` issues accumulator mo_perm[0][pos] (Python _mo_ilv) */
    for(int pos = 0; pos < n; ++pos)
    {
        {
            int flat = ctx->mo_perm[0][pos];
            mi = flat / mfmas_n;
            ni = flat % mfmas_n;
            if(deferred && pos == bar->pre)
            {
                rocke_b_s_waitcnt(b, bar->vm_wait, 0, -1);
                rocke_b_s_barrier_bare(b);
                if(bar->with_load)
                {
                    rocke_value_t* cst = rocke_b_const_i32(b, st->S * ctx->block_k);
                    rocke_value_t* kld = rocke_b_add(b, bar->k_i, cst);
                    *iss = staged_dtl_issues(st, bar->s, kld, bar->tile0s, NULL);
                    n_issues = iss->count;
                }
                fl->stage = (bar->s + 1) % st->S;
                fl->kk = 0;
                n_loads = mfmas_m + mfmas_n;
                lo = bar->pre;
            }
            acc[flat] = staged_mma_ab(st, fa[mi], fb[ni], acc[flat], ni);
            if(ctx->spec->trait.ilv_read_span > 0 || ctx->spec->trait.ilv_dtl_span > 0)
            {
                /* Python _ilv_slots, ilv_read_span / ilv_dtl_span: the reads over
                 * the first rp % of [lo, n), the DTL issues over the first ip % */
                int rp = ctx->spec->trait.ilv_read_span > 0 ? ctx->spec->trait.ilv_read_span : 100;
                int ip = ctx->spec->trait.ilv_dtl_span > 0 ? ctx->spec->trait.ilv_dtl_span : 100;
                int sp_l = ((n - lo) * rp) / 100;
                int sp_i = ((n - lo) * ip) / 100;
                if(sp_l < 1)
                    sp_l = 1;
                if(sp_i < 1)
                    sp_i = 1;
                for(j = 0; j < n_loads; ++j)
                    if(lo + (j * sp_l) / n_loads == pos)
                        staged_frag_one(st, fl, j);
                for(j = 0; j < n_issues; ++j)
                    if(lo + (j * sp_i) / n_issues == pos)
                        staged_issue_one(st, iss, j);
                rocke_b_sched_barrier(b, 0);
                continue;
            }
            if(ctx->spec->trait.ilv_merge)
            {
                /* one schedule (Python _ilv_slots, ilv_merge): rank by
                 * ((2j+1) * other_count, kind, j), spread the ranks over [lo, n) */
                int ev_n = n_loads + n_issues;
                int r = 0;
                int jl = 0, jd = 0;
                int wl = n_issues > 0 ? n_issues : 1;
                int wd = n_loads > 0 ? n_loads : 1;
                while(jl < n_loads || jd < n_issues)
                {
                    bool take_load;
                    if(jl >= n_loads)
                        take_load = false;
                    else if(jd >= n_issues)
                        take_load = true;
                    else
                        take_load = (2 * jl + 1) * wl <= (2 * jd + 1) * wd;
                    if(lo + (r * (n - lo)) / ev_n == pos)
                    {
                        if(take_load)
                            staged_frag_one(st, fl, jl);
                        else
                            staged_issue_one(st, iss, jd);
                    }
                    if(take_load)
                        ++jl;
                    else
                        ++jd;
                    ++r;
                }
                rocke_b_sched_barrier(b, 0);
                continue;
            }
            for(j = 0; j < n_loads; ++j)
                if(lo + (j * (n - lo)) / n_loads == pos)
                    staged_frag_one(st, fl, j);
            for(j = 0; j < n_issues; ++j)
            {
                int span = n - lo;
                int at = every > 0 ? lo + (j * every < span - 1 ? j * every : span - 1)
                                   : lo + (j * span) / n_issues;
                if(at == pos)
                    staged_issue_one(st, iss, j);
            }
            rocke_b_sched_barrier(b, 0);
        }
    }
    if(ctx->interwave)
    {
        rocke_b_s_setprio(b, 0);
        rocke_b_sched_barrier(b, 0);
    }
}

/* ilv_early_release (early-release interleave): Python _ilv_cluster_ev. Each
 * event runs in front of MFMA `pos`, then its items (one kind per event) are
 * spread over [pos, next event's pos) as Python _ilv_slots does for one list. */
enum
{
    STG_EV_LOADS = 0, /* fragment loads of `fl` (no ops at the event)        */
    STG_EV_RELEASE = 1, /* lgkmcnt(0) + barrier, DTL set of tile i+S into s  */
    STG_EV_ACQUIRE = 2, /* vmcnt(vm) + barrier, fl -> stage (s+1) % S, kk 0   */
    STG_EV_CARRY = 3 /* the DTL issues [n1, count) of the released set        */
};

typedef struct staged_ev
{
    int pos;
    int kind;
} staged_ev_t;

typedef struct staged_ev_ctx
{
    int s;
    int vm;
    bool with_load;
    rocke_value_t* k_i;
    rocke_value_t* const* tile0s;
    int split_rel; /* mode 3: n1 from (n_at - rel, aq); 0: all issues */
    int split_aq;
    staged_issue_set_t* iss; /* the released set (kept for the carry) */
    int* n1; /* issues placed in the release atom                     */
} staged_ev_ctx_t;

static int
    staged_ev_slot(const rocke_gemm_build_ctx_t* ctx, bool is_issue, int lo, int hi, int j, int c)
{
    int span = hi - lo;
    int rp = ctx->spec->trait.ilv_read_span;
    int ip = ctx->spec->trait.ilv_dtl_span;
    if(rp > 0 || ip > 0)
    {
        int pct = is_issue ? (ip > 0 ? ip : 100) : (rp > 0 ? rp : 100);
        int sp = (span * pct) / 100;
        if(sp < 1)
            sp = 1;
        return lo + (j * sp) / c;
    }
    if(!ctx->spec->trait.ilv_merge && is_issue && ctx->spec->trait.ilv_dtl_every > 0)
    {
        int at = j * ctx->spec->trait.ilv_dtl_every;
        return lo + (at < span - 1 ? at : span - 1);
    }
    return lo + (j * span) / c;
}

static void staged_ilv_cluster_ev(staged_state_t* st,
                                  rocke_value_t** acc,
                                  rocke_value_t* const* fr,
                                  staged_frag_loader_t* fl,
                                  const staged_ev_t* evs,
                                  int n_ev,
                                  staged_ev_ctx_t* ec)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int mfmas_m = ctx->mfmas_m, mfmas_n = ctx->mfmas_n;
    int n = mfmas_m * mfmas_n;
    rocke_value_t* const* fa = fr;
    rocke_value_t* const* fb = fr + mfmas_m;
    int cur = -1; /* active event */
    int lo = 0, hi = 0, cnt = 0, off = 0;
    bool is_issue = false;
    int mi, ni, j, e;
    if(ctx->interwave)
    {
        rocke_b_sched_barrier(b, 0);
        rocke_b_s_setprio(b, 1);
    }
    /* MFMA slot `pos` issues accumulator mo_perm[0][pos] (Python _mo_ilv) */
    for(int pos = 0; pos < n; ++pos)
    {
        {
            int flat = ctx->mo_perm[0][pos];
            mi = flat / mfmas_n;
            ni = flat % mfmas_n;
            for(e = 0; e < n_ev; ++e)
            {
                if(evs[e].pos != pos)
                    continue;
                cur = e;
                lo = pos;
                hi = e + 1 < n_ev ? evs[e + 1].pos : n;
                off = 0;
                switch(evs[e].kind)
                {
                case STG_EV_LOADS:
                    cnt = mfmas_m + mfmas_n;
                    is_issue = false;
                    break;
                case STG_EV_RELEASE:
                    rocke_b_s_waitcnt(b, -1, 0, -1);
                    rocke_b_s_barrier_bare(b);
                    ec->iss->count = 0;
                    if(ec->with_load)
                    {
                        rocke_value_t* cst = rocke_b_const_i32(b, st->S * ctx->block_k);
                        rocke_value_t* kld = rocke_b_add(b, ec->k_i, cst);
                        *ec->iss = staged_dtl_issues(st, ec->s, kld, ec->tile0s, NULL);
                    }
                    if(ec->split_rel > 0)
                    {
                        int a = n - ec->split_rel, w = a + ec->split_aq;
                        *ec->n1 = (ec->iss->count * a + w / 2) / w;
                    }
                    else
                        *ec->n1 = ec->iss->count;
                    cnt = *ec->n1;
                    is_issue = true;
                    break;
                case STG_EV_ACQUIRE:
                    rocke_b_s_waitcnt(b, ec->vm, -1, -1);
                    rocke_b_s_barrier_bare(b);
                    fl->stage = (ec->s + 1) % st->S;
                    fl->kk = 0;
                    cnt = mfmas_m + mfmas_n;
                    is_issue = false;
                    break;
                default: /* STG_EV_CARRY */
                    off = *ec->n1;
                    cnt = ec->iss->count - *ec->n1;
                    is_issue = true;
                    break;
                }
                rocke_b_sched_barrier(b, 0);
            }
            acc[flat] = staged_mma_ab(st, fa[mi], fb[ni], acc[flat], ni);
            if(cur >= 0)
                for(j = 0; j < cnt; ++j)
                    if(staged_ev_slot(ctx, is_issue, lo, hi, j, cnt) == pos)
                    {
                        if(is_issue)
                            staged_issue_one(st, ec->iss, off + j);
                        else
                            staged_frag_one(st, fl, j);
                    }
            rocke_b_sched_barrier(b, 0);
        }
    }
    if(ctx->interwave)
    {
        rocke_b_s_setprio(b, 0);
        rocke_b_sched_barrier(b, 0);
    }
}

/* ---- hb_sched: the K-tile slot schedule (Python _tile_hb) and the deferred
 * DTL address steps of dtl_addr_spread (Python _dtl_issues_deferred) ---- */

/* _dtl_issues_deferred(stage, k_i, tile0s, kup): the hold dict of the address
 * steps; NULL = not computed yet */
typedef struct staged_def
{
    int stage;
    rocke_value_t* k_i;
    rocke_value_t* t0[2]; /* the (A, B) tile origins */
    bool tile0s; /* a persistent tile's origins (Python tile0s is not None) */
    rocke_value_t* k;
    rocke_value_t* ok;
    rocke_value_t* nrec;
    rocke_value_t* ka;
    rocke_value_t* org[2];
    rocke_value_t* soff[2];
    rocke_value_t* rs[2];
} staged_def_t;

/* das_anchor: a side-effecting read of v keeps its SALU here */
static void staged_def_anc(staged_state_t* st, rocke_value_t* v)
{
    if(!st->ctx->spec->trait.das_anchor)
        return;
    rocke_inline_asm_opts_t o;
    memset(&o, 0, sizeof o);
    o.sideeffect = true;
    o.sideeffect_set = true;
    rocke_b_inline_asm(st->b, "", "s", &v, 1, NULL, 0, &o);
}

static void staged_def_s_k(staged_state_t* st, staged_def_t* d)
{
    rocke_ir_builder_t* b = st->b;
    /* pinned (side-effecting no-op asm) so the SALU stays in this slot instead
     * of sinking to its first use */
    rocke_value_t* cst = rocke_b_const_i32(b, st->S * st->ctx->block_k);
    rocke_value_t* add = rocke_b_add(b, d->k_i, cst);
    d->k = rocke_b_pin_sgpr(b, add);
    d->ok = rocke_b_cmp_lt(b, d->k, st->cur_kup != NULL ? st->cur_kup : st->k_up);
    /* (dtl_clamp_k is a Python-engine-only lever) */
    rocke_value_t* sel = rocke_b_select(b, d->ok, st->c_big, st->c_zero_rec);
    d->nrec = rocke_b_pin_sgpr(b, sel);
    staged_def_anc(st, d->nrec);
    /* the DMA's K: k_stagger / dtl_clamp_k / stagger_u / k_stagger_rc are
     * Python-engine-only levers, so it is the logical K */
    d->ka = d->k;
}

static bool staged_def_soff0(const staged_state_t* st)
{
    return st->ctx->spec->trait.dtl_soff0 || st->tight;
}

static void staged_def_s_org(staged_state_t* st, staged_def_t* d, int o)
{
    rocke_ir_builder_t* b = st->b;
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    if(d->k == NULL)
        staged_def_s_k(st, d);
    bool soff0 = staged_def_soff0(st);
    rocke_value_t* by;
    if(st->fold[o] != NULL && !d->tile0s && soff0)
    {
        /* _korg(nm, ka) */
        rocke_value_t* kor = d->ka;
        if(o == 0 ? ctx->has_mn_a : ctx->has_mn_b)
            kor = rocke_b_mul(b, d->ka, o == 0 ? ctx->M : ctx->N);
        by = rocke_b_mul(b, kor, st->c2s);
    }
    else
    {
        rocke_value_t* sum = staged_org(st, o == 0, d->t0[o], d->ka);
        by = rocke_b_mul(b, sum, st->c2s);
    }
    if(soff0)
    {
        d->org[o] = rocke_b_to_sgpr_u32(b, by);
        staged_def_anc(st, d->org[o]);
    }
    else
    {
        rocke_value_t* sel = rocke_b_select(b, d->ok, by, st->c_zero_rec);
        d->soff[o] = rocke_b_to_sgpr_u32(b, sel);
        staged_def_anc(st, d->soff[o]);
    }
}

static void staged_def_s_rsrc(staged_state_t* st, staged_def_t* d, int o)
{
    rocke_ir_builder_t* b = st->b;
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_value_t* ptr = o == 0 ? ctx->A : ctx->Bp;
    if(d->k == NULL)
        staged_def_s_k(st, d);
    if(staged_def_soff0(st))
    {
        if(d->org[o] == NULL)
            staged_def_s_org(st, d, o);
        /* _tight_ops: the operands with exact bounds (dtl_tight_ragged_only:
         * the operand whose row dimension is padded) */
        bool tg = st->tight
                  && (!ctx->spec->trait.dtl_tight_ragged_only
                      || (o == 0 ? ctx->spec->trait.pad_m : ctx->spec->trait.pad_n));
        rocke_value_t* nr;
        if(tg)
        {
            rocke_value_t* nb = o == 0 ? st->a_bytes : st->b_bytes;
            rocke_value_t* sub = rocke_b_sub(b, nb, d->org[o]);
            rocke_value_t* left = rocke_b_smax(b, sub, st->c_zero_rec);
            nr = rocke_b_select(b, d->ok, left, st->c_zero_rec);
        }
        else
            nr = d->nrec;
        rocke_value_t* bp = (st->fold[o] != NULL && !d->tile0s) ? st->fold[o] : ptr;
        rocke_value_t* gp = rocke_b_global_ptr_add(b, bp, d->org[o]);
        if(ctx->spec->trait.das_anchor)
            staged_def_anc(st, rocke_b_global_ptr_to_i64(b, gp));
        d->rs[o] = rocke_b_buffer_rsrc(b, gp, nr);
        d->soff[o] = st->c_zero_rec;
    }
    else
        d->rs[o] = rocke_b_buffer_rsrc(b, ptr, d->nrec);
}

/* prep step j: k, A origin, A resource, B origin, B resource */
static void staged_def_prep(staged_state_t* st, staged_def_t* d, int j)
{
    switch(j)
    {
    case 0:
        staged_def_s_k(st, d);
        break;
    case 1:
        staged_def_s_org(st, d, 0);
        break;
    case 2:
        staged_def_s_rsrc(st, d, 0);
        break;
    case 3:
        staged_def_s_org(st, d, 1);
        break;
    default:
        staged_def_s_rsrc(st, d, 1);
        break;
    }
}

/* issue idx: the A passes, then the B passes */
static void staged_def_issue(staged_state_t* st, staged_def_t* d, int idx)
{
    rocke_ir_builder_t* b = st->b;
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    int na = ctx->dtl_a_passes;
    int o = idx < na ? 0 : 1;
    int p = idx < na ? idx : idx - na;
    if(d->soff[o] == NULL)
        staged_def_s_org(st, d, o);
    if(d->rs[o] == NULL)
        staged_def_s_rsrc(st, d, o);
    rocke_value_t* lds = o == 0 ? st->a_wbase[d->stage] : st->b_wbase[d->stage];
    if(p)
    {
        rocke_value_t* cst = rocke_b_const_i32(b, p * st->op_pass_bytes[o]);
        rocke_value_t* z = rocke_b_zext(b, cst, rocke_i64());
        lds = rocke_b_smem_ptr_add(b, lds, z);
    }
    rocke_value_t* const* voffs = o == 0 ? st->a_voff : st->b_voff;
    int coh = o == 0 ? ctx->spec->trait.dtl_cache_a : ctx->spec->trait.dtl_cache_b;
    rocke_b_async_buffer_load_lds_addr(
        b, d->rs[o], lds, voffs[p], d->soff[o], ctx->dtl_dwords, coh);
}

/* one event pinned after an MFMA slot of _tile_hb */
enum
{
    HB_LOAD = 0, /* fragment load q of a loader set */
    HB_RELEASE = 1, /* lgkmcnt(0) + barrier: this tile's stage is fully read */
    HB_ACQUIRE = 2, /* vmcnt + barrier, then the next tile's first-atom reads */
    HB_ACQUIRE_B = 3, /* hb_acq_b_slot: the B operand's own acquire */
    HB_ISSUE = 4, /* DTL issue j */
    HB_PREP = 5 /* dtl_addr_spread address step j */
};

typedef struct hb_ev
{
    int kind;
    int idx;
    staged_frag_loader_t* fl;
} hb_ev_t;

/* _tile_hb(s, k_i, acc, fr, vm_wait, with_load, tile0s): one K tile as a single
 * MFMA stream with every ds_read, DTL issue, wait and barrier pinned after an
 * MFMA slot (TraitSpec.hb_sched). acc and fr (the next tile's first-atom
 * fragments) are updated in place. */
static void staged_tile_hb(staged_state_t* st,
                           int s,
                           rocke_value_t* k_i,
                           rocke_value_t** acc,
                           rocke_value_t** fr,
                           int vm_wait,
                           bool with_load,
                           rocke_value_t* const* tile0s)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_trait_spec_t* tr = &ctx->spec->trait;
    int S = st->S;
    int mfmas_m = ctx->mfmas_m, mfmas_n = ctx->mfmas_n;
    int n = mfmas_m * mfmas_n;
    int nf = mfmas_m + mfmas_n;
    int k_atoms = ctx->k_atoms;
    int ntot = k_atoms * n;
    int shift = st->hb_shift;
    std::map<int, std::vector<hb_ev_t>> ops, pre;
    /* frs[kk]: the fragments of K atom kk (frs[0] = fr, the others filled by
     * the loader sets read during the tile) */
    std::vector<std::vector<rocke_value_t*>> frs(k_atoms, std::vector<rocke_value_t*>(nf, nullptr));
    for(int i = 0; i < nf; ++i)
        frs[0][i] = fr[i];
    std::vector<staged_frag_loader_t> fls(k_atoms + 1);
    int e_rd = tr->hb_read_every > 1 ? tr->hb_read_every : 1;
    bool split = tr->hb_split_rel;
    int last_rd = -1, last_a = -1, last_b = -1;
    for(int kk = 0; kk + 1 < k_atoms; ++kk)
    {
        staged_frag_loader_t* fl = &fls[kk + 1];
        fl->stage = s;
        fl->kk = kk + 1;
        fl->col_base = NULL;
        fl->out = frs[kk + 1].data();
        /* the loader order (fa0, fb0 .. fb[n-1], fa1 ..); hb_split_rel: every A
         * fragment first, then every B */
        std::vector<int> order;
        order.push_back(0);
        if(split)
        {
            for(int q = 1 + mfmas_n; q < nf; ++q)
                order.push_back(q);
            for(int q = 1; q < 1 + mfmas_n; ++q)
                order.push_back(q);
        }
        else
            for(int q = 1; q < nf; ++q)
                order.push_back(q);
        for(size_t j = 0; j < order.size(); ++j)
        {
            int x = (int)j * e_rd + shift;
            int at = kk * n + (n - 1 < x ? n - 1 : x);
            ops[at].push_back(hb_ev_t{HB_LOAD, order[j], fl});
            last_rd = last_rd > at ? last_rd : at;
            if((int)j < mfmas_m)
                last_a = last_a > at ? last_a : at;
            else
                last_b = last_b > at ? last_b : at;
        }
    }
    int rel = st->hb_rel, acq = st->hb_acq, rel_b = 0;
    if(split)
    {
        int gap = tr->hb_rel_gap > 1 ? tr->hb_rel_gap : 1;
        rel = ntot - 1 < last_a + gap ? ntot - 1 : last_a + gap;
        rel_b = ntot - 1 < last_b + gap ? ntot - 1 : last_b + gap;
    }
    if(!split && rel <= last_rd)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "hb_sched: release slot %d must follow the last fragment read (MFMA %d)",
                        rel,
                        last_rd);
        return;
    }
    /* the DTL issues of tile k_i + S * block_k into stage s */
    bool deferred = with_load && tr->dtl_addr_spread;
    staged_def_t def;
    memset(&def, 0, sizeof def);
    staged_issue_set_t iss;
    memset(&iss, 0, sizeof iss);
    int n_issues = 0;
    if(deferred)
    {
        def.stage = s;
        def.k_i = k_i;
        def.t0[0] = tile0s != NULL ? tile0s[0] : st->a_tile0;
        def.t0[1] = tile0s != NULL ? tile0s[1] : st->b_tile0;
        def.tile0s = tile0s != NULL;
        n_issues = ctx->dtl_a_passes + ctx->dtl_b_passes;
    }
    else if(with_load)
    {
        rocke_value_t* cst = rocke_b_const_i32(b, S * ctx->block_k);
        rocke_value_t* kld = rocke_b_add(b, k_i, cst);
        iss = staged_dtl_issues(st, s, kld, tile0s, NULL);
        n_issues = iss.count;
    }
    /* DTL issue slots: from the release on, evenly or every hb_dtl_every */
    int every = tr->hb_dtl_every;
    int dly = tr->hb_dtl_delay;
    int span = ntot - rel - dly;
    std::vector<int> iss_at;
    if(split && n_issues)
    {
        int ev = every ? every : 3;
        int na = ctx->dtl_a_passes;
        for(int j = 0; j < n_issues; ++j)
        {
            if(j < na)
            {
                int v = rel + j * ev;
                iss_at.push_back(ntot - 1 < v ? ntot - 1 : v);
            }
            else
            {
                int stt = rel_b;
                if(na)
                {
                    int w = iss_at[na - 1] + ev;
                    stt = rel_b > w ? rel_b : w;
                }
                int v = stt + (j - na) * ev;
                iss_at.push_back(ntot - 1 < v ? ntot - 1 : v);
            }
        }
    }
    for(int j = 0; j < (split ? 0 : n_issues); ++j)
    {
        if(every)
        {
            int v = j * every;
            iss_at.push_back(rel + dly + (span - 1 < v ? span - 1 : v));
        }
        else
            iss_at.push_back(rel + dly + (j * span) / (n_issues > 1 ? n_issues : 1));
    }
    if(shift)
    {
        int dsh = tr->hb_skew_dtl ? tr->hb_skew_dtl : shift;
        for(auto& a : iss_at)
            a = ntot - 1 < a + dsh ? ntot - 1 : a + dsh;
    }
    int n_before_acq = 0;
    for(int a : iss_at)
        n_before_acq += a < acq;
    int acq_b = tr->hb_acq_b_slot;
    /* per slot, in order: release, acquire, DTL issues, then reads */
    if(n_issues)
    {
        pre[rel].push_back(hb_ev_t{HB_RELEASE, 0, NULL});
        if(split && rel_b != rel)
            pre[rel_b].push_back(hb_ev_t{HB_RELEASE, 0, NULL});
    }
    pre[acq].push_back(hb_ev_t{HB_ACQUIRE, 0, NULL});
    for(size_t j = 0; j < iss_at.size(); ++j)
        pre[iss_at[j]].push_back(hb_ev_t{HB_ISSUE, (int)j, NULL});
    if(deferred)
    {
        /* dtl_addr_spread: one address step per free MFMA slot (no fragment
         * read, wait or DTL there) before the first DTL issue */
        int first_iss = ntot;
        for(int a : iss_at)
            first_iss = a < first_iss ? a : first_iss;
        auto free_in = [&](int lo, int hi) {
            std::vector<int> f, g;
            for(int x = lo; x < hi; ++x)
                if(ops.find(x) == ops.end() && pre.find(x) == pre.end())
                    f.push_back(x);
            /* every other free slot first */
            for(size_t i = 0; i < f.size(); i += 2)
                g.push_back(f[i]);
            for(size_t i = 1; i < f.size(); i += 2)
                g.push_back(f[i]);
            return g;
        };
        std::vector<int> fre = free_in(1 + shift, first_iss);
        if(tr->das_late)
        {
            /* das_late: k + A steps after the last read, B steps between A's
             * first DTL and the acquire */
            int na_ = ctx->dtl_a_passes;
            std::vector<int> fa_ = free_in(last_rd + 1, first_iss);
            int fb_end = (int)iss_at.size() > na_ ? iss_at[na_] : ntot;
            std::vector<int> fb_ = free_in(first_iss + 1, fb_end < acq ? fb_end : acq);
            if(fa_.size() >= 3 && fb_.size() >= 2)
            {
                std::vector<int> x(fa_.begin(), fa_.begin() + 3), y(fb_.begin(), fb_.begin() + 2);
                std::sort(x.begin(), x.end());
                std::sort(y.begin(), y.end());
                fre = x;
                fre.insert(fre.end(), y.begin(), y.end());
            }
        }
        for(int j = 0; j < 5; ++j)
            if(j < (int)fre.size())
                pre[fre[j]].push_back(hb_ev_t{HB_PREP, j, NULL});
    }
    /* the next tile's first-atom fragments (read after the acquire) */
    std::vector<rocke_value_t*> nxt(nf, nullptr);
    staged_frag_loader_t* fl_nxt = &fls[0];
    fl_nxt->stage = (s + 1) % S;
    fl_nxt->kk = 0;
    fl_nxt->col_base = NULL;
    fl_nxt->out = nxt.data();
    int n_before_b = 0;
    auto run = [&](const hb_ev_t& e) {
        switch(e.kind)
        {
        case HB_LOAD:
            staged_frag_one(st, e.fl, e.idx);
            break;
        case HB_RELEASE:
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_s_barrier_bare(b);
            break;
        case HB_ACQUIRE:
            if(acq_b < 0)
            {
                rocke_b_s_waitcnt(b, vm_wait + n_before_acq, 0, -1);
                rocke_b_s_barrier_bare(b);
                for(int j = 0; j < nf; ++j)
                {
                    int x = acq + 1 + j * e_rd + shift;
                    ops[ntot - 1 < x ? ntot - 1 : x].push_back(hb_ev_t{HB_LOAD, j, fl_nxt});
                }
                break;
            }
            /* split: A now (the previous tile's B loads may stay in flight) */
            rocke_b_s_waitcnt(b, vm_wait + ctx->dtl_b_passes + n_before_acq, 0, -1);
            rocke_b_s_barrier_bare(b);
            {
                /* ld_a = [ld[0]] + ld[1 + mfmas_n:] */
                std::vector<int> ld_a;
                ld_a.push_back(0);
                for(int q = 1 + mfmas_n; q < nf; ++q)
                    ld_a.push_back(q);
                for(size_t j = 0; j < ld_a.size(); ++j)
                {
                    int x = acq + 1 + (int)j * e_rd;
                    ops[ntot - 1 < x ? ntot - 1 : x].push_back(hb_ev_t{HB_LOAD, ld_a[j], fl_nxt});
                }
                for(int a : iss_at)
                    n_before_b += a < acq_b;
                auto& pb = pre[acq_b];
                pb.insert(pb.begin(), hb_ev_t{HB_ACQUIRE_B, 0, NULL});
            }
            break;
        case HB_ACQUIRE_B:
            rocke_b_s_waitcnt(b, vm_wait + n_before_b, -1, -1);
            rocke_b_s_barrier_bare(b);
            for(int j = 0; j < mfmas_n; ++j)
            {
                int x = acq_b + 1 + j * e_rd;
                ops[ntot - 1 < x ? ntot - 1 : x].push_back(hb_ev_t{HB_LOAD, 1 + j, fl_nxt});
            }
            break;
        case HB_ISSUE:
            if(deferred)
                staged_def_issue(st, &def, e.idx);
            else
                staged_issue_one(st, &iss, e.idx);
            break;
        default:
            staged_def_prep(st, &def, e.idx);
            break;
        }
    };
    if(ctx->interwave)
    {
        rocke_b_sched_barrier(b, 0);
        rocke_b_s_setprio(b, 1);
    }
    for(int kk = 0; kk < k_atoms; ++kk)
    {
        rocke_value_t* const* fa = frs[kk].data();
        rocke_value_t* const* fb = frs[kk].data() + mfmas_m;
        /* MFMA issue order: slot x = kk * n + pos runs accumulator flat */
        for(int pos = 0; pos < n; ++pos)
        {
            int flat = ctx->mo_perm[kk % 2][pos];
            int mi = flat / mfmas_n, ni = flat % mfmas_n;
            int x = kk * n + pos;
            acc[flat] = staged_mma_ab(st, fa[mi], fb[ni], acc[flat], ni);
            auto pit = pre.find(x);
            if(pit != pre.end())
                for(size_t i = 0; i < pit->second.size(); ++i)
                {
                    hb_ev_t e = pre[x][i];
                    run(e);
                }
            auto oit = ops.find(x);
            if(oit != ops.end())
                for(size_t i = 0; i < ops[x].size(); ++i)
                {
                    hb_ev_t e = ops[x][i];
                    run(e);
                }
            rocke_b_sched_barrier(b, 0);
            if(!rocke_ir_builder_ok(b))
                return;
        }
    }
    if(ctx->interwave)
    {
        rocke_b_s_setprio(b, 0);
        rocke_b_sched_barrier(b, 0);
    }
    if(tr->hb_tile_lgkm0)
    {
        /* hb_tile_lgkm0: the next tile's first-atom fragments (read after the
         * acquire) have landed; LLVM then needs no per-MFMA lgkmcnt(N) at the
         * next tile's start */
        rocke_b_s_waitcnt(b, -1, 0, -1);
        rocke_b_sched_barrier(b, 0);
    }
    for(int i = 0; i < nf; ++i)
        fr[i] = nxt[i];
}

/* _tile(s, k_i, acc, fr, vm_wait, with_load, tile0s): acc / fr updated in place
 * (fr only with frag prefetch). */
static void staged_tile(staged_state_t* st,
                        int s,
                        rocke_value_t* k_i,
                        rocke_value_t** acc,
                        rocke_value_t** fr,
                        int vm_wait,
                        bool with_load,
                        rocke_value_t* const* tile0s)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &ctx->spec->tile;
    int S = st->S;
    int k_atoms = ctx->k_atoms;
    int per = ctx->mfmas_m * ctx->mfmas_n;
    int kk;
    staged_pos_t pos;
    staged_issue_set_t iss;
    staged_issue_set_t er_iss; /* ilv_early_release: the released DTL set */
    int er_n1 = 0;
    memset(&iss, 0, sizeof(iss));
    memset(&er_iss, 0, sizeof(er_iss));

    if(ctx->spec->trait.hb_sched)
    {
        staged_tile_hb(st, s, k_i, acc, fr, vm_wait, with_load, tile0s);
        return;
    }
    if(st->iglp_set)
        rocke_b_iglp_opt(b, st->iglp);
    if(st->instream && !st->fprf)
    {
        for(kk = 0; kk < k_atoms; ++kk)
        {
            rocke_value_t* fr_k[STG_MAX_FRAGS];
            staged_frags(st, s, kk, fr_k);
            pos.on = false;
            if(kk + 1 == k_atoms)
            {
                rocke_b_s_waitcnt(b, vm_wait, 0, -1);
                rocke_b_s_barrier_bare(b);
                if(with_load)
                {
                    rocke_value_t* cst = rocke_b_const_i32(b, S * ctx->block_k);
                    rocke_value_t* kld = rocke_b_add(b, k_i, cst);
                    iss = staged_dtl_issues(st, s, kld, tile0s, NULL);
                    if(st->spread)
                        staged_spread_pos(st, &pos, iss.count, kk * per, per);
                    else
                        staged_issue_all(st, &iss);
                }
            }
            staged_cluster(st, acc, fr_k, kk, &pos, &iss);
        }
        return;
    }
    if(!st->fprf)
    {
        rocke_b_s_waitcnt(b, vm_wait, 0, -1);
        rocke_b_s_barrier_bare(b);
        pos.on = false;
        if(with_load)
        {
            rocke_value_t* cst = rocke_b_const_i32(b, (S - 1) * ctx->block_k);
            rocke_value_t* kld = rocke_b_add(b, k_i, cst);
            iss = staged_dtl_issues(st, (s + S - 1) % S, kld, tile0s, NULL);
            if(st->spread)
                staged_spread_pos(st, &pos, iss.count, 0, st->n_mfma_tile);
            else
                staged_issue_all(st, &iss);
        }
        for(kk = 0; kk < k_atoms; ++kk)
        {
            rocke_value_t* fr_k[STG_MAX_FRAGS];
            staged_frags(st, s, kk, fr_k);
            staged_cluster(st, acc, fr_k, kk, &pos, &iss);
        }
        return;
    }
    if(st->ilv)
    {
        /* frag-prefetch order with every ds_read / DTL issue pinned between two
         * MFMAs (Tensile-style interleave) */
        for(kk = 0; kk < k_atoms; ++kk)
        {
            rocke_value_t* nxt[STG_MAX_FRAGS];
            int n_fr = ctx->mfmas_m + ctx->mfmas_n;
            int n_issues = 0;
            int q;
            staged_frag_loader_t fl;
            fl.col_base = NULL;
            fl.out = nxt;
            staged_ilv_barrier_t bar;
            int er = ctx->spec->trait.ilv_early_release;
            int n_ld = ctx->mfmas_m + ctx->mfmas_n;
            memset(&bar, 0, sizeof(bar));
            if(er >= 2 && kk + 2 == k_atoms)
            {
                /* modes 2 / 3: the last atom's fragments are read first, then the
                 * release point inside THIS atom */
                staged_ev_t evs[2];
                staged_ev_ctx_t ec;
                int rel = ctx->spec->trait.ilv_release_at > 0
                              ? ctx->spec->trait.ilv_release_at
                              : (per - 1 < n_ld + n_ld / 2 ? per - 1 : n_ld + n_ld / 2);
                int aq3 = ctx->spec->trait.ilv_acquire_at > 0
                              ? ctx->spec->trait.ilv_acquire_at
                              : (1 > per - n_ld - n_ld / 2 ? 1 : per - n_ld - n_ld / 2);
                fl.stage = s;
                fl.kk = kk + 1;
                evs[0].pos = 0;
                evs[0].kind = STG_EV_LOADS;
                evs[1].pos = rel;
                evs[1].kind = STG_EV_RELEASE;
                memset(&ec, 0, sizeof(ec));
                ec.s = s;
                ec.with_load = with_load;
                ec.k_i = k_i;
                ec.tile0s = tile0s;
                ec.split_rel = er == 3 ? rel : 0;
                ec.split_aq = aq3;
                ec.iss = &er_iss;
                ec.n1 = &er_n1;
                staged_ilv_cluster_ev(st, acc, fr, &fl, evs, 2, &ec);
                for(q = 0; q < n_fr; ++q)
                    fr[q] = nxt[q];
                continue;
            }
            if(er >= 2 && kk + 1 == k_atoms)
            {
                staged_ev_t evs[2];
                staged_ev_ctx_t ec;
                int nev = 0;
                int aq;
                if(er == 2)
                    aq = ctx->spec->trait.ilv_acquire_at > 0
                             ? ctx->spec->trait.ilv_acquire_at
                             : (per - 1 < n_ld + n_ld / 2 ? per - 1 : n_ld + n_ld / 2);
                else
                    aq = ctx->spec->trait.ilv_acquire_at > 0
                             ? ctx->spec->trait.ilv_acquire_at
                             : (1 > per - n_ld - n_ld / 2 ? 1 : per - n_ld - n_ld / 2);
                if(er == 3)
                {
                    evs[nev].pos = 0;
                    evs[nev].kind = STG_EV_CARRY;
                    ++nev;
                }
                evs[nev].pos = aq;
                evs[nev].kind = STG_EV_ACQUIRE;
                ++nev;
                memset(&ec, 0, sizeof(ec));
                ec.s = s;
                ec.vm = vm_wait + (with_load ? st->L : 0);
                ec.with_load = with_load;
                ec.iss = &er_iss;
                ec.n1 = &er_n1;
                staged_ilv_cluster_ev(st, acc, fr, &fl, evs, nev, &ec);
                for(q = 0; q < n_fr; ++q)
                    fr[q] = nxt[q];
                continue;
            }
            if(kk + 1 < k_atoms)
            {
                fl.stage = s;
                fl.kk = kk + 1;
            }
            else if(er == 1)
            {
                /* mode 1: release at MFMA ilv_barrier_after, acquire later */
                staged_ev_t evs[2];
                staged_ev_ctx_t ec;
                int pre = ctx->spec->trait.ilv_barrier_after;
                int aq = ctx->spec->trait.ilv_acquire_at > 0
                             ? ctx->spec->trait.ilv_acquire_at
                             : (pre + 1 > per - 2 * n_ld ? pre + 1 : per - 2 * n_ld);
                evs[0].pos = pre;
                evs[0].kind = STG_EV_RELEASE;
                evs[1].pos = aq;
                evs[1].kind = STG_EV_ACQUIRE;
                memset(&ec, 0, sizeof(ec));
                ec.s = s;
                ec.vm = vm_wait + (with_load ? st->L : 0);
                ec.with_load = with_load;
                ec.k_i = k_i;
                ec.tile0s = tile0s;
                ec.iss = &er_iss;
                ec.n1 = &er_n1;
                staged_ilv_cluster_ev(st, acc, fr, &fl, evs, 2, &ec);
                for(q = 0; q < n_fr; ++q)
                    fr[q] = nxt[q];
                continue;
            }
            else if(ctx->spec->trait.ilv_barrier_after > 0)
            {
                /* the wait + barrier sit in front of MFMA `pre` of this cluster */
                bar.pre = ctx->spec->trait.ilv_barrier_after;
                bar.s = s;
                bar.vm_wait = vm_wait;
                bar.with_load = with_load;
                bar.k_i = k_i;
                bar.tile0s = tile0s;
            }
            else
            {
                rocke_b_s_waitcnt(b, vm_wait, 0, -1);
                rocke_b_s_barrier_bare(b);
                if(with_load)
                {
                    rocke_value_t* cst = rocke_b_const_i32(b, S * ctx->block_k);
                    rocke_value_t* kld = rocke_b_add(b, k_i, cst);
                    iss = staged_dtl_issues(st, s, kld, tile0s, NULL);
                    n_issues = iss.count;
                }
                fl.stage = (s + 1) % S;
                fl.kk = 0;
            }
            staged_ilv_cluster(st, acc, fr, &fl, &iss, n_issues, &bar);
            for(q = 0; q < n_fr; ++q)
                fr[q] = nxt[q];
        }
        return;
    }
    /* frag-prefetch order */
    for(kk = 0; kk < k_atoms; ++kk)
    {
        rocke_value_t* nxt[STG_MAX_FRAGS];
        int n_fr = ctx->mfmas_m + ctx->mfmas_n;
        int q;
        pos.on = false;
        if(kk + 1 < k_atoms)
        {
            staged_frags(st, s, kk + 1, nxt);
        }
        else
        {
            rocke_b_s_waitcnt(b, vm_wait, 0, -1);
            rocke_b_s_barrier_bare(b);
            if(with_load)
            {
                rocke_value_t* cst = rocke_b_const_i32(b, S * ctx->block_k);
                rocke_value_t* kld = rocke_b_add(b, k_i, cst);
                iss = staged_dtl_issues(st, s, kld, tile0s, NULL);
                if(st->spread)
                    staged_spread_pos(st, &pos, iss.count, kk * per, per);
                else
                    staged_issue_all(st, &iss);
            }
            staged_frags(st, (s + 1) % S, 0, nxt);
        }
        staged_cluster(st, acc, fr, kk, &pos, &iss);
        for(q = 0; q < n_fr; ++q)
            fr[q] = nxt[q];
    }
    (void)t;
}

static void staged_prologue(staged_state_t* st,
                            rocke_value_t* const* tile0s,
                            rocke_value_t* valid,
                            rocke_value_t* klo,
                            rocke_value_t* kup)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    rocke_value_t* kl = klo != NULL ? klo : ctx->k_lo;
    rocke_value_t* save = st->cur_kup;
    int j;
    st->cur_kup = kup;
    for(j = 0; j < st->n_pro; ++j)
    {
        rocke_value_t* cst = rocke_b_const_i32(b, j * ctx->block_k);
        rocke_value_t* kld = rocke_b_add(b, kl, cst);
        staged_issue_set_t iss = staged_dtl_issues(st, j, kld, tile0s, valid);
        staged_issue_all(st, &iss);
    }
    st->cur_kup = save;
}

static const char*
    staged_name(rocke_ir_builder_t* b, const char* fmt, const char* tag, int i, const char* nm)
{
    char buf[96];
    char* out;
    size_t n;
    if(nm != NULL)
        snprintf(buf, sizeof(buf), fmt, tag, i, nm);
    else
        snprintf(buf, sizeof(buf), fmt, tag, i);
    n = strlen(buf) + 1;
    out = (char*)rocke_arena_alloc(&b->arena, n);
    if(out != NULL)
        memcpy(out, buf, n);
    return out;
}

/* _kloop(acc_init, tile0s, tag): main loop + tail; writes out_acc. */
static void staged_kloop(staged_state_t* st,
                         rocke_value_t* const* acc_init,
                         rocke_value_t* const* tile0s,
                         const char* tag,
                         rocke_value_t** out_acc,
                         rocke_value_t* klo,
                         rocke_value_t* Tn,
                         rocke_value_t* kup)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    int S = st->S;
    int na = ctx->num_accs;
    int nf = ctx->mfmas_m + ctx->mfmas_n;
    rocke_value_t* fr0[STG_MAX_FRAGS];
    rocke_iter_arg_t args[ROCKE_GEMM_MAX_ACCS + STG_MAX_FRAGS];
    int nargs = 0;
    rocke_value_t* acc[ROCKE_GEMM_MAX_ACCS];
    rocke_value_t* fr[STG_MAX_FRAGS];
    rocke_value_t* k_main_hi;
    rocke_for_t loop;
    int i, s_;
    char ivn[32];
    /* Python kl_ / T_ / nm_ (a stream-K item passes its own K range) */
    rocke_value_t* kl = klo != NULL ? klo : ctx->k_lo;
    rocke_value_t* T_ = Tn != NULL ? Tn : st->T;
    rocke_value_t* nm = st->n_main;
    rocke_value_t* save_kup = st->cur_kup;
    int U = st->U;
    if(Tn != NULL)
    {
        rocke_value_t* cs1 = rocke_b_const_i32(b, U);
        rocke_value_t* dv = rocke_b_div(b, Tn, cs1);
        rocke_value_t* cs2 = rocke_b_const_i32(b, U);
        nm = rocke_b_mul(b, dv, cs2);
    }
    st->cur_kup = kup;

    if(st->instream)
    {
        rocke_b_s_waitcnt(b, (S - 1) * st->L, 0, -1);
        rocke_b_s_barrier_bare(b);
    }
    if(st->fprf)
    {
        staged_frags(st, 0, 0, fr0);
        if(ctx->spec->trait.hb_tile_lgkm0)
        {
            /* the loop header's waitcnt state then matches the back edge's (no
             * outstanding LDS read) */
            rocke_b_s_waitcnt(b, -1, 0, -1);
        }
    }

    for(i = 0; i < na; ++i)
    {
        args[nargs].name = staged_name(b, "%ssa%d_%s", tag, i, ctx->acc_names[i]);
        args[nargs].init = acc_init[i];
        ++nargs;
    }
    if(st->fprf)
    {
        for(i = 0; i < nf; ++i)
        {
            args[nargs].name = staged_name(b, "%ssf%d", tag, i, NULL);
            args[nargs].init = fr0[i];
            ++nargs;
        }
    }
    {
        rocke_value_t* m = rocke_b_mul(b, nm, ctx->c_block_k);
        k_main_hi = rocke_b_add(b, kl, m);
    }
    /* hb_skew: two copies of the main loop; a wave runs the even copy or the odd
     * one (the other has an empty range for it) */
    struct LoopCopy
    {
        int shift; /* -1: no hb_skew (the shift is left alone) */
        rocke_value_t* hi;
        const char* sfx;
    };
    LoopCopy copies[2] = {{-1, k_main_hi, ""}, {-1, NULL, ""}};
    int n_copies = 1;
    int skew = ctx->spec->trait.hb_skew;
    if(skew)
    {
        rocke_value_t* par;
        if(skew == 1)
        {
            rocke_inline_asm_opts_t o;
            memset(&o, 0, sizeof o);
            o.sideeffect = true;
            o.sideeffect_set = true;
            const rocke_type_t* i32 = rocke_i32();
            rocke_op_t* op = rocke_b_inline_asm_named(b,
                                                      "s_getreg_b32 $0, hwreg(HW_REG_HW_ID, 4, 1)",
                                                      "=s",
                                                      NULL,
                                                      0,
                                                      &i32,
                                                      1,
                                                      &o,
                                                      "simdpar");
            if(op == NULL)
                return;
            par = op->results[0];
        }
        else
        {
            rocke_value_t* wv = rocke_b_to_sgpr_u32(b, ctx->warp_id);
            rocke_value_t* c2 = rocke_b_const_i32(b, 2);
            par = rocke_b_mod(b, wv, c2);
        }
        rocke_value_t* odd = rocke_b_cmp_ne(b, par, ctx->c0);
        rocke_value_t* s0 = rocke_b_select(b, odd, kl, k_main_hi);
        rocke_value_t* hi0 = rocke_b_to_sgpr_u32(b, s0);
        rocke_value_t* s1 = rocke_b_select(b, odd, k_main_hi, kl);
        rocke_value_t* hi1 = rocke_b_to_sgpr_u32(b, s1);
        copies[0] = LoopCopy{0, hi0, ""};
        copies[1] = LoopCopy{1, hi1, "o"};
        n_copies = 2;
    }
    for(int c = 0; c < n_copies; ++c)
    {
        if(copies[c].shift >= 0)
            st->hb_shift = copies[c].shift;
        if(c > 0)
        {
            /* the odd copy's iter args: the even copy's names with the suffix, its
             * results as the initial values */
            for(i = 0; i < nargs; ++i)
            {
                char buf[160];
                snprintf(buf, sizeof buf, "%s%s%s", tag, copies[c].sfx, args[i].name);
                args[i].name = rocke_arena_strdup(&b->arena, buf);
                args[i].init = loop.op->results[i];
            }
        }
        snprintf(ivn, sizeof(ivn), "%s%skg", tag, copies[c].sfx);
        {
            rocke_value_t* step = rocke_b_const_i32(b, U * ctx->block_k);
            loop = rocke_b_scf_for_iter(b,
                                        kl,
                                        copies[c].hi,
                                        step,
                                        args,
                                        nargs,
                                        rocke_arena_strdup(&b->arena, ivn),
                                        false,
                                        true);
        }
        rocke_b_region_enter(b, loop.body);
        {
            rocke_value_t* yv[ROCKE_GEMM_MAX_ACCS + STG_MAX_FRAGS];
            int ny = 0;
            for(i = 0; i < na; ++i)
                acc[i] = loop.iter_vars[i];
            if(st->fprf)
                for(i = 0; i < nf; ++i)
                    fr[i] = loop.iter_vars[na + i];
            for(s_ = 0; s_ < U; ++s_)
            {
                rocke_value_t* k_i = loop.iv;
                if(s_)
                    k_i = rocke_b_add(b, loop.iv, rocke_b_const_i32(b, s_ * ctx->block_k));
                staged_tile(st, s_ % S, k_i, acc, fr, st->keep, true, tile0s);
                if(ctx->gett != NULL)
                {
                    std::vector<rocke_value_t*> av(acc, acc + na);
                    av = ctx->gett->tile_end(b, av);
                    for(i = 0; i < na; ++i)
                        acc[i] = av[i];
                }
            }
            for(i = 0; i < na; ++i)
                yv[ny++] = acc[i];
            if(st->fprf)
                for(i = 0; i < nf; ++i)
                    yv[ny++] = fr[i];
            rocke_b_scf_yield(b, yv, ny);
        }
        rocke_b_region_leave(b);
    }
    st->hb_shift = 0;
    for(i = 0; i < na; ++i)
        acc[i] = loop.op->results[i];
    if(st->fprf)
        for(i = 0; i < nf; ++i)
            fr[i] = loop.op->results[na + i];

    /* tail: T % U tiles (< U), each a 0/1-trip loop, static stage s */
    {
        rocke_value_t* rem = rocke_b_sub(b, T_, nm);
        for(s_ = 0; s_ < U - 1; ++s_)
        {
            rocke_iter_arg_t targs[ROCKE_GEMM_MAX_ACCS + STG_MAX_FRAGS];
            int nt = 0;
            rocke_for_t tl;
            for(i = 0; i < na; ++i)
            {
                char fmt[32];
                snprintf(fmt, sizeof(fmt), "%%sst%da%%d", s_);
                targs[nt].name = staged_name(b, fmt, tag, i, NULL);
                targs[nt].init = acc[i];
                ++nt;
            }
            if(st->fprf)
            {
                for(i = 0; i < nf; ++i)
                {
                    char fmt[32];
                    snprintf(fmt, sizeof(fmt), "%%sst%df%%d", s_);
                    targs[nt].name = staged_name(b, fmt, tag, i, NULL);
                    targs[nt].init = fr[i];
                    ++nt;
                }
            }
            snprintf(ivn, sizeof(ivn), "%skt%d", tag, s_);
            {
                rocke_value_t* lo = rocke_b_const_i32(b, s_);
                rocke_value_t* step = rocke_b_const_i32(b, U);
                tl = rocke_b_scf_for_iter(
                    b, lo, rem, step, targs, nt, rocke_arena_strdup(&b->arena, ivn), false, true);
            }
            rocke_b_region_enter(b, tl.body);
            {
                rocke_value_t* a_[ROCKE_GEMM_MAX_ACCS];
                rocke_value_t* f_[STG_MAX_FRAGS];
                rocke_value_t* yv[ROCKE_GEMM_MAX_ACCS + STG_MAX_FRAGS];
                rocke_value_t* k_i;
                int ny = 0;
                for(i = 0; i < na; ++i)
                    a_[i] = tl.iter_vars[i];
                if(st->fprf)
                    for(i = 0; i < nf; ++i)
                        f_[i] = tl.iter_vars[na + i];
                {
                    rocke_value_t* cs = rocke_b_const_i32(b, s_);
                    rocke_value_t* ad = rocke_b_add(b, nm, cs);
                    rocke_value_t* mu = rocke_b_mul(b, ad, ctx->c_block_k);
                    k_i = rocke_b_add(b, kl, mu);
                }
                if(ctx->spec->trait.kloop_unroll > 1)
                {
                    /* tail tiles up to U - 1 > S - 1: tile i + S can still be in
                     * range, so issue (the main loop's waits apply) */
                    staged_tile(st, s_ % S, k_i, a_, f_, st->keep, true, tile0s);
                }
                else
                    staged_tile(st, s_, k_i, a_, f_, (S - 2 - s_) * st->L, false, tile0s);
                for(i = 0; i < na; ++i)
                    yv[ny++] = a_[i];
                if(st->fprf)
                    for(i = 0; i < nf; ++i)
                        yv[ny++] = f_[i];
                rocke_b_scf_yield(b, yv, ny);
            }
            rocke_b_region_leave(b);
            for(i = 0; i < na; ++i)
                acc[i] = tl.op->results[i];
            if(st->fprf)
                for(i = 0; i < nf; ++i)
                    fr[i] = tl.op->results[na + i];
        }
    }
    for(i = 0; i < na; ++i)
        out_acc[i] = acc[i];
    st->cur_kup = save_kup;
}

/* persistent: _tile_offs(tid_flat) -> (bm, bn, (t0a, t0b)) */
static void staged_tile_offs(staged_state_t* st,
                             rocke_value_t* tid_flat,
                             rocke_value_t* n_pid_m,
                             rocke_value_t* n_pid_n,
                             rocke_value_t** bm,
                             rocke_value_t** bn,
                             rocke_value_t** t0)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_trait_spec_t* tr = &ctx->spec->trait;
    rocke_value_t* row;
    rocke_value_t* col;
    if(tr->chiplet_swizzle)
    {
        rocke_super_tile_swizzle_result_t sw
            = rocke_chiplet_aware_super_tile_dynamic(b,
                                                     tid_flat,
                                                     n_pid_m,
                                                     n_pid_n,
                                                     tr->chiplet_wgm,
                                                     tr->chiplet_num_xcds,
                                                     tr->chiplet_chunk_size);
        row = sw.row;
        col = sw.col;
    }
    else
    {
        row = rocke_b_div(b, tid_flat, n_pid_n);
        col = rocke_b_mod(b, tid_flat, n_pid_n);
    }
    *bm = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, row, ctx->c_block_m));
    *bn = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, col, ctx->c_block_n));
    if(tr->mn_ld_any && ctx->has_mn_a)
    {
        rocke_value_t* ct = rocke_b_const_i32(b, ctx->block_m);
        rocke_value_t* lim = rocke_b_sub(b, ctx->M, ct);
        *bm = rocke_b_to_sgpr_u32(b, rocke_b_smin(b, *bm, lim));
    }
    if(tr->mn_ld_any && ctx->has_mn_b)
    {
        rocke_value_t* ct = rocke_b_const_i32(b, ctx->block_n);
        rocke_value_t* lim = rocke_b_sub(b, ctx->N, ct);
        *bn = rocke_b_to_sgpr_u32(b, rocke_b_smin(b, *bn, lim));
    }
    if(ctx->gett_addr)
    {
        /* t0 = [A voffs..., B voffs...] */
        std::vector<rocke_value_t*> va = ctx->gett->tile_voffs(b, 'A', *bm);
        std::vector<rocke_value_t*> vb = ctx->gett->tile_voffs(b, 'B', *bn);
        int n = 0;
        for(rocke_value_t* v : va)
            t0[n++] = v;
        for(rocke_value_t* v : vb)
            t0[n++] = v;
        return;
    }
    t0[0] = ctx->has_mn_a ? *bm : rocke_b_to_sgpr_u32(b, rocke_b_mul(b, *bm, ctx->K));
    t0[1] = ctx->has_mn_b
                ? *bn
                : rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_gemm_brow(ctx, *bn), ctx->K));
}

/* ===================================================================== *
 * stream-K persistent loop (Python _streamk_loop /
 * _sk_fixup in _emit_kloop_staged). Every op in Python order.
 * ===================================================================== */
typedef struct staged_sk
{
    staged_state_t* st;
    rocke_value_t* c0;
    rocke_value_t* c1;
    rocke_value_t* ipt;
    rocke_value_t* total;
    rocke_value_t* wg;
    rocke_value_t* c_p;
    rocke_value_t* n_pid_m;
    rocke_value_t* n_pid_n;
    rocke_value_t* n_dp;
    rocke_value_t* first_tile;
    rocke_value_t* dp_iters;
    rocke_value_t* per;
    rocke_value_t* extra;
    rocke_streamk_iter_range_t rng;
    rocke_value_t* c_waves;
    rocke_value_t* voff_p;
    int nq;
    int slot;
} staged_sk_t;

static void sk_item(
    staged_sk_t* k, rocke_value_t* it, rocke_value_t** tl, rocke_value_t** lo, rocke_value_t** hi)
{
    rocke_ir_builder_t* b = k->st->b;
    rocke_value_t* is_dp = rocke_b_cmp_lt(b, it, k->n_dp);
    rocke_value_t* mu = rocke_b_mul(b, it, k->c_p);
    rocke_value_t* dp_tile = rocke_b_add(b, k->wg, mu);
    rocke_value_t* su = rocke_b_sub(b, it, k->n_dp);
    rocke_value_t* sk_tile = rocke_b_add(b, k->first_tile, su);
    rocke_value_t* t1 = rocke_b_select(b, is_dp, dp_tile, sk_tile);
    rocke_value_t* l = rocke_b_cmp_lt(b, t1, k->total);
    rocke_value_t* se = rocke_b_select(b, l, t1, k->c0);
    rocke_value_t* ts;
    rocke_value_t* st_;
    rocke_value_t* a1;
    rocke_value_t* en_;
    rocke_value_t* mx;
    rocke_value_t* s1;
    rocke_value_t* a2;
    rocke_value_t* mn;
    rocke_value_t* s2;
    *tl = rocke_b_to_sgpr_u32(b, se);
    ts = rocke_b_mul(b, *tl, k->ipt);
    st_ = rocke_b_select(b, is_dp, ts, k->rng.start);
    a1 = rocke_b_add(b, ts, k->ipt);
    en_ = rocke_b_select(b, is_dp, a1, k->rng.end);
    mx = rocke_b_smax(b, st_, ts);
    s1 = rocke_b_sub(b, mx, ts);
    *lo = rocke_b_to_sgpr_u32(b, s1);
    a2 = rocke_b_add(b, ts, k->ipt);
    mn = rocke_b_smin(b, en_, a2);
    s2 = rocke_b_sub(b, mn, ts);
    *hi = rocke_b_to_sgpr_u32(b, s2);
}

static rocke_value_t* sk_kb(staged_sk_t* k, rocke_value_t* v)
{
    rocke_ir_builder_t* b = k->st->b;
    return rocke_b_to_sgpr_u32(b, rocke_b_mul(b, v, k->st->ctx->c_block_k));
}

static rocke_value_t* sk_flag_idx(staged_sk_t* k, rocke_value_t* w)
{
    rocke_ir_builder_t* b = k->st->b;
    rocke_value_t* mu = rocke_b_mul(b, w, k->c_waves);
    return rocke_b_add(b, mu, k->st->ctx->warp_id);
}

static rocke_value_t* sk_part_rsrc(staged_sk_t* k, rocke_value_t* w)
{
    rocke_ir_builder_t* b = k->st->b;
    rocke_value_t* cs = rocke_b_const_i32(b, k->slot * 4);
    rocke_value_t* mu = rocke_b_mul(b, w, cs);
    rocke_value_t* base = rocke_b_to_sgpr_u32(b, mu);
    rocke_value_t* gp = rocke_b_global_ptr_add(b, k->st->ctx->sk_part, base);
    rocke_value_t* nb = rocke_b_const_i32(b, k->slot * 4);
    return rocke_b_buffer_rsrc(b, gp, nb);
}

static rocke_value_t* sk_soff(staged_sk_t* k, int ai, int q)
{
    return rocke_b_const_i32(k->st->b, (ai * k->nq + q) * k->st->ctx->threads * 16);
}

static rocke_value_t* sk_load_atom(staged_sk_t* k, rocke_value_t* rs, int ai)
{
    rocke_ir_builder_t* b = k->st->b;
    int cpl = k->st->ctx->c_per_lane;
    rocke_value_t* qs[16];
    rocke_value_t* comps[64];
    int q, i;
    for(q = 0; q < k->nq; ++q)
    {
        rocke_value_t* so = sk_soff(k, ai, q);
        qs[q] = rocke_b_buffer_load_vN(b, rs, k->voff_p, so, rocke_f32(), 4);
    }
    if(cpl == 4)
        return qs[0];
    for(i = 0; i < cpl; ++i)
        comps[i] = rocke_b_vec_extract(b, qs[i / 4], i % 4);
    return rocke_b_vec_pack(b, comps, cpl, rocke_f32());
}

static rocke_value_t* sk_cta_of(staged_sk_t* k, rocke_value_t* it)
{
    rocke_ir_builder_t* b = k->st->b;
    rocke_value_t* rel = rocke_b_sub(b, it, k->dp_iters);
    rocke_value_t* wide = rocke_b_add(b, k->per, k->c1);
    rocke_value_t* boundary = rocke_b_mul(b, k->extra, wide);
    rocke_value_t* lead = rocke_b_div(b, rel, wide);
    rocke_value_t* sb = rocke_b_sub(b, rel, boundary);
    rocke_value_t* dv = rocke_b_div(b, sb, k->per);
    rocke_value_t* tail = rocke_b_add(b, k->extra, dv);
    rocke_value_t* l = rocke_b_cmp_lt(b, rel, boundary);
    return rocke_b_select(b, l, lead, tail);
}

static rocke_value_t* sk_agpr_pin_out(rocke_ir_builder_t* b, rocke_value_t* r)
{
    rocke_inline_asm_opts_t opts;
    const rocke_type_t* ty = r->type;
    rocke_op_t* op;
    memset(&opts, 0, sizeof opts);
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    op = rocke_b_inline_asm(b, "", "=a,0", &r, 1, &ty, 1, &opts);
    return op != NULL ? op->results[0] : NULL;
}

static void sk_store_partial(staged_sk_t* k, rocke_value_t* w, rocke_value_t* const* vals)
{
    rocke_gemm_build_ctx_t* ctx = k->st->ctx;
    rocke_ir_builder_t* b = k->st->b;
    int cpl = ctx->c_per_lane;
    rocke_value_t* rs = sk_part_rsrc(k, w);
    int ai, q, i;
    for(ai = 0; ai < ctx->num_accs; ++ai)
    {
        rocke_value_t* v = rocke_gemm_acc_f32_out(b, ctx->spec, vals[ai]);
        rocke_value_t* qv[16];
        if(cpl == 4)
        {
            qv[0] = v;
        }
        else
        {
            for(q = 0; q < k->nq; ++q)
            {
                rocke_value_t* comps[4];
                for(i = 0; i < 4; ++i)
                    comps[i] = rocke_b_vec_extract(b, v, 4 * q + i);
                qv[q] = rocke_b_vec_pack(b, comps, 4, rocke_f32());
            }
        }
        for(q = 0; q < (cpl == 4 ? 1 : k->nq); ++q)
        {
            rocke_value_t* so = sk_soff(k, ai, q);
            rocke_b_buffer_store_vN_f32(b, rs, k->voff_p, so, qv[q], 4);
        }
    }
    rocke_b_fence(b, "agent", "release");
    rocke_b_global_flag_store(b, ctx->sk_flags, sk_flag_idx(k, w), k->c1, "agent", "monotonic");
}

static void sk_fixup(staged_sk_t* k,
                     rocke_value_t* const* acc,
                     rocke_value_t* hi_p,
                     rocke_value_t* bm,
                     rocke_value_t* bn)
{
    rocke_gemm_build_ctx_t* ctx = k->st->ctx;
    rocke_ir_builder_t* b = k->st->b;
    const rocke_gemm_universal_spec_t* spec = ctx->spec;
    int na = ctx->num_accs;
    int cpl = ctx->c_per_lane;
    int grp = (spec->trait.acc_agpr ? 64 : 16) / cpl;
    rocke_value_t* vals[ROCKE_GEMM_MAX_ACCS];
    rocke_for_t pl;
    int g0, i;
    if(grp < 1)
        grp = 1;
    pl = rocke_b_scf_for(b, k->c1, hi_p, k->c1, "skw");
    rocke_b_region_enter(b, pl.body);
    {
        rocke_value_t* a = rocke_b_add(b, k->wg, pl.iv);
        rocke_value_t* fi = sk_flag_idx(k, a);
        rocke_b_global_flag_wait_eq_ex(b, ctx->sk_flags, fi, k->c1, "agent", "monotonic");
        rocke_b_fence(b, "agent", "acquire");
    }
    rocke_b_region_leave(b);
    for(i = 0; i < na; ++i)
        vals[i] = acc[i];
    for(g0 = 0; g0 < na; g0 += grp)
    {
        int g1 = g0 + grp < na ? g0 + grp : na;
        int n = g1 - g0;
        rocke_iter_arg_t args[ROCKE_GEMM_MAX_ACCS];
        rocke_for_t fold;
        for(i = 0; i < n; ++i)
        {
            args[i].name = rocke_arena_printf(&b->arena, "skf_%s", ctx->acc_names[g0 + i]);
            args[i].init = rocke_gemm_acc_f32_out(b, spec, vals[g0 + i]);
        }
        fold = rocke_b_scf_for_iter(b,
                                    k->c1,
                                    hi_p,
                                    k->c1,
                                    args,
                                    n,
                                    rocke_arena_printf(&b->arena, "skp%d", g0),
                                    false,
                                    true);
        rocke_b_region_enter(b, fold.body);
        {
            rocke_value_t* a = rocke_b_add(b, k->wg, fold.iv);
            rocke_value_t* rs = sk_part_rsrc(k, a);
            rocke_value_t* parts[ROCKE_GEMM_MAX_ACCS];
            rocke_value_t* sums[ROCKE_GEMM_MAX_ACCS];
            for(i = 0; i < n; ++i)
                parts[i] = sk_load_atom(k, rs, g0 + i);
            for(i = 0; i < n; ++i)
                sums[i] = rocke_b_vector_add(b, fold.iter_vars[i], parts[i]);
            rocke_b_scf_yield(b, sums, n);
        }
        rocke_b_region_leave(b);
        for(i = 0; i < n; ++i)
        {
            rocke_value_t* r = fold.op->results[i];
            vals[g0 + i] = spec->trait.acc_agpr ? sk_agpr_pin_out(b, r) : r;
        }
    }
    pl = rocke_b_scf_for(b, k->c1, hi_p, k->c1, "skz");
    rocke_b_region_enter(b, pl.body);
    {
        rocke_value_t* a = rocke_b_add(b, k->wg, pl.iv);
        rocke_value_t* fi = sk_flag_idx(k, a);
        rocke_b_global_flag_store(b, ctx->sk_flags, fi, k->c0, "agent", "monotonic");
    }
    rocke_b_region_leave(b);
    rocke_gemm_ep_default(ctx, vals, na, bm, bn, NULL, NULL, false);
}

static void staged_streamk(staged_state_t* st,
                           rocke_value_t* total,
                           rocke_value_t* wg,
                           rocke_value_t* c_p,
                           rocke_value_t* n_pid_m,
                           rocke_value_t* n_pid_n)
{
    rocke_gemm_build_ctx_t* ctx = st->ctx;
    rocke_ir_builder_t* b = st->b;
    const rocke_gemm_tile_spec_t* t = &ctx->spec->tile;
    staged_sk_t k;
    rocke_streamk_iter_args_t sk_args;
    rocke_value_t* in_pool;
    rocke_value_t* n_sk;
    rocke_value_t* n_items;
    rocke_value_t* tl0;
    rocke_value_t* lo0;
    rocke_value_t* hi0;
    rocke_value_t* bm0;
    rocke_value_t* bn0;
    rocke_value_t* t00[2];
    rocke_for_t pl;
    memset(&k, 0, sizeof(k));
    k.st = st;
    k.c0 = ctx->c0;
    k.ipt = st->T;
    k.total = total;
    k.wg = wg;
    k.c_p = c_p;
    k.n_pid_m = n_pid_m;
    k.n_pid_n = n_pid_n;
    k.c1 = rocke_b_const_i32(b, 1);
    {
        rocke_value_t* rem_t = rocke_b_mod(b, total, c_p);
        rocke_value_t* lt = rocke_b_cmp_lt(b, c_p, total);
        rocke_value_t* ad = rocke_b_add(b, c_p, rem_t);
        rocke_value_t* two_t = rocke_b_select(b, lt, ad, total);
        rocke_value_t* eq = rocke_b_cmp_eq(b, rem_t, k.c0);
        rocke_value_t* sk_t = rocke_b_select(b, eq, k.c0, two_t);
        rocke_value_t* mu = rocke_b_mul(b, sk_t, k.ipt);
        rocke_value_t* l2 = rocke_b_cmp_lt(b, mu, c_p);
        rocke_value_t* se = rocke_b_select(b, l2, k.c0, sk_t);
        rocke_value_t* dp_t;
        rocke_value_t* sk_iters;
        rocke_value_t* n_dp;
        sk_t = rocke_b_to_sgpr_u32(b, se);
        dp_t = rocke_b_to_sgpr_u32(b, rocke_b_sub(b, total, sk_t));
        sk_iters = rocke_b_mul(b, sk_t, k.ipt);
        {
            rocke_value_t* dv = rocke_b_div(b, sk_iters, c_p);
            rocke_value_t* mx = rocke_b_smax(b, dv, k.c1);
            k.per = rocke_b_to_sgpr_u32(b, mx);
        }
        k.extra = rocke_b_to_sgpr_u32(b, rocke_b_mod(b, sk_iters, c_p));
        k.dp_iters = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, dp_t, k.ipt));
        sk_args.iters_per_tile = k.ipt;
        sk_args.dp_tiles = dp_t;
        sk_args.total_dp_iters = k.dp_iters;
        sk_args.iters_per_sk_cta = k.per;
        sk_args.extra_iters = k.extra;
        in_pool = rocke_b_cmp_lt(b, wg, c_p);
        {
            rocke_value_t* s1 = rocke_b_sub(b, dp_t, wg);
            rocke_value_t* s2 = rocke_b_sub(b, c_p, k.c1);
            rocke_value_t* a = rocke_b_add(b, s1, s2);
            rocke_value_t* d = rocke_b_div(b, a, c_p);
            n_dp = rocke_b_select(b, in_pool, d, k.c0);
        }
        k.rng = rocke_emit_streamk_iter_range(b, wg, &sk_args, false);
        k.first_tile = rocke_b_to_sgpr_u32(b, rocke_b_div(b, k.rng.start, k.ipt));
        {
            rocke_value_t* s = rocke_b_sub(b, k.rng.end, k.c1);
            rocke_value_t* last_tile = rocke_b_div(b, s, k.ipt);
            rocke_value_t* s2 = rocke_b_sub(b, last_tile, k.first_tile);
            n_sk = rocke_b_add(b, s2, k.c1);
        }
        {
            rocke_value_t* l = rocke_b_cmp_lt(b, k.c0, sk_t);
            rocke_value_t* la = rocke_b_land(b, in_pool, l);
            n_sk = rocke_b_select(b, la, n_sk, k.c0);
        }
        k.n_dp = rocke_b_to_sgpr_u32(b, n_dp);
        n_items = rocke_b_to_sgpr_u32(b, rocke_b_add(b, k.n_dp, n_sk));
    }
    k.c_waves = rocke_b_const_i32(b, t->warp_m * t->warp_n * t->warp_k);
    k.nq = ctx->c_per_lane % 4 == 0 ? ctx->c_per_lane / 4 : 0;
    k.slot = ctx->num_accs * ctx->c_per_lane * ctx->threads;
    {
        rocke_value_t* c16 = rocke_b_const_i32(b, 16);
        k.voff_p = rocke_b_mul(b, ctx->tid, c16);
    }

    sk_item(&k, k.c0, &tl0, &lo0, &hi0);
    staged_tile_offs(st, tl0, n_pid_m, n_pid_n, &bm0, &bn0, t00);
    {
        rocke_value_t* v = rocke_b_cmp_lt(b, k.c0, n_items);
        rocke_value_t* kl = sk_kb(&k, lo0);
        rocke_value_t* ku = sk_kb(&k, hi0);
        staged_prologue(st, t00, v, kl, ku);
    }
    pl = rocke_b_scf_for(b, k.c0, n_items, k.c1, "skitem");
    rocke_b_region_enter(b, pl.body);
    {
        rocke_value_t* tl;
        rocke_value_t* lo;
        rocke_value_t* hi;
        rocke_value_t* bm;
        rocke_value_t* bn;
        rocke_value_t* t0[2];
        rocke_value_t* acc[ROCKE_GEMM_MAX_ACCS];
        rocke_value_t* nxt;
        rocke_value_t* has_next;
        rocke_value_t* tl1;
        rocke_value_t* lo1;
        rocke_value_t* hi1;
        rocke_value_t* bm1;
        rocke_value_t* bn1;
        rocke_value_t* t01[2];
        rocke_value_t* started;
        rocke_value_t* ended;
        rocke_if_else_t ie;
        sk_item(&k, pl.iv, &tl, &lo, &hi);
        staged_tile_offs(st, tl, n_pid_m, n_pid_n, &bm, &bn, t0);
        {
            rocke_value_t* kl = sk_kb(&k, lo);
            rocke_value_t* sb = rocke_b_sub(b, hi, lo);
            rocke_value_t* tn = rocke_b_to_sgpr_u32(b, sb);
            rocke_value_t* ku = sk_kb(&k, hi);
            staged_kloop(st, ctx->acc_inits, t0, "p", acc, kl, tn, ku);
        }
        nxt = rocke_b_add(b, pl.iv, k.c1);
        has_next = rocke_b_cmp_lt(b, nxt, n_items);
        sk_item(&k, rocke_b_select(b, has_next, nxt, pl.iv), &tl1, &lo1, &hi1);
        staged_tile_offs(st, tl1, n_pid_m, n_pid_n, &bm1, &bn1, t01);
        rocke_b_s_waitcnt(b, -1, 0, -1);
        rocke_b_s_barrier_bare(b);
        {
            rocke_value_t* kl1 = sk_kb(&k, lo1);
            rocke_value_t* ku1 = sk_kb(&k, hi1);
            staged_prologue(st, t01, has_next, kl1, ku1);
        }
        started = rocke_b_cmp_eq(b, lo, k.c0);
        ended = rocke_b_cmp_eq(b, hi, k.ipt);
        ie = rocke_b_scf_if_else(b, started);
        rocke_b_region_enter(b, ie.then_region);
        {
            rocke_value_t* mu = rocke_b_mul(b, tl, k.ipt);
            rocke_value_t* tile_end = rocke_b_add(b, mu, k.ipt);
            rocke_value_t* s = rocke_b_sub(b, tile_end, k.c1);
            rocke_value_t* last = sk_cta_of(&k, s);
            rocke_value_t* d = rocke_b_sub(b, last, wg);
            rocke_value_t* n_part = rocke_b_select(b, ended, k.c0, d);
            rocke_value_t* l = rocke_b_cmp_lt(b, k.c0, n_part);
            rocke_if_else_t ie2 = rocke_b_scf_if_else(b, l);
            rocke_b_region_enter(b, ie2.then_region);
            {
                rocke_value_t* a = rocke_b_add(b, n_part, k.c1);
                rocke_value_t* hp = rocke_b_to_sgpr_u32(b, a);
                sk_fixup(&k, acc, hp, bm, bn);
            }
            rocke_b_region_leave(b);
            rocke_b_region_enter(b, ie2.else_region);
            rocke_gemm_ep_default(ctx, acc, ctx->num_accs, bm, bn, NULL, NULL, false);
            rocke_b_region_leave(b);
        }
        rocke_b_region_leave(b);
        rocke_b_region_enter(b, ie.else_region);
        sk_store_partial(&k, wg, acc);
        rocke_b_region_leave(b);
    }
    rocke_b_region_leave(b);
}

void rocke_gemm_emit_kloop_staged(rocke_gemm_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_gemm_universal_spec_t* spec = ctx->spec;
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    staged_state_t* st;
    int i, j;

    st = (staged_state_t*)rocke_arena_alloc(&b->arena, sizeof(staged_state_t));
    if(st == NULL)
    {
        rocke_i_set_err(b, ROCKE_ERR_OOM, "gemm staged: state OOM");
        return;
    }
    memset(st, 0, sizeof(*st));
    st->ctx = ctx;
    st->b = b;
    st->S = ctx->stages;
    st->L = ctx->gett_addr ? ctx->gett->passes('A') + ctx->gett->passes('B')
                           : ctx->dtl_a_passes + ctx->dtl_b_passes;
    st->keep = (st->S - 2) * st->L;
    st->fprf = spec->trait.dtl_frag_prefetch;
    st->instream = st->fprf || spec->trait.dtl_stream_barrier;
    st->spread = spec->trait.dtl_issue_spread;
    st->ilv = spec->trait.mfma_interleave;
    st->iglp_set = spec->trait.iglp_opt_set;
    st->iglp = spec->trait.iglp_opt;
    st->k_up = ctx->k_upper;
    st->c2s = rocke_b_const_i32(b, 2);

    /* loop-invariant DTL addressing */
    {
        int wave_bytes = spec->wave_size * ctx->dtl_bytes_per_lane;
        st->pass_bytes = ctx->dtl_pass_bytes;
        if(ctx->rilv)
        {
            /* every wave's 1 KiB DTL block is followed by the rilv_pad-byte row
             * pad (one padded alloc row per wave and pass) */
            wave_bytes += spec->trait.rilv_pad;
            st->pass_bytes = (spec->block_size / spec->wave_size) * wave_bytes;
        }
        if(t->warp_m * t->warp_n * t->warp_k > 1)
        {
            rocke_value_t* wv = rocke_b_to_sgpr_u32(b, ctx->warp_id);
            rocke_value_t* cst = rocke_b_const_i32(b, wave_bytes);
            rocke_value_t* mu = rocke_b_mul(b, wv, cst);
            rocke_value_t* sg = rocke_b_to_sgpr_u32(b, mu);
            st->wpo = rocke_b_zext(b, sg, rocke_i64());
            st->wv = wv;
        }
        else
        {
            st->wpo = NULL;
            st->wv = NULL;
        }
    }
    st->op_pass_bytes[0] = st->op_pass_bytes[1] = st->pass_bytes;
    if(ctx->gett_own_lds)
    {
        /* _gett_base(smem, nm): per-operand DTL width, the per-wave LDS slice
         * is 64 lanes x the operand's bytes per lane */
        for(int o = 0; o < 2; ++o)
        {
            for(j = 0; j < st->S; ++j)
            {
                rocke_value_t* base
                    = rocke_b_smem_addr_of(b, o == 0 ? ctx->A_stg[j] : ctx->B_stg[j]);
                if(t->warp_m * t->warp_n * t->warp_k > 1)
                {
                    int wb = ctx->gett->wave_bytes(o == 0 ? 'A' : 'B');
                    rocke_value_t* cwb = rocke_b_const_i32(b, wb);
                    rocke_value_t* mu = rocke_b_mul(b, st->wv, cwb);
                    rocke_value_t* sg = rocke_b_to_sgpr_u32(b, mu);
                    rocke_value_t* off = rocke_b_zext(b, sg, rocke_i64());
                    base = rocke_b_smem_ptr_add(b, base, off);
                }
                if(o == 0)
                    st->a_wbase[j] = base;
                else
                    st->b_wbase[j] = base;
            }
        }
        ctx->gett->bind(b, ctx->tid, ctx->lane, ctx->warp_m_idx, ctx->warp_n_idx);
    }
    else
    {
        staged_stage_bases(st);
        if(ctx->gett_addr)
        {
            /* MN-layout GETT: the hook's per-lane DTL geometry */
            ctx->gett->bind(b, ctx->tid, ctx->lane, ctx->warp_m_idx, ctx->warp_n_idx);
        }
    }
    /* MN-contiguous operands (gemm_mn_operand): per-operand LDS wave slice (one
     * 1 KiB block + mn_pad) and pass stride */
    for(int o = 0; o < 2; ++o)
    {
        bool has = o == 0 ? ctx->has_mn_a : ctx->has_mn_b;
        if(!has)
            continue;
        const rocke_gemm_mn_layout_t* lay = o == 0 ? &ctx->mn_lay_a : &ctx->mn_lay_b;
        if(rocke_gemm_mn_n_pass(lay) != (o == 0 ? ctx->dtl_a_passes : ctx->dtl_b_passes))
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "MN operand %s: DTL pass count mismatch", o == 0 ? "A" : "B");
            return;
        }
        st->op_pass_bytes[o] = rocke_gemm_mn_pass_bytes(lay);
        rocke_value_t* wpo_mn = NULL;
        if(t->warp_m * t->warp_n * t->warp_k > 1)
        {
            rocke_value_t* cwb = rocke_b_const_i32(b, rocke_gemm_mn_wave_bytes(lay));
            rocke_value_t* mu = rocke_b_mul(b, st->wv, cwb);
            rocke_value_t* sg = rocke_b_to_sgpr_u32(b, mu);
            wpo_mn = rocke_b_zext(b, sg, rocke_i64());
        }
        for(j = 0; j < st->S; ++j)
        {
            rocke_value_t* base = rocke_b_smem_addr_of(b, o == 0 ? ctx->A_stg[j] : ctx->B_stg[j]);
            if(wpo_mn != NULL)
                base = rocke_b_smem_ptr_add(b, base, wpo_mn);
            if(o == 0)
                st->a_wbase[j] = base;
            else
                st->b_wbase[j] = base;
        }
    }
    if(!ctx->gett_addr)
    {
        if(ctx->has_mn_a)
        {
            rocke_value_t* vo[ROCKE_GEMM_MAX_DTL_PASSES];
            rocke_gemm_mn_emit_dtl_voffs(b, &ctx->mn_lay_a, ctx->tid, ctx->M, vo);
            for(int p = 0; p < rocke_gemm_mn_n_pass(&ctx->mn_lay_a); ++p)
                st->a_voff[p] = rocke_b_mul(b, vo[p], st->c2s);
        }
        else
            staged_lane_offs(st, ctx->dtl_a_passes, ctx->mfmas_m, false, st->a_voff);
        if(ctx->has_mn_b)
        {
            rocke_value_t* vo[ROCKE_GEMM_MAX_DTL_PASSES];
            rocke_gemm_mn_emit_dtl_voffs(b, &ctx->mn_lay_b, ctx->tid, ctx->N, vo);
            for(int p = 0; p < rocke_gemm_mn_n_pass(&ctx->mn_lay_b); ++p)
                st->b_voff[p] = rocke_b_mul(b, vo[p], st->c2s);
        }
        else
            staged_lane_offs(st, ctx->dtl_b_passes, ctx->mfmas_n, true, st->b_voff);
    }
    st->pers = spec->trait.persistent_ctas;
    if(ctx->gett_addr && !st->pers)
    {
        /* GETT: the "tile origin" of an operand is its list of per-pass
         * per-lane byte offsets; the K tile origin goes to soffset */
        std::vector<rocke_value_t*> va = ctx->gett->tile_voffs(b, 'A', ctx->block_m_off);
        std::vector<rocke_value_t*> vb = ctx->gett->tile_voffs(b, 'B', ctx->block_n_off);
        int n = 0;
        for(rocke_value_t* v : va)
            st->g_t0[n++] = v;
        for(rocke_value_t* v : vb)
            st->g_t0[n++] = v;
    }
    else if(!st->pers)
    {
        /* (MN-contiguous operand: the tile origin is the MN offset itself) */
        rocke_value_t* ma
            = ctx->has_mn_a ? ctx->block_m_off : rocke_b_mul(b, ctx->block_m_off, ctx->K);
        rocke_value_t* aa = rocke_b_add(b, ctx->batch_off_a, ma);
        rocke_value_t* mb;
        rocke_value_t* ab;
        st->a_tile0 = rocke_b_to_sgpr_u32(b, aa);
        mb = ctx->has_mn_b ? ctx->block_n_off
                           : rocke_b_mul(b, rocke_gemm_brow(ctx, ctx->block_n_off), ctx->K);
        ab = rocke_b_add(b, ctx->batch_off_b, mb);
        st->b_tile0 = rocke_b_to_sgpr_u32(b, ab);
    }
    st->c_big = rocke_b_const_i32(b, ROCKE_GEMM_DTL_BUFFER_NUM_RECORDS);
    st->c_zero_rec = rocke_b_const_i32(b, 0);
    st->tight = spec->trait.dtl_tight_rsrc;
    st->cur_kup = NULL;
    st->wide = spec->trait.wide_addr;
    st->fold[0] = st->fold[1] = NULL;
    if(st->wide)
    {
        /* wide_addr: 64-bit per-operand base at the output tile's origin (row
         * origin * K * 2 bytes in i64); a K tile's resource is base + k * 2.
         * dtl_tight_rsrc: the range is the operand bytes left from the tile
         * origin, clamped to the buffer range. */
        rocke_value_t* kb = rocke_b_mul(b, ctx->K, st->c2s);
        rocke_value_t* kbs = rocke_b_to_sgpr_u32(b, kb);
        rocke_value_t* row_b = rocke_b_zext(b, kbs, rocke_i64());
        rocke_value_t* za = rocke_b_zext(b, ctx->block_m_off, rocke_i64());
        rocke_value_t* org_a = rocke_b_mul(b, za, row_b);
        rocke_value_t* bnr = rocke_gemm_brow(ctx, ctx->block_n_off);
        rocke_value_t* zb = rocke_b_zext(b, bnr, rocke_i64());
        rocke_value_t* org_b = rocke_b_mul(b, zb, row_b);
        st->fold[0] = rocke_b_global_ptr_add(b, ctx->A, org_a);
        st->fold[1] = rocke_b_global_ptr_add(b, ctx->Bp, org_b);
        if(st->tight)
        {
            rocke_value_t* c_big64 = rocke_b_const_i64(b, ROCKE_GEMM_DTL_BUFFER_NUM_RECORDS);
            for(int o = 0; o < 2; ++o)
            {
                /* _w_left(rows, org64) */
                rocke_value_t* rows = o == 0 ? ctx->M : rocke_gemm_brow(ctx, ctx->N);
                rocke_value_t* zr = rocke_b_zext(b, rows, rocke_i64());
                rocke_value_t* mr = rocke_b_mul(b, zr, row_b);
                rocke_value_t* left = rocke_b_sub(b, mr, o == 0 ? org_a : org_b);
                rocke_value_t* lt = rocke_b_cmp_lt(b, left, c_big64);
                rocke_value_t* sel = rocke_b_select(b, lt, left, c_big64);
                rocke_value_t* tr32 = rocke_b_trunc(b, sel, rocke_i32());
                rocke_value_t* nb = rocke_b_to_sgpr_u32(b, tr32);
                if(o == 0)
                    st->a_bytes = nb;
                else
                    st->b_bytes = nb;
            }
        }
    }
    else if(st->tight)
    {
        rocke_value_t* mk = rocke_b_mul(b, ctx->M, ctx->K);
        rocke_value_t* by = rocke_b_mul(b, mk, st->c2s);
        st->a_bytes = rocke_b_to_sgpr_u32(b, by);
        mk = rocke_b_mul(b, rocke_gemm_brow(ctx, ctx->N), ctx->K);
        by = rocke_b_mul(b, mk, st->c2s);
        st->b_bytes = rocke_b_to_sgpr_u32(b, by);
    }

    /* loop-invariant fragment addressing */
    st->m_in_atom = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, t->warp_tile_m));
    st->k_blk = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, t->warp_tile_m));
    st->n_in_atom = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, t->warp_tile_n));
    st->warp_m_off = rocke_b_to_sgpr_u32(
        b, rocke_b_mul(b, ctx->warp_m_idx, rocke_b_const_i32(b, ctx->mfmas_m * t->warp_tile_m)));
    st->warp_n_off = rocke_b_to_sgpr_u32(
        b, rocke_b_mul(b, ctx->warp_n_idx, rocke_b_const_i32(b, ctx->mfmas_n * t->warp_tile_n)));
    st->k_blk_kbase = rocke_b_mul(b, st->k_blk, rocke_b_const_i32(b, ctx->a_per_lane * ctx->kmul));
    for(i = 0; i < ctx->mfmas_m; ++i)
        st->a_row[i]
            = rocke_b_add(b,
                          st->warp_m_off,
                          rocke_b_add(b, rocke_b_const_i32(b, i * t->warp_tile_m), st->m_in_atom));
    for(i = 0; i < ctx->mfmas_n; ++i)
        st->b_row[i]
            = rocke_b_add(b,
                          st->warp_n_off,
                          rocke_b_add(b, rocke_b_const_i32(b, i * t->warp_tile_n), st->n_in_atom));
    {
        int span = 1 << (ctx->swz_r + ctx->swz_w);
        st->lane_key = (t->warp_tile_m % span == 0) && (t->warp_tile_n % span == 0);
    }
    /* element width from the storage dtype (Python: type_bits(storage_dtype) // 8) */
    st->row_bytes = ctx->block_k * (rocke_i_type_bits(ctx->storage_dtype) / 8);
    {
        int o = 0;
        int elem = rocke_i_type_bits(ctx->storage_dtype) / 8;
        for(j = 0; j < st->S; ++j)
        {
            st->offs_a[j] = o;
            o += ctx->has_mn_a ? rocke_gemm_mn_stage_bytes(&ctx->mn_lay_a)
                 : ctx->rilv   ? (ctx->block_m / 8) * ctx->rilv_cols * elem
                               : ctx->block_m * st->row_bytes;
        }
        for(j = 0; j < st->S; ++j)
        {
            st->offs_b[j] = o;
            o += ctx->has_mn_b ? rocke_gemm_mn_stage_bytes(&ctx->mn_lay_b)
                 : ctx->rilv   ? (ctx->block_n / 8) * ctx->rilv_cols * elem
                               : ctx->block_n * st->row_bytes;
        }
    }
    /* MN-contiguous operand fragments: ONE lane address per (operand, stage)
     * plus an immediate; a stage the pool places at >= 64 KiB folds that
     * multiple into the opaque lane address */
    for(int o = 0; o < 2; ++o)
    {
        bool has = o == 0 ? ctx->has_mn_a : ctx->has_mn_b;
        if(!has)
            continue;
        rocke_value_t* lane_e
            = rocke_gemm_mn_emit_read_lane_elems(b,
                                                 o == 0 ? &ctx->mn_lay_a : &ctx->mn_lay_b,
                                                 ctx->lane,
                                                 o == 0 ? ctx->warp_m_idx : ctx->warp_n_idx);
        for(j = 0; j < st->S; ++j)
        {
            int off = o == 0 ? st->offs_a[j] : st->offs_b[j];
            int sh = ((off / 65536) * 65536) / 2;
            rocke_value_t* v = lane_e;
            if(sh)
            {
                rocke_value_t* cs = rocke_b_const_i32(b, sh);
                v = rocke_b_add(b, lane_e, cs);
            }
            st->mn_fbase[o][j] = rocke_b_optimization_barrier(b, v);
            st->mn_fsh[o][j] = sh;
        }
    }
    if(st->lane_key && !ctx->rilv && !ctx->gett_own_lds)
    {
        int op_i;
        for(op_i = 0; op_i < 2; ++op_i)
        {
            bool is_a = op_i == 0;
            for(j = 0; j < st->S; ++j)
            {
                int sh = staged_shift_rows(st, is_a, j);
                if(sh && staged_opq_get(st, is_a, sh) == NULL)
                {
                    rocke_value_t* w_off = is_a ? st->warp_m_off : st->warp_n_off;
                    rocke_value_t* in_atom = is_a ? st->m_in_atom : st->n_in_atom;
                    rocke_value_t* s1 = rocke_b_add(b, w_off, in_atom);
                    rocke_value_t* cst = rocke_b_const_i32(b, sh);
                    rocke_value_t* s2 = rocke_b_add(b, s1, cst);
                    rocke_value_t* ob = rocke_b_optimization_barrier(b, s2);
                    if(is_a)
                    {
                        st->opq_shift_a[st->n_opq_a] = sh;
                        st->opq_a[st->n_opq_a++] = ob;
                    }
                    else
                    {
                        st->opq_shift_b[st->n_opq_b] = sh;
                        st->opq_b[st->n_opq_b++] = ob;
                    }
                }
            }
        }
    }
    if(ctx->rilv)
    {
        /* lds_row_interleave fragment addressing: LDS alloc row (8 tile rows) of
         * the wave's first row of each 8-row group, per operand and row shift */
        int ro = 0;
        st->rb = ctx->rilv_cols * (rocke_i_type_bits(ctx->storage_dtype) / 8);
        for(j = 0; j < st->S; ++j)
        {
            st->roffs_a[j] = ro;
            ro += ctx->has_mn_a ? rocke_gemm_mn_stage_bytes(&ctx->mn_lay_a)
                                : (ctx->block_m / 8) * st->rb;
        }
        for(j = 0; j < st->S; ++j)
        {
            st->roffs_b[j] = ro;
            ro += ctx->has_mn_b ? rocke_gemm_mn_stage_bytes(&ctx->mn_lay_b)
                                : (ctx->block_n / 8) * st->rb;
        }
        for(int o = 0; o < 2; ++o)
        {
            bool is_a = o == 0;
            if(is_a ? ctx->has_mn_a : ctx->has_mn_b)
                continue;
            int mf = is_a ? ctx->mfmas_m : ctx->mfmas_n;
            rocke_value_t* w_off = is_a ? st->warp_m_off : st->warp_n_off;
            rocke_value_t* in_atom = is_a ? st->m_in_atom : st->n_in_atom;
            rocke_value_t* c8 = rocke_b_const_i32(b, 8);
            rocke_value_t* dv = rocke_b_div(b, w_off, c8);
            rocke_value_t* cm = rocke_b_const_i32(b, mf / 8);
            rocke_value_t* mu = rocke_b_mul(b, in_atom, cm);
            rocke_value_t* lr8 = rocke_b_add(b, dv, mu);
            st->n_rbase[o] = 0;
            for(j = 0; j < st->S; ++j)
            {
                int sh = staged_rsh(st, is_a, j);
                if(staged_rbase_get(st, is_a, sh) != NULL)
                    continue;
                rocke_value_t* v = lr8;
                if(sh)
                {
                    rocke_value_t* cs = rocke_b_const_i32(b, sh);
                    rocke_value_t* ad = rocke_b_add(b, lr8, cs);
                    v = rocke_b_optimization_barrier(b, ad);
                }
                st->rbase_shift[o][st->n_rbase[o]] = sh;
                st->rbase[o][st->n_rbase[o]++] = v;
            }
        }
    }
    st->n_mfma_tile = ctx->k_atoms * ctx->mfmas_m * ctx->mfmas_n;

    /* driver */
    {
        rocke_value_t* sb = rocke_b_sub(b, st->k_up, ctx->k_lo);
        rocke_value_t* dv = rocke_b_div(b, sb, ctx->c_block_k);
        st->T = rocke_b_to_sgpr_u32(b, dv);
    }
    /* kloop_unroll: U tiles per main-loop trip */
    st->U = st->S * (spec->trait.kloop_unroll > 1 ? spec->trait.kloop_unroll : 1);
    if(spec->trait.hb_sched)
        rocke_gemm_hb_slots(spec, &st->hb_rel, &st->hb_acq);
    st->hb_shift = 0;
    {
        rocke_value_t* cs1 = rocke_b_const_i32(b, st->U);
        rocke_value_t* dv = rocke_b_div(b, st->T, cs1);
        rocke_value_t* cs2 = rocke_b_const_i32(b, st->U);
        st->n_main = rocke_b_mul(b, dv, cs2);
    }
    st->n_pro = st->instream ? st->S : st->S - 1;

    if(!st->pers)
    {
        staged_prologue(st, NULL, NULL, NULL, NULL);
        staged_kloop(st, ctx->acc_inits, NULL, "", ctx->for_results, NULL, NULL, NULL);
        ctx->num_for_results = ctx->num_accs;
        ctx->staged_persistent_done = false;
        return;
    }

    /* persistent body */
    {
        rocke_value_t* n_pid_m;
        rocke_value_t* n_pid_n;
        rocke_value_t* total;
        rocke_value_t* wg;
        rocke_value_t* c_p;
        rocke_value_t* mine;
        rocke_value_t* first;
        rocke_value_t* bm0;
        rocke_value_t* bn0;
        rocke_value_t* t00[2 * ROCKE_GEMM_MAX_DTL_PASSES];
        rocke_value_t* hi;
        rocke_for_t pl;

        if(spec->_fused_epilogue != NULL)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "persistent_ctas does not support a fused epilogue");
            return;
        }
        {
            rocke_value_t* c1 = rocke_b_const_i32(b, ctx->block_m - 1);
            rocke_value_t* ad = rocke_b_add(b, ctx->M, c1);
            n_pid_m = rocke_b_div(b, ad, ctx->c_block_m);
        }
        {
            rocke_value_t* c1 = rocke_b_const_i32(b, ctx->block_n - 1);
            rocke_value_t* ad = rocke_b_add(b, ctx->N, c1);
            n_pid_n = rocke_b_div(b, ad, ctx->c_block_n);
        }
        total = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, n_pid_m, n_pid_n));
        {
            rocke_value_t* by = rocke_b_block_id_y(b);
            rocke_value_t* mu = rocke_b_mul(b, by, n_pid_n);
            rocke_value_t* bx = rocke_b_block_id_x(b);
            rocke_value_t* ad = rocke_b_add(b, mu, bx);
            wg = rocke_b_to_sgpr_u32(b, ad);
        }
        c_p = rocke_b_const_i32(b, st->pers);
        if(spec->trait.streamk)
        {
            staged_streamk(st, total, wg, c_p, n_pid_m, n_pid_n);
            ctx->num_for_results = 0;
            ctx->staged_persistent_done = true;
            return;
        }
        {
            rocke_value_t* l1 = rocke_b_cmp_lt(b, wg, c_p);
            rocke_value_t* l2 = rocke_b_cmp_lt(b, wg, total);
            mine = rocke_b_land(b, l1, l2);
        }
        {
            rocke_value_t* lt = rocke_b_cmp_lt(b, wg, total);
            rocke_value_t* sel = rocke_b_select(b, lt, wg, ctx->c0);
            first = rocke_b_to_sgpr_u32(b, sel);
        }
        staged_tile_offs(st, first, n_pid_m, n_pid_n, &bm0, &bn0, t00);
        staged_prologue(st, t00, mine, NULL, NULL);
        hi = rocke_b_select(b, mine, total, wg);
        pl = rocke_b_scf_for(b, wg, hi, c_p, "ptile");
        rocke_b_region_enter(b, pl.body);
        {
            rocke_value_t* bm;
            rocke_value_t* bn;
            rocke_value_t* t0[2 * ROCKE_GEMM_MAX_DTL_PASSES];
            rocke_value_t* acc[ROCKE_GEMM_MAX_ACCS];
            rocke_value_t* tnext;
            rocke_value_t* has_next;
            rocke_value_t* bm1;
            rocke_value_t* bn1;
            rocke_value_t* t01[2 * ROCKE_GEMM_MAX_DTL_PASSES];
            staged_tile_offs(st, pl.iv, n_pid_m, n_pid_n, &bm, &bn, t0);
            staged_kloop(st, ctx->acc_inits, t0, "p", acc, NULL, NULL, NULL);
            tnext = rocke_b_add(b, pl.iv, c_p);
            has_next = rocke_b_cmp_lt(b, tnext, total);
            {
                rocke_value_t* sel = rocke_b_select(b, has_next, tnext, pl.iv);
                staged_tile_offs(st, sel, n_pid_m, n_pid_n, &bm1, &bn1, t01);
            }
            rocke_b_s_waitcnt(b, -1, 0, -1);
            rocke_b_s_barrier_bare(b);
            staged_prologue(st, t01, has_next, NULL, NULL);
            rocke_gemm_ep_default(ctx, acc, ctx->num_accs, bm, bn, NULL, NULL, false);
        }
        rocke_b_region_leave(b);
        ctx->num_for_results = 0;
        ctx->staged_persistent_done = true;
    }
}
