// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gfx950_attention_tiled_3d_gfx950_attention_tiled_3d_reduce.c --
 * C99 port of the arch-neutral REDUCE kernel of
 * rocke/instances/gfx950/attention_tiled_3d.py:
 *   build_unified_attention_reduce_tiled   lines 985-1164
 *
 * Implements the reduce-kernel phase functions declared in
 * rocke/instance_gfx950_attention_tiled_3d_internal.h:
 *   rocke_gfx950_attention_tiled_3d_reduce_declare_and_prologue (1014-1080)
 *   rocke_gfx950_attention_tiled_3d_reduce_max_pass             (1082-1105)
 *   rocke_gfx950_attention_tiled_3d_reduce_combine_pass         (1107-1132)
 *   rocke_gfx950_attention_tiled_3d_reduce_normalize_pass       (1134-1162)
 *
 * Pure f32 load / exp2 / store; no MFMA, no async DMA. wave64_reduce_max /
 * wave64_reduce_sum come from helper_helper_rocke.helpers.attention.h. The
 * builder-call sequence is a byte-identical translation of the Python span
 * (which is itself byte-for-byte the same as the gfx942 reduce).
 *
 * Peers (segment-kernel phases, ctx init, config_from_spec) live in sibling
 * translation units and are called only via the internal header. This file
 * edits no headers and implements only its scope.
 */

#include <math.h> /* INFINITY */
#include <stdio.h> /* snprintf  */
#include <string.h>

#include "rocke/instance_gfx950_attention_tiled_3d_internal.h"
#include "rocke/instance_lse_store_internal.h"

/* ============================================================ *
 * Per-slot caches shared between reduce_max_pass and reduce_combine_pass.
 *
 * The internal header notes the body .c owns the per-slot caches; ctx only
 * exposes the cross-pass overall_max / overall_expsum / inv_l. The driver runs
 * the passes once, in order, within this single translation unit, so file-scope
 * pointers (arena-allocated, sized by cfg.SEG_PER_LANE) carry the Python
 * seg_idx_of / seg_max_cache / seg_l_cache lists between the two passes.
 *
 * Python tuple (sv, in_rng, sv_safe): in_rng == NULL encodes the Python `None`
 * (the whole lane slot is in range, no guard needed).
 * ============================================================ */
static rocke_value_t** s_seg_sv = NULL; /* sv      per lane slot              */
static rocke_value_t** s_seg_in_rng = NULL; /* in_rng  per lane slot (NULL=None)  */
static rocke_value_t** s_seg_sv_safe = NULL; /* sv_safe per lane slot              */
static rocke_value_t** s_seg_max = NULL; /* seg_max_cache per lane slot        */
static rocke_value_t** s_seg_l = NULL; /* seg_l_cache   per lane slot        */
static int s_seg_slots = 0; /* SEG_PER_LANE captured by pass 1    */

/* ============================================================ *
 * Local descriptor offset helpers (Python `idx, _ = desc.offset(...)` drops
 * the validity). Return NULL on a sticky builder error (no-op propagation).
 * ============================================================ */

static rocke_value_t* rocke__red_ml_offset(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                           rocke_value_t* token,
                                           rocke_value_t* head,
                                           rocke_value_t* seg)
{
    const char* in_names[3] = {"token", "head", "seg"};
    rocke_value_t* in_values[3];
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    in_values[0] = token;
    in_values[1] = head;
    in_values[2] = seg;
    if(!rocke_transforms_descriptor_offset(
           ctx->b, ctx->ml_desc_red, in_names, in_values, 3, &off, &valid))
    {
        return NULL;
    }
    return off;
}

static rocke_value_t* rocke__red_seg_acc_offset(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                                rocke_value_t* token,
                                                rocke_value_t* head,
                                                rocke_value_t* seg,
                                                rocke_value_t* dim)
{
    const char* in_names[4] = {"token", "head", "seg", "dim"};
    rocke_value_t* in_values[4];
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    in_values[0] = token;
    in_values[1] = head;
    in_values[2] = seg;
    in_values[3] = dim;
    if(!rocke_transforms_descriptor_offset(
           ctx->b, ctx->seg_acc_desc_red, in_names, in_values, 4, &off, &valid))
    {
        return NULL;
    }
    return off;
}

static rocke_value_t* rocke__red_out_offset(rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx,
                                            rocke_value_t* token,
                                            rocke_value_t* head,
                                            rocke_value_t* dim)
{
    const char* in_names[3] = {"token", "head", "dim"};
    rocke_value_t* in_values[3];
    rocke_value_t* off = NULL;
    rocke_value_t* valid = NULL;
    in_values[0] = token;
    in_values[1] = head;
    in_values[2] = dim;
    if(!rocke_transforms_descriptor_offset(
           ctx->b, ctx->out_desc_red, in_names, in_values, 3, &off, &valid))
    {
        return NULL;
    }
    return off;
}

/* ============================================================ *
 * reduce_declare_and_prologue (Python lines 1014-1080).
 *
 * Declares the 5 reduce params (out / segm_output / segm_max / segm_expsum /
 * seq_lens) in load-bearing ABI order, the grid ids + tid, the neg_inf/zero_f
 * SSA constants, the three descriptors (segm_ml / segm_output / out), base_ml,
 * and the factor_lds smem alloc. Also stamps the kernel attrs
 * (max_workgroup_size, optional waves_per_eu, lines 1015-1017). The heavy
 * lifting (cfg derivation + the HALFS_PER_THREAD*THREADS == HD assert) is done
 * by the peer rocke_gfx950_attn_tiled_3d_reduce_config_from_spec; this threads it
 * into the ctx.
 * ============================================================ */
void rocke_gfx950_attention_tiled_3d_reduce_declare_and_prologue(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_unified_attention_reduce_tiled_spec_t* spec = ctx->reduce_spec;
    const rocke_gfx950_attn_tiled_3d_config_t* cfg = &ctx->cfg;
    rocke_param_opts_t opts;

    int NUM_SEG = cfg->NUM_SEG;
    int HD = cfg->HD;

    rocke_value_t* zero_i32;

    /* ---- kernel attrs (lines 1015-1017) ---- */
    if(b != NULL && b->kernel != NULL)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", cfg->THREADS);
        if(spec != NULL && spec->has_waves_per_eu)
        {
            rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
        }
    }

    /* ---- params (lines 1019-1027, load-bearing ABI order) ---- */

    /* output_ptr : ptr<dtype, global>, noalias, writeonly, align=16 */
    memset(&opts, 0, sizeof(opts));
    opts.noalias = true;
    opts.noalias_set = true;
    opts.writeonly = true;
    opts.writeonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    ctx->out = rocke_b_param(b, "output_ptr", rocke_ptr_type(b, ctx->cfg.dtype, "global"), &opts);

    /* segm_output_ptr : ptr<f32, global>, readonly, align=16 */
    memset(&opts, 0, sizeof(opts));
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 16;
    opts.align_set = true;
    ctx->seg_out
        = rocke_b_param(b, "segm_output_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts);

    /* segm_max_ptr : ptr<f32, global>, readonly, align=4 */
    memset(&opts, 0, sizeof(opts));
    opts.readonly = true;
    opts.readonly_set = true;
    opts.align = 4;
    opts.align_set = true;
    ctx->seg_max
        = rocke_b_param(b, "segm_max_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts);

    /* segm_expsum_ptr : ptr<f32, global>, readonly, align=4 */
    ctx->seg_l
        = rocke_b_param(b, "segm_expsum_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts);

    /* seq_lens_ptr : ptr<i32, global>, readonly, align=4 (unused in body) */
    ctx->red_seq_lens
        = rocke_b_param(b, "seq_lens_ptr", rocke_ptr_type(b, rocke_i32(), "global"), &opts);

    /* RUNTIME_KERNARG_FIELDS : the query head count */
    ctx->num_qh_p = rocke_b_param(b, "num_query_heads", rocke_i32(), NULL);

    /* lse_ptr : ptr<f32, global>, noalias, writeonly, align=4 (emit_lse only) */
    ctx->red_lse = NULL;
    if(spec != NULL && spec->emit_lse)
    {
        memset(&opts, 0, sizeof(opts));
        opts.noalias = true;
        opts.noalias_set = true;
        opts.writeonly = true;
        opts.writeonly_set = true;
        opts.align = 4;
        opts.align_set = true;
        ctx->red_lse = rocke_b_param(b, "lse_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts);
    }

    /* ---- grid ids + thread (lines 1029-1031) ---- */
    ctx->q_token = rocke_b_block_id_x(b);
    ctx->q_head = rocke_b_block_id_y(b);
    ctx->tid = rocke_b_thread_id_x(b);

    /* ---- SSA constants (lines 1033-1034) ---- */
    ctx->neg_inf = rocke_b_const_f32(b, -INFINITY);
    ctx->zero_f = rocke_b_const_f32(b, 0.0);

    /* ---- descriptors (lines 1042-1056) ----
     * The head count is a kernarg, so each token stride is too. */
    {
        static const char* const ml_coords[3] = {"token", "head", "seg"};
        rocke_value_t* ml_dyn[3]
            = {rocke_b_mul(b, ctx->num_qh_p, rocke_b_const_i32(b, NUM_SEG)), NULL, NULL};
        const int ml_static[3] = {1, NUM_SEG, 1};
        ctx->ml_desc_red = rocke_tensor_descriptor_naive_dynamic_mixed(
            b, "segm_ml", ml_coords, 3, ml_dyn, ml_static);
    }
    ctx->seg_acc_desc_red = NULL;
    ctx->out_desc_red = NULL;
    if(!(spec != NULL && spec->use_scalar_reduce))
    {
        {
            static const char* const sa_coords[4] = {"token", "head", "seg", "dim"};
            rocke_value_t* sa_dyn[4]
                = {rocke_b_mul(b, ctx->num_qh_p, rocke_b_const_i32(b, NUM_SEG * HD)),
                   NULL,
                   NULL,
                   NULL};
            const int sa_static[4] = {1, NUM_SEG * HD, HD, 1};
            ctx->seg_acc_desc_red = rocke_tensor_descriptor_naive_dynamic_mixed(
                b, "segm_output", sa_coords, 4, sa_dyn, sa_static);
        }
        {
            static const char* const out_coords[3] = {"token", "head", "dim"};
            rocke_value_t* out_dyn[3]
                = {rocke_b_mul(b, ctx->num_qh_p, rocke_b_const_i32(b, HD)), NULL, NULL};
            const int out_static[3] = {1, HD, 1};
            ctx->out_desc_red = rocke_tensor_descriptor_naive_dynamic_mixed(
                b, "out", out_coords, 3, out_dyn, out_static);
        }
    }

    /* ---- base_ml = ml_desc_red.offset(token=q_token, head=q_head, seg=0) ----
     * (line 1061) */
    zero_i32 = rocke_b_const_i32(b, 0);
    ctx->base_ml = rocke__red_ml_offset(ctx, ctx->q_token, ctx->q_head, zero_i32);

    /* ---- factor_lds = smem_alloc_f32([NUM_SEG]) unless readlane-factored ---- */
    ctx->use_readlane_factor = (spec != NULL && spec->use_scalar_reduce && cfg->SEG_PER_LANE == 1);
    ctx->factor_reg = NULL;
    if(ctx->use_readlane_factor)
    {
        ctx->factor_lds = NULL;
    }
    else
    {
        int factor_shape[1] = {NUM_SEG};
        ctx->factor_lds = rocke_b_smem_alloc_f32(b, factor_shape, 1, "seg_factor");
    }
}

/* ============================================================ *
 * pass 1: per-lane partial max over the owned segments (lines 1082-1105).
 *
 *   local_max = neg_inf
 *   for j in range(SEG_PER_LANE):
 *       sv = add(const_i32(j*THREADS), tid)
 *       in_rng = None if (j*THREADS+THREADS) <= NUM_SEG
 *                else cmp_lt(sv, const_i32(NUM_SEG))
 *       sv_safe = sv if in_rng is None else select(in_rng, sv, const_i32(0))
 *       idx = add(base_ml, sv_safe)
 *       ms = global_load_f32(seg_max, idx)
 *       ls = global_load_f32(seg_l,   idx)
 *       if in_rng is not None:
 *           ms = select(in_rng, ms, neg_inf)
 *           ls = select(in_rng, ls, zero_f)
 *       ms = select(fcmp("ogt", ls, zero_f), ms, neg_inf)   # empty segment -> -inf
 *       cache (sv, in_rng, sv_safe), ms, ls
 *       local_max = fmax(local_max, ms)
 *   overall_max = _wave64_reduce_max(local_max)
 * ============================================================ */
void rocke_gfx950_attention_tiled_3d_reduce_max_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_gfx950_attn_tiled_3d_config_t* cfg = &ctx->cfg;
    int THREADS = cfg->THREADS;
    int NUM_SEG = cfg->NUM_SEG;
    int SEG_PER_LANE = cfg->SEG_PER_LANE;
    rocke_value_t* local_max;
    int j;

    /* Allocate the cross-pass per-slot caches (arena-owned). */
    s_seg_slots = SEG_PER_LANE;
    if(b != NULL && SEG_PER_LANE > 0)
    {
        size_t n = (size_t)SEG_PER_LANE * sizeof(rocke_value_t*);
        s_seg_sv = (rocke_value_t**)rocke_arena_calloc(&b->arena, n);
        s_seg_in_rng = (rocke_value_t**)rocke_arena_calloc(&b->arena, n);
        s_seg_sv_safe = (rocke_value_t**)rocke_arena_calloc(&b->arena, n);
        s_seg_max = (rocke_value_t**)rocke_arena_calloc(&b->arena, n);
        s_seg_l = (rocke_value_t**)rocke_arena_calloc(&b->arena, n);
    }

    local_max = ctx->neg_inf;

    for(j = 0; j < SEG_PER_LANE; ++j)
    {
        rocke_value_t* sv;
        rocke_value_t* in_rng;
        rocke_value_t* sv_safe;
        rocke_value_t* idx;
        rocke_value_t* ms;
        rocke_value_t* ls;
        rocke_value_t* has_mass;

        sv = rocke_b_add(b, rocke_b_const_i32(b, (int64_t)j * THREADS), ctx->tid);

        if((j * THREADS + THREADS) <= NUM_SEG)
        {
            in_rng = NULL;
        }
        else
        {
            in_rng = rocke_b_cmp_lt(b, sv, rocke_b_const_i32(b, NUM_SEG));
        }

        if(in_rng == NULL)
        {
            sv_safe = sv;
        }
        else
        {
            sv_safe = rocke_b_select(b, in_rng, sv, rocke_b_const_i32(b, 0));
        }

        idx = rocke_b_add(b, ctx->base_ml, sv_safe);
        ms = rocke_b_global_load_f32(b, ctx->seg_max, idx, 0);
        ls = rocke_b_global_load_f32(b, ctx->seg_l, idx, 0);

        if(in_rng != NULL)
        {
            ms = rocke_b_select(b, in_rng, ms, ctx->neg_inf);
            ls = rocke_b_select(b, in_rng, ls, ctx->zero_f);
        }

        /* A segment whose tiles were all masked for this row stores max=0 with
         * sum=0. Its max carries no mass, so it must not set overall_max (it
         * would underflow every real segment's factor) nor get a factor in
         * pass 2: treat it as -inf. fcmp is emitted before select, as in Python. */
        has_mass = rocke_b_fcmp(b, "ogt", ls, ctx->zero_f);
        ms = rocke_b_select(b, has_mass, ms, ctx->neg_inf);

        if(s_seg_sv != NULL)
        {
            s_seg_sv[j] = sv;
            s_seg_in_rng[j] = in_rng;
            s_seg_sv_safe[j] = sv_safe;
            s_seg_max[j] = ms;
            s_seg_l[j] = ls;
        }

        local_max = rocke_b_fmax(b, local_max, ms);
    }

    ctx->overall_max = rocke_wave64_reduce_max(b, local_max);
}

/* ============================================================ *
 * pass 2: per-lane partial expsum + cache per-segment factor.
 *
 * When ctx->use_readlane_factor is true (use_scalar_reduce && SEG_PER_LANE == 1),
 * the factor stays in ctx->factor_reg (1 VGPR per lane) and factor_lds + sync()
 * are skipped; otherwise factors are stored to factor_lds and published by sync().
 * ============================================================ */
void rocke_gfx950_attention_tiled_3d_reduce_combine_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* local_den;
    rocke_value_t* safe_expsum;
    int j;

    local_den = ctx->zero_f;

    for(j = 0; j < s_seg_slots; ++j)
    {
        rocke_value_t* sv;
        rocke_value_t* in_rng;
        rocke_value_t* sv_safe;
        rocke_value_t* ms;
        rocke_value_t* ls;
        rocke_value_t* ms_finite;
        rocke_value_t* factor_raw;
        rocke_value_t* factor;

        sv = s_seg_sv ? s_seg_sv[j] : NULL;
        in_rng = s_seg_in_rng ? s_seg_in_rng[j] : NULL;
        sv_safe = s_seg_sv_safe ? s_seg_sv_safe[j] : NULL;
        ms = s_seg_max ? s_seg_max[j] : NULL;
        ls = s_seg_l ? s_seg_l[j] : NULL;

        ms_finite = rocke_b_fcmp(b, "ogt", ms, ctx->neg_inf);
        factor_raw = rocke_b_exp2_fast(b, rocke_b_fsub(b, ms, ctx->overall_max));
        factor = rocke_b_select(b, ms_finite, factor_raw, ctx->zero_f);

        local_den = rocke_b_fadd(b, local_den, rocke_b_fmul(b, ls, factor));

        if(ctx->use_readlane_factor)
        {
            ctx->factor_reg = factor;
        }
        else if(in_rng == NULL)
        {
            rocke_value_t* indices[1];
            indices[0] = sv_safe;
            rocke_b_smem_store_vN_f32(b, ctx->factor_lds, indices, 1, factor, 1);
        }
        else
        {
            rocke_if_t guard = rocke_b_scf_if(b, in_rng);
            rocke_b_region_enter(b, guard.then_region);
            {
                rocke_value_t* indices[1];
                indices[0] = sv;
                rocke_b_smem_store_vN_f32(b, ctx->factor_lds, indices, 1, factor, 1);
            }
            rocke_b_region_leave(b);
        }
    }

    ctx->overall_expsum = rocke_wave64_reduce_sum(b, local_den);
    safe_expsum = rocke_b_fcmp(b, "oeq", ctx->overall_expsum, ctx->zero_f);
    ctx->inv_l = rocke_b_select(b, safe_expsum, ctx->zero_f, rocke_b_rcp(b, ctx->overall_expsum));

    if(!ctx->use_readlane_factor)
    {
        rocke_b_sync(b);
    }
}

/* ============================================================ *
 * pass 3: per-element reduce + normalize + write.
 *
 * Default path walks each li in [0, HALFS_PER_THREAD) with an scf.for over
 * NUM_SEG reading factor_lds and seg_acc_desc_red. When spec->use_scalar_reduce
 * is true, hoists wave-uniform seg_base_ptr/seg_rsrc and out_base_ptr to SGPRs,
 * reads factors via readlane (or factor_lds + to_sgpr_u32 when NUM_SEG > 64),
 * and chunks accumulators in pairs when NUM_SEG * HALFS_PER_THREAD > 128 and
 * HALFS_PER_THREAD > 2.
 * ============================================================ */
void rocke_gfx950_attention_tiled_3d_reduce_normalize_pass(
    rocke_gfx950_attention_tiled_3d_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_gfx950_attn_tiled_3d_config_t* cfg = &ctx->cfg;
    int THREADS = cfg->THREADS;
    int NUM_SEG = cfg->NUM_SEG;
    int HALFS_PER_THREAD = cfg->HALFS_PER_THREAD;
    int li;

    if(ctx->reduce_spec != NULL && ctx->reduce_spec->use_scalar_reduce)
    {
        int HD = cfg->HD;
        int raw_page_segs = (4096 / (HD * 4) > 1) ? (4096 / (HD * 4)) : 1;
        int page_segs = 1;
        int page_bytes;
        int acc_chunk;
        int chunk_idx = 0;
        int li_base;
        rocke_value_t* seg_slice_idx64;
        rocke_value_t* seg_slice_bytes;
        rocke_value_t* seg_base_ptr;
        rocke_value_t* seg_rsrc;
        rocke_value_t* tid_b;
        rocke_value_t* out_slice_bytes;
        rocke_value_t* out_base_ptr;

        while((page_segs << 1) <= raw_page_segs)
        {
            page_segs <<= 1;
        }
        page_bytes = page_segs * HD * 4;

        {
            rocke_value_t* q_token64 = rocke_b_zext(b, ctx->q_token, rocke_i64());
            rocke_value_t* num_qh64 = rocke_b_zext(b, ctx->num_qh_p, rocke_i64());
            rocke_value_t* slice_row64 = rocke_b_mul(b, q_token64, num_qh64);
            rocke_value_t* q_head64 = rocke_b_zext(b, ctx->q_head, rocke_i64());
            seg_slice_idx64 = rocke_b_add(b, slice_row64, q_head64);
        }
        {
            rocke_value_t* stride64 = rocke_b_const_i64(b, (int64_t)NUM_SEG * HD * 4);
            seg_slice_bytes = rocke_b_mul(b, seg_slice_idx64, stride64);
        }
        seg_base_ptr = rocke_b_global_ptr_add(b, ctx->seg_out, seg_slice_bytes);
        {
            rocke_value_t* span_i32 = rocke_b_const_i32(b, (int64_t)NUM_SEG * HD * 4);
            seg_rsrc = rocke_b_buffer_rsrc(b, seg_base_ptr, span_i32);
        }
        tid_b = rocke_b_mul(b, ctx->tid, rocke_b_const_i32(b, 4));
        {
            rocke_value_t* stride64 = rocke_b_const_i64(b, (int64_t)HD * 2);
            out_slice_bytes = rocke_b_mul(b, seg_slice_idx64, stride64);
        }
        out_base_ptr = rocke_b_global_ptr_add(b, ctx->out, out_slice_bytes);

        acc_chunk
            = (NUM_SEG * HALFS_PER_THREAD > 128 && HALFS_PER_THREAD > 2) ? 2 : HALFS_PER_THREAD;
        for(li_base = 0; li_base < HALFS_PER_THREAD; li_base += acc_chunk, ++chunk_idx)
        {
            int li_end = (li_base + acc_chunk < HALFS_PER_THREAD) ? (li_base + acc_chunk)
                                                                  : HALFS_PER_THREAD;
            int chunk_len = li_end - li_base;
            rocke_iter_arg_t* iter_args = (rocke_iter_arg_t*)rocke_arena_calloc(
                &b->arena, (size_t)chunk_len * sizeof(*iter_args));
            rocke_value_t** yields = (rocke_value_t**)rocke_arena_calloc(
                &b->arena, (size_t)chunk_len * sizeof(*yields));
            char ivname[32];
            rocke_for_t acc_loop;
            int k;

            for(k = 0; k < chunk_len; ++k)
            {
                char acbuf[32];
                snprintf(acbuf, sizeof(acbuf), "ac%d", li_base + k);
                iter_args[k].name = rocke_arena_strdup(&b->arena, acbuf);
                iter_args[k].init = ctx->zero_f;
            }
            if(acc_chunk == HALFS_PER_THREAD)
            {
                snprintf(ivname, sizeof(ivname), "s_acc");
            }
            else
            {
                snprintf(ivname, sizeof(ivname), "s_acc%d", chunk_idx);
            }

            {
                rocke_value_t* acc_lb = rocke_b_const_i32(b, 0);
                rocke_value_t* acc_ub = rocke_b_const_i32(b, NUM_SEG);
                rocke_value_t* acc_step = rocke_b_const_i32(b, 1);
                acc_loop = rocke_b_scf_for_iter(
                    b, acc_lb, acc_ub, acc_step, iter_args, (size_t)chunk_len, ivname, false, true);
            }

            rocke_b_region_enter(b, acc_loop.body);
            {
                rocke_value_t* sv = acc_loop.iv;
                rocke_value_t* factor_s;
                rocke_value_t* sv_page;
                rocke_value_t* sv_rem;
                rocke_value_t* soff;
                rocke_value_t* seg_rem_b;

                if(ctx->use_readlane_factor)
                {
                    factor_s = rocke_b_readlane(b, ctx->factor_reg, sv);
                }
                else
                {
                    rocke_value_t* indices[1];
                    rocke_value_t* factor;
                    rocke_value_t* f0;
                    rocke_value_t* fi32;
                    rocke_value_t* fs32;
                    indices[0] = sv;
                    factor = rocke_b_smem_load_vN_f32(b, ctx->factor_lds, indices, 1, 1);
                    f0 = rocke_b_vec_extract(b, factor, 0);
                    fi32 = rocke_b_bitcast(b, f0, rocke_i32());
                    fs32 = rocke_b_to_sgpr_u32(b, fi32);
                    factor_s = rocke_b_bitcast(b, fs32, rocke_f32());
                }

                sv_page = rocke_b_div(b, sv, rocke_b_const_i32(b, page_segs));
                sv_rem = rocke_b_mod(b, sv, rocke_b_const_i32(b, page_segs));
                soff = rocke_b_mul(b, sv_page, rocke_b_const_i32(b, page_bytes));
                seg_rem_b = rocke_b_mul(b, sv_rem, rocke_b_const_i32(b, (int64_t)HD * 4));

                for(k = 0; k < chunk_len; ++k)
                {
                    int cur_li = li_base + k;
                    rocke_value_t* ac = acc_loop.iter_vars ? acc_loop.iter_vars[k] : NULL;
                    rocke_value_t* li_off = rocke_b_const_i32(b, (int64_t)cur_li * THREADS * 4);
                    rocke_value_t* voff = rocke_b_add(b, tid_b, rocke_b_add(b, seg_rem_b, li_off));
                    rocke_value_t* ov = rocke_b_buffer_load(b, seg_rsrc, voff, soff, rocke_f32());
                    rocke_value_t* prod = rocke_b_fmul(b, ov, factor_s);
                    yields[k] = rocke_b_fadd(b, ac, prod);
                }
                rocke_b_scf_yield(b, yields, (size_t)chunk_len);
            }
            rocke_b_region_leave(b);

            for(k = 0; k < chunk_len; ++k)
            {
                int cur_li = li_base + k;
                rocke_value_t* d_li = rocke_b_const_i32(b, cur_li);
                rocke_value_t* d_thr = rocke_b_const_i32(b, THREADS);
                rocke_value_t* d = rocke_b_add(b, rocke_b_mul(b, d_li, d_thr), ctx->tid);
                rocke_value_t* res = (acc_loop.op != NULL && acc_loop.op->num_results > k)
                                         ? acc_loop.op->results[k]
                                         : NULL;
                rocke_value_t* scalar_out_f32 = rocke_b_fmul(b, res, ctx->inv_l);
                rocke_value_t* scalar_out = rocke_b_cast_f32_to(b, scalar_out_f32, ctx->cfg.dtype);
                rocke_b_global_store(b, out_base_ptr, d, scalar_out, 2);
            }
        }
    }
    else
    {
        for(li = 0; li < HALFS_PER_THREAD; ++li)
        {
            rocke_value_t* d;
            rocke_for_t acc_loop;
            rocke_iter_arg_t iter_args[1];
            char acname[32];
            char ivname[32];
            rocke_value_t* scalar_out_f32;
            rocke_value_t* scalar_out;
            rocke_value_t* out_idx;

            {
                rocke_value_t* d_li = rocke_b_const_i32(b, li);
                rocke_value_t* d_thr = rocke_b_const_i32(b, THREADS);
                d = rocke_b_add(b, rocke_b_mul(b, d_li, d_thr), ctx->tid);
            }

            snprintf(acname, sizeof(acname), "ac%d", li);
            snprintf(ivname, sizeof(ivname), "s_acc%d", li);

            iter_args[0].name = acname;
            iter_args[0].init = ctx->zero_f;

            {
                rocke_value_t* acc_lb = rocke_b_const_i32(b, 0);
                rocke_value_t* acc_ub = rocke_b_const_i32(b, NUM_SEG);
                rocke_value_t* acc_step = rocke_b_const_i32(b, 1);
                acc_loop = rocke_b_scf_for_iter(
                    b, acc_lb, acc_ub, acc_step, iter_args, 1, ivname, false, true);
            }

            rocke_b_region_enter(b, acc_loop.body);
            {
                rocke_value_t* sv = acc_loop.iv;
                rocke_value_t* ac = acc_loop.iter_vars ? acc_loop.iter_vars[0] : NULL;
                rocke_value_t* factor;
                rocke_value_t* factor_s;
                rocke_value_t* idx_acc;
                rocke_value_t* ov;
                rocke_value_t* indices[1];
                rocke_value_t* yields[1];

                indices[0] = sv;
                factor = rocke_b_smem_load_vN_f32(b, ctx->factor_lds, indices, 1, 1);
                factor_s = rocke_b_vec_extract(b, factor, 0);

                idx_acc = rocke__red_seg_acc_offset(ctx, ctx->q_token, ctx->q_head, sv, d);
                ov = rocke_b_global_load_f32(b, ctx->seg_out, idx_acc, 0);

                yields[0] = rocke_b_fadd(b, ac, rocke_b_fmul(b, ov, factor_s));
                rocke_b_scf_yield(b, yields, 1);
            }
            rocke_b_region_leave(b);

            scalar_out_f32 = rocke_b_fmul(b,
                                          (acc_loop.op != NULL && acc_loop.op->num_results >= 1)
                                              ? acc_loop.op->results[0]
                                              : NULL,
                                          ctx->inv_l);
            scalar_out = rocke_b_cast_f32_to(b, scalar_out_f32, ctx->cfg.dtype);

            out_idx = rocke__red_out_offset(ctx, ctx->q_token, ctx->q_head, d);
            rocke_b_global_store(b, ctx->out, out_idx, scalar_out, 2);
        }
    }
    /* emit_lse: every lane holds the same butterfly-reduced overall_max/expsum,
     * so lane 0 writes. overall_max is in log2 units; lse_store converts to
     * natural log and writes -inf for a row with no mass (sum 0); a NaN sum
     * keeps NaN, as O does (!(l == 0), never l > 0). One builder call per
     * statement, in Python order. */
    if(ctx->reduce_spec != NULL && ctx->reduce_spec->emit_lse)
    {
        rocke_value_t* c0 = rocke_b_const_i32(b, 0);
        rocke_value_t* is_writer = rocke_b_cmp_eq(b, ctx->tid, c0);
        rocke_if_t guard = rocke_b_scf_if(b, is_writer);
        rocke_b_region_enter(b, guard.then_region);
        {
            rocke_value_t* nqh = ctx->num_qh_p;
            rocke_value_t* row = rocke_b_mul(b, ctx->q_token, nqh);
            rocke_value_t* lse_index = rocke_b_add(b, row, ctx->q_head);
            rocke_value_t* has_mass = rocke_lse_row_has_mass(b, ctx->overall_expsum);
            rocke_lse_store(
                b, ctx->red_lse, lse_index, ctx->overall_max, ctx->overall_expsum, has_mass);
        }
        rocke_b_region_leave(b);
    }
}
