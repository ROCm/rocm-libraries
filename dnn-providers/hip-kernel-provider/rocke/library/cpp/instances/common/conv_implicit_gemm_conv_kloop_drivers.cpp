// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_implicit_gemm_conv_kloop_drivers.c -- C99 port of the three
 * K-loop drivers of build_implicit_gemm_conv
 * (rocke/instances/common/conv_implicit_gemm.py, lines 1276-1347).
 *
 * Each driver sequences the per-K-tile load + compute phases and writes the
 * final-tile accumulators into ctx->final_accs / ctx->num_final_accs, which the
 * epilogue phase then reads. Exactly one driver is called per build, chosen by
 * the public driver as Python does:
 *   spec.unroll_k          -> rocke_conv_emit_kloop_unroll
 *   else not async_dma     -> rocke_conv_emit_kloop_simple
 *   else (async_dma)       -> rocke_conv_emit_kloop_async
 *
 * The builder-call sequence here is byte-identical to the Python source span.
 * Phase functions (emit_load_phase / emit_mfma_phase) are peers reached through
 * the internal header; this TU touches only ctx + the builder it carries.
 */
#include <cstdio> /* snprintf */
#include <cstring> /* strcmp */

#include "rocke/helper_rocke.helpers.mfma_gemm_inner.h" /* rocke_decode_mfma_lanes */
#include "rocke/helper_rocke.helpers.pipeline.h"
#include "rocke/instance_conv_implicit_gemm_internal.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* ----- shared small helper: copy a working acc array into ctx->final_accs ----
 * Python sets `final_accs = current_accs` (or `for_op.results`); in C the
 * drivers write the ctx slot the epilogue reads. */
/* Every driver now walks a runtime [k_lo, k_hi) range with an scf.for, so the
 * old build-time tile-offset helper (const_i32(it*block_k), plus the slice base
 * for wgrad) has no callers left: the loop induction variable *is* the offset.
 */

static void
    rocke_conv_set_final_accs(rocke_conv_build_ctx_t* ctx, rocke_value_t* const* accs, int num_accs)
{
    int i;
    ctx->num_final_accs = num_accs;
    for(i = 0; i < num_accs; ++i)
        ctx->final_accs[i] = accs[i];
}

/* Mirrors the Python ping-pong's odd-tail guard: with ctx->kloop_k_zero_fill
 * set, a prefetch offset at or past k_hi is redirected to it (a tile that
 * reads as zero), so a split-K slice with an odd tile count cannot pull in the
 * next slice's first tile. Without it the offset passes through unchanged and
 * nothing is emitted. */
static rocke_value_t* rocke_conv_kloop_guard_prefetch(rocke_conv_build_ctx_t* ctx,
                                                      rocke_value_t* k,
                                                      rocke_value_t* k_hi)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* in_slice;
    if(ctx->kloop_k_zero_fill == NULL)
        return k;
    in_slice = rocke_b_cmp_lt(b, k, k_hi);
    return rocke_b_select(b, in_slice, k, ctx->kloop_k_zero_fill);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_unroll   (Python lines 1276-1310)
 *
 * Double-buffered Python-unrolled K-loop software pipeline (ping-pong
 * A_smem/A_smem2). Stage tile it+1 into the alternate LDS buffer while the MFMA
 * for tile it reads the current buffer. One barrier per iteration publishes the
 * prefetched tile and orders the current tile's ds_reads ahead of the it+2
 * prefetch that reuses the same buffer two iterations later.
 * ===================================================================== */
void rocke_conv_emit_kloop_unroll(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    int block_k = ctx->block_k;
    int num_accs = ctx->num_accs;
    int i;

    rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
    rocke_for_t for_op;
    rocke_value_t* iter_vars[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* accs_a[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* accs_b[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* c_2block_k;
    rocke_value_t* k_lo;
    rocke_value_t* k_hi;

    k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    k_hi = (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm;
    c_2block_k = rocke_b_const_i32(b, 2 * block_k);

    /* Prologue: stage tile 0 into buf0 and publish it. */
    rocke_conv_emit_load_phase(ctx, k_lo, ctx->A_smem, ctx->B_smem);
    rocke_b_sync(b);

    for(i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }

    /* AOT: the trip count is runtime, so bufs[it % 2] cannot be evaluated --
     * an LDS allocation is a build-time value. The body is unrolled twice and
     * steps by 2*block_k instead, which binds each phase to a build-time
     * buffer while still alternating them. An odd tile count needs no guard:
     * the trailing phase addresses k >= K, whose coords fall outside the
     * descriptor's padded bounds, so the buffer resource returns zero. */
    for_op = rocke_b_scf_for_iter(b,
                                  k_lo,
                                  k_hi,
                                  c_2block_k,
                                  iter_args,
                                  num_accs,
                                  "k_unroll",
                                  /*unroll=*/false,
                                  /*elide_trailing_barrier=*/true);
    for(i = 0; i < for_op.num_iter_vars; ++i)
        iter_vars[i] = for_op.iter_vars[i];

    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* k_odd = rocke_b_add(b, for_op.iv, ctx->c_block_k);
        rocke_value_t* k_nxt_pair = rocke_b_add(b, for_op.iv, c_2block_k);
        rocke_value_t* k_odd_load = rocke_conv_kloop_guard_prefetch(ctx, k_odd, k_hi);

        /* Phase A: prefetch tile k+1 into buf1, MFMA tile k out of buf0. */
        rocke_conv_emit_load_phase(ctx, k_odd_load, ctx->A_smem2, ctx->B_smem2);
        ctx->k_off_capture = for_op.iv;
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem, ctx->B_smem, iter_vars, for_op.num_iter_vars, accs_a);
        /* Publishes buf1 and drains buf0's ds_reads. */
        rocke_b_sync(b);

        /* Phase B: the buffers swap roles. */
        rocke_conv_emit_load_phase(ctx, k_nxt_pair, ctx->A_smem, ctx->B_smem);
        ctx->k_off_capture = k_odd;
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem2, ctx->B_smem2, accs_a, for_op.num_iter_vars, accs_b);
        rocke_b_sync(b);

        rocke_b_scf_yield(b, accs_b, for_op.num_iter_vars);
    }
    rocke_b_region_leave(b);

    rocke_conv_set_final_accs(ctx, for_op.op->results, for_op.op->num_results);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_async_global_lds   (wgrad ``elif _wmma_async:``)
 *
 * gfx1250 async ping-pong with one barrier per tile. Each phase waits for its
 * own tile's global_load_async_to_lds copies (asynccnt 0), the LDS barrier
 * publishes that tile and retires the ds_reads of the other buffer, and only
 * then is the next tile issued into the other buffer, streaming while this
 * tile's WMMAs run. Unrolled twice so each phase binds a build-time buffer.
 * ===================================================================== */
void rocke_conv_emit_kloop_async_global_lds(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    int num_accs = ctx->num_accs;
    int i;

    rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* iter_vars[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* accs_a[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* accs_b[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_value_t* k_hi = (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm;
    rocke_value_t* c_2block_k = rocke_b_const_i32(b, 2 * ctx->block_k);
    rocke_for_t for_op;

    rocke_conv_emit_load_phase(ctx, k_lo, ctx->A_smem, ctx->B_smem);

    for(i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for_op = rocke_b_scf_for_iter(b,
                                  k_lo,
                                  k_hi,
                                  c_2block_k,
                                  iter_args,
                                  num_accs,
                                  "k_async",
                                  /*unroll=*/false,
                                  /*elide_trailing_barrier=*/true);
    for(i = 0; i < for_op.num_iter_vars; ++i)
        iter_vars[i] = for_op.iter_vars[i];

    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* k_odd = rocke_b_add(b, for_op.iv, ctx->c_block_k);
        rocke_value_t* k_nxt_pair = rocke_b_add(b, for_op.iv, c_2block_k);
        rocke_value_t* k_load;

        /* Phase A: compute tile k out of buf0 while tile k+1 streams into buf1. */
        rocke_b_s_wait_asynccnt(b, 0);
        rocke_b_sync_lds_only(b);
        k_load = rocke_conv_kloop_guard_prefetch(ctx, k_odd, k_hi);
        rocke_conv_emit_load_phase(ctx, k_load, ctx->A_smem2, ctx->B_smem2);
        ctx->k_off_capture = for_op.iv;
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem, ctx->B_smem, iter_vars, for_op.num_iter_vars, accs_a);

        /* Phase B: the buffers swap roles. */
        rocke_b_s_wait_asynccnt(b, 0);
        rocke_b_sync_lds_only(b);
        k_load = rocke_conv_kloop_guard_prefetch(ctx, k_nxt_pair, k_hi);
        rocke_conv_emit_load_phase(ctx, k_load, ctx->A_smem, ctx->B_smem);
        ctx->k_off_capture = k_odd;
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem2, ctx->B_smem2, accs_a, for_op.num_iter_vars, accs_b);

        rocke_b_scf_yield(b, accs_b, for_op.num_iter_vars);
    }
    rocke_b_region_leave(b);

    /* The last phase left one tile in flight; drain it and the zero-fill
     * stores before the epilogue reuses LDS. */
    rocke_b_s_wait_asynccnt(b, 0);
    rocke_b_sync(b);
    rocke_conv_set_final_accs(ctx, for_op.op->results, for_op.op->num_results);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_simple   (Python lines 1311-1319)
 *
 * Single scf.for_iter load + sync + mfma + sync. The not-async, not-unroll
 * branch.
 * ===================================================================== */
void rocke_conv_emit_kloop_simple(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    int num_accs = ctx->num_accs;
    int i;

    /* for_op = b.scf_for_iter(c0, c_K_gemm, c_block_k, accs, iv_name="k0") */
    rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
    rocke_for_t for_op;
    rocke_value_t* k0;
    rocke_value_t* iter_vars[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* new_accs[ROCKE_CONV_MAX_ACCS];

    for(i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }

    /* Start at the slice base, not at a bare zero: wgrad hands the drivers a
     * runtime k_lo and only the forward conv leaves it NULL. Reading ctx->c0
     * here worked while wgrad aliased the two, and silently restarted every
     * split-K slice from 0 once they came apart. The forward split-K binary
     * also ends at its slice: kloop_k_hi (wgrad sets it to c_K_gemm). */
    for_op = rocke_b_scf_for_iter(b,
                                  (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0,
                                  (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm,
                                  ctx->c_block_k,
                                  iter_args,
                                  num_accs,
                                  "k0",
                                  /*unroll=*/false,
                                  /*elide_trailing_barrier=*/true);

    /* with for_op as (k0, iter_vars): */
    k0 = for_op.iv;
    for(i = 0; i < for_op.num_iter_vars; ++i)
        iter_vars[i] = for_op.iter_vars[i];

    rocke_b_region_enter(b, for_op.body);
    {
        /* emit_load_phase(k0, A_smem, B_smem) */
        rocke_conv_emit_load_phase(ctx, k0, ctx->A_smem, ctx->B_smem);
        rocke_b_sync(b);
        /* new_accs = emit_mfma_phase(A_smem, B_smem, iter_vars) */
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem, ctx->B_smem, iter_vars, for_op.num_iter_vars, new_accs);
        rocke_b_sync(b);
        /* b.scf_yield(*new_accs) */
        rocke_b_scf_yield(b, new_accs, for_op.num_iter_vars);
    }
    rocke_b_region_leave(b);

    /* final_accs = for_op.results */
    rocke_conv_set_final_accs(ctx, for_op.op->results, for_op.op->num_results);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_prefetch_global_regs
 *
 * Python prefetch_global_regs branch (the wgrad register-prefetch loop on the
 * forward loaders). The prologue issues tile k_lo's global reads into VGPRs;
 * each iteration writes the tile it carries to LDS (split once for pre-split
 * TF32 tiles), publishes it with an LDS-only barrier, issues tile k+1's reads,
 * runs tile k's MFMAs and closes with another LDS-only barrier. The reads of
 * the last iteration are never stored.
 * ===================================================================== */
#define CONV_PGR_MAX_ITER_ARGS (ROCKE_CONV_MAX_ACCS + 2 * ROCKE_CTL_MAX_VECS_PER_THREAD)
/* The overlapped loop under uniform_k_decode also carries the tap of two
 * tiles: (y, x, c0), or (z, y, x, c0) in 3-D. */
#define CONV_OVERLAP_TAPS 8
#define CONV_OVERLAP_MAX_ITER_ARGS (CONV_PGR_MAX_ITER_ARGS + CONV_OVERLAP_TAPS)

static void conv_pgr_load_regs(rocke_conv_build_ctx_t* ctx,
                               rocke_value_t* k_off,
                               rocke_ctl_staged_t* a_st,
                               rocke_ctl_staged_t* b_st)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_loads_descriptor_fn b_fn
        = (ctx->b_descriptor_fn != NULL) ? ctx->b_descriptor_fn : rocke_conv_b_descriptor;
    ctx->k_off_capture = k_off;
    a_st->count = 0;
    b_st->count = 0;
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->a_sync_loader, ctx->tid, rocke_conv_a_descriptor, ctx, ctx->a_rsrc, NULL, a_st);
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, b_st);
}

static void conv_pgr_store(rocke_conv_build_ctx_t* ctx,
                           const rocke_coalesced_tile_loader_t* loader,
                           rocke_value_t* dst,
                           const rocke_ctl_staged_t* staged)
{
    if(ctx->tf32_presplit)
    {
        for(int i = 0; i < staged->count; ++i)
            rocke_conv_tf32_presplit_store_ex(ctx->b,
                                              dst,
                                              staged->vecs[i].row,
                                              staged->vecs[i].col,
                                              staged->vecs[i].v,
                                              loader->load_vec,
                                              ctx->presplit_col,
                                              loader == &ctx->b_sync_loader ? ctx->gps_b
                                                                            : ctx->gps_a);
    }
    else
        rocke_coalesced_tile_loader_store_lds(ctx->b, loader, dst, staged);
}

void rocke_conv_emit_kloop_prefetch_global_regs(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;
    if(ctx->ov != NULL && ctx->ov->a_load_override != NULL)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "prefetch_global_regs does not support a_load_override: the "
                        "override stages A itself");
        return;
    }
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_value_t* k_hi = (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm;

    rocke_ctl_staged_t a0;
    rocke_ctl_staged_t b0;
    conv_pgr_load_regs(ctx, k_lo, &a0, &b0);
    if(!rocke_ir_builder_ok(b))
        return;
    const int n_a = a0.count;
    const int n_v = a0.count + b0.count;
    if(num_accs + n_v > CONV_PGR_MAX_ITER_ARGS)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "prefetch_global_regs: %d accumulators + %d staged vectors exceed %d "
                        "iter args",
                        num_accs,
                        n_v,
                        CONV_PGR_MAX_ITER_ARGS);
        return;
    }

    rocke_iter_arg_t iter_args[CONV_PGR_MAX_ITER_ARGS];
    char reg_names[CONV_PGR_MAX_ITER_ARGS][24];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for(int i = 0; i < n_a; ++i)
    {
        snprintf(reg_names[i], sizeof(reg_names[i]), "pgra%d", i);
        iter_args[num_accs + i].name = reg_names[i];
        iter_args[num_accs + i].init = a0.vecs[i].v;
    }
    for(int i = 0; i < b0.count; ++i)
    {
        snprintf(reg_names[n_a + i], sizeof(reg_names[n_a + i]), "pgrb%d", i);
        iter_args[num_accs + n_a + i].name = reg_names[n_a + i];
        iter_args[num_accs + n_a + i].init = b0.vecs[i].v;
    }

    rocke_for_t for_op = rocke_b_scf_for_iter(b,
                                              k_lo,
                                              k_hi,
                                              ctx->c_block_k,
                                              iter_args,
                                              num_accs + n_v,
                                              "k0",
                                              /*unroll=*/false,
                                              /*elide_trailing_barrier=*/true);
    if(!rocke_ir_builder_ok(b))
        return;

    rocke_b_region_enter(b, for_op.body);
    {
        /* The (row, col) of each chunk depends only on tid, so the prologue's
         * slots address the carried values of every tile. */
        rocke_ctl_staged_t a_cur = a0;
        rocke_ctl_staged_t b_cur = b0;
        for(int i = 0; i < n_a; ++i)
            a_cur.vecs[i].v = for_op.iter_vars[num_accs + i];
        for(int i = 0; i < b0.count; ++i)
            b_cur.vecs[i].v = for_op.iter_vars[num_accs + n_a + i];
        conv_pgr_store(ctx, &ctx->a_sync_loader, ctx->A_smem, &a_cur);
        conv_pgr_store(ctx, &ctx->b_sync_loader, ctx->B_smem, &b_cur);
        rocke_b_sync_lds_only(b);

        rocke_ctl_staged_t a_next;
        rocke_ctl_staged_t b_next;
        conv_pgr_load_regs(ctx, rocke_b_add(b, for_op.iv, ctx->c_block_k), &a_next, &b_next);

        ctx->k_off_capture = for_op.iv;
        rocke_value_t* yields[CONV_PGR_MAX_ITER_ARGS];
        rocke_conv_emit_mfma_phase(
            ctx, ctx->A_smem, ctx->B_smem, for_op.iter_vars, num_accs, yields);
        rocke_b_sync_lds_only(b);
        for(int i = 0; i < a_next.count; ++i)
            yields[num_accs + i] = a_next.vecs[i].v;
        for(int i = 0; i < b_next.count; ++i)
            yields[num_accs + n_a + i] = b_next.vecs[i].v;
        rocke_b_scf_yield(b, yields, num_accs + n_v);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;

    /* final_accs = list(for_op.results)[:n_acc] */
    rocke_conv_set_final_accs(ctx, for_op.op->results, num_accs);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_prefetch_overlap
 *
 * Python prefetch_global_regs + unroll_k branch: the overlapped
 * register-prefetch K loop on two LDS buffers. The phase of tile t first
 * issues tile t+2's global reads into VGPRs, then runs tile t's MFMAs out of
 * one buffer while it stores (splits, for pre-split TF32 tiles) the tile t+1
 * it carries into the other, the stores spread between the MFMA steps through
 * the MFMA phase's between_steps hook. One LDS-only barrier per phase. The
 * body is unrolled twice to bind each phase to a build-time buffer; reads past
 * the last tile address k >= K_gemm and read zero.
 * ===================================================================== */
typedef struct conv_overlap_work
{
    const rocke_coalesced_tile_loader_t* loader;
    rocke_value_t* dst;
    rocke_ctl_staged_vec_t vec;
} conv_overlap_work_t;

typedef struct conv_overlap_phase
{
    conv_overlap_work_t work[2 * ROCKE_CTL_MAX_VECS_PER_THREAD];
    int count;
    int done;
} conv_overlap_phase_t;

static void conv_overlap_store_chunk(rocke_conv_build_ctx_t* ctx, const conv_overlap_work_t* w)
{
    if(ctx->tf32_presplit)
    {
        rocke_conv_tf32_presplit_store_ex(ctx->b,
                                          w->dst,
                                          w->vec.row,
                                          w->vec.col,
                                          w->vec.v,
                                          w->loader->load_vec,
                                          ctx->presplit_col,
                                          w->loader == &ctx->b_sync_loader ? ctx->gps_b
                                                                           : ctx->gps_a);
    }
    else
    {
        rocke_ctl_staged_t one;
        one.count = 1;
        one.vecs[0] = w->vec;
        rocke_coalesced_tile_loader_store_lds(ctx->b, w->loader, w->dst, &one);
    }
}

static void conv_overlap_store_until(rocke_conv_build_ctx_t* ctx, conv_overlap_phase_t* ph, int end)
{
    while(ph->done < end)
    {
        conv_overlap_store_chunk(ctx, &ph->work[ph->done]);
        ++ph->done;
    }
}

static void conv_overlap_between(rocke_conv_build_ctx_t* ctx, int step, int steps)
{
    conv_overlap_phase_t* ph = (conv_overlap_phase_t*)ctx->between_steps_user;
    conv_overlap_store_until(ctx, ph, (ph->count * (step + 1)) / steps);
}

/* _chunks(a_staged, b_staged, A_dst, B_dst): A's chunks, then B's. */
static void conv_overlap_chunks(rocke_conv_build_ctx_t* ctx,
                                conv_overlap_phase_t* ph,
                                const rocke_ctl_staged_t* a_st,
                                const rocke_ctl_staged_t* b_st,
                                rocke_value_t* A_dst,
                                rocke_value_t* B_dst)
{
    ph->count = 0;
    ph->done = 0;
    for(int i = 0; i < a_st->count; ++i)
    {
        conv_overlap_work_t* w = &ph->work[ph->count++];
        w->loader = &ctx->a_sync_loader;
        w->dst = A_dst;
        w->vec = a_st->vecs[i];
    }
    for(int i = 0; i < b_st->count; ++i)
    {
        conv_overlap_work_t* w = &ph->work[ph->count++];
        w->loader = &ctx->b_sync_loader;
        w->dst = B_dst;
        w->vec = b_st->vecs[i];
    }
}

/* _overlapped_phase(bufs, accs_in, staged) */
static void conv_overlap_phase(rocke_conv_build_ctx_t* ctx,
                               rocke_value_t* A_src,
                               rocke_value_t* B_src,
                               rocke_value_t* A_dst,
                               rocke_value_t* B_dst,
                               rocke_value_t* const* accs_in,
                               const rocke_ctl_staged_t* a_st,
                               const rocke_ctl_staged_t* b_st,
                               rocke_value_t** accs_out)
{
    conv_overlap_phase_t ph;
    conv_overlap_chunks(ctx, &ph, a_st, b_st, A_dst, B_dst);
    ctx->between_steps = conv_overlap_between;
    ctx->between_steps_user = &ph;
    rocke_conv_emit_mfma_phase(ctx, A_src, B_src, accs_in, ctx->num_accs, accs_out);
    ctx->between_steps = NULL;
    ctx->between_steps_user = NULL;
    conv_overlap_store_until(ctx, &ph, ph.count);
}

void rocke_conv_emit_kloop_prefetch_overlap(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;
    const int block_k = ctx->block_k;
    rocke_value_t* c_2block_k = rocke_b_const_i32(b, 2 * block_k);

    /* Prologue: tile 0 into buffer 0, tile 1 in flight in VGPRs. */
    rocke_ctl_staged_t a0;
    rocke_ctl_staged_t b0;
    conv_pgr_load_regs(ctx, ctx->c0, &a0, &b0);
    if(!rocke_ir_builder_ok(b))
        return;
    {
        conv_overlap_phase_t ph;
        conv_overlap_chunks(ctx, &ph, &a0, &b0, ctx->A_smem, ctx->B_smem);
        conv_overlap_store_until(ctx, &ph, ph.count);
    }
    rocke_ctl_staged_t a1;
    rocke_ctl_staged_t b1;
    conv_pgr_load_regs(ctx, ctx->c_block_k, &a1, &b1);
    rocke_b_sync_lds_only(b);
    if(!rocke_ir_builder_ok(b))
        return;

    const int n_a = a1.count;
    const int n_v = a1.count + b1.count;
    if(num_accs + n_v > CONV_PGR_MAX_ITER_ARGS)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "prefetch_global_regs: %d accumulators + %d staged vectors exceed %d "
                        "iter args",
                        num_accs,
                        n_v,
                        CONV_PGR_MAX_ITER_ARGS);
        return;
    }

    rocke_iter_arg_t iter_args[CONV_OVERLAP_MAX_ITER_ARGS];
    char reg_names[CONV_OVERLAP_MAX_ITER_ARGS][24];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    for(int i = 0; i < n_a; ++i)
    {
        snprintf(reg_names[i], sizeof(reg_names[i]), "pgra%d", i);
        iter_args[num_accs + i].name = reg_names[i];
        iter_args[num_accs + i].init = a1.vecs[i].v;
    }
    for(int i = 0; i < b1.count; ++i)
    {
        snprintf(reg_names[n_a + i], sizeof(reg_names[n_a + i]), "pgrb%d", i);
        iter_args[num_accs + n_a + i].name = reg_names[n_a + i];
        iter_args[num_accs + n_a + i].init = b1.vecs[i].v;
    }
    /* uniform_k_decode: the (y, x, c0) of the two tiles an iteration reads
     * ride along as uniform iteration arguments, decoded one iteration
     * ahead, so no division sits in front of the reads. */
    int n_tap = 0; /* per tile: 3, or 4 in 3-D */
    if(ctx->split_ukd)
    {
        rocke_value_t* taps0[CONV_OVERLAP_TAPS];
        n_tap = rocke_conv_fwd_tap_decode(ctx, c_2block_k, taps0);
        rocke_value_t* c_3bk = rocke_b_const_i32(b, 3 * block_k);
        rocke_conv_fwd_tap_decode(ctx, c_3bk, taps0 + n_tap);
        for(int i = 0; i < 2 * n_tap; ++i)
        {
            snprintf(reg_names[n_v + i], sizeof(reg_names[n_v + i]), "ukd%d", i);
            iter_args[num_accs + n_v + i].name = reg_names[n_v + i];
            iter_args[num_accs + n_v + i].init = taps0[i];
        }
    }

    rocke_for_t for_op = rocke_b_scf_for_iter(b,
                                              ctx->c0,
                                              ctx->c_K_gemm,
                                              c_2block_k,
                                              iter_args,
                                              num_accs + n_v + 2 * n_tap,
                                              "k_unroll",
                                              /*unroll=*/false,
                                              /*elide_trailing_barrier=*/true);
    if(!rocke_ir_builder_ok(b))
        return;

    rocke_b_region_enter(b, for_op.body);
    {
        /* The (row, col) of each chunk depends only on tid, so the prologue's
         * slots address the carried values of every tile. */
        rocke_ctl_staged_t a_car = a1;
        rocke_ctl_staged_t b_car = b1;
        for(int i = 0; i < n_a; ++i)
            a_car.vecs[i].v = for_op.iter_vars[num_accs + i];
        for(int i = 0; i < b1.count; ++i)
            b_car.vecs[i].v = for_op.iter_vars[num_accs + n_a + i];
        rocke_value_t* k_odd = rocke_b_add(b, for_op.iv, ctx->c_block_k);

        rocke_value_t* const* taps = for_op.iter_vars + num_accs + n_v;

        /* Phase A: tile k out of buffer 0, tile k+1 into buffer 1. */
        for(int i = 0; i < n_tap; ++i)
            ctx->tap[i] = taps[i];
        rocke_ctl_staged_t a_ld;
        rocke_ctl_staged_t b_ld;
        conv_pgr_load_regs(ctx, rocke_b_add(b, for_op.iv, c_2block_k), &a_ld, &b_ld);
        ctx->k_off_capture = for_op.iv;
        rocke_value_t* accs_a[ROCKE_CONV_MAX_ACCS];
        conv_overlap_phase(ctx,
                           ctx->A_smem,
                           ctx->B_smem,
                           ctx->A_smem2,
                           ctx->B_smem2,
                           for_op.iter_vars,
                           &a_car,
                           &b_car,
                           accs_a);
        rocke_b_sync_lds_only(b);

        /* Phase B: the buffers swap roles. */
        for(int i = 0; i < n_tap; ++i)
            ctx->tap[i] = taps[n_tap + i];
        rocke_value_t* c_3block_k = rocke_b_const_i32(b, 3 * block_k);
        conv_pgr_load_regs(ctx, rocke_b_add(b, for_op.iv, c_3block_k), &a_car, &b_car);
        for(int i = 0; i < 4; ++i)
            ctx->tap[i] = NULL;
        rocke_value_t* next_taps[CONV_OVERLAP_TAPS];
        if(ctx->split_ukd)
        {
            for(int s = 0; s < 2; ++s)
            {
                rocke_value_t* c_step = rocke_b_const_i32(b, (4 + s) * block_k);
                rocke_value_t* k_step = rocke_b_add(b, for_op.iv, c_step);
                rocke_conv_fwd_tap_decode(ctx, k_step, next_taps + s * n_tap);
            }
        }
        ctx->k_off_capture = k_odd;
        rocke_value_t* yields[CONV_OVERLAP_MAX_ITER_ARGS];
        conv_overlap_phase(ctx,
                           ctx->A_smem2,
                           ctx->B_smem2,
                           ctx->A_smem,
                           ctx->B_smem,
                           accs_a,
                           &a_ld,
                           &b_ld,
                           yields);
        rocke_b_sync_lds_only(b);
        for(int i = 0; i < a_car.count; ++i)
            yields[num_accs + i] = a_car.vecs[i].v;
        for(int i = 0; i < b_car.count; ++i)
            yields[num_accs + n_a + i] = b_car.vecs[i].v;
        for(int i = 0; i < 2 * n_tap; ++i)
            yields[num_accs + n_v + i] = next_taps[i];
        rocke_b_scf_yield(b, yields, num_accs + n_v + 2 * n_tap);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;

    /* final_accs = list(for_op.results)[:n_acc] */
    rocke_conv_set_final_accs(ctx, for_op.op->results, num_accs);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_async
 *
 * async_dma path: SoftwarePipeline.run_ping_pong_dynamic over the
 * AsyncTileLoader path, through the helper port
 * (helper_rocke.helpers.pipeline.h) with the policy the conv builders
 * construct:
 *
 *   SoftwarePipeline(wait_vmcnt=True, sync_after_wait=True,
 *                    sync_before_issue=True, overlap_vmcnt=True)
 *   issue_load(k, buf)      = emit_load_phase(k, buf[0], buf[1])
 *   compute(k, buf, state)  = emit_mfma_phase(buf[0], buf[1], state)
 *   buffers = [(A_smem,B_smem),(A_smem2,B_smem2)]
 *   schedule = ctx->schedule
 *   k_zero_fill = ctx->kloop_k_zero_fill (wgrad: wg_K under split-K)
 * ===================================================================== */
static void kloop_async_issue_load(rocke_ir_builder_t* b,
                                   rocke_value_t* k_offset,
                                   const rocke_buffer_pair_t* buf,
                                   void* user)
{
    (void)b;
    rocke_conv_emit_load_phase((rocke_conv_build_ctx_t*)user, k_offset, buf->a, buf->b);
}

static void kloop_async_compute(rocke_ir_builder_t* b,
                                rocke_value_t* k_offset,
                                const rocke_buffer_pair_t* buf,
                                rocke_value_t* const* state_in,
                                int num_state,
                                rocke_value_t** state_out,
                                void* user)
{
    rocke_conv_build_ctx_t* ctx = (rocke_conv_build_ctx_t*)user;
    (void)b;
    ctx->k_off_capture = k_offset;
    rocke_conv_emit_mfma_phase(ctx, buf->a, buf->b, state_in, num_state, state_out);
}

void rocke_conv_emit_kloop_async(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    int num_accs = ctx->num_accs;
    rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* results[ROCKE_CONV_MAX_ACCS];
    rocke_software_pipeline_t pipe;
    rocke_buffer_pair_t buffers[2];

    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    pipe.wait_vmcnt = true;
    /* The accumulators only ever see a zero tile past the extent. */
    pipe.mask_tail_state = false;
    pipe.sync_after_wait = true;
    pipe.sync_before_issue = true;
    pipe.overlap_vmcnt = true;
    buffers[0].a = ctx->A_smem;
    buffers[0].b = ctx->B_smem;
    buffers[1].a = ctx->A_smem2;
    buffers[1].b = ctx->B_smem2;

    if(!rocke_software_pipeline_run_ping_pong_dynamic(
           &pipe,
           b,
           (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm,
           ctx->block_k,
           (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0,
           ctx->kloop_k_zero_fill,
           buffers,
           iter_args,
           num_accs,
           kloop_async_issue_load,
           kloop_async_compute,
           ctx,
           &ctx->schedule,
           results))
    {
        return;
    }
    rocke_conv_set_final_accs(ctx, results, num_accs);
}

/* ===================================================================== *
 * rocke_conv_emit_kloop_wavelet   (Python lines 1539-1797)
 *
 * Dedicated load-wave / math-wave split pipeline (CK Tile #8009).
 *
 * The workgroup is split into two roles identified by warp_id:
 *   math waves  [0,         n_math_warps)  -- LDS reads + WMMA/MFMA + epilogue
 *   load waves  [n_math_warps, total_warps) -- DRAM→register fetch + LDS write
 *
 * Two sub-paths:
 *
 *   WMMA path (ctx->is_wmma == true, e.g. gfx1250):
 *     Uses scf_if_else (br i1) with a shared join block.  Both branches emit
 *     s_barrier calls; the shared join prevents simplifycfg from removing them.
 *
 *   MFMA path (ctx->is_wmma == false, e.g. gfx942):
 *     Uses exec-mask instructions (exec_and_saveexec / exec_xor /
 *     exec_or_saveexec / exec_or) to flat-sequentially encode the split.
 *     LLVM divergent branches would deadlock the barriers; exec-mask avoids
 *     that by keeping all threads in one basic block while suppressing VGPR
 *     writes for the inactive side.
 *
 * Barrier protocol (must be bit-identical in both branches):
 *
 *   MATH branch:
 *     barrier_0
 *     for i in 0..K_iters-2:
 *       MFMA(LDS)
 *       barrier_A   <- math done reading LDS
 *       barrier_B   <- wait for load to write next tile
 *     MFMA(LDS)     <- tail, no barriers
 *     [epilogue -- emits epi_barriers barriers]
 *
 *   LOAD branch:
 *     fetch tile 0 -> regs
 *     store regs -> LDS
 *     barrier_0
 *     for i in 0..K_iters-2:
 *       fetch tile i+1 -> regs    <- overlaps math MFMA
 *       barrier_A                 <- wait for math to release LDS
 *       store regs -> LDS
 *       barrier_B                 <- signal LDS ready
 *     [epilogue stub -- epi_barriers bare barriers, no stores]
 * ===================================================================== */

/* wavelet_fetch: issue buffer_load_vN for A and B into VGPR staging using
 * load_tid (load-wave-relative thread index). Sets k_off_capture.
 * Mirrors Python wavelet_fetch = a_wavelet_loader.fetch(b, k_off, load_tid). */
static void wavelet_fetch(rocke_conv_build_ctx_t* ctx,
                          rocke_value_t* k_off,
                          rocke_ctl_staged_t* a_staged,
                          rocke_ctl_staged_t* b_staged)
{
    rocke_ir_builder_t* b = ctx->b;
    ctx->k_off_capture = k_off;
    rocke_coalesced_tile_loader_load_global(b,
                                            &ctx->a_wavelet_loader,
                                            ctx->wavelet_load_tid,
                                            rocke_conv_a_descriptor,
                                            ctx,
                                            ctx->a_rsrc,
                                            NULL,
                                            a_staged);
    /* The merged B descriptor under group_merge, as the sync path: Python
     * swaps the closure once, so every consumer, the wavelet fetch included,
     * loads through it. */
    rocke_coalesced_tile_loader_load_global(
        b,
        &ctx->b_wavelet_loader,
        ctx->wavelet_load_tid,
        (ctx->b_descriptor_fn != NULL) ? ctx->b_descriptor_fn : rocke_conv_b_descriptor,
        ctx,
        ctx->b_rsrc,
        NULL,
        b_staged);
}

/* wavelet_store: write staged VGPRs to LDS.
 * Mirrors Python wavelet_store = a_wavelet_loader.store_fetched(b, a_regs, A_smem). */
static void wavelet_store(rocke_conv_build_ctx_t* ctx,
                          const rocke_ctl_staged_t* a_staged,
                          const rocke_ctl_staged_t* b_staged,
                          rocke_value_t* A_smem,
                          rocke_value_t* B_smem)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_coalesced_tile_loader_store_lds(b, &ctx->a_wavelet_loader, A_smem, a_staged);
    rocke_coalesced_tile_loader_store_lds(b, &ctx->b_wavelet_loader, B_smem, b_staged);
}

void rocke_conv_emit_kloop_wavelet(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;
    const int epi_barriers = ctx->wavelet_epi_barriers;
    int i;

    /* The wavelet driver emits the epilogue inline (inside the math branch).
     * Signal the build driver to skip its epilogue call. */
    ctx->epilogue_already_emitted = true;

    rocke_value_t* A_smem = ctx->A_smem;
    rocke_value_t* B_smem = ctx->B_smem;
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_value_t* k_hi = (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm;
    rocke_value_t* c_block_k;
    rocke_value_t* c_nmath;
    rocke_value_t* warp_id_s;

    rocke_ctl_staged_t a_staged;
    rocke_ctl_staged_t b_staged;

    /* Python emits this prologue at the top of emit_wavelet_kloop_dynamic, so
     * it lands after the D descriptor. c_block_k is a fresh constant there,
     * not the one the build prologue already made. */
    c_block_k = rocke_b_const_i32(b, ctx->block_k);
    c_nmath = rocke_b_const_i32(b, ctx->wavelet_n_math_warps);
    /* warp_id is tid/wave_size -- a VGPR. Materialise it as a scalar via
     * readfirstlane so the branch lowers to s_cmp + s_cbranch (uniform) rather
     * than v_cmpx (exec-masked), which would make barrier placement inside the
     * branch accidentally legal. */
    warp_id_s = rocke_b_readfirstlane(b, ctx->warp_id);
    ctx->wavelet_is_math = rocke_b_cmp_lt(b, warp_id_s, c_nmath);
    ctx->wavelet_load_tid
        = rocke_b_sub(b, ctx->tid, rocke_b_const_i32(b, ctx->wavelet_math_block_size));

    if(ctx->is_wmma)
    {
        /* ----------------------------------------------------------------
         * WMMA path: scf_if_else (gfx1250).
         *
         * gfx1250 has separate VMEM and WMMA issue slots, so load and math
         * waves truly overlap without exec-mask interleaving. The LLVM br i1
         * divergent branch is fine here — the hardware concurrency comes
         * from the distinct issue queues, not from hardware scheduling at
         * s_barrier.
         * ---------------------------------------------------------------- */
        rocke_if_else_t ife = rocke_b_scf_if_else(b, ctx->wavelet_is_math);

        /* ---- MATH WAVE branch ---- */
        rocke_value_t* new_accs[ROCKE_CONV_MAX_ACCS];

        rocke_b_region_enter(b, ife.then_region);
        {
            /* AOT: the reduction extent is a kernarg, so the compile-time
             * peel of the final tile is gone. Every iteration now emits the
             * full barrier pair, and the load branch below runs the same trip
             * count -- guarding the barriers instead would make the two wave
             * groups emit different counts and hang the workgroup. */
            rocke_iter_arg_t m_args[ROCKE_CONV_MAX_ACCS];
            rocke_for_t for_m;
            rocke_value_t* m_vars[ROCKE_CONV_MAX_ACCS];

            rocke_b_sync(b); /* barrier_0 */

            for(i = 0; i < num_accs; ++i)
            {
                m_args[i].name = ctx->acc_names[i];
                m_args[i].init = ctx->acc_inits[i];
            }
            for_m = rocke_b_scf_for_iter(b,
                                         k_lo,
                                         k_hi,
                                         c_block_k,
                                         m_args,
                                         num_accs,
                                         "k_math",
                                         /*unroll=*/false,
                                         /*elide_trailing_barrier=*/true);
            for(i = 0; i < for_m.num_iter_vars; ++i)
                m_vars[i] = for_m.iter_vars[i];

            rocke_b_region_enter(b, for_m.body);
            {
                ctx->k_off_capture = for_m.iv;
                rocke_conv_emit_mfma_phase(
                    ctx, A_smem, B_smem, m_vars, for_m.num_iter_vars, new_accs);
                rocke_b_sync(b); /* barrier_A */
                rocke_b_sync(b); /* barrier_B */
                rocke_b_scf_yield(b, new_accs, for_m.num_iter_vars);
            }
            rocke_b_region_leave(b);

            rocke_conv_set_final_accs(ctx, for_m.op->results, for_m.op->num_results);
            rocke_conv_emit_epilogue(ctx);
        }
        rocke_b_region_leave(b);

        /* ---- LOAD WAVE branch ---- */
        rocke_b_region_enter(b, ife.else_region);
        {
            /* fetch tile k_lo -> regs, store -> LDS, barrier_0 */
            rocke_for_t for_l;

            wavelet_fetch(ctx, k_lo, &a_staged, &b_staged);
            rocke_b_s_waitcnt(b, 0, -1, -1); /* vmcnt=0 */
            wavelet_store(ctx, &a_staged, &b_staged, A_smem, B_smem);
            rocke_b_s_waitcnt(b, -1, 0, -1); /* lgkmcnt=0 */
            rocke_b_sync(b); /* barrier_0 */

            /* Same trip count as the math branch -- that is what keeps the two
             * wave groups' barrier counts equal. The trailing iteration
             * prefetches a tile past the extent; its coords fall outside the
             * descriptor bounds, so the buffer resource returns zero. */
            for_l = rocke_b_scf_for(b, k_lo, k_hi, c_block_k, "k_load");
            rocke_b_region_enter(b, for_l.body);
            {
                wavelet_fetch(ctx, rocke_b_add(b, for_l.iv, c_block_k), &a_staged, &b_staged);
                rocke_b_sync(b); /* barrier_A */
                rocke_b_s_waitcnt(b, 0, -1, -1); /* vmcnt=0 */
                wavelet_store(ctx, &a_staged, &b_staged, A_smem, B_smem);
                rocke_b_s_waitcnt(b, -1, 0, -1); /* lgkmcnt=0 */
                rocke_b_sync(b); /* barrier_B */
            }
            rocke_b_region_leave(b);

            /* epilogue stub: N_epi bare barriers matching the math branch */
            for(i = 0; i < epi_barriers; ++i)
                rocke_b_sync(b);
        }
        rocke_b_region_leave(b);
    }
    else
    {
        /* The exec-mask MFMA wavelet path has a data race: the math section reads
         * a single-buffer LDS that the load section overwrites every K iteration.
         * True concurrent execution (different SIMD units) is required, but this
         * driver emits flat sequential code with no cross-section barriers, so
         * math reads garbage after iteration 0.
         * is_valid_spec blocks wavelet on MFMA targets, so this branch is
         * unreachable in normal use. Emit an error and bail. */
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "pipeline='wavelet' is not supported for MFMA/CDNA targets: "
                        "the exec-mask split path has a data race (single LDS buffer "
                        "overwritten each K iteration with no cross-section barriers).");
    }
}

/* ===================================================================== *
 * W-axis halo K loop (Python fwd_whalo_rows / fwd_whalo_applies /
 * _emit_whalo_loop): at stride 1 with an output the size of the input, the
 * A rows of tap (z, y, x) are one contiguous run of input pixels per (z, y),
 * shifted by one row per x. The run is staged once per (z, y) tap row and
 * channel chunk and every x tap reads it at a row shift.
 * ===================================================================== */
#define CONV_FWD_WHALO_XMAX 3
#define CONV_FWD_WHALO_MAX_TILE_N 64

/* Python _fwd_whalo_any_n: 2-D TF32 without the register-prefetch loop takes
 * the halo loop on every N tile and every number of N tiles. */
static bool conv_fwd_whalo_any_n(const rocke_implicit_gemm_conv_spec_t* spec)
{
    return !spec->problem.is_3d && rocke_conv_data_is_tf32(spec->mma_dtype)
           && !spec->prefetch_global_regs;
}

int rocke_conv_fwd_whalo_rows(const rocke_implicit_gemm_conv_spec_t* spec)
{
    const int load_vec_a
        = spec->has_vector_size_a ? spec->vector_size_a : rocke_conv_default_load_vec(spec);
    int per_pass = rocke_implicit_gemm_conv_spec_block_size(spec) * load_vec_a / spec->tile_k;
    if(per_pass < 1)
        per_pass = 1;
    const int need = spec->tile_m + CONV_FWD_WHALO_XMAX - 1;
    return (need + per_pass - 1) / per_pass * per_pass;
}

bool rocke_conv_fwd_whalo_applies(const rocke_implicit_gemm_conv_spec_t* spec, const char* arch)
{
    const rocke_conv_problem_t* p = &spec->problem;
    const char* pipe = spec->pipeline != NULL ? spec->pipeline : "";
    /* 2-D: fp32 storage (fp32 and TF32) only. */
    const bool fp32_a = spec->dtype_a != NULL && strcmp(spec->dtype_a, "fp32") == 0;
    if(arch == NULL || strcmp(arch, "gfx950") != 0 || !(p->is_3d || fp32_a)
       || rocke_conv_problem_is_pointwise(p) || spec->wave_size != 64 || spec->async_dma
       || spec->unroll_k
       || !(strcmp(pipe, "mem") == 0 || strcmp(pipe, "compv3") == 0 || strcmp(pipe, "compv4") == 0)
       || spec->group_merge != 1 || spec->split_k != 1
       || !(conv_fwd_whalo_any_n(spec) || spec->tile_n <= CONV_FWD_WHALO_MAX_TILE_N))
        return false;
    /* Python implicit_gemm_lds_bytes (single A/B copy: no async DMA or
     * unroll_k here) plus the halo rows. */
    rocke_conv_lds_layout_t layout;
    char reason[256];
    if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(spec, &layout, reason, sizeof(reason)))
        return false;
    const int ab_dtype_bytes = (spec->dtype_a && strcmp(spec->dtype_a, "fp32") == 0) ? 4 : 2;
    const long ab_bytes
        = (long)(spec->tile_m * layout.row_stride + spec->tile_n * layout.row_stride)
          * ab_dtype_bytes;
    const bool is_cshuffle = spec->epilogue && strcmp(spec->epilogue, "cshuffle") == 0;
    const int c_dtype_bytes
        = ((spec->dtype_d && strcmp(spec->dtype_d, "fp32") == 0) || spec->split_k > 1) ? 4 : 2;
    const long c_lds = is_cshuffle ? (long)spec->tile_m * spec->tile_n * c_dtype_bytes : 0;
    const long extra = (long)(rocke_conv_fwd_whalo_rows(spec) + 1 - spec->tile_m)
                       * layout.row_stride * ab_dtype_bytes;
    long total;
    if(spec->cshuffle_no_alias)
        total = ab_bytes + extra + c_lds;
    else
        total = (ab_bytes + extra > c_lds) ? ab_bytes + extra : c_lds;
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    return target != NULL && rocke_archtarget_fits_lds(target, total);
}

/* Python halo_a: linear input pixel q = q0 + row of the staged run; bounded by
 * the tensor and by the rows a tile really needs. */
static rocke_value_t* conv_whalo_a_descriptor(rocke_ir_builder_t* b,
                                              rocke_value_t* row,
                                              rocke_value_t* col,
                                              rocke_value_t** out_valid,
                                              void* user)
{
    rocke_conv_build_ctx_t* ctx = (rocke_conv_build_ctx_t*)user;
    rocke_value_t* q = rocke_b_add(b, ctx->whalo_q0, row);
    rocke_value_t* in_tensor = rocke_b_cmp_ult(b, q, ctx->p_M);
    rocke_value_t* in_run = rocke_b_cmp_lt(b, row, ctx->whalo_real_rows);
    *out_valid = rocke_b_land(b, in_tensor, in_run);
    rocke_value_t* q_off = rocke_b_mul(b, q, ctx->p_A_stride_wi);
    rocke_value_t* off = rocke_b_add(b, q_off, ctx->whalo_c_off);
    return rocke_b_add(b, off, col);
}

static void conv_whalo_names(rocke_conv_build_ctx_t* ctx,
                             const char* tag,
                             rocke_value_t* const* vals,
                             char (*names)[48],
                             rocke_iter_arg_t* args)
{
    for(int i = 0; i < ctx->num_accs; ++i)
    {
        snprintf(names[i], sizeof(names[i]), "%s%s", ctx->acc_names[i], tag);
        args[i].name = names[i];
        args[i].init = vals[i];
    }
}

void rocke_conv_emit_kloop_whalo(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_implicit_gemm_conv_spec_t* spec = ctx->spec;
    const int num_accs = ctx->num_accs;
    rocke_value_t* c0 = ctx->c0;

    const bool is_3d = spec->problem.is_3d;
    rocke_value_t* c1 = rocke_b_const_i32(b, 1);
    rocke_value_t* ok = rocke_b_cmp_eq(b, ctx->p_sW, c1);
    /* Python builds the whole condition tuple before the land chain. */
    rocke_value_t* conds[14];
    int nc = 0;
    conds[nc++] = rocke_b_cmp_eq(b, ctx->p_dW, c1);
    conds[nc++] = rocke_b_cmp_eq(b, ctx->p_sH, c1);
    if(is_3d)
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_sD, c1);
    conds[nc++] = rocke_b_cmp_lt(b, c1, ctx->p_X);
    {
        rocke_value_t* x_cap = rocke_b_const_i32(b, CONV_FWD_WHALO_XMAX + 1);
        conds[nc++] = rocke_b_cmp_lt(b, ctx->p_X, x_cap);
    }
    if(!conv_fwd_whalo_any_n(spec))
    {
        rocke_value_t* n_cap = rocke_b_const_i32(b, ctx->block_n + 1);
        conds[nc++] = rocke_b_cmp_lt(b, ctx->p_kpg, n_cap);
    }
    conds[nc++] = rocke_b_cmp_eq(b, ctx->p_Wo, ctx->p_Wi);
    conds[nc++] = rocke_b_cmp_eq(b, ctx->p_Ho, ctx->p_Hi);
    if(is_3d)
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_Do, ctx->p_Di);
    {
        rocke_value_t* rem = rocke_b_mod(b, ctx->p_cpg, ctx->c_block_k);
        conds[nc++] = rocke_b_cmp_eq(b, rem, c0);
    }
    {
        rocke_value_t* s_hi = rocke_b_mul(b, ctx->p_Wi, ctx->p_A_stride_wi);
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_A_stride_hi, s_hi);
    }
    if(is_3d)
    {
        rocke_value_t* s_di = rocke_b_mul(b, ctx->p_Hi, ctx->p_A_stride_hi);
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_A_stride_di, s_di);
        rocke_value_t* s_n = rocke_b_mul(b, ctx->p_Di, ctx->p_A_stride_di);
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_A_stride_n, s_n);
    }
    else
    {
        rocke_value_t* s_n = rocke_b_mul(b, ctx->p_Hi, ctx->p_A_stride_hi);
        conds[nc++] = rocke_b_cmp_eq(b, ctx->p_A_stride_n, s_n);
    }
    for(int i = 0; i < nc; ++i)
        ok = rocke_b_land(b, ok, conds[i]);
    /* 2-D: the tap-row loop runs over Y alone (no depth axis). */
    rocke_value_t* zy_total = is_3d ? rocke_b_mul(b, ctx->p_Z, ctx->p_Y) : ctx->p_Y;
    rocke_value_t* n_zy = rocke_b_select(b, ok, zy_total, c0);
    rocke_value_t* plain_lo = rocke_b_select(b, ok, ctx->c_K_gemm, c0);
    rocke_value_t* zero_row = rocke_b_const_i32(b, ctx->whalo_rows);
    {
        rocke_value_t* rows_c = rocke_b_const_i32(b, ctx->block_m - 1);
        ctx->whalo_real_rows = rocke_b_add(b, rows_c, ctx->p_X);
    }
    rocke_value_t* hw_i = is_3d ? rocke_b_mul(b, ctx->p_Hi, ctx->p_Wi) : NULL;
    rocke_value_t* x_cpg = rocke_b_mul(b, ctx->p_X, ctx->p_cpg);

    /* Zero row: every thread writes the same zeros. */
    {
        const int row_len = ctx->tf32_presplit ? ctx->presplit_row : ctx->lds_layout.row_stride;
        const int zvec = (row_len % 8 == 0) ? 8 : 4;
        const rocke_type_t* smem_dtype_a = ctx->tf32_presplit ? rocke_bf16() : ctx->ir_dtype_a;
        rocke_value_t* chunks = rocke_b_const_i32(b, row_len / zvec);
        rocke_value_t* chunk = rocke_b_mod(b, ctx->tid, chunks);
        rocke_value_t* zv_c = rocke_b_const_i32(b, zvec);
        rocke_value_t* zcol = rocke_b_mul(b, chunk, zv_c);
        rocke_value_t* zeros = rocke_b_zero_vec(b, smem_dtype_a, zvec);
        rocke_value_t* idx[2] = {zero_row, zcol};
        rocke_b_smem_store_vN(b, ctx->A_smem, idx, 2, zeros, zvec);
    }

    /* (do, ho, wo) of every fragment row, once. */
    rocke_value_t* frag_do[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* frag_ho[ROCKE_CONV_MAX_ACCS];
    {
        rocke_lane_decode_t decoded = rocke_decode_mfma_lanes(b, ctx->atom, ctx->lane);
        rocke_value_t* warp_m_off = rocke_warp_grid_warp_m_off(b, &ctx->grid);
        for(int mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            rocke_value_t* mi_c = rocke_b_const_i32(b, mi * spec->warp_tile_m);
            rocke_value_t* in_warp = rocke_b_add(b, mi_c, decoded.m_in_atom);
            rocke_value_t* a_row = rocke_b_add(b, warp_m_off, in_warp);
            rocke_value_t* m_val = rocke_b_add(b, ctx->block_m_off_v, a_row);
            rocke_value_t *q_wo, *wo, *q_ho, *ho, *q_do, *dout;
            rocke_conv_magic_divmod(b,
                                    m_val,
                                    ctx->p_magic_m_Wo_mult,
                                    ctx->p_magic_m_Wo_shift,
                                    ctx->p_Wo,
                                    false,
                                    &q_wo,
                                    &wo);
            rocke_conv_magic_divmod(b,
                                    q_wo,
                                    ctx->p_magic_m_Ho_mult,
                                    ctx->p_magic_m_Ho_shift,
                                    ctx->p_Ho,
                                    false,
                                    &q_ho,
                                    &ho);
            dout = NULL;
            if(is_3d)
                rocke_conv_magic_divmod(b,
                                        q_ho,
                                        ctx->p_magic_m_Do_mult,
                                        ctx->p_magic_m_Do_shift,
                                        ctx->p_Do,
                                        false,
                                        &q_do,
                                        &dout);
            frag_do[mi] = dout;
            frag_ho[mi] = ho;
            ctx->whalo_wo[mi] = wo;
        }
    }

    rocke_coalesced_tile_loader_t halo_loader;
    {
        const int load_vec_a = spec->has_vector_size_a ? spec->vector_size_a : ctx->load_vec;
        if(rocke_coalesced_tile_loader_from_tile(
               ctx->whalo_rows, ctx->block_k, ctx->threads, load_vec_a, true, &halo_loader)
           != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "whalo: halo A loader does not tile");
            return;
        }
        halo_loader.elem_dtype = ctx->ir_dtype_a;
    }
    rocke_loads_descriptor_fn b_fn
        = (ctx->b_descriptor_fn != NULL) ? ctx->b_descriptor_fn : rocke_conv_b_descriptor;

    char zy_names[ROCKE_CONV_MAX_ACCS][48];
    char cc_names[ROCKE_CONV_MAX_ACCS][48];
    char x_names[ROCKE_CONV_MAX_ACCS][48];
    rocke_iter_arg_t zy_args[ROCKE_CONV_MAX_ACCS];
    rocke_iter_arg_t cc_args[ROCKE_CONV_MAX_ACCS];
    rocke_iter_arg_t x_args[ROCKE_CONV_MAX_ACCS];
    for(int i = 0; i < num_accs; ++i)
    {
        snprintf(zy_names[i], sizeof(zy_names[i]), "%s", ctx->acc_names[i]);
        zy_args[i].name = zy_names[i];
        zy_args[i].init = ctx->acc_inits[i];
    }
    rocke_for_t zy_for
        = rocke_b_scf_for_iter(b, c0, n_zy, c1, zy_args, num_accs, "zy", false, true);
    if(!rocke_ir_builder_ok(b))
        return;
    rocke_b_region_enter(b, zy_for.body);
    {
        rocke_value_t* zy = zy_for.iv;
        rocke_value_t *dz = NULL, *dy, *shift_zy;
        if(is_3d)
        {
            rocke_value_t* z = rocke_b_div(b, zy, ctx->p_Y);
            rocke_value_t* z_y = rocke_b_mul(b, z, ctx->p_Y);
            rocke_value_t* y = rocke_b_sub(b, zy, z_y);
            rocke_value_t* z_d = rocke_b_mul(b, z, ctx->p_dD);
            dz = rocke_b_sub(b, z_d, ctx->p_pD);
            rocke_value_t* y_d = rocke_b_mul(b, y, ctx->p_dH);
            dy = rocke_b_sub(b, y_d, ctx->p_pH);
            rocke_value_t* sz = rocke_b_mul(b, dz, hw_i);
            rocke_value_t* sy = rocke_b_mul(b, dy, ctx->p_Wi);
            shift_zy = rocke_b_add(b, sz, sy);
        }
        else
        {
            /* 2-D: the tap row is the loop index. */
            rocke_value_t* y_d = rocke_b_mul(b, zy, ctx->p_dH);
            dy = rocke_b_sub(b, y_d, ctx->p_pH);
            shift_zy = rocke_b_mul(b, dy, ctx->p_Wi);
        }
        rocke_value_t* base = rocke_b_add(b, ctx->block_m_off_v, shift_zy);
        ctx->whalo_q0 = rocke_b_sub(b, base, ctx->p_pW);
        for(int mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            if(is_3d)
            {
                rocke_value_t* di = rocke_b_add(b, frag_do[mi], dz);
                rocke_value_t* d_ok = rocke_b_cmp_ult(b, di, ctx->p_Di);
                rocke_value_t* hi = rocke_b_add(b, frag_ho[mi], dy);
                rocke_value_t* h_ok = rocke_b_cmp_ult(b, hi, ctx->p_Hi);
                ctx->whalo_dh_ok[mi] = rocke_b_land(b, d_ok, h_ok);
            }
            else
            {
                rocke_value_t* hi = rocke_b_add(b, frag_ho[mi], dy);
                ctx->whalo_dh_ok[mi] = rocke_b_cmp_ult(b, hi, ctx->p_Hi);
            }
        }
        rocke_value_t* k_zy = rocke_b_mul(b, zy, x_cpg);
        conv_whalo_names(ctx, "_c", zy_for.iter_vars, cc_names, cc_args);
        rocke_for_t cc_for = rocke_b_scf_for_iter(
            b, c0, ctx->p_cpg, ctx->c_block_k, cc_args, num_accs, "cc", false, true);
        rocke_b_region_enter(b, cc_for.body);
        {
            rocke_value_t* cc = cc_for.iv;
            ctx->whalo_c_off
                = (ctx->split_group_base != NULL) ? rocke_b_add(b, ctx->split_group_base, cc) : cc;
            rocke_ctl_staged_t a_st;
            a_st.count = 0;
            rocke_coalesced_tile_loader_load_global(
                b, &halo_loader, ctx->tid, conv_whalo_a_descriptor, ctx, ctx->a_rsrc, NULL, &a_st);
            conv_pgr_store(ctx, &halo_loader, ctx->A_smem, &a_st);
            conv_whalo_names(ctx, "_x", cc_for.iter_vars, x_names, x_args);
            rocke_for_t x_for
                = rocke_b_scf_for_iter(b, c0, ctx->p_X, c1, x_args, num_accs, "xt", false, true);
            rocke_b_region_enter(b, x_for.body);
            {
                rocke_value_t* xt = x_for.iv;
                rocke_value_t* x_c = rocke_b_mul(b, xt, ctx->p_cpg);
                rocke_value_t* k_x = rocke_b_add(b, k_zy, x_c);
                ctx->k_off_capture = rocke_b_add(b, k_x, cc);
                rocke_ctl_staged_t b_st;
                b_st.count = 0;
                rocke_coalesced_tile_loader_load_global(
                    b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, &b_st);
                conv_pgr_store(ctx, &ctx->b_sync_loader, ctx->B_smem, &b_st);
                rocke_b_sync(b);
                ctx->whalo_dw = rocke_b_sub(b, xt, ctx->p_pW);
                ctx->whalo_xt = xt;
                ctx->whalo_zero_row = zero_row;
                ctx->whalo_map = true;
                rocke_value_t* new_accs[ROCKE_CONV_MAX_ACCS];
                rocke_conv_emit_mfma_phase(
                    ctx, ctx->A_smem, ctx->B_smem, x_for.iter_vars, num_accs, new_accs);
                ctx->whalo_map = false;
                rocke_b_sync(b);
                rocke_b_scf_yield(b, new_accs, num_accs);
            }
            rocke_b_region_leave(b);
            rocke_b_scf_yield(b, x_for.op->results, num_accs);
        }
        rocke_b_region_leave(b);
        rocke_b_scf_yield(b, cc_for.op->results, num_accs);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;
    /* Python: accs = named("", zy_for.results) -- the plain loop's inits,
     * under the same names. */
    for(int i = 0; i < num_accs; ++i)
        ctx->acc_inits[i] = zy_for.op->results[i];
    ctx->kloop_k_lo = plain_lo;
}
