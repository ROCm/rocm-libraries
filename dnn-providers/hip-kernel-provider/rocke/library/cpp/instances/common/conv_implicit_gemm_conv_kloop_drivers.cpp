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
#include "rocke/helper_rocke.helpers.pipeline.h"
#include "rocke/instance_conv_implicit_gemm_internal.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

#include <stdio.h> /* snprintf */
#include <string.h> /* memset */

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
 * Mirrors Python emit_prefetch_global_regs_kloop, which the forward
 * (``elif spec.prefetch_global_regs:``) and wgrad K-loop branches both call.
 * The prologue issues tile k_lo's global reads into VGPRs. Each iteration
 * writes the tile it carries to LDS, publishes it, and only then issues tile
 * k+1's reads, which stay in flight under tile k's MFMAs and arrive as the next
 * iteration's carried values. Both barriers are LDS-only: a full barrier would
 * wait for those reads too. The reads issued in the last iteration are never
 * stored.
 *
 * Descriptors: wgrad installs its dY / X descriptors in ctx->a_descriptor_fn /
 * b_descriptor_fn; the forward conv leaves A NULL (rocke_conv_a_descriptor, as
 * its sync load phase uses) and sets B only under group_merge. The range is
 * [kloop_k_lo, kloop_k_hi), which defaults to [0, K_gemm) for an unsplit
 * forward and is the slice for split-K (wgrad sets kloop_k_hi to K_gemm).
 * ===================================================================== */
#define ROCKE_CONV_PGR_MAX_ITER_ARGS (ROCKE_CONV_MAX_ACCS + 2 * ROCKE_CTL_MAX_VECS_PER_THREAD)

void rocke_conv_emit_kloop_prefetch_global_regs(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;

    rocke_loads_descriptor_fn a_fn
        = (ctx->a_descriptor_fn != NULL) ? ctx->a_descriptor_fn : rocke_conv_a_descriptor;
    rocke_loads_descriptor_fn b_fn
        = (ctx->b_descriptor_fn != NULL) ? ctx->b_descriptor_fn : rocke_conv_b_descriptor;
    rocke_value_t* k_lo = (ctx->kloop_k_lo != NULL) ? ctx->kloop_k_lo : ctx->c0;
    rocke_value_t* k_hi = (ctx->kloop_k_hi != NULL) ? ctx->kloop_k_hi : ctx->c_K_gemm;

    /* _load_regs(k_lo) */
    rocke_ctl_staged_t a0;
    rocke_ctl_staged_t b0;
    ctx->k_off_capture = k_lo;
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->a_sync_loader, ctx->tid, a_fn, ctx, ctx->a_rsrc, NULL, &a0);
    rocke_coalesced_tile_loader_load_global(
        b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, &b0);
    if(!rocke_ir_builder_ok(b))
        return;

    const int n_a = a0.count;
    const int n_v = a0.count + b0.count;
    if(num_accs + n_v > ROCKE_CONV_PGR_MAX_ITER_ARGS)
    {
        rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "prefetch_global_regs: %d accumulators + %d staged vectors exceed %d iter args",
            num_accs,
            n_v,
            ROCKE_CONV_PGR_MAX_ITER_ARGS);
        return;
    }

    rocke_iter_arg_t iter_args[ROCKE_CONV_PGR_MAX_ITER_ARGS];
    char reg_names[ROCKE_CONV_PGR_MAX_ITER_ARGS][24];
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
        rocke_coalesced_tile_loader_store_lds(b, &ctx->a_sync_loader, ctx->A_smem, &a_cur);
        rocke_coalesced_tile_loader_store_lds(b, &ctx->b_sync_loader, ctx->B_smem, &b_cur);
        rocke_b_sync_lds_only(b);

        /* _load_regs(k0 + block_k) */
        rocke_ctl_staged_t a_next;
        rocke_ctl_staged_t b_next;
        ctx->k_off_capture = rocke_b_add(b, for_op.iv, ctx->c_block_k);
        rocke_coalesced_tile_loader_load_global(
            b, &ctx->a_sync_loader, ctx->tid, a_fn, ctx, ctx->a_rsrc, NULL, &a_next);
        rocke_coalesced_tile_loader_load_global(
            b, &ctx->b_sync_loader, ctx->tid, b_fn, ctx, ctx->b_rsrc, NULL, &b_next);

        ctx->k_off_capture = for_op.iv;
        rocke_value_t* yields[ROCKE_CONV_PGR_MAX_ITER_ARGS];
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

    /* final_accs = for_op.results[:n_acc] */
    rocke_conv_set_final_accs(ctx, for_op.op->results, num_accs);
}

/* ===================================================================== *
 * dtl: the DMA-staged two-stage K loop of the forward patch GEMM
 * ===================================================================== */

/* Python dma_lds_at (_conv_implicit_gemm_common.py). */
void rocke_conv_dma_lds_at(rocke_ir_builder_t* b,
                           rocke_value_t* rsrc,
                           rocke_value_t* base,
                           int imm,
                           rocke_value_t* voff,
                           rocke_value_t* soff)
{
    char tmpl[128];
    snprintf(tmpl,
             sizeof(tmpl),
             "s_add_u32 m0, $3, %d\n\tbuffer_load_dwordx4 $0, $1, $2 offen lds",
             imm);
    rocke_value_t* ops[4] = {voff, rsrc, soff, base};
    rocke_inline_asm_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    (void)rocke_b_inline_asm(b, tmpl, "v,s,s,s,~{m0},~{scc},~{memory}", ops, 4, NULL, 0, &opts);
}

/* Python emit_dtl_load: one K tile of A and B as 16-byte DRAM->LDS DMAs; lane
 * l of wave w in pass p fills packed slot (p * threads + w * 64 + l), whose row
 * r and slot s take the global chunk s ^ (r & (min(cpr, 8) - 1)) of that row. */
static void conv_emit_dtl_load(rocke_conv_build_ctx_t* ctx,
                               rocke_value_t* k_off,
                               rocke_value_t* A_dst,
                               rocke_value_t* B_dst)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_loads_descriptor_fn a_fn
        = (ctx->a_descriptor_fn != NULL) ? ctx->a_descriptor_fn : rocke_conv_a_descriptor;
    rocke_loads_descriptor_fn b_fn
        = (ctx->b_descriptor_fn != NULL) ? ctx->b_descriptor_fn : rocke_conv_b_descriptor;
    const int cpr = ctx->dtl_cpr;
    const int cpr8 = cpr < 8 ? cpr : 8;

    ctx->k_off_capture = k_off;
    rocke_value_t* c_oob = rocke_b_const_i32(b, 2147483647);
    rocke_value_t* c_eb = rocke_b_const_i32(b, 2);
    rocke_value_t* c_cpr = rocke_b_const_i32(b, cpr);
    rocke_value_t* dsts[2] = {A_dst, B_dst};
    const int rows_of[2] = {ctx->block_m, ctx->block_n};
    rocke_loads_descriptor_fn fns[2] = {a_fn, b_fn};
    rocke_value_t* rsrcs[2] = {ctx->a_rsrc, ctx->b_rsrc};
    for(int t = 0; t < 2; ++t)
    {
        rocke_value_t* addr = rocke_b_smem_addr_of(b, dsts[t]);
        rocke_value_t* c_wbytes = rocke_b_const_i32(b, 64 * 16);
        rocke_value_t* w_off = rocke_b_mul(b, ctx->warp_id, c_wbytes);
        rocke_value_t* w_off64 = rocke_b_zext(b, w_off, rocke_i64());
        rocke_value_t* wave_base = rocke_b_smem_ptr_add(b, addr, w_off64);
        rocke_value_t* sbase = rocke_b_readfirstlane(b, rocke_b_trunc(b, wave_base, rocke_i32()));
        const int passes = rows_of[t] * cpr / ctx->threads;
        for(int p_ = 0; p_ < passes; ++p_)
        {
            rocke_value_t* c_pass = rocke_b_const_i32(b, p_ * ctx->threads);
            rocke_value_t* chunk = rocke_b_add(b, ctx->tid, c_pass);
            rocke_value_t* row = rocke_b_div(b, chunk, c_cpr);
            rocke_value_t* slot = rocke_b_mod(b, chunk, c_cpr);
            rocke_value_t* c_m = rocke_b_const_i32(b, cpr8 - 1);
            rocke_value_t* r_m = rocke_b_land(b, row, c_m);
            rocke_value_t* x = rocke_b_xor(b, slot, r_m);
            rocke_value_t* c3 = rocke_b_const_i32(b, 3);
            rocke_value_t* col = rocke_b_shl(b, x, c3);
            rocke_value_t* valid = NULL;
            rocke_value_t* off = fns[t](b, row, col, &valid, ctx);
            rocke_value_t* voff = rocke_b_mul(b, off, c_eb);
            if(valid != NULL)
                voff = rocke_b_select(b, valid, voff, c_oob);
            rocke_conv_dma_lds_at(b, rsrcs[t], sbase, p_ * ctx->threads * 16, voff, ctx->c0);
        }
    }
}

/* Mirrors Python's ``elif spec.dtl:`` K-loop branch: two LDS stages, the
 * loop unrolled 2x so each phase names its stage -- wait for the tile, one
 * barrier (it also retires the other stage's reads of the phase before),
 * refill the other stage, MFMAs on this one. An odd tile count's extra tile
 * reads past K: zeros (descriptor bound). */
void rocke_conv_emit_kloop_dtl(rocke_conv_build_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int num_accs = ctx->num_accs;

    conv_emit_dtl_load(ctx, ctx->c0, ctx->A_smem, ctx->B_smem);
    rocke_value_t* c_2bk = rocke_b_const_i32(b, 2 * ctx->block_k);
    rocke_iter_arg_t iter_args[ROCKE_CONV_MAX_ACCS];
    for(int i = 0; i < num_accs; ++i)
    {
        iter_args[i].name = ctx->acc_names[i];
        iter_args[i].init = ctx->acc_inits[i];
    }
    rocke_for_t for_op = rocke_b_scf_for_iter(
        b, ctx->c0, ctx->c_K_gemm, c_2bk, iter_args, num_accs, "k_dtl", false, true);
    if(!rocke_ir_builder_ok(b))
        return;
    rocke_b_region_enter(b, for_op.body);
    {
        rocke_value_t* state[ROCKE_CONV_MAX_ACCS];
        rocke_value_t* next[ROCKE_CONV_MAX_ACCS];
        for(int i = 0; i < num_accs; ++i)
            state[i] = for_op.iter_vars[i];
        rocke_value_t* stages[2][2] = {{ctx->A_smem, ctx->B_smem}, {ctx->A_smem2, ctx->B_smem2}};
        for(int ph = 0; ph < 2; ++ph)
        {
            rocke_value_t* const* cur = stages[ph];
            rocke_value_t* const* nxt = stages[1 - ph];
            rocke_value_t* k_cur = ph == 0 ? for_op.iv : rocke_b_add(b, for_op.iv, ctx->c_block_k);
            rocke_b_s_waitcnt(b, 0, -1, -1);
            rocke_b_sync(b);
            conv_emit_dtl_load(ctx, rocke_b_add(b, k_cur, ctx->c_block_k), nxt[0], nxt[1]);
            ctx->k_off_capture = k_cur;
            rocke_conv_emit_mfma_phase(ctx, cur[0], cur[1], state, num_accs, next);
            for(int i = 0; i < num_accs; ++i)
                state[i] = next[i];
        }
        rocke_b_scf_yield(b, state, num_accs);
    }
    rocke_b_region_leave(b);
    if(!rocke_ir_builder_ok(b))
        return;
    rocke_b_s_waitcnt(b, 0, -1, -1);
    rocke_b_sync(b);
    rocke_conv_set_final_accs(ctx, for_op.op->results, for_op.op->num_results);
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
