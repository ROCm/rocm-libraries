// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_direct_grouped_build_4c_phases_and_loop.c -- the four 4c
 * IR-emitting phase functions of the C99 port of build_direct_conv_4c
 * (rocke/instances/common/conv_direct_grouped.py, lines 833-1033).
 *
 * SCOPE (this TU):
 *   rocke_dconv4c_prologue          Python lines 833-876 (validate / spec gate,
 *                                 param decls, SSA constants, thread/wave/lane
 *                                 + grid/group decode, buffer rsrcs, the two
 *                                 register-zero vectors).
 *   rocke_dconv4c_load_weights      lines 878-901 (b_desc, k_out_val, the KH*KW
 *                                 per-lane weight loads).
 *   rocke_dconv4c_build_descriptors lines 903-965 (a_desc + 2 embeds, d_desc,
 *                                 acc_tiles zero seed, c_val_groupc, s_consts).
 *   rocke_dconv4c_stream_h_loop     lines 967-1033 (the unrolled H-row loop:
 *                                 OOB-safe A loads, the 4x4x4 MFMA chain into
 *                                 the circular acc slot, the conditional flush
 *                                 to D and the unconditional slot reset).
 *
 * The 4c builder is self-contained: no named closures. The Python prologue's
 * shared locals live in rocke_dconv_4c_ctx_t (see the internal header); the driver
 * (a peer TU) populates ctx->b/spec/arch/p and calls these in Python order.
 *
 * Builder-call sequence is byte-identical to the Python so the emitted IR op
 * stream matches exactly.
 */
#include "rocke/instance_conv_bias.h"
#include "rocke/instance_conv_direct_grouped_internal.h"

#include <stdio.h> /* snprintf (error messages) */
#include <string.h> /* strcmp */

#include "rocke/helper_rocke.helpers.io.h" /* rocke_b_io_ir_type */

/* ===================================================================== *
 *  rocke_dconv4c_prologue -- Python lines 833-876.
 *
 *  NOTE on line 838 (`b = IRBuilder(spec.kernel_name())`): in the C port the
 *  builder is created/initialised by the public entry (rocke_build_direct_conv_4c)
 *  before any phase runs, exactly as the public header documents ("Does NOT
 *  re-init the builder"). So this phase does NOT construct the builder; it only
 *  sets the kernel attr (line 839) and proceeds with param decls onward.
 * ===================================================================== */
bool rocke_dconv4c_check_spec(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_4c_spec_t* spec = ctx->spec;
    char reason[ROCKE_ERR_MSG_CAP];
    rocke_status_t vst;
    bool ok;

    /* Line 833: spec.validate(). */
    vst = rocke_direct_conv_4c_validate(spec, reason, sizeof reason);
    if(vst != ROCKE_OK)
    {
        snprintf(b->err, sizeof b->err, "%s", reason);
        b->status = vst;
        return false;
    }

    /* Lines 834-836: is_valid_spec_4c(spec, arch); raise on reject. */
    ok = rocke_direct_conv_4c_is_valid_spec(spec, ctx->arch, reason, sizeof reason);
    if(!ok)
    {
        ROCKE_ERR_SNPRINTF(b->err,
                           sizeof b->err,
                           "invalid direct_conv_4c spec for %s: %s",
                           ctx->arch ? ctx->arch : "gfx950",
                           reason);
        b->status = ROCKE_ERR_VALUE;
        return false;
    }
    return true;
}

bool rocke_dconv4c_prologue(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_4c_spec_t* spec = ctx->spec;
    const rocke_direct_conv_problem_t* p = &ctx->p;

    /* Lines 833-836: spec.validate(); is_valid_spec_4c gate. */
    if(!rocke_dconv4c_check_spec(ctx))
    {
        return false;
    }

    /* Line 837: p = spec.problem (already copied into ctx->p by the driver). */

    /* io_type = _io_type(p.dtype): f16 or bf16 IR type (emits no IR). */
    ctx->io_type = rocke_b_io_ir_type(b, p->dtype ? p->dtype : "fp16");
    if(ctx->io_type == NULL)
    {
        return false; /* builder sticky error already set by rocke_b_io_ir_type */
    }
    ctx->is_bf16 = (p->dtype != NULL && strcmp(p->dtype, "bf16") == 0) ? 1 : 0;

    /* Line 839: b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block. */
    rocke_attr_set_int(
        b, &b->kernel->attrs, "max_workgroup_size", rocke_direct_conv_4c_threads_per_block(spec));

    /* Lines 841-846: kernel params (AOT kernarg block, conv_abi order). */
    if(ctx->spec->bias)
        rocke_dconv_emit_params_bias(b, &ctx->params, ctx->io_type);
    else
        rocke_dconv_emit_params(b, &ctx->params, "fwd", ctx->io_type);
    ctx->A = ctx->params.A;
    ctx->Bp = ctx->params.Bp;
    ctx->D = ctx->params.D;
    ctx->A_bytes = ctx->params.A_bytes;
    ctx->B_bytes = ctx->params.B_bytes;
    ctx->D_bytes = ctx->params.D_bytes;

    /* Lines 848-857: common SSA constants. */
    ctx->c0 = rocke_b_const_i32(b, 0);
    /* AOT: the store guard bounds against the runtime output width. */
    ctx->c_W = ctx->params.p_Wo;
    ctx->c_cpg = rocke_b_const_i32(b, p->cpg);
    ctx->c_kpg = rocke_b_const_i32(b, p->kpg);
    ctx->c_half_bytes = rocke_b_const_i32(b, 2);
    ctx->oob_sentinel = rocke_b_const_i32(b, ((int64_t)1 << 31) - 1);

    /* Lines 859-863: thread/wave/lane decode. */
    ctx->tid = rocke_b_thread_id_x(b);
    ctx->wave_id = rocke_b_div(b, ctx->tid, rocke_b_const_i32(b, spec->wave_size));
    ctx->lane = rocke_b_mod(b, ctx->tid, rocke_b_const_i32(b, spec->wave_size));
    ctx->batch = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, 4));
    ctx->lane_q = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, 4));

    /* Lines 865-870: grid/group decode. */
    ctx->bx = rocke_b_block_id_x(b);
    ctx->by = rocke_b_block_id_y(b);
    ctx->n = rocke_b_block_id_z(b);
    ctx->q_tile_start = rocke_b_mul(b, ctx->bx, rocke_b_const_i32(b, spec->block_q));
    ctx->group_in_wg
        = rocke_b_add(b, rocke_b_mul(b, ctx->wave_id, rocke_b_const_i32(b, 16)), ctx->batch);
    ctx->g = rocke_b_add(
        b, rocke_b_mul(b, ctx->by, rocke_b_const_i32(b, spec->block_groups)), ctx->group_in_wg);

    /* Lines 872-876: buffer rsrcs + register-zero vectors. */
    ctx->a_rsrc = rocke_b_buffer_rsrc(b, ctx->A, ctx->A_bytes);
    ctx->b_rsrc = rocke_b_buffer_rsrc(b, ctx->Bp, ctx->B_bytes);
    ctx->d_rsrc = rocke_b_buffer_rsrc(b, ctx->D, ctx->D_bytes);
    ctx->io_vec4_zero = rocke_b_zero_vec(b, ctx->io_type, 4);
    ctx->zero_acc = rocke_b_zero_vec_f32(b, 4);

    return rocke_ir_builder_ok(b);
}

/* ===================================================================== *
 *  Fused dgrad weights (spec.dgrad_fused_weights): B is the ORIGINAL weight
 *  W[groups*cpg, KH, KW, kpg] (transposed-problem terms) and lane
 *  (batch, lane_q) needs element e = W[g*cpg + e, KH-1-r, KW-1-s, lane_q].
 *  Every temporary below is materialised in the Python evaluation order so
 *  the emitted op stream is byte-identical.
 * ===================================================================== */

static rocke_value_t* rocke_dconv4c_load_v(rocke_dconv_4c_ctx_t* ctx,
                                           rocke_value_t* rsrc,
                                           rocke_value_t* off,
                                           int dwords)
{
    if(ctx->is_bf16)
        return rocke_b_buffer_load_vN_bf16(ctx->b, rsrc, off, ctx->c0, dwords);
    return rocke_b_buffer_load_vN_f16(ctx->b, rsrc, off, ctx->c0, dwords);
}

/* Gather path: four scalar loads per tap packed into <4 x io>. */
static void rocke_dconv4c_load_weights_dgrad_gather(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    const rocke_tensor_descriptor_t* fw_desc;
    rocke_value_t* fw_k_base;
    int fw_k_stride = p->KH * p->KW * p->kpg;
    int r_const, s_const, e;

    {
        int lengths[4];
        static const char* const coord_names[4] = {"k", "r", "s", "c"};
        lengths[0] = (int)rocke_direct_conv_problem_total_c(p);
        lengths[1] = p->KH;
        lengths[2] = p->KW;
        lengths[3] = p->kpg;
        fw_desc = rocke_tensor_descriptor_naive(b, "B", lengths, 4, NULL, coord_names, 4);
    }
    fw_k_base = rocke_b_mul(b, ctx->g, ctx->c_cpg);
    for(r_const = 0; r_const < p->KH; ++r_const)
    {
        for(s_const = 0; s_const < p->KW; ++s_const)
        {
            const char* in_names[4] = {"k", "r", "s", "c"};
            rocke_value_t* in_values[4];
            rocke_value_t* fw_off = NULL;
            rocke_value_t* fw_valid = NULL;
            rocke_value_t* elems[16];

            in_values[0] = fw_k_base;
            in_values[1] = rocke_b_const_i32(b, p->KH - 1 - r_const);
            in_values[2] = rocke_b_const_i32(b, p->KW - 1 - s_const);
            in_values[3] = ctx->lane_q;
            rocke_transforms_descriptor_offset(
                b, fw_desc, in_names, in_values, 4, &fw_off, &fw_valid);
            for(e = 0; e < p->cpg && e < 16; ++e)
            {
                rocke_value_t* ce = rocke_b_const_i32(b, e * fw_k_stride);
                rocke_value_t* sum = rocke_b_add(b, fw_off, ce);
                rocke_value_t* e_off = rocke_b_mul(b, sum, ctx->c_half_bytes);
                if(ctx->is_bf16)
                    elems[e] = rocke_b_buffer_load_bf16(b, ctx->b_rsrc, e_off, ctx->c0);
                else
                    elems[e] = rocke_b_buffer_load_f16(b, ctx->b_rsrc, e_off, ctx->c0);
            }
            ctx->weights[ctx->n_weights++] = rocke_b_vec_pack(b, elems, p->cpg, ctx->io_type);
        }
    }
}

/* Python _4c_stage_weights_lds: the 16-byte loads of the workgroup's raw W
 * slice. Returns the LDS buffer; the (vec, lds_idx) pairs go to wl_vec /
 * wl_idx and their count to *n_out. The stores are the caller's. */
static rocke_value_t* rocke_dconv4c_stage_weights_lds(rocke_dconv_4c_ctx_t* ctx,
                                                      rocke_value_t** wl_vec,
                                                      rocke_value_t** wl_idx,
                                                      int* n_out)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    const rocke_direct_conv_4c_spec_t* spec = ctx->spec;
    const int threads = rocke_direct_conv_4c_threads_per_block(spec);
    const int wl_group = p->cpg * p->KH * p->KW * p->kpg;
    const int wl_vecs = spec->block_groups * wl_group / 8;
    const int wl_passes = (wl_vecs + threads - 1) / threads;
    rocke_value_t* wl_lds;
    rocke_value_t* wl_base;
    int pi;

    *n_out = 0;
    if(wl_passes > ROCKE_DCONV4C_MAX_WL_PASSES)
    {
        snprintf(b->err,
                 sizeof b->err,
                 "direct_conv_4c dgrad_weights_lds: %d staging passes exceed the C++ bound %d",
                 wl_passes,
                 ROCKE_DCONV4C_MAX_WL_PASSES);
        b->status = ROCKE_ERR_VALUE;
        return NULL;
    }
    {
        int shape[2];
        shape[0] = 1;
        shape[1] = wl_passes * threads * 8;
        wl_lds = rocke_b_smem_alloc(b, ctx->io_type, shape, 2, "lds_w");
    }
    wl_base = rocke_b_mul(b, ctx->by, rocke_b_const_i32(b, spec->block_groups * wl_group));
    for(pi = 0; pi < wl_passes; ++pi)
    {
        rocke_value_t* wl_v = rocke_b_add(b, ctx->tid, rocke_b_const_i32(b, pi * threads));
        rocke_value_t* m8 = rocke_b_mul(b, wl_v, rocke_b_const_i32(b, 8));
        rocke_value_t* sum = rocke_b_add(b, wl_base, m8);
        rocke_value_t* wl_off = rocke_b_mul(b, sum, ctx->c_half_bytes);
        if((pi + 1) * threads > wl_vecs)
        {
            rocke_value_t* lt = rocke_b_cmp_lt(b, wl_v, rocke_b_const_i32(b, wl_vecs));
            wl_off = rocke_b_select(b, lt, wl_off, ctx->oob_sentinel);
        }
        wl_vec[pi] = rocke_dconv4c_load_v(ctx, ctx->b_rsrc, wl_off, 4);
        wl_idx[pi] = rocke_b_mul(b, wl_v, rocke_b_const_i32(b, 8));
    }
    *n_out = wl_passes;
    return wl_lds;
}

/* Python _4c_read_weights_lds: one ds_read_b64_tr_b16 per tap. The transpose
 * read hands lane 16h+4a+b element b of lane 16h+4j+a's 8-byte read, so lane
 * 16h+4j+a reads the kpg-run W[g(4h+a)*cpg + j, KH-1-r, KW-1-s, 0:4].
 * `wave_c` is the wave's 16-group block within the workgroup. */
static void rocke_dconv4c_read_weights_lds(rocke_dconv_4c_ctx_t* ctx,
                                           rocke_value_t* wl_lds,
                                           rocke_value_t* wave_c)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    const int wl_group = p->cpg * p->KH * p->KW * p->kpg;
    rocke_value_t* wl_grp;
    rocke_value_t* wl_lane_base;
    int r_const, s_const;

    {
        rocke_value_t* t1 = rocke_b_mul(b, wave_c, rocke_b_const_i32(b, 16));
        rocke_value_t* t2 = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, 16));
        rocke_value_t* t3 = rocke_b_mul(b, t2, rocke_b_const_i32(b, 4));
        rocke_value_t* t4 = rocke_b_add(b, t1, t3);
        rocke_value_t* t5 = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, 4));
        wl_grp = rocke_b_add(b, t4, t5);
    }
    {
        rocke_value_t* u1 = rocke_b_mul(b, wl_grp, rocke_b_const_i32(b, wl_group));
        rocke_value_t* u2 = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, 4));
        rocke_value_t* u3 = rocke_b_mod(b, u2, rocke_b_const_i32(b, 4));
        rocke_value_t* u4 = rocke_b_mul(b, u3, rocke_b_const_i32(b, p->KH * p->KW * p->kpg));
        wl_lane_base = rocke_b_add(b, u1, u4);
    }
    ctx->n_weights = 0;
    for(r_const = 0; r_const < p->KH; ++r_const)
    {
        for(s_const = 0; s_const < p->KW; ++s_const)
        {
            int tap = (p->KH - 1 - r_const) * p->KW + (p->KW - 1 - s_const);
            rocke_value_t* idx[2];
            idx[0] = ctx->c0;
            idx[1] = rocke_b_add(b, wl_lane_base, rocke_b_const_i32(b, tap * p->kpg));
            ctx->weights[ctx->n_weights++]
                = rocke_b_ds_read_tr16_b64(b, wl_lds, idx, 2, ctx->io_type);
        }
    }
}

/* LDS path of the direct-load kernel: stage, store, barrier, transpose reads. */
static void rocke_dconv4c_load_weights_dgrad_lds(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* wl_vec[ROCKE_DCONV4C_MAX_WL_PASSES];
    rocke_value_t* wl_idx[ROCKE_DCONV4C_MAX_WL_PASSES];
    rocke_value_t* wl_lds;
    int n, pi;

    wl_lds = rocke_dconv4c_stage_weights_lds(ctx, wl_vec, wl_idx, &n);
    if(wl_lds == NULL)
        return;
    for(pi = 0; pi < n; ++pi)
    {
        rocke_value_t* idx[2];
        idx[0] = ctx->c0;
        idx[1] = wl_idx[pi];
        rocke_b_smem_store_vN(b, wl_lds, idx, 2, wl_vec[pi], 8);
    }
    rocke_b_sync(b);
    rocke_dconv4c_read_weights_lds(ctx, wl_lds, ctx->wave_id);
}

/* ===================================================================== *
 *  rocke_dconv4c_load_weights -- Python lines 878-901.
 *
 *  Weights: per (r, s), per lane: B[g*kpg + lane_q, r, s, 0:4].
 * ===================================================================== */
void rocke_dconv4c_load_weights(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    int r_const, s_const;

    /* Lines 883-887: b_desc = TensorDescriptor.naive("B", ...). */
    {
        int lengths[4];
        static const char* const coord_names[4] = {"k_out", "r", "s", "c"};
        lengths[0] = (int)rocke_direct_conv_problem_total_k(p);
        lengths[1] = p->KH;
        lengths[2] = p->KW;
        lengths[3] = p->cpg;
        ctx->b_desc = rocke_tensor_descriptor_naive(b, "B", lengths, 4, NULL, coord_names, 4);
    }

    ctx->n_weights = 0;
    if(ctx->spec->dgrad_weights_lds)
    {
        rocke_dconv4c_load_weights_dgrad_lds(ctx);
        return;
    }
    if(ctx->spec->dgrad_fused_weights)
    {
        rocke_dconv4c_load_weights_dgrad_gather(ctx);
        return;
    }

    /* Line 888: k_out_val = b.add(b.mul(g, c_kpg), lane_q). */
    ctx->k_out_val = rocke_b_add(b, rocke_b_mul(b, ctx->g, ctx->c_kpg), ctx->lane_q);

    /* Lines 889-901: per (r, s) weight loads. */
    for(r_const = 0; r_const < p->KH; ++r_const)
    {
        for(s_const = 0; s_const < p->KW; ++s_const)
        {
            const char* in_names[4] = {"k_out", "r", "s", "c"};
            rocke_value_t* in_values[4];
            rocke_value_t* w_off = NULL;
            rocke_value_t* w_valid = NULL;
            rocke_value_t* w;

            in_values[0] = ctx->k_out_val;
            in_values[1] = rocke_b_const_i32(b, r_const);
            in_values[2] = rocke_b_const_i32(b, s_const);
            in_values[3] = ctx->c0;

            /* b_desc.offset(b, k_out=..., r=..., s=..., c=c0). */
            rocke_transforms_descriptor_offset(
                b, ctx->b_desc, in_names, in_values, 4, &w_off, &w_valid);

            /* _buf_load_vN(b, dtype, b_rsrc, b.mul(w_off, c_half_bytes), c0, 2). */
            {
                rocke_value_t* w_byte_off = rocke_b_mul(b, w_off, ctx->c_half_bytes);
                if(ctx->is_bf16)
                    w = rocke_b_buffer_load_vN_bf16(b, ctx->b_rsrc, w_byte_off, ctx->c0, 2);
                else
                    w = rocke_b_buffer_load_vN_f16(b, ctx->b_rsrc, w_byte_off, ctx->c0, 2);
            }
            ctx->weights[ctx->n_weights++] = w;
        }
    }
}

/* ===================================================================== *
 *  rocke_dconv4c_build_descriptors -- Python lines 903-965.
 *
 *  a_desc (naive + 2 embeds), d_desc (naive), acc_tiles zero seed,
 *  c_val_groupc, s_consts. Also derives q_tiles_per_wave / n_iters.
 * ===================================================================== */
void rocke_dconv4c_build_descriptors(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    int qt, slot, s;

    /* Line 903: q_tiles_per_wave = spec.block_q // 4. */
    ctx->q_tiles_per_wave = ctx->spec->block_q / 4;

    /* Lines 904-906: acc_tiles[qt] = [zero_acc, zero_acc, zero_acc]. The Python
     * seeds exactly p.KH (=3) slots per qt; the literal triple is KH-wide. */
    for(qt = 0; qt < ctx->q_tiles_per_wave; ++qt)
    {
        for(slot = 0; slot < p->KH; ++slot)
        {
            ctx->acc_tiles[qt][slot] = ctx->zero_acc;
        }
    }

    /* Line 907: n_iters = p.H + p.KH - 1. */
    ctx->n_iters = p->H + p->KH - 1;

    /* Lines 925-946: a_desc with runtime extents. Only PAD and stride stay
     * build-time -- they shape the filter-tap offsets, so they are kernel
     * capabilities rather than shape. */
    {
        rocke_dynamic_tensor_descriptor_t* a_dyn
            = rocke_dconv_a_descriptor_dynamic(b, &ctx->params, p->PAD, p->stride, "wo", "s");
        if(!a_dyn)
            return;
        ctx->a_desc = &a_dyn->base;
    }

    /* Output descriptor D[N, Ho, Wo, total_k] in NHWK. */
    {
        rocke_dynamic_tensor_descriptor_t* d_dyn
            = rocke_dconv_d_descriptor_dynamic(b, &ctx->params);
        if(!d_dyn)
            return;
        ctx->d_desc = &d_dyn->base;
    }
    /* Conv + bias: bias[g*kpg .. +4) (the lane's output channels), as fp32,
     * added to every flushed accumulator. */
    if(ctx->spec->bias)
    {
        rocke_value_t* bias_rsrc
            = rocke_conv_bias_rsrc(b, ctx->params.Bias, ctx->params.Bias_bytes);
        ctx->bias_acc = rocke_conv_bias_load_vec_f32(
            b, bias_rsrc, rocke_b_mul(b, ctx->g, ctx->c_kpg), 4, ctx->io_type, ctx->c0);
    }

    /* Line 959: c_val_groupc = b.mul(g, c_cpg). */
    ctx->c_val_groupc = rocke_b_mul(b, ctx->g, ctx->c_cpg);

    /* Line 965: s_consts = [b.const_i32(s) for s in range(p.KW)]. */
    ctx->n_s_consts = 0;
    for(s = 0; s < p->KW; ++s)
    {
        ctx->s_consts[ctx->n_s_consts++] = rocke_b_const_i32(b, s);
    }
}

/* ===================================================================== *
 *  rocke_dconv4c_stream_h_loop -- Python lines 967-1033.
 *
 *  The unrolled H-row loop. For each of n_iters rows: gather per-(qt,s) OOB-safe
 *  A inputs, run the per-(qt,r,s) 4x4x4 MFMA chain into the circular acc slot,
 *  conditionally flush the oldest slot to D, then unconditionally reset it.
 * ===================================================================== */
rocke_kernel_def_t* rocke_dconv4c_stream_h_loop(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    int j, qt, s_idx, r_const, s_const;
    int KH = p->KH;
    int q_tiles = ctx->q_tiles_per_wave;
    int num_accs = q_tiles * KH;

    rocke_iter_arg_t iter_args[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS];
    char acc_names[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS][32];
    rocke_value_t* accs_flat[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS];
    rocke_for_t for_op;
    rocke_value_t* y_base;
    int UNROLL;
    rocke_value_t* c_unroll;
    rocke_value_t* n_iters_v;

    /* AOT: Hi is a kernarg, so the trip count is runtime. The only
     * build-time periodicity in this variant is the accumulator slot rotation
     * (period KH) -- 4c reads straight from DRAM, with no LDS ping-pong -- so
     * the body is unrolled KH times. The step is then a multiple of KH, which
     * keeps the loop variable at 0 mod KH and every slot index a constant.
     *
     * The trip count rounds up; rows past the image zero-fill through the A
     * descriptor's 0 <= h < Hi bound and the flush predicate drops them. */
    UNROLL = rocke_dconv_row_loop_unroll(KH, /*lds_ping_pong=*/false);
    c_unroll = rocke_b_const_i32(b, UNROLL);
    n_iters_v = rocke_b_add(b, ctx->params.p_Hi, rocke_b_const_i32(b, KH - 1));

    if(num_accs > (int)(sizeof(iter_args) / sizeof(iter_args[0])))
    {
        if(b->status == ROCKE_OK)
            b->status = ROCKE_ERR_VALUE; /* too many accumulator slots */
        return NULL;
    }

    for(qt = 0; qt < q_tiles; ++qt)
    {
        int pi;
        for(pi = 0; pi < KH; ++pi)
        {
            int idx = qt * KH + pi;
            snprintf(acc_names[idx], sizeof(acc_names[0]), "acc_q%d_p%d", qt, pi);
            iter_args[idx].name = acc_names[idx];
            iter_args[idx].init = ctx->zero_acc;
        }
    }

    for_op = rocke_b_scf_for_iter(b,
                                  ctx->c0,
                                  n_iters_v,
                                  c_unroll,
                                  iter_args,
                                  num_accs,
                                  "y_row",
                                  /*unroll=*/false,
                                  /*elide_trailing_barrier=*/false);
    y_base = for_op.iv;
    {
        int i;
        for(i = 0; i < for_op.num_iter_vars; ++i)
            accs_flat[i] = for_op.iter_vars[i];
    }

    rocke_b_region_enter(b, for_op.body);
    for(j = 0; j < UNROLL; ++j)
    {
        rocke_value_t* y_iter = rocke_b_add(b, y_base, rocke_b_const_i32(b, j));
        rocke_value_t* inputs_by_qtile[ROCKE_DCONV_MAX_QTILES][16];
        int P_FLUSH;
        rocke_value_t* p_flush_v;
        rocke_value_t* row_ok;
        rocke_value_t* ho_row_v;
        rocke_value_t* k_out_base;

        /* Gather A inputs per (qt, s). */
        for(qt = 0; qt < q_tiles; ++qt)
        {
            rocke_value_t* q_base = rocke_b_add(b, ctx->q_tile_start, rocke_b_const_i32(b, qt * 4));
            rocke_value_t* q_pos = rocke_b_add(b, q_base, ctx->lane_q);

            for(s_idx = 0; s_idx < ctx->n_s_consts; ++s_idx)
            {
                rocke_value_t* s_val = ctx->s_consts[s_idx];
                const char* in_names[5] = {"n", "y_iter", "wo", "s", "c"};
                rocke_value_t* in_values[5];
                rocke_value_t* a_off = NULL;
                rocke_value_t* valid = NULL;
                rocke_value_t* safe_a;
                rocke_value_t* vec;

                in_values[0] = ctx->n;
                in_values[1] = y_iter;
                in_values[2] = q_pos;
                in_values[3] = s_val;
                in_values[4] = ctx->c_val_groupc;

                if(!rocke_transforms_descriptor_offset(
                       b, ctx->a_desc, in_names, in_values, 5, &a_off, &valid))
                {
                    return NULL;
                }
                safe_a = rocke_b_select(
                    b, valid, rocke_b_mul(b, a_off, ctx->c_half_bytes), ctx->oob_sentinel);
                if(ctx->is_bf16)
                    vec = rocke_b_buffer_load_vN_bf16(b, ctx->a_rsrc, safe_a, ctx->c0, 2);
                else
                    vec = rocke_b_buffer_load_vN_f16(b, ctx->a_rsrc, safe_a, ctx->c0, 2);
                vec = rocke_b_select(b, valid, vec, ctx->io_vec4_zero);
                inputs_by_qtile[qt][s_idx] = vec;
            }
        }

        /* The per-(qt, r, s) 4x4x4 MFMA chain. */
        for(qt = 0; qt < q_tiles; ++qt)
        {
            rocke_value_t** inputs = inputs_by_qtile[qt];
            for(r_const = 0; r_const < KH; ++r_const)
            {
                /* y_base is 0 mod KH, so the rotating slot collapses to j. */
                int p_idx = (((j - r_const) % KH) + KH) % KH;
                int flat = qt * KH + p_idx;
                rocke_value_t* acc = accs_flat[flat];
                for(s_const = 0; s_const < p->KW; ++s_const)
                {
                    /* _mfma(b, dtype, "4x4x4", w, x, acc). */
                    if(ctx->is_bf16)
                        acc = rocke_b_mfma_f32_4x4x4_bf16(
                            b, ctx->weights[r_const * p->KW + s_const], inputs[s_const], acc);
                    else
                        acc = rocke_b_mfma_f32_4x4x4_f16(
                            b, ctx->weights[r_const * p->KW + s_const], inputs[s_const], acc);
                }
                accs_flat[flat] = acc;
            }
        }

        /* Flush the slot this row completed, then ALWAYS reset it: the first
         * KH-1 rows have a negative flush index and would otherwise leak
         * their r = KH-1 term into a slot a later real output row flushes. */
        P_FLUSH = (((j - (KH - 1)) % KH) + KH) % KH;
        p_flush_v = rocke_b_add(b, y_base, rocke_b_const_i32(b, j - (KH - 1)));
        {
            rocke_value_t* ge = rocke_b_cmp_ge(b, p_flush_v, ctx->c0);
            rocke_value_t* lt = rocke_b_cmp_lt(b, p_flush_v, ctx->params.p_Hi);
            row_ok = rocke_b_land(b, ge, lt);
        }
        if(p->stride > 1)
        {
            rocke_value_t* c_stride_v = rocke_b_const_i32(b, p->stride);
            rocke_value_t* md = rocke_b_mod(b, p_flush_v, c_stride_v);
            rocke_value_t* eq = rocke_b_cmp_eq(b, md, ctx->c0);
            row_ok = rocke_b_land(b, row_ok, eq);
            ho_row_v = rocke_b_div(b, p_flush_v, c_stride_v);
        }
        else
        {
            ho_row_v = p_flush_v;
        }
        ho_row_v = rocke_b_select(b, row_ok, ho_row_v, ctx->c0);

        k_out_base = rocke_b_mul(b, ctx->g, ctx->c_kpg);
        for(qt = 0; qt < q_tiles; ++qt)
        {
            int flat = qt * KH + P_FLUSH;
            rocke_value_t* acc = accs_flat[flat];
            if(ctx->bias_acc != NULL)
                acc = rocke_conv_bias_add(b, acc, ctx->bias_acc);
            rocke_value_t* q_base = rocke_b_add(b, ctx->q_tile_start, rocke_b_const_i32(b, qt * 4));
            rocke_value_t* out_q = rocke_b_add(b, q_base, ctx->lane_q);
            rocke_value_t* store_ok = rocke_b_land(b, row_ok, rocke_b_cmp_lt(b, out_q, ctx->c_W));
            const char* in_names[4] = {"n", "h", "w", "k"};
            rocke_value_t* in_values[4];
            rocke_value_t* d_base = NULL;
            rocke_value_t* d_valid = NULL;
            rocke_value_t* safe_d;
            rocke_value_t* acc_h;

            in_values[0] = ctx->n;
            in_values[1] = ho_row_v;
            in_values[2] = out_q;
            in_values[3] = k_out_base;

            if(!rocke_transforms_descriptor_offset(
                   b, ctx->d_desc, in_names, in_values, 4, &d_base, &d_valid))
            {
                return NULL;
            }
            safe_d = rocke_b_select(
                b, store_ok, rocke_b_mul(b, d_base, ctx->c_half_bytes), ctx->oob_sentinel);
            /* MFMA 4x4x4 wave64 per-lane output layout:
             *   acc[i] -> D[n, ho_row, out_q, g*kpg + i]  for i in 0..3 */
            if(ctx->is_bf16)
            {
                acc_h = rocke_b_vec_trunc_f32_to_bf16(b, acc);
                rocke_b_buffer_store_vN_bf16(b, ctx->d_rsrc, safe_d, ctx->c0, acc_h, 2);
            }
            else
            {
                acc_h = rocke_b_vec_trunc_f32_to_f16(b, acc);
                rocke_b_buffer_store_vN_f16(b, ctx->d_rsrc, safe_d, ctx->c0, acc_h, 2);
            }
            accs_flat[flat] = ctx->zero_acc;
        }
    }
    rocke_b_scf_yield(b, accs_flat, num_accs);
    rocke_b_region_leave(b);

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}

/* ===================================================================== *
 *  rocke_dconv4c_build_staged -- Python _build_direct_conv_4c_staged.
 *
 *  Row-staged 4c dgrad kernel (spec.stage_rows) with fused LDS weights. The
 *  workgroup is (block_groups/16) channel waves x waves_q q waves. Per input
 *  row every thread issues the next row's 16-byte loads, the waves run their
 *  KH*KW 4x4x4 MFMAs from the current LDS row, then the next row is committed
 *  to the other LDS buffer behind a barrier.
 *
 *  AOT: the rows stream through a runtime scf.for over the padded row index
 *  y (input row y - PAD, output row y - (KH - 1)) from PAD to p_Hi + KH - 1,
 *  unrolled lcm(KH, 2) times so the ping-pong buffer and the accumulator
 *  slots are build-time constants. Rows outside [0, p_Hi) load zeros through
 *  the sentinel and drop their stores the same way; row and pixel offsets
 *  come from the stride kernargs. Every temporary is bound in Python
 *  evaluation order.
 * ===================================================================== */

/* The per-chunk loader state of one row-staging pass. */
typedef struct rocke_dconv4c_row_chunk
{
    rocke_value_t* ok;
    rocke_value_t* base_bytes;
    rocke_value_t* lds_idx;
} rocke_dconv4c_row_chunk_t;

/* issue_row(h): the 16-byte loads of runtime input row h. */
static void rocke_dconv4c_staged_issue_row(rocke_dconv_4c_ctx_t* ctx,
                                           const rocke_dconv4c_row_chunk_t* chunks,
                                           int passes,
                                           rocke_value_t* h,
                                           rocke_value_t* a_row_bytes,
                                           rocke_value_t** vecs)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* ge;
    rocke_value_t* lt;
    rocke_value_t* row_ok;
    rocke_value_t* row_off;
    int pi;

    ge = rocke_b_cmp_ge(b, h, ctx->c0);
    lt = rocke_b_cmp_lt(b, h, ctx->params.p_Hi);
    row_ok = rocke_b_land(b, ge, lt);
    row_off = rocke_b_mul(b, h, a_row_bytes);
    for(pi = 0; pi < passes; ++pi)
    {
        rocke_value_t* both = rocke_b_land(b, chunks[pi].ok, row_ok);
        rocke_value_t* sum = rocke_b_add(b, chunks[pi].base_bytes, row_off);
        rocke_value_t* off = rocke_b_select(b, both, sum, ctx->oob_sentinel);
        vecs[pi] = rocke_dconv4c_load_v(ctx, ctx->a_rsrc, off, 4);
    }
}

/* commit_row(loads, buf). */
static void rocke_dconv4c_staged_commit_row(rocke_dconv_4c_ctx_t* ctx,
                                            const rocke_dconv4c_row_chunk_t* chunks,
                                            int passes,
                                            rocke_value_t* const* vecs,
                                            rocke_value_t* buf)
{
    int pi;
    for(pi = 0; pi < passes; ++pi)
    {
        rocke_value_t* idx[2];
        idx[0] = ctx->c0;
        idx[1] = chunks[pi].lds_idx;
        rocke_b_smem_store_vN(ctx->b, buf, idx, 2, vecs[pi], 8);
    }
}

rocke_kernel_def_t* rocke_dconv4c_build_staged(rocke_dconv_4c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_4c_spec_t* spec = ctx->spec;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    rocke_dconv4c_staged_geo_t geo;
    int NWC, THREADS, BC, VPC, ROW_STRIDE, NCHUNK, PASSES, ROW_ELEMS, UNROLL;
    int n_wl, pi, j;
    rocke_value_t* wave_c;
    rocke_value_t* wave_q;
    rocke_value_t* q0;
    rocke_value_t* wl_lds;
    rocke_value_t* wl_vec[ROCKE_DCONV4C_MAX_WL_PASSES];
    rocke_value_t* wl_idx[ROCKE_DCONV4C_MAX_WL_PASSES];
    rocke_dconv4c_row_chunk_t chunks[ROCKE_DCONV4C_MAX_ROW_PASSES];
    rocke_value_t* first_loads[ROCKE_DCONV4C_MAX_ROW_PASSES];
    rocke_value_t* a_img;
    rocke_value_t* a_row_bytes;
    rocke_value_t* bufs[2];
    rocke_value_t* x_col;
    rocke_value_t* x_base;
    rocke_value_t* out_q;
    rocke_value_t* out_q_ok;
    rocke_value_t* d_base;
    rocke_value_t* d_row_bytes;
    rocke_value_t* y_end;
    rocke_value_t* lower;
    rocke_value_t* step;
    rocke_iter_arg_t iter_args[ROCKE_DCONV_MAX_ACC_SLOTS];
    char acc_names[ROCKE_DCONV_MAX_ACC_SLOTS][32];
    rocke_value_t* accs[ROCKE_DCONV_MAX_ACC_SLOTS];
    rocke_for_t for_op;
    rocke_value_t* y_base;

    if(!rocke_dconv4c_check_spec(ctx))
    {
        return NULL;
    }
    ctx->io_type = rocke_b_io_ir_type(b, p->dtype ? p->dtype : "fp16");
    if(ctx->io_type == NULL)
    {
        return NULL;
    }
    ctx->is_bf16 = (p->dtype != NULL && strcmp(p->dtype, "bf16") == 0) ? 1 : 0;

    NWC = spec->block_groups / 16;
    THREADS = rocke_direct_conv_4c_threads_per_block(spec);
    rocke_dconv4c_staged_geometry(spec, &geo);
    BC = geo.bc;
    VPC = geo.vpc;
    ROW_STRIDE = geo.row_stride;
    NCHUNK = geo.nchunk;
    PASSES = geo.passes;
    ROW_ELEMS = geo.row_elems;
    if(PASSES > ROCKE_DCONV4C_MAX_ROW_PASSES || p->KH > ROCKE_DCONV_MAX_ACC_SLOTS)
    {
        snprintf(b->err,
                 sizeof b->err,
                 "direct_conv_4c stage_rows: %d row passes or KH %d exceed the C++ bounds",
                 PASSES,
                 p->KH);
        b->status = ROCKE_ERR_VALUE;
        return NULL;
    }

    /* b.kernel.attrs["max_workgroup_size"] = THREADS */
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", THREADS);
    rocke_dconv_emit_params(b, &ctx->params, "fwd", ctx->io_type);
    ctx->A = ctx->params.A;
    ctx->Bp = ctx->params.Bp;
    ctx->D = ctx->params.D;

    ctx->c0 = rocke_b_const_i32(b, 0);
    ctx->c_half_bytes = rocke_b_const_i32(b, 2);
    ctx->oob_sentinel = rocke_b_const_i32(b, ((int64_t)1 << 31) - 1);
    ctx->tid = rocke_b_thread_id_x(b);
    ctx->wave_id = rocke_b_div(b, ctx->tid, rocke_b_const_i32(b, spec->wave_size));
    ctx->lane = rocke_b_mod(b, ctx->tid, rocke_b_const_i32(b, spec->wave_size));
    ctx->batch = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, 4));
    ctx->lane_q = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, 4));
    wave_c = rocke_b_mod(b, ctx->wave_id, rocke_b_const_i32(b, NWC));
    wave_q = rocke_b_div(b, ctx->wave_id, rocke_b_const_i32(b, NWC));

    ctx->bx = rocke_b_block_id_x(b);
    ctx->by = rocke_b_block_id_y(b);
    ctx->n = rocke_b_block_id_z(b);
    q0 = rocke_b_mul(b, ctx->bx, rocke_b_const_i32(b, spec->block_q));
    {
        rocke_value_t* t = rocke_b_mul(b, wave_c, rocke_b_const_i32(b, 16));
        ctx->group_in_wg = rocke_b_add(b, t, ctx->batch);
    }
    {
        rocke_value_t* t = rocke_b_mul(b, ctx->by, rocke_b_const_i32(b, spec->block_groups));
        ctx->g = rocke_b_add(b, t, ctx->group_in_wg);
    }

    ctx->a_rsrc = rocke_b_buffer_rsrc(b, ctx->A, ctx->params.A_bytes);
    ctx->b_rsrc = rocke_b_buffer_rsrc(b, ctx->Bp, ctx->params.B_bytes);
    ctx->d_rsrc = rocke_b_buffer_rsrc(b, ctx->D, ctx->params.D_bytes);
    ctx->zero_acc = rocke_b_zero_vec_f32(b, 4);

    /* ---- fused dgrad weights via LDS (the wave's group block is wave_c). */
    wl_lds = rocke_dconv4c_stage_weights_lds(ctx, wl_vec, wl_idx, &n_wl);
    if(wl_lds == NULL)
    {
        return NULL;
    }

    /* ---- input row loader: chunk -> (column, 16-byte channel vector). Same
     * padding: the input width is the output width. */
    ctx->c_W = ctx->params.p_Wi;
    a_img = rocke_b_mul(b, ctx->n, ctx->params.p_A_stride_n);
    a_row_bytes = rocke_b_mul(b, ctx->params.p_A_stride_hi, ctx->c_half_bytes);
    for(pi = 0; pi < PASSES; ++pi)
    {
        rocke_value_t* chunk = rocke_b_add(b, ctx->tid, rocke_b_const_i32(b, pi * THREADS));
        rocke_value_t* col = rocke_b_div(b, chunk, rocke_b_const_i32(b, VPC));
        rocke_value_t* cv = rocke_b_mod(b, chunk, rocke_b_const_i32(b, VPC));
        rocke_value_t* w_in = rocke_b_add(b, q0, rocke_b_const_i32(b, -p->PAD));
        rocke_value_t* ge;
        rocke_value_t* lt;
        rocke_value_t* ok;
        rocke_value_t* e1;
        rocke_value_t* e2;
        rocke_value_t* e3;
        rocke_value_t* e4;
        rocke_value_t* e5;
        rocke_value_t* elem;
        w_in = rocke_b_add(b, w_in, col);
        ge = rocke_b_cmp_ge(b, w_in, ctx->c0);
        lt = rocke_b_cmp_lt(b, w_in, ctx->c_W);
        ok = rocke_b_land(b, ge, lt);
        if((pi + 1) * THREADS > NCHUNK)
        {
            rocke_value_t* lt2 = rocke_b_cmp_lt(b, chunk, rocke_b_const_i32(b, NCHUNK));
            ok = rocke_b_land(b, ok, lt2);
        }
        /* elem = (a_img + w_in*stride_wi) + (by*BC + cv*8) */
        e1 = rocke_b_mul(b, w_in, ctx->params.p_A_stride_wi);
        e2 = rocke_b_add(b, a_img, e1);
        e3 = rocke_b_mul(b, ctx->by, rocke_b_const_i32(b, BC));
        e4 = rocke_b_mul(b, cv, rocke_b_const_i32(b, 8));
        e5 = rocke_b_add(b, e3, e4);
        elem = rocke_b_add(b, e2, e5);
        chunks[pi].ok = ok;
        chunks[pi].base_bytes = rocke_b_mul(b, elem, ctx->c_half_bytes);
        {
            rocke_value_t* l1 = rocke_b_mul(b, col, rocke_b_const_i32(b, ROW_STRIDE));
            rocke_value_t* l2 = rocke_b_mul(b, cv, rocke_b_const_i32(b, 8));
            chunks[pi].lds_idx = rocke_b_add(b, l1, l2);
        }
    }

    /* The first streamed row y = PAD is input row 0. */
    rocke_dconv4c_staged_issue_row(ctx, chunks, PASSES, ctx->c0, a_row_bytes, first_loads);
    for(pi = 0; pi < n_wl; ++pi)
    {
        rocke_value_t* idx[2];
        idx[0] = ctx->c0;
        idx[1] = wl_idx[pi];
        rocke_b_smem_store_vN(b, wl_lds, idx, 2, wl_vec[pi], 8);
    }
    rocke_b_sync(b);
    rocke_dconv4c_read_weights_lds(ctx, wl_lds, wave_c);
    /* The transpose reads finish before the (pool-overlaid) row buffers are
     * written. */
    rocke_b_sync(b);
    {
        int shape[2];
        shape[0] = 1;
        shape[1] = ROW_ELEMS;
        bufs[0] = rocke_b_smem_alloc(b, ctx->io_type, shape, 2, "lds_row_a");
        bufs[1] = rocke_b_smem_alloc(b, ctx->io_type, shape, 2, "lds_row_b");
    }
    rocke_dconv4c_staged_commit_row(ctx, chunks, PASSES, first_loads, bufs[p->PAD % 2]);
    rocke_b_sync(b);

    /* Per-lane LDS fragment offset (column wave_q*4 + lane_q, + s per tap). */
    {
        rocke_value_t* t = rocke_b_mul(b, wave_q, rocke_b_const_i32(b, 4));
        x_col = rocke_b_add(b, t, ctx->lane_q);
    }
    {
        rocke_value_t* t1 = rocke_b_mul(b, x_col, rocke_b_const_i32(b, ROW_STRIDE));
        rocke_value_t* t2 = rocke_b_mul(b, ctx->group_in_wg, rocke_b_const_i32(b, p->cpg));
        x_base = rocke_b_add(b, t1, t2);
    }
    out_q = rocke_b_add(b, q0, x_col);
    out_q_ok = rocke_b_cmp_lt(b, out_q, ctx->params.p_Wo);
    {
        rocke_value_t* d1 = rocke_b_mul(b, ctx->n, ctx->params.p_D_stride_n);
        rocke_value_t* d2 = rocke_b_mul(b, out_q, ctx->params.p_D_stride_wo);
        rocke_value_t* d3 = rocke_b_add(b, d1, d2);
        rocke_value_t* d4 = rocke_b_mul(b, ctx->g, rocke_b_const_i32(b, p->kpg));
        rocke_value_t* d5 = rocke_b_add(b, d3, d4);
        d_base = rocke_b_mul(b, d5, ctx->c_half_bytes);
    }
    d_row_bytes = rocke_b_mul(b, ctx->params.p_D_stride_ho, ctx->c_half_bytes);

    /* ---- the runtime row stream. y_base is PAD mod lcm(KH, 2), so the
     * buffer parity and the accumulator slots of unrolled row j are those of
     * y = PAD + j. */
    UNROLL = rocke_dconv_row_loop_unroll(p->KH, /*lds_ping_pong=*/true);
    y_end = rocke_b_add(b, ctx->params.p_Hi, rocke_b_const_i32(b, p->KH - 1));
    for(pi = 0; pi < p->KH; ++pi)
    {
        snprintf(acc_names[pi], sizeof(acc_names[0]), "acc_p%d", pi);
        iter_args[pi].name = acc_names[pi];
        iter_args[pi].init = ctx->zero_acc;
    }
    lower = rocke_b_const_i32(b, p->PAD);
    step = rocke_b_const_i32(b, UNROLL);
    for_op = rocke_b_scf_for_iter(b,
                                  lower,
                                  y_end,
                                  step,
                                  iter_args,
                                  p->KH,
                                  "y_row",
                                  /*unroll=*/false,
                                  /*elide_trailing_barrier=*/false);
    y_base = for_op.iv;
    for(pi = 0; pi < for_op.num_iter_vars; ++pi)
    {
        accs[pi] = for_op.iter_vars[pi];
    }

    rocke_b_region_enter(b, for_op.body);
    for(j = 0; j < UNROLL; ++j)
    {
        const int y_c = p->PAD + j;
        rocke_value_t* y = rocke_b_add(b, y_base, rocke_b_const_i32(b, j));
        rocke_value_t* cur = bufs[y_c % 2];
        rocke_value_t* nxt_loads[ROCKE_DCONV4C_MAX_ROW_PASSES];
        rocke_value_t* xs[ROCKE_DCONV4C_MAX_TAPS];
        const int P_FLUSH = (((y_c - (p->KH - 1)) % p->KH) + p->KH) % p->KH;
        rocke_value_t* p_flush;
        rocke_value_t* flush_ok;
        rocke_value_t* acc_h;
        rocke_value_t* off;
        int s_c, r_c;

        {
            rocke_value_t* h_next = rocke_b_add(b, y, rocke_b_const_i32(b, 1 - p->PAD));
            rocke_dconv4c_staged_issue_row(ctx, chunks, PASSES, h_next, a_row_bytes, nxt_loads);
        }
        for(s_c = 0; s_c < p->KW; ++s_c)
        {
            rocke_value_t* idx[2];
            rocke_value_t* c_s = rocke_b_const_i32(b, (int64_t)s_c * ROW_STRIDE);
            idx[0] = ctx->c0;
            idx[1] = rocke_b_add(b, x_base, c_s);
            xs[s_c] = rocke_b_smem_load_vN(b, cur, idx, 2, ctx->io_type, 4);
        }
        for(s_c = 0; s_c < p->KW; ++s_c)
        {
            for(r_c = 0; r_c < p->KH; ++r_c)
            {
                const int slot = ((y_c - r_c) % p->KH + p->KH) % p->KH;
                rocke_value_t* w = ctx->weights[r_c * p->KW + s_c];
                if(ctx->is_bf16)
                    accs[slot] = rocke_b_mfma_f32_4x4x4_bf16(b, w, xs[s_c], accs[slot]);
                else
                    accs[slot] = rocke_b_mfma_f32_4x4x4_f16(b, w, xs[s_c], accs[slot]);
            }
        }
        rocke_dconv4c_staged_commit_row(ctx, chunks, PASSES, nxt_loads, bufs[(y_c + 1) % 2]);
        rocke_b_sync(b);
        /* Flush output row y - (KH - 1) when it is inside the image, then
         * ALWAYS reset its slot. */
        p_flush = rocke_b_add(b, y, rocke_b_const_i32(b, -(p->KH - 1)));
        {
            rocke_value_t* ge = rocke_b_cmp_ge(b, p_flush, ctx->c0);
            rocke_value_t* lt = rocke_b_cmp_lt(b, p_flush, ctx->params.p_Hi);
            flush_ok = rocke_b_land(b, ge, lt);
        }
        if(ctx->is_bf16)
            acc_h = rocke_b_vec_trunc_f32_to_bf16(b, accs[P_FLUSH]);
        else
            acc_h = rocke_b_vec_trunc_f32_to_f16(b, accs[P_FLUSH]);
        {
            rocke_value_t* both = rocke_b_land(b, out_q_ok, flush_ok);
            rocke_value_t* m = rocke_b_mul(b, p_flush, d_row_bytes);
            rocke_value_t* sum = rocke_b_add(b, d_base, m);
            off = rocke_b_select(b, both, sum, ctx->oob_sentinel);
        }
        if(ctx->is_bf16)
            rocke_b_buffer_store_vN_bf16(b, ctx->d_rsrc, off, ctx->c0, acc_h, 2);
        else
            rocke_b_buffer_store_vN_f16(b, ctx->d_rsrc, off, ctx->c0, acc_h, 2);
        accs[P_FLUSH] = ctx->zero_acc;
    }
    rocke_b_scf_yield(b, accs, p->KH);
    rocke_b_region_leave(b);

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    return b->kernel;
}
