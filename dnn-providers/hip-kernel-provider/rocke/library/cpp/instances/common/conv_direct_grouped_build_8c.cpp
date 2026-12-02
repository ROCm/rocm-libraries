// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_direct_grouped_build_8c.c -- C99 port of build_direct_conv_8c
 * (rocke/instances/common/conv_direct_grouped.py, lines 1215-1555).
 *
 * The 8c kernel uses mfma_f32_16x16x16_f16 (K=16) with two filter S-positions
 * (s=0 and s=1) folded into the K=16 dimension.  The residual s=2 column is
 * handled as a zero-padded K=16 atom (lanes c4 in {2,3} carry zeros).
 * Structurally identical to the 16c non-fold_k32 path except:
 *   - chunk_desc has ch_block_dim=2 (cpg=8 → 2 blocks of 4 channels per group).
 *   - weights_main[r]: one folded K=16 vec4 (s_lane selects s from c4).
 *   - weights_s2[r]:   one s=2 residual K=16 vec4 (zeroed for c4 in {2,3}).
 *   - Two MFMAs per (qt, r): one for the folded main atom, one for the residual.
 *   - Store gate: c4 < kpg/4 = 2 (only c4 in {0,1} carry valid k_out rows).
 *
 * Phase functions: prologue, load_weights, build_chunk_meta, build_descriptors,
 * prologue_prefetch, stream_h_loop.  Byte-identical to the Python source.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.transforms.h"
#include "rocke/instance_conv_direct_grouped.h"
#include <stdio.h>

#include "rocke/instance_conv_bias.h"
#include "rocke/instance_conv_direct_grouped_internal.h"
#include "rocke/ir.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* ===================================================================== *
 *  Prologue  (Python lines 1239-1319)
 * ===================================================================== */
bool rocke_dconv8c_prologue(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_direct_conv_8c_spec_t* spec = ctx->spec;
    char reason[ROCKE_ERR_MSG_CAP];

    /* spec.validate(), then is_valid_spec_8c -- both raise ValueError. */
    if(rocke_direct_conv_8c_validate(spec, reason, sizeof reason) != ROCKE_OK)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
        return false;
    }
    if(!rocke_direct_conv_8c_is_valid_spec(spec, ctx->arch, reason, sizeof reason))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "invalid direct_conv_8c spec for %s: %s", ctx->arch, reason);
        return false;
    }

    ctx->p = spec->problem;

    /* io_type = _io_type(p.dtype): f16 or bf16 IR type. */
    ctx->io_type = rocke_dconv_io_type(b, ctx->p.dtype ? ctx->p.dtype : "fp16");
    if(ctx->io_type == NULL)
    {
        return false; /* builder sticky error already set by rocke_b_io_ir_type */
    }

    /* ---- block geometry ---- */
    ctx->BLOCK_Q = spec->block_q;
    ctx->BLOCK_GROUPS = spec->block_groups;
    ctx->WAVE = spec->wave_size;
    ctx->THREADS = rocke_direct_conv_8c_threads_per_block(spec);
    ctx->LDS_W = (ctx->BLOCK_Q - 1) * ctx->p.stride + ctx->p.KW;
    ctx->LDS_ROW_FP16 = ctx->LDS_W * ctx->BLOCK_GROUPS * ctx->p.cpg;
    ctx->LOAD_VEC = 4;
    ctx->NUM_VEC4 = ctx->LDS_ROW_FP16 / ctx->LOAD_VEC;
    if(ctx->NUM_VEC4 == 0)
    {
        if(b->status == ROCKE_OK)
        {
            b->status = ROCKE_ERR_VALUE;
        }
        return false;
    }
    ctx->PASSES = (ctx->NUM_VEC4 + ctx->THREADS - 1) / ctx->THREADS;
    ctx->q_subtiles = ctx->BLOCK_Q / 16;
    ctx->n_iters = ctx->p.H + ctx->p.KH - 1;

    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", ctx->THREADS);

    /* ---- params (AOT kernarg block, conv_abi order) ---- */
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

    /* ---- SSA constants (Python lines 1266-1274) ---- */
    ctx->c0 = rocke_b_const_i32(b, 0);
    ctx->c_wave = rocke_b_const_i32(b, ctx->WAVE);
    ctx->c_BG = rocke_b_const_i32(b, ctx->BLOCK_GROUPS);
    ctx->c_BQ = rocke_b_const_i32(b, ctx->BLOCK_Q);
    ctx->c_cpg = rocke_b_const_i32(b, ctx->p.cpg);
    ctx->c_kpg = rocke_b_const_i32(b, ctx->p.kpg);
    /* AOT: the store guard bounds against the runtime output width. */
    ctx->c_W = ctx->params.p_Wo;
    ctx->c_BG_cpg = rocke_b_const_i32(b, ctx->BLOCK_GROUPS * ctx->p.cpg);
    ctx->c_half_bytes = rocke_b_const_i32(b, rocke_dconv_elem_bytes(ctx->p.dtype));
    ctx->oob_sentinel = rocke_b_const_i32(b, ((int64_t)1 << 31) - 1);

    /* ---- thread / wave / lane decode (Python lines 1277-1290) ---- */
    ctx->tid = rocke_b_thread_id_x(b);
    ctx->wave_id = rocke_b_div(b, ctx->tid, ctx->c_wave);
    ctx->lane = rocke_b_mod(b, ctx->tid, ctx->c_wave);
    ctx->c4 = rocke_b_div(b, ctx->lane, rocke_b_const_i32(b, 16));
    ctx->q_in_lane = rocke_b_mod(b, ctx->lane, rocke_b_const_i32(b, 16));

    /* s_lane = c4 / 2  (Python: b.div(c4, b.const_i32(2)))
     * ch_lane = (c4 % 2) * 4  (Python: b.mul(b.mod(c4, b.const_i32(2)), b.const_i32(4)))
     * Force Python left-to-right SSA emission. */
    ctx->s_lane = rocke_b_div(b, ctx->c4, rocke_b_const_i32(b, 2));
    {
        rocke_value_t* mod_c4_2 = rocke_b_mod(b, ctx->c4, rocke_b_const_i32(b, 2));
        ctx->ch_lane = rocke_b_mul(b, mod_c4_2, rocke_b_const_i32(b, 4));
    }
    /* lane_in_lo_half = b.cmp_lt(c4, b.const_i32(2)) */
    ctx->lane_in_lo_half = rocke_b_cmp_lt(b, ctx->c4, rocke_b_const_i32(b, 2));

    /* ---- grid / group decode (Python lines 1297-1302) ---- */
    ctx->bx = rocke_b_block_id_x(b);
    ctx->by = rocke_b_block_id_y(b);
    ctx->n = rocke_b_block_id_z(b);
    ctx->g_tile = ctx->by;
    ctx->g = rocke_b_add(b, rocke_b_mul(b, ctx->g_tile, ctx->c_BG), ctx->wave_id);
    ctx->q_tile_start = rocke_b_mul(b, ctx->bx, ctx->c_BQ);

    /* ---- LDS (Python lines 1305-1315) ---- */
    ctx->lds_total_elems = ctx->PASSES * ctx->THREADS * ctx->LOAD_VEC;
    {
        int shape[2];
        shape[0] = 1;
        shape[1] = ctx->lds_total_elems;
        ctx->A_smem = rocke_b_smem_alloc(b, ctx->io_type, shape, 2, "lds_a");
        if(spec->double_buffer)
        {
            ctx->B_smem = rocke_b_smem_alloc(b, ctx->io_type, shape, 2, "lds_b");
        }
        else
        {
            ctx->B_smem = ctx->A_smem;
        }
    }

    ctx->a_rsrc = rocke_b_buffer_rsrc(b, ctx->A, ctx->A_bytes);
    ctx->b_rsrc = rocke_b_buffer_rsrc(b, ctx->Bp, ctx->B_bytes);
    ctx->d_rsrc = rocke_b_buffer_rsrc(b, ctx->D, ctx->D_bytes);

    ctx->io_vec4_zero = rocke_b_zero_vec(b, ctx->io_type, 4);
    ctx->zero_acc = rocke_b_zero_vec_f32(b, 4);

    return rocke_ir_builder_ok(b);
}

/* ===================================================================== *
 *  Weight-load phase  (Python lines 1320-1353)
 *
 *  For each r_const:
 *    weights_main[r]: folded K=16 vec4 — s_lane selects s=0 (c4∈{0,1}) or
 *                     s=1 (c4∈{2,3}), ch_lane selects channel block.
 *    weights_s2[r]:   s=2 residual — valid only for c4∈{0,1}; zeroed otherwise.
 * ===================================================================== */
void rocke_dconv8c_load_weights(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const char* dtype = rocke_direct_conv_problem_dtype(&ctx->p);
    int total_k = (int)rocke_direct_conv_problem_total_k(&ctx->p);
    int r_const;

    /* b_desc = TensorDescriptor.naive("B", [total_k, KH, KW, cpg],
     *                                 coord_names=("k_out","r","s","c")) */
    {
        int lengths[4];
        static const char* const coord_names[4] = {"k_out", "r", "s", "c"};
        lengths[0] = total_k;
        lengths[1] = ctx->p.KH;
        lengths[2] = ctx->p.KW;
        lengths[3] = ctx->p.cpg;
        ctx->b_desc = rocke_tensor_descriptor_naive(b, "B", lengths, 4, NULL, coord_names, 4);
    }

    /* k_out_val = g*kpg + q_in_lane */
    ctx->k_out_val = rocke_b_add(b, rocke_b_mul(b, ctx->g, ctx->c_kpg), ctx->q_in_lane);

    ctx->n_weights = 0;

    for(r_const = 0; r_const < ctx->p.KH; ++r_const)
    {
        rocke_value_t* r_i = rocke_b_const_i32(b, r_const);
        rocke_value_t* w_off_main = NULL;
        rocke_value_t* w_off_s2 = NULL;
        rocke_value_t* valid = NULL;
        rocke_value_t* w_s2 = NULL;

        /* Main atom: s_lane selects s=0 (c4∈{0,1}) or s=1 (c4∈{2,3}).
         * w_off_main, _ = b_desc.offset(b, k_out=k_out_val, r=r_i, s=s_lane, c=ch_lane) */
        {
            const char* in_names[4] = {"k_out", "r", "s", "c"};
            rocke_value_t* in_values[4];
            in_values[0] = ctx->k_out_val;
            in_values[1] = r_i;
            in_values[2] = ctx->s_lane;
            in_values[3] = ctx->ch_lane;
            rocke_transforms_descriptor_offset(
                b, ctx->b_desc, in_names, in_values, 4, &w_off_main, &valid);
        }
        ctx->weights_main[r_const] = rocke_dconv_load_elems(
            b, dtype, ctx->b_rsrc, rocke_b_mul(b, w_off_main, ctx->c_half_bytes), ctx->c0, 4);

        /* Residual s=2 atom: valid only for c4∈{0,1}; zeroed for c4∈{2,3}. */
        {
            const char* in_names[4] = {"k_out", "r", "s", "c"};
            rocke_value_t* in_values[4];
            in_values[0] = ctx->k_out_val;
            in_values[1] = r_i;
            in_values[2] = rocke_b_const_i32(b, 2);
            in_values[3] = ctx->ch_lane;
            rocke_transforms_descriptor_offset(
                b, ctx->b_desc, in_names, in_values, 4, &w_off_s2, &valid);
        }
        w_s2 = rocke_dconv_load_elems(
            b, dtype, ctx->b_rsrc, rocke_b_mul(b, w_off_s2, ctx->c_half_bytes), ctx->c0, 4);
        ctx->weights_s2[r_const] = rocke_b_select(b, ctx->lane_in_lo_half, w_s2, ctx->io_vec4_zero);
    }
    ctx->n_weights = ctx->p.KH;
}

/* ===================================================================== *
 *  Chunk-decode phase  (Python lines 1358-1387)
 *
 *  chunk_desc = naive("chunk_unmerge", [LDS_W, BLOCK_GROUPS, 2],
 *                     coord_names=(W_lds, group_in_wg, ch_block))
 *               .transform(unmerge_magic(...))
 *  Note: ch_block_dim = 2 (cpg=8 → 2 blocks of 4 channels, not 4 as in 16c).
 * ===================================================================== */
void rocke_dconv8c_build_chunk_meta(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    static const char* const coord_names[3] = {"W_lds", "group_in_wg", "ch_block"};
    int lengths[3];
    int pass_idx;
    rocke_tensor_descriptor_t* naive;

    lengths[0] = ctx->LDS_W;
    lengths[1] = ctx->BLOCK_GROUPS;
    lengths[2] = 2; /* cpg=8: 2 blocks of 4 channels */

    naive = rocke_tensor_descriptor_naive(b, "chunk_unmerge", lengths, 3, NULL, coord_names, 3);

    {
        const rocke_transform_t* xforms[1];
        xforms[0] = rocke_unmerge_magic(b, "chunk_idx", coord_names, 3, lengths);
        ctx->chunk_desc = rocke_tensor_descriptor_transform(b, naive, xforms, 1);
    }

    ctx->n_chunk_meta = 0;
    for(pass_idx = 0; pass_idx < ctx->PASSES; ++pass_idx)
    {
        rocke_value_t* chunk_idx
            = rocke_b_add(b, ctx->tid, rocke_b_const_i32(b, pass_idx * ctx->THREADS));

        const char* out_names[8];
        rocke_value_t* out_values[8];
        const char* in_names[1] = {"chunk_idx"};
        rocke_value_t* in_values[1];
        rocke_value_t* ch_block = NULL;
        rocke_value_t* group_in_wg = NULL;
        rocke_value_t* W_lds = NULL;
        int n_out, i;

        in_values[0] = chunk_idx;
        n_out
            = rocke_tensor_descriptor_unmerge_lower(b,
                                                    ctx->chunk_desc,
                                                    in_names,
                                                    in_values,
                                                    1,
                                                    out_names,
                                                    out_values,
                                                    (int)(sizeof out_names / sizeof out_names[0]));
        for(i = 0; i < n_out; ++i)
        {
            if(out_names[i] && out_names[i][0] == 'c' && out_names[i][1] == 'h'
               && out_names[i][2] == '_')
            {
                ch_block = out_values[i];
            }
            else if(out_names[i] && out_names[i][0] == 'g')
            {
                group_in_wg = out_values[i];
            }
            else if(out_names[i] && out_names[i][0] == 'W')
            {
                W_lds = out_values[i];
            }
        }

        ctx->chunk_meta[pass_idx].chunk_idx = chunk_idx;
        ctx->chunk_meta[pass_idx].ch_block = ch_block;
        ctx->chunk_meta[pass_idx].group_in_wg = group_in_wg;
        ctx->chunk_meta[pass_idx].W_lds = W_lds;
        ctx->chunk_meta[pass_idx].in_bounds
            = rocke_b_cmp_lt(b, chunk_idx, rocke_b_const_i32(b, ctx->NUM_VEC4));
        ctx->chunk_meta[pass_idx].abs_group
            = rocke_b_add(b, rocke_b_mul(b, ctx->g_tile, ctx->c_BG), group_in_wg);
        ctx->n_chunk_meta++;
    }
}

/* ===================================================================== *
 *  Descriptor phase  (Python lines 1389-1410, 1478-1482)
 * ===================================================================== */
void rocke_dconv8c_build_descriptors(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_dynamic_tensor_descriptor_t* a_dyn;

    /* AOT: every extent and base stride comes from the kernarg block; PAD and
     * stride stay build-time (they shape the LDS row and the tap offsets).
     * The output descriptor is built inside the streaming-loop phase, where
     * Python builds it. */
    a_dyn = rocke_dconv_a_descriptor_dynamic(
        b, &ctx->params, ctx->p.PAD, ctx->p.stride, "q_pos", "W_lds_pos");
    if(!a_dyn)
        return;
    ctx->a_desc = &a_dyn->base;
}

/* ===================================================================== *
 *  Helper: issue_dram_load for 8c.
 *  Identical logic to the 16c version — the chunk_meta fields have the same
 *  meaning; only ch_block_dim differs (2 instead of 4 in chunk_desc, but the
 *  load formula is the same: abs_group*cpg + ch_block*4).
 * ===================================================================== */
static int rocke_dconv8c_issue_dram_load(rocke_dconv_8c_ctx_t* ctx,
                                         rocke_value_t* y_iter_val,
                                         rocke_value_t** out_vecs,
                                         rocke_value_t** out_lds_idx,
                                         int out_cap)
{
    rocke_ir_builder_t* b = ctx->b;
    int count = 0;
    int i;

    for(i = 0; i < ctx->n_chunk_meta; ++i)
    {
        rocke_value_t* c_val;
        rocke_value_t* a_off_elems;
        rocke_value_t* addr_valid;
        rocke_value_t* valid;
        rocke_value_t* a_off_bytes;
        rocke_value_t* safe_off;
        rocke_value_t* a_vec;
        rocke_value_t* lds_idx;
        const char* off_names[5];
        rocke_value_t* off_vals[5];

        if(count >= out_cap)
        {
            return -1;
        }

        /* c_val = abs_group*cpg + ch_block*4 -- force Python left-to-right SSA. */
        {
            rocke_value_t* mul_ag = rocke_b_mul(b, ctx->chunk_meta[i].abs_group, ctx->c_cpg);
            rocke_value_t* mul_cb
                = rocke_b_mul(b, ctx->chunk_meta[i].ch_block, rocke_b_const_i32(b, 4));
            c_val = rocke_b_add(b, mul_ag, mul_cb);
        }

        off_names[0] = "n";
        off_vals[0] = ctx->n;
        off_names[1] = "y_iter";
        off_vals[1] = y_iter_val;
        off_names[2] = "q_pos";
        off_vals[2] = ctx->q_tile_start;
        off_names[3] = "W_lds_pos";
        off_vals[3] = ctx->chunk_meta[i].W_lds;
        off_names[4] = "c";
        off_vals[4] = c_val;
        if(!rocke_transforms_descriptor_offset(
               b, ctx->a_desc, off_names, off_vals, 5, &a_off_elems, &addr_valid))
        {
            return -1;
        }

        valid = rocke_b_land(b, addr_valid, ctx->chunk_meta[i].in_bounds);
        a_off_bytes = rocke_b_mul(b, a_off_elems, ctx->c_half_bytes);
        safe_off = rocke_b_select(b, valid, a_off_bytes, ctx->oob_sentinel);
        a_vec = rocke_dconv_load_elems(
            b, rocke_direct_conv_problem_dtype(&ctx->p), ctx->a_rsrc, safe_off, ctx->c0, 4);
        a_vec = rocke_b_select(b, valid, a_vec, ctx->io_vec4_zero);
        lds_idx = rocke_b_mul(b, ctx->chunk_meta[i].chunk_idx, rocke_b_const_i32(b, 4));

        out_vecs[count] = a_vec;
        out_lds_idx[count] = lds_idx;
        ++count;
    }
    return count;
}

static void rocke_dconv8c_store_to_lds(rocke_dconv_8c_ctx_t* ctx,
                                       rocke_value_t* const* vecs,
                                       rocke_value_t* const* lds_idx,
                                       int n,
                                       rocke_value_t* lds)
{
    rocke_ir_builder_t* b = ctx->b;
    int i;
    for(i = 0; i < n; ++i)
    {
        rocke_value_t* indices[2];
        indices[0] = ctx->c0;
        indices[1] = lds_idx[i];
        rocke_b_smem_store_vN(b, lds, indices, 2, vecs[i], 4);
    }
}

/* lds_read_input_main(q_subtile, lds) -- per-lane <4 x half> read.
 * W_lds_idx = q_in_lane + q_subtile*16 + s_lane
 * ch_block_idx = ch_lane / 4
 * lds_idx = W_lds_idx*BG_cpg + wave_id*cpg + ch_block_idx*4 */
static rocke_value_t*
    rocke_dconv8c_lds_read_main(rocke_dconv_8c_ctx_t* ctx, int q_subtile, rocke_value_t* lds)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* W_lds_idx;
    rocke_value_t* lds_idx;
    rocke_value_t* indices[2];

    /* W_lds_idx = b.add(
     *     b.mul(b.add(q_in_lane, b.const_i32(q_subtile*16)), b.const_i32(c_stride_8c)),
     *     s_lane)
     * Force Python left-to-right SSA order: inner add first, then mul, then outer add. */
    {
        rocke_value_t* base = rocke_b_add(b, ctx->q_in_lane, rocke_b_const_i32(b, q_subtile * 16));
        W_lds_idx = rocke_b_add(
            b, rocke_b_mul(b, base, rocke_b_const_i32(b, ctx->p.stride)), ctx->s_lane);
    }

    /* lds_idx = W_lds_idx*BG_cpg + wave_id*cpg + (ch_lane/4)*4
     * Python order: ch_block_idx first, then mul_wlds/mul_wave/inner/mul_ch. */
    {
        rocke_value_t* ch_block_idx = rocke_b_div(b, ctx->ch_lane, rocke_b_const_i32(b, 4));
        rocke_value_t* mul_wlds = rocke_b_mul(b, W_lds_idx, ctx->c_BG_cpg);
        rocke_value_t* mul_wave = rocke_b_mul(b, ctx->wave_id, ctx->c_cpg);
        rocke_value_t* inner = rocke_b_add(b, mul_wlds, mul_wave);
        rocke_value_t* mul_ch = rocke_b_mul(b, ch_block_idx, rocke_b_const_i32(b, 4));
        lds_idx = rocke_b_add(b, inner, mul_ch);
    }
    indices[0] = ctx->c0;
    indices[1] = lds_idx;
    return rocke_b_smem_load_vN(b, lds, indices, 2, ctx->io_type, 4);
}

/* lds_read_input_s2(q_subtile, lds) -- per-lane <4 x half> read for the s=2 residual.
 * Valid only for c4∈{0,1}; zeroed via select(lane_in_lo_half, vec, io_vec4_zero). */
static rocke_value_t*
    rocke_dconv8c_lds_read_s2(rocke_dconv_8c_ctx_t* ctx, int q_subtile, rocke_value_t* lds)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* W_lds_idx;
    rocke_value_t* lds_idx;
    rocke_value_t* vec;
    rocke_value_t* indices[2];

    /* W_lds_idx = b.add(
     *     b.mul(b.add(q_in_lane, b.const_i32(q_subtile*16)), b.const_i32(c_stride_8c)),
     *     b.const_i32(2))
     * Force Python left-to-right SSA order: inner add first, then mul, then outer add. */
    {
        rocke_value_t* base = rocke_b_add(b, ctx->q_in_lane, rocke_b_const_i32(b, q_subtile * 16));
        rocke_value_t* c_s = rocke_b_const_i32(b, ctx->p.stride);
        rocke_value_t* mul_v = rocke_b_mul(b, base, c_s);
        rocke_value_t* c_2 = rocke_b_const_i32(b, 2);
        W_lds_idx = rocke_b_add(b, mul_v, c_2);
    }

    {
        rocke_value_t* ch_block_idx = rocke_b_div(b, ctx->ch_lane, rocke_b_const_i32(b, 4));
        rocke_value_t* mul_wlds = rocke_b_mul(b, W_lds_idx, ctx->c_BG_cpg);
        rocke_value_t* mul_wave = rocke_b_mul(b, ctx->wave_id, ctx->c_cpg);
        rocke_value_t* inner = rocke_b_add(b, mul_wlds, mul_wave);
        rocke_value_t* mul_ch = rocke_b_mul(b, ch_block_idx, rocke_b_const_i32(b, 4));
        lds_idx = rocke_b_add(b, inner, mul_ch);
    }
    indices[0] = ctx->c0;
    indices[1] = lds_idx;
    vec = rocke_b_smem_load_vN(b, lds, indices, 2, ctx->io_type, 4);
    return rocke_b_select(b, ctx->lane_in_lo_half, vec, ctx->io_vec4_zero);
}

/* ===================================================================== *
 *  Prologue prefetch  (Python lines 1472-1473)
 * ===================================================================== */
void rocke_dconv8c_prologue_prefetch(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_value_t* vecs[ROCKE_DCONV16C_MAX_PASSES];
    rocke_value_t* lds_idx[ROCKE_DCONV16C_MAX_PASSES];
    int n;

    n = rocke_dconv8c_issue_dram_load(ctx, ctx->c0, vecs, lds_idx, ROCKE_DCONV16C_MAX_PASSES);
    if(n < 0)
    {
        return;
    }
    rocke_dconv8c_store_to_lds(ctx, vecs, lds_idx, n, ctx->A_smem);
    rocke_b_sync(ctx->b);
}

/* ===================================================================== *
 *  H-row streaming loop  (Python lines 1483-1537)
 * ===================================================================== */
rocke_kernel_def_t* rocke_dconv8c_stream_h_loop(rocke_dconv_8c_ctx_t* ctx)
{
    rocke_ir_builder_t* b = ctx->b;
    const int is_bf16 = ctx->p.dtype && strcmp(ctx->p.dtype, "bf16") == 0;
    const rocke_direct_conv_problem_t* p = &ctx->p;
    int KH = p->KH;
    int j, qt;
    int q_subtiles = ctx->q_subtiles;
    int num_accs = q_subtiles * KH;
    int UNROLL;
    rocke_value_t* c_unroll;
    rocke_value_t* n_iters_v;
    rocke_iter_arg_t iter_args[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS];
    char acc_names[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS][32];
    rocke_value_t* accs_flat[ROCKE_DCONV_MAX_QTILES * ROCKE_DCONV_MAX_ACC_SLOTS];
    rocke_for_t for_op;
    rocke_value_t* y_base;

    /* AOT: Hi is a kernarg. The body is unrolled lcm(2, KH) times so the LDS
     * ping-pong (period 2) and the accumulator slot rotation (period KH) both
     * line up with the body boundary and stay constants while y is runtime. */
    UNROLL = rocke_dconv_row_loop_unroll(KH, /*lds_ping_pong=*/true);
    c_unroll = rocke_b_const_i32(b, UNROLL);
    n_iters_v = rocke_b_add(b, ctx->params.p_Hi, rocke_b_const_i32(b, KH - 1));

    {
        rocke_dynamic_tensor_descriptor_t* d_dyn
            = rocke_dconv_d_descriptor_dynamic(b, &ctx->params);
        if(!d_dyn)
            return NULL;
        ctx->d_desc = &d_dyn->base;
    }
    /* Conv + bias: bias[g*kpg + c4*4 .. +4) of the lane's accumulator
     * quad (rows past kpg are never stored), as fp32. */
    if(ctx->spec->bias)
    {
        rocke_value_t* bias_rsrc
            = rocke_conv_bias_rsrc(b, ctx->params.Bias, ctx->params.Bias_bytes);
        rocke_value_t* m_g = rocke_b_mul(b, ctx->g, ctx->c_kpg);
        rocke_value_t* m_c4 = rocke_b_mul(b, ctx->c4, rocke_b_const_i32(b, 4));
        rocke_value_t* k_bias = rocke_b_add(b, m_g, m_c4);
        ctx->bias_acc
            = rocke_conv_bias_load_vec_f32(b, bias_rsrc, k_bias, 4, ctx->io_type, ctx->c0);
    }

    if(num_accs > (int)(sizeof(iter_args) / sizeof(iter_args[0])))
    {
        if(b->status == ROCKE_OK)
            b->status = ROCKE_ERR_VALUE; /* too many accumulator slots */
        return NULL;
    }
    for(qt = 0; qt < q_subtiles; ++qt)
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
        rocke_value_t* cur;
        rocke_value_t* nxt;
        rocke_value_t* in_main[ROCKE_DCONV_MAX_QTILES];
        rocke_value_t* in_s2[ROCKE_DCONV_MAX_QTILES];
        rocke_value_t* loads_next_vecs[ROCKE_DCONV16C_MAX_PASSES];
        rocke_value_t* loads_next_lds[ROCKE_DCONV16C_MAX_PASSES];
        int n_loads_next;
        int P_FLUSH;
        rocke_value_t* p_flush_v;
        rocke_value_t* row_ok;
        rocke_value_t* ho_row_v;

        if((j % 2 == 0) || !ctx->spec->double_buffer)
        {
            cur = ctx->A_smem;
            nxt = ctx->B_smem;
        }
        else
        {
            cur = ctx->B_smem;
            nxt = ctx->A_smem;
        }

        /* Two separate passes to match Python op order: all in_main first,
         * then all in_s2. Interleaving diverges for q_subtiles > 1. */
        for(qt = 0; qt < q_subtiles; ++qt)
            in_main[qt] = rocke_dconv8c_lds_read_main(ctx, qt, cur);
        for(qt = 0; qt < q_subtiles; ++qt)
            in_s2[qt] = rocke_dconv8c_lds_read_s2(ctx, qt, cur);

        /* Rows past the image zero-fill through the descriptor bound, so the
         * next-row prefetch needs no guard. */
        n_loads_next
            = rocke_dconv8c_issue_dram_load(ctx,
                                            rocke_b_add(b, y_base, rocke_b_const_i32(b, j + 1)),
                                            loads_next_vecs,
                                            loads_next_lds,
                                            ROCKE_DCONV16C_MAX_PASSES);
        if(n_loads_next < 0)
            return NULL;

        for(qt = 0; qt < q_subtiles; ++qt)
        {
            int r_const;
            for(r_const = 0; r_const < KH; ++r_const)
            {
                /* y_base is 0 mod KH, so the rotating slot collapses to j. */
                int p_idx = (((j - r_const) % KH) + KH) % KH;
                int flat = qt * KH + p_idx;
                rocke_value_t* acc_in = accs_flat[flat];
                if(rocke_dconv_is_f32_storage(p->dtype))
                {
                    /* Same two logical atoms on fp32 / TF32 MFMAs; gfx950
                     * TF32 pairs them into one emulated 16x16x32 atom. */
                    rocke_value_t* as[2] = {ctx->weights_main[r_const], ctx->weights_s2[r_const]};
                    rocke_value_t* bs[2] = {in_main[qt], in_s2[qt]};
                    accs_flat[flat]
                        = rocke_dconv_mma_f32_chain(b, ctx->arch, p->dtype, 16, as, bs, 2, acc_in);
                    continue;
                }
                /* Main atom: s=0 and s=1 folded into K=16. */
                if(is_bf16)
                    acc_in = rocke_b_mfma_f32_16x16x16_bf16(
                        b, ctx->weights_main[r_const], in_main[qt], acc_in);
                else
                    acc_in = rocke_b_mfma_f32_16x16x16_f16(
                        b, ctx->weights_main[r_const], in_main[qt], acc_in);
                /* Residual atom: s=2, zero-padded to K=16 (upper lanes zero). */
                if(is_bf16)
                    acc_in = rocke_b_mfma_f32_16x16x16_bf16(
                        b, ctx->weights_s2[r_const], in_s2[qt], acc_in);
                else
                    acc_in = rocke_b_mfma_f32_16x16x16_f16(
                        b, ctx->weights_s2[r_const], in_s2[qt], acc_in);
                accs_flat[flat] = acc_in;
            }
        }

        /* Single-buffer read-after-write guard; see the 16c builder. */
        if(!ctx->spec->double_buffer)
            rocke_b_sync(b);
        rocke_dconv8c_store_to_lds(ctx, loads_next_vecs, loads_next_lds, n_loads_next, nxt);
        rocke_b_sync(b);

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

        for(qt = 0; qt < q_subtiles; ++qt)
        {
            int flat = qt * KH + P_FLUSH;
            rocke_value_t* acc_to_flush = accs_flat[flat];
            if(ctx->bias_acc != NULL)
                acc_to_flush = rocke_conv_bias_add(b, acc_to_flush, ctx->bias_acc);
            rocke_value_t* out_q;
            rocke_value_t* out_q_valid;
            rocke_value_t* k_val;
            rocke_value_t* c4_valid;
            rocke_value_t* d_base;
            rocke_value_t* d_valid;
            rocke_value_t* d_base_bytes;
            rocke_value_t* store_valid;
            rocke_value_t* safe_d_off;
            const char* off_names[4];
            rocke_value_t* off_vals[4];

            {
                rocke_value_t* inner
                    = rocke_b_add(b, ctx->q_tile_start, rocke_b_const_i32(b, qt * 16));
                out_q = rocke_b_add(b, inner, ctx->q_in_lane);
            }
            out_q_valid = rocke_b_cmp_lt(b, out_q, ctx->c_W);
            /* C output layout for mfma_f32_16x16x16_f16 (wave64):
             *   row = c4 * 4 + slot (slot in 0..3), col = q_in_lane.
             * Valid k_out rows: c4 * 4 in {0,4} (c4 in {0,1}, since kpg=8);
             * c4 in {2,3} -> rows 8..15 are out-of-group, never stored. */
            {
                rocke_value_t* mul_g = rocke_b_mul(b, ctx->g, ctx->c_kpg);
                rocke_value_t* mul_c4 = rocke_b_mul(b, ctx->c4, rocke_b_const_i32(b, 4));
                k_val = rocke_b_add(b, mul_g, mul_c4);
            }
            c4_valid = rocke_b_cmp_lt(b, ctx->c4, rocke_b_const_i32(b, ctx->p.kpg / 4));

            off_names[0] = "n";
            off_vals[0] = ctx->n;
            off_names[1] = "h";
            off_vals[1] = ho_row_v;
            off_names[2] = "w";
            off_vals[2] = out_q;
            off_names[3] = "k";
            off_vals[3] = k_val;
            if(!rocke_transforms_descriptor_offset(
                   b, ctx->d_desc, off_names, off_vals, 4, &d_base, &d_valid))
            {
                return NULL;
            }

            d_base_bytes = rocke_b_mul(b, d_base, ctx->c_half_bytes);
            store_valid = rocke_b_land(b, rocke_b_land(b, out_q_valid, c4_valid), row_ok);
            safe_d_off = rocke_b_select(b, store_valid, d_base_bytes, ctx->oob_sentinel);
            rocke_dconv_store_from_f32(
                b, p->dtype, ctx->d_rsrc, safe_d_off, ctx->c0, acc_to_flush, 4);
            accs_flat[flat] = ctx->zero_acc;
        }
    }
    rocke_b_scf_yield(b, accs_flat, num_accs);
    rocke_b_region_leave(b);

    return rocke_ir_builder_kernel(b);
}
