// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_grid.hpp"
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.mfma_attention.h"
#include "rocke/helper_rocke.helpers.schedule.h"
#include <algorithm>
#include <cassert>
#include <cstring>

namespace rocke_dense_gfx950::grid
{
namespace
{
template <class F>
void pv_steps(const Spec& spec, int d_tiles, int kk_steps, F step)
{
    if(std::strcmp(rocke_gfx950_attention_dense_resolved_pv_loop_order(&spec), "k_major") == 0)
        for(int k = 0; k < kk_steps; ++k)
            for(int d = 0; d < d_tiles; ++d)
                step(d, k);
    else
        for(int d = 0; d < d_tiles; ++d)
            for(int k = 0; k < kk_steps; ++k)
                step(d, k);
}
}

Scores Grid::do_qk(V kbuf)
{
    Scores scores{};
    for(int n = 0; n < N_SUB; ++n)
    {
        V acc = DENSE_OP(zero_vec_f32, 16);
        V row = K_GROUP == 1 ? DENSE_OP(add, DENSE_OP(const_i32, n * 32), lane_m)
                             : DENSE_OP(add, DENSE_OP(const_i32, n * (32 / K_GROUP)), k_lane_grp);
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, DENSE_OP(const_i32, ks * 16), d_base);
            if(K_GROUP > 1)
                col = DENSE_OP(add, k_sub_col, col);
            V idx[] = {kbuf, row, col};
            V k = DENSE_OP(smem_load_vN, K_lds, idx, 3, dtype, 8);
            acc = rocke_mfma_attn_mfma_32x32x16_for_dtype(b, dtype, k, q_packs[ks], acc);
        }
        for(int i = 0; i < 16; ++i)
            scores[n][i] = DENSE_OP(vec_extract, acc, i);
    }
    return scores;
}

void Grid::do_mask(Scores& scores, V tile_idx, bool lower, bool upper)
{
    if(!causal && !lower)
        return;
    V tile = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
    V q = DENSE_OP(add, q_tok0, rocke__mfma_32x32_c_col(b, lane, 0));
    if(DIAG_OFF)
        q = DENSE_OP(add, q, DENSE_OP(const_i32, DIAG_OFF));
    if(spec.scalar_mask_key)
    {
        V lane_row_off = rocke__mfma_32x32_c_row(b, lane, 0);
        V lo = lower ? DENSE_OP(sub, DENSE_OP(sub, q, DENSE_OP(const_i32, W)), lane_row_off)
                     : nullptr;
        V hi = (upper && causal)
                   ? DENSE_OP(sub,
                              RIGHT ? DENSE_OP(add, q, DENSE_OP(const_i32, RIGHT)) : q,
                              lane_row_off)
                   : nullptr;
        for(int n = 0; n < N_SUB; ++n)
        {
            for(int i = 0; i < 16; ++i)
            {
                const int elem_off = rocke__mfma_32x32_c_row_elem_offset(i);
                V k = DENSE_OP(add, tile, DENSE_OP(const_i32, n * 32 + elem_off));
                V& s = scores[n][i];
                if(upper && causal)
                    s = DENSE_OP(select, DENSE_OP(cmp_le, k, hi), s, neg_inf);
                if(lower)
                    s = DENSE_OP(select, DENSE_OP(cmp_gt, k, lo), s, neg_inf);
            }
        }
        return;
    }
    V lo = lower ? DENSE_OP(sub, q, DENSE_OP(const_i32, W)) : nullptr;
    V hi = RIGHT ? DENSE_OP(add, q, DENSE_OP(const_i32, RIGHT)) : q;
    for(int n = 0; n < N_SUB; ++n)
    {
        V base = DENSE_OP(add, tile, DENSE_OP(const_i32, n * 32));
        for(int i = 0; i < 16; ++i)
        {
            V k = DENSE_OP(add, base, rocke__mfma_32x32_c_row(b, lane, i));
            V& s = scores[n][i];
            if(upper && causal)
                s = DENSE_OP(select, DENSE_OP(cmp_le, k, hi), s, neg_inf);
            if(lower)
                s = DENSE_OP(select, DENSE_OP(cmp_gt, k, lo), s, neg_inf);
        }
    }
}

void Grid::do_kbound_mask(Scores& scores, V tile_idx)
{
    V tile = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
    if(spec.scalar_mask_key)
    {
        V skv_thresh = DENSE_OP(sub, DENSE_OP(const_i32, Skv), rocke__mfma_32x32_c_row(b, lane, 0));
        for(int n = 0; n < N_SUB; ++n)
        {
            for(int i = 0; i < 16; ++i)
            {
                const int elem_off = rocke__mfma_32x32_c_row_elem_offset(i);
                V k = DENSE_OP(add, tile, DENSE_OP(const_i32, n * 32 + elem_off));
                V keep = DENSE_OP(cmp_lt, k, skv_thresh);
                scores[n][i] = DENSE_OP(select, keep, scores[n][i], neg_inf);
            }
        }
        return;
    }
    for(int n = 0; n < N_SUB; ++n)
    {
        V base = DENSE_OP(add, tile, DENSE_OP(const_i32, n * 32));
        for(int i = 0; i < 16; ++i)
        {
            V k = DENSE_OP(add, base, rocke__mfma_32x32_c_row(b, lane, i));
            V keep = DENSE_OP(cmp_lt, k, DENSE_OP(const_i32, Skv));
            scores[n][i] = DENSE_OP(select, keep, scores[n][i], neg_inf);
        }
    }
}

V Grid::bias_x4_tile_ptr(V tile_key0)
{
    // The x4 path's one bias pointer per KV tile (tile_key0 is the tile's first
    // key), at the lane's first key. The x4 loads read at constant element offsets
    // from it, which the backend folds into their immediates.
    V c_row_lane = rocke__mfma_32x32_c_row(b, lane, 0);
    V key0 = DENSE_OP(add, tile_key0, c_row_lane);
    return rocke_additive_bias_elem_ptr(b, &additive_bias, bias_row, key0);
}

BiasVecs Grid::load_bias_x4(V tile_idx)
{
    // All N_SUB * 4 x4 bias loads of this KV tile, into distinct values. Their
    // address does not depend on the scores, so the loop body issues them before
    // the QK step reads LDS; the prologue's tile 0, whose scores come from the
    // peeled QK, issues them after it.
    V tile_ptr = bias_x4_tile_ptr(DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN)));
    BiasVecs vecs{};
    for(int n = 0; n < N_SUB; ++n)
        for(int i0 = 0; i0 < 16; i0 += 4)
            vecs[n][i0 / 4] = rocke_load_additive_bias_x4_at(b, tile_ptr, n * 32 + (i0 / 4) * 8);
    return vecs;
}

void Grid::add_bias(Scores& scores, V tile_idx, const BiasVecs* vecs)
{
    // Bias on: each raw score becomes its log2-domain biased score s * qk_scale +
    // bias * log2 e, before any mask, so the row max is taken over the biased scores
    // and softmax_max / p_exp skip the scale on this path.
    if(HOIST_BIAS_LOADS)
    {
        // The loads come as a group, into distinct values, ahead of the arithmetic.
        // ``vecs`` are the loop body's, issued before the QK step; without them (the
        // prologue's tile 0) they are issued here, with the same fence as there.
        BiasVecs owned{};
        if(vecs == nullptr)
        {
            owned = load_bias_x4(tile_idx);
            rocke_b_sched_barrier(b, 0);
            vecs = &owned;
        }
        for(int n = 0; n < N_SUB; ++n)
        {
            for(int i0 = 0; i0 < 16; i0 += 4)
            {
                V group[4];
                for(int j = 0; j < 4; ++j)
                    group[j] = DENSE_OP(fmul, scores[n][i0 + j], qk_scale);
                rocke_apply_additive_bias_x4(b, group, (*vecs)[n][i0 / 4], bias_log2e, &bias_floor);
                std::copy_n(group, 4, scores[n].begin() + i0);
            }
        }
        return;
    }
    assert(vecs == nullptr && "bias vectors are only passed to a hoisting kernel");
    V tile = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
    const bool x4 = BIAS_X4;
    V tile_ptr = nullptr;
    if(x4)
        tile_ptr = bias_x4_tile_ptr(tile);
    for(int n = 0; n < N_SUB; ++n)
    {
        if(x4)
        {
            // C elements i0..i0+3 are keys c_row(i0)..c_row(i0)+3 of the lane's bias
            // row, nsub * 32 + (i0 / 4) * 8 keys past the tile pointer, all in range.
            for(int i0 = 0; i0 < 16; i0 += 4)
            {
                V group[4];
                for(int j = 0; j < 4; ++j)
                    group[j] = DENSE_OP(fmul, scores[n][i0 + j], qk_scale);
                rocke_add_additive_bias_x4_at(
                    b, group, tile_ptr, n * 32 + (i0 / 4) * 8, bias_log2e, &bias_floor);
                std::copy_n(group, 4, scores[n].begin() + i0);
            }
            continue;
        }
        // Scalar loads: masked per key on the ragged body, plain otherwise.
        V base = DENSE_OP(add, tile, DENSE_OP(const_i32, n * 32));
        for(int i = 0; i < 16; ++i)
        {
            V key = DENSE_OP(add, base, rocke__mfma_32x32_c_row(b, lane, i));
            V in_range = nullptr;
            if(RAGGED)
            {
                V key_ok = DENSE_OP(cmp_lt, key, DENSE_OP(const_i32, Skv));
                in_range = DENSE_OP(land, bias_row_ok, key_ok);
            }
            V scaled = DENSE_OP(fmul, scores[n][i], qk_scale);
            scores[n][i] = rocke_add_additive_bias_at(
                b, scaled, &additive_bias, bias_row, key, in_range, bias_log2e, &bias_floor);
        }
    }
}

V Grid::p_exp(V s, V neg_m)
{
    // P = exp2(s * qk_scale - m); bias-on scores already carry the scale.
    if(USE_BIAS)
        return exp2(DENSE_OP(fadd, s, neg_m));
    return exp2(DENSE_OP(fma, s, qk_scale, neg_m));
}

std::tuple<V, V, V> Grid::softmax_max(const Scores& scores, V m_i)
{
    V local = neg_inf;
    for(int n = 0; n < N_SUB; ++n)
        for(V s : scores[n])
            local = DENSE_OP(fmax, local, s);
    V raw = DENSE_OP(fmax, local, DENSE_OP(warp_shuffle_xor, local, 32));
    // Into the log2 domain (bias-on scores are already there).
    V tile = USE_BIAS ? raw : DENSE_OP(fmul, raw, qk_scale);
    V within = nullptr, skip = nullptr;
    if(LAZY_RESCALE)
    {
        within
            = DENSE_OP(fcmp, "ole", DENSE_OP(fsub, tile, m_i), DENSE_OP(const_f32, LAZY_THRESHOLD));
        V below = DENSE_OP(select, within, DENSE_OP(const_i32, 1), DENSE_OP(const_i32, 0));
        skip = DENSE_OP(cmp_ne, DENSE_OP(wave_all, below), DENSE_OP(const_i32, 0));
    }
    V m = DENSE_OP(fmax, m_i, tile);
    if(LAZY_RESCALE)
        m = DENSE_OP(select, within, m_i, m);
    V alpha = exp2(DENSE_OP(fsub, m_i, m));
    if(LAZY_RESCALE)
        alpha = DENSE_OP(select, within, DENSE_OP(const_f32, 1.0), alpha);
    return {m, alpha, skip};
}

Packs Grid::relayout_p(const Scores& p)
{
    Packs packs{};
    for(int k = 0; k < KK_STEPS; ++k)
    {
        V elems[8];
        for(int j = 0; j < 8; ++j)
        {
            int key = k * 16 + (j / 4) * 8 + j % 4;
            int row = key % 32;
            elems[j] = DENSE_OP(cast_f32_to, p[key / 32][(row / 8) * 4 + row % 4], dtype);
        }
        packs[k] = DENSE_OP(vec_pack, elems, 8, dtype);
    }
    return packs;
}

void Grid::do_pv(Acc& out, const Packs& p, V vbuf)
{
    pv_steps(spec, D_TILES, KK_STEPS, [&](int d, int k) {
        V v = rocke_pv32_v_load_paired(b, V_lds, vbuf, d, k, lane_h, lane_m, dtype);
        out[d] = rocke_mfma_attn_mfma_32x32x16_for_dtype(b, dtype, v, p[k], out[d]);
    });
}

void Grid::rescale_o(Acc& out, V alpha)
{
    for(int d = 0; d < D_TILES; ++d)
    {
        V elems[16];
        for(int i = 0; i < 16; ++i)
            elems[i] = DENSE_OP(fmul, DENSE_OP(vec_extract, out[d], i), alpha);
        out[d] = DENSE_OP(vec_pack, elems, 16, rocke_f32());
    }
}

std::pair<Scores, V>
    Grid::pv_fused_exp(Acc& out, const Packs& packs, V vbuf, const Scores& scores, V m_new)
{
    V neg_m = DENSE_OP(fneg, m_new);
    Scores p{};
    int slot = 0;
    auto emit = [&] {
        int n = slot / 16, i = slot % 16;
        p[n][i] = p_exp(scores[n][i], neg_m);
        ++slot;
    };
    int per = rocke_gfx950_attention_dense_resolved_exp_per_pv_step(&spec);
    bool group = rocke_gfx950_attention_dense_resolved_pv_sched_group_template(&spec);
    pv_steps(spec, D_TILES, KK_STEPS, [&](int d, int k) {
        V v = rocke_pv32_v_load_paired(b, V_lds, vbuf, d, k, lane_h, lane_m, dtype);
        out[d] = rocke_mfma_attn_mfma_32x32x16_for_dtype(b, dtype, v, packs[k], out[d]);
        int count = std::min(per, N_SUB * 16 - slot);
        for(int j = 0; j < count; ++j)
            emit();
        if(group)
        {
            DENSE_OP(sched_group_barrier, ROCKE_SCHED_DS_READ, spec.pv_sched_group_ds_read, 0);
            DENSE_OP(sched_group_barrier, ROCKE_SCHED_MFMA, 1, 0);
            DENSE_OP(sched_group_barrier, ROCKE_SCHED_VALU, std::max(1, count), 0);
            DENSE_OP(sched_group_barrier, ROCKE_SCHED_TRANS, std::max(1, count), 0);
        }
    });
    while(slot < N_SUB * 16)
        emit();
    V local = DENSE_OP(const_f32, 0.0);
    for(int n = 0; n < N_SUB; ++n)
        for(V prob : p[n])
            local = DENSE_OP(fadd, local, prob);
    return {p, DENSE_OP(fadd, local, DENSE_OP(warp_shuffle_xor, local, 32))};
}
} // namespace rocke_dense_gfx950::grid
