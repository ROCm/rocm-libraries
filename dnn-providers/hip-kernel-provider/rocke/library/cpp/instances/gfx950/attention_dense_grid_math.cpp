// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_grid.hpp"
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.mfma_attention.h"
#include "rocke/helper_rocke.helpers.schedule.h"
#include <algorithm>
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

Scores Grid::do_qk(V kbuf, V tile_idx, Offsets& offs)
{
    Scores scores{};
    const bool pre_qk = ALIBI && std::strcmp(ALIBI_MODE, "pre_qk") == 0;
    const bool post_qk = ALIBI && std::strcmp(ALIBI_MODE, "post_qk") == 0;
    std::array<V, max_block_n / 32 * 16> bias{};
    if(ALIBI && !ALIBI_INVARIANT)
    {
        V key0 = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
        rocke_attn_alibi_tile_bias(
            b, alibi.slope_raw, key0, alibi.lane_key, alibi.anchor, N_SUB, bias.data());
    }
    for(int n = 0; n < N_SUB; ++n)
    {
        // ALiBi seeds the accumulator, so the MFMA adds the bias for free.
        V acc = pre_qk            ? DENSE_OP(vec_pack, &bias[n * 16], 16, rocke_f32())
                : ALIBI_INVARIANT ? alibi.seed
                                  : DENSE_OP(zero_vec_f32, 16);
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
        // This body keeps raw scores, so post_qk adds the term after the MFMA.
        if(post_qk)
            for(int i = 0; i < 16; ++i)
                scores[n][i] = DENSE_OP(fadd, scores[n][i], bias[n * 16 + i]);
    }
    if(ALIBI_INVARIANT)
    {
        V key0 = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
        rocke_attn_alibi_invariant_tile_offsets(
            b, alibi.slope_raw, key0, alibi.anchor0, N_SUB, offs.data());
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

void Grid::add_bias(Scores& scores, V tile_idx)
{
    // Bias on: each raw score becomes its log2-domain biased score s * qk_scale +
    // bias * log2 e, before any mask, so the row max is taken over the biased scores
    // and softmax_max / p_exp skip the scale on this path.
    V tile = DENSE_OP(mul, tile_idx, DENSE_OP(const_i32, BN));
    // The x4 bias loads lift the D128 LSE kernels past the 256-VGPR budget into a
    // scratch spill; those and the ragged body keep the scalar loads.
    const bool x4 = !RAGGED && !(spec.emit_lse && D == 128);
    V tile_ptr = nullptr;
    if(x4)
    {
        // One bias pointer per KV tile at the lane's first key; the x4 loads read at
        // constant element offsets from it.
        V key0 = DENSE_OP(add, tile, rocke__mfma_32x32_c_row(b, lane, 0));
        tile_ptr = rocke_additive_bias_elem_ptr(b, &additive_bias, bias_row, key0);
    }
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

std::tuple<V, V, V> Grid::softmax_max(const Scores& scores, const Offsets* offs, V m_i)
{
    V local = neg_inf;
    for(int n = 0; n < N_SUB; ++n)
    {
        if(offs == nullptr)
        {
            for(V s : scores[n])
                local = DENSE_OP(fmax, local, s);
            continue;
        }
        // pre_qk_invariant: the sub-block's offset completes the term of its max.
        V sub_max = neg_inf;
        for(V s : scores[n])
            sub_max = DENSE_OP(fmax, sub_max, s);
        V shifted = DENSE_OP(fadd, sub_max, (*offs)[n]);
        local = DENSE_OP(fmax, local, shifted);
    }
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

std::array<V, max_block_n / 32> Grid::exp_offsets(const Offsets* offs, V neg_m)
{
    std::array<V, max_block_n / 32> neg_ms{};
    for(int n = 0; n < N_SUB; ++n)
        neg_ms[n] = offs ? DENSE_OP(fma, (*offs)[n], qk_scale, neg_m) : neg_m;
    return neg_ms;
}

std::pair<Scores, V> Grid::pv_fused_exp(
    Acc& out, const Packs& packs, V vbuf, const Scores& scores, const Offsets* offs, V m_new)
{
    V neg_m = DENSE_OP(fneg, m_new);
    const auto neg_ms = exp_offsets(offs, neg_m);
    Scores p{};
    int slot = 0;
    auto emit = [&] {
        int n = slot / 16, i = slot % 16;
        p[n][i] = p_exp(scores[n][i], neg_ms[n]);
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
