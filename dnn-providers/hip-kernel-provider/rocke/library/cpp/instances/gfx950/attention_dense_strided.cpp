// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Launch-time stride address helpers shared by the gfx950 dense grid and
 * persistent bodies, mirroring kernels/gfx950/attention_dense.py:
 *
 *   Python                          C++ (rocke_dense_gfx950)
 *   _reads_dense_strides        ->  reads_dense_strides
 *   _dense_row_offset           ->  dense_row_offset
 *   _dense_kv_lane_offsets      ->  dense_kv_lane_offsets
 *   _dense_kv_lane_offsets_wide ->  dense_kv_lane_offsets_wide
 */
#include "attention_dense_internal.hpp"

namespace rocke_dense_gfx950
{
bool reads_dense_strides(const Spec& s)
{
    // fp8 K/V reads K and V through plain packed pointers in its dequant loader;
    // scalar_dma_offset rebases its per-wave K/V descriptors across the packed K/V
    // extent; the additive-bias bodies sit at the 256-VGPR budget and keep packed
    // addressing.
    if(s.kv_storage_dtype != nullptr || s.scalar_dma_offset || s.use_additive_bias)
        return false;
    if(s.base.persistent)
        return rocke_gfx950_attention_dense_runtime_shape(&s);
    return !(s.base.ragged || s.base.varlen || s.base.paged);
}

V dense_row_offset(Builder* b, V token_stride, V lane_row, V qb, int block_m, V wave)
{
    V lane_part = DENSE_OP(
        mul, DENSE_OP(add, DENSE_OP(mul, wave, DENSE_OP(const_i32, 32)), lane_row), token_stride);
    V tile_u = DENSE_OP(
        to_sgpr_u32, DENSE_OP(mul, DENSE_OP(mul, qb, DENSE_OP(const_i32, block_m)), token_stride));
    return DENSE_OP(add, lane_part, tile_u);
}

KvLaneOffsets dense_kv_lane_offsets(Builder* b,
                                    V k_token_stride,
                                    V v_token_stride,
                                    V lane,
                                    V wave,
                                    int rows_per_wave,
                                    int rows_per_instr,
                                    int head_size)
{
    V row0, col;
    if(rows_per_instr == 1)
    {
        // One row per instruction: the lane holds 2 elements of that row.
        row0 = DENSE_OP(mul, wave, DENSE_OP(const_i32, rows_per_wave));
        col = DENSE_OP(mul, lane, DENSE_OP(const_i32, 2));
    }
    else
    {
        // rows_per_instr rows per instruction: the lane owns its own sub-row.
        const int lanes_per_row = head_size / 2;
        V sub_row = DENSE_OP(div, lane, DENSE_OP(const_i32, lanes_per_row));
        col = DENSE_OP(
            mul, DENSE_OP(mod, lane, DENSE_OP(const_i32, lanes_per_row)), DENSE_OP(const_i32, 2));
        row0 = DENSE_OP(add, DENSE_OP(mul, wave, DENSE_OP(const_i32, rows_per_wave)), sub_row);
    }
    V k = DENSE_OP(add, DENSE_OP(mul, row0, k_token_stride), col);
    V v = DENSE_OP(add, DENSE_OP(mul, row0, v_token_stride), col);
    return {k, v};
}

KvLaneOffsets
    dense_kv_lane_offsets_wide(Builder* b, V k_token_stride, V v_token_stride, V lane, V wave_s)
{
    V n_in_wave = DENSE_OP(div, lane, DENSE_OP(const_i32, 8));
    V col = DENSE_OP(mul, DENSE_OP(mod, lane, DENSE_OP(const_i32, 8)), DENSE_OP(const_i32, 8));
    V row0 = DENSE_OP(add, DENSE_OP(mul, n_in_wave, DENSE_OP(const_i32, 8)), wave_s);
    V k = DENSE_OP(add, DENSE_OP(mul, row0, k_token_stride), col);
    V v = DENSE_OP(add, DENSE_OP(mul, row0, v_token_stride), col);
    return {k, v};
}
} // namespace rocke_dense_gfx950
