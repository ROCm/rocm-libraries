// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Launch-time stride address helpers shared by the gfx950 dense grid and
 * persistent bodies, mirroring kernels/gfx950/attention_dense.py:
 *
 *   Python                            C++ (rocke_dense_gfx950)
 *   _reads_dense_strides            ->  reads_dense_strides
 *   _dense_row_offset               ->  dense_row_offset
 *   _dense_kv_lane_offsets          ->  dense_kv_lane_offsets
 *   _dense_kv_lane_offsets_wide     ->  dense_kv_lane_offsets_wide
 *   _dense_kv_lane_voffsets_in_wave ->  dense_kv_lane_voffsets_in_wave
 *
 * The scalar_dma_offset DMA issue loop they feed (_rebased_dmas,
 * _strided_rebased_dmas) is in attention_dense_internal.hpp, its descriptor
 * (_rebased_dma_rsrc) in attention_dense.cpp.
 */
#include "attention_dense_internal.hpp"

namespace rocke_dense_gfx950
{
bool reads_dense_strides(const Spec& s)
{
    // fp8 K/V reads K and V through plain packed pointers in its dequant loader;
    // the additive-bias bodies sit at the 256-VGPR budget and keep packed
    // addressing. scalar_dma_offset does not decide it: a strided body rebases its
    // per-wave K/V descriptors per slab.
    if(s.kv_storage_dtype != nullptr || s.use_additive_bias)
        return false;
    if(s.base.persistent)
        return rocke_gfx950_attention_dense_runtime_shape(&s);
    return !(s.base.varlen || s.base.paged);
}

V dense_row_offset(Builder* b, V token_stride, V lane_row, V qb, int block_m, V wave)
{
    V lane_part = DENSE_OP(
        mul, DENSE_OP(add, DENSE_OP(mul, wave, DENSE_OP(const_i32, 32)), lane_row), token_stride);
    V tile_u = DENSE_OP(
        to_sgpr_u32, DENSE_OP(mul, DENSE_OP(mul, qb, DENSE_OP(const_i32, block_m)), token_stride));
    return DENSE_OP(add, lane_part, tile_u);
}

V strided_q_row_clamped(
    Builder* b, V token_stride, V lane_row, V qb, int block_m, V wave, V seqlen_q)
{
    V q_tile0 = DENSE_OP(mul, qb, DENSE_OP(const_i32, block_m));
    V q_last = DENSE_OP(sub, DENSE_OP(sub, seqlen_q, DENSE_OP(const_i32, 1)), q_tile0);
    V q_row = DENSE_OP(add, DENSE_OP(mul, wave, DENSE_OP(const_i32, 32)), lane_row);
    q_row = DENSE_OP(select, DENSE_OP(cmp_lt, q_row, q_last), q_row, q_last);
    return DENSE_OP(add,
                    DENSE_OP(mul, q_row, token_stride),
                    DENSE_OP(to_sgpr_u32, DENSE_OP(mul, q_tile0, token_stride)));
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
    const DmaLanePosition lane_pos = narrow_dma_lane_position(b, lane, head_size, rows_per_instr);
    V row0, col;
    if(rows_per_instr == 1)
    {
        row0 = DENSE_OP(mul, wave, DENSE_OP(const_i32, rows_per_wave));
        col = lane_pos.column();
    }
    else
    {
        col = lane_pos.column();
        row0 = DENSE_OP(
            add, DENSE_OP(mul, wave, DENSE_OP(const_i32, rows_per_wave)), lane_pos.row());
    }
    V k = DENSE_OP(add, DENSE_OP(mul, row0, k_token_stride), col);
    V v = DENSE_OP(add, DENSE_OP(mul, row0, v_token_stride), col);
    return {k, v};
}

KvLaneOffsets
    dense_kv_lane_offsets_wide(Builder* b, V k_token_stride, V v_token_stride, V lane, V wave_s)
{
    const DmaLanePosition lane_pos = wide_dma_lane_position(b, lane);
    V col = lane_pos.column();
    V row0 = DENSE_OP(add, lane_pos.row(), wave_s);
    V k = DENSE_OP(add, DENSE_OP(mul, row0, k_token_stride), col);
    V v = DENSE_OP(add, DENSE_OP(mul, row0, v_token_stride), col);
    return {k, v};
}

KvLaneOffsets dense_kv_lane_voffsets_in_wave(
    Builder* b, V k_token_stride, V v_token_stride, V lane, int rows_per_instr, int head_size)
{
    const DmaLanePosition lane_pos = narrow_dma_lane_position(b, lane, head_size, rows_per_instr);
    V col = lane_pos.column();
    if(rows_per_instr == 1)
    {
        V col_bytes = DENSE_OP(mul, col, DENSE_OP(const_i32, ROCKE_DENSE_ELEM_BYTES));
        return {col_bytes, col_bytes};
    }
    V row = lane_pos.row();
    V k = DENSE_OP(mul,
                   DENSE_OP(add, DENSE_OP(mul, row, k_token_stride), col),
                   DENSE_OP(const_i32, ROCKE_DENSE_ELEM_BYTES));
    V v = DENSE_OP(mul,
                   DENSE_OP(add, DENSE_OP(mul, row, v_token_stride), col),
                   DENSE_OP(const_i32, ROCKE_DENSE_ELEM_BYTES));
    return {k, v};
}
} // namespace rocke_dense_gfx950
