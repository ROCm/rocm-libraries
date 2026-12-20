// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_grid.hpp"
#include "rocke/helper_rocke.helpers.attention.h"
#include <bit>
#include <cassert>

namespace rocke_dense_gfx950::grid
{
namespace
{
// Port of the addressing helpers in kernels/common/_attention_dense_paged.py.
std::pair<V, V> paged_seq_setup(Builder* b, V bt, V kv_lens, V bt_stride, int block_size)
{
    V seq_base = rocke_b_mul(b, bt, bt_stride);
    V kv_len = rocke_b_global_load_i32(b, kv_lens, bt, 4);
    V rounded = DENSE_OP(add, kv_len, rocke_b_const_i32(b, block_size - 1));
    return {seq_base, DENSE_OP(div, rounded, rocke_b_const_i32(b, block_size))};
}

V paged_wave_row_base(
    Builder* b, V block_tables, V seq_base, V n_pages, V wave_key0, int block_size)
{
    const int shift = std::bit_width(static_cast<unsigned>(block_size)) - 1;
    V page = DENSE_OP(lshr, wave_key0, rocke_b_const_i32(b, shift));
    V block = DENSE_OP(masked_global_load,
                       block_tables,
                       DENSE_OP(add, seq_base, page),
                       DENSE_OP(cmp_lt, page, n_pages),
                       rocke_b_const_i32(b, 0),
                       rocke_i32(),
                       4);
    return DENSE_OP(mul, block, rocke_b_const_i32(b, block_size));
}

V paged_kv_row(Builder* b, V row_base, V key, int block_size)
{
    return DENSE_OP(add, row_base, DENSE_OP(land, key, rocke_b_const_i32(b, block_size - 1)));
}
} // namespace

void Grid::prepare_loads()
{
    auto c = [&](int64_t i) { return rocke_b_const_i32(b, i); };
    // The DMA writes a contiguous group of rows. For packed D<128 only K has
    // a pad, and it goes between groups, never between rows within a group.
    K_GROUP = ROWS_PER_INSTR;
    const int k_rows = BN / K_GROUP;
    const int ldrow = K_GROUP == 1 ? D + PAD : K_GROUP * D + spec.base.lds_k_group_pad;
    const int vrow = K_GROUP == 1 ? D + spec.lds_v_row_pad : D;
    const int k_shape[] = {NBUF, k_rows, ldrow};
    const int v_shape[] = {NBUF, BN, vrow};
    K_lds = rocke_b_smem_alloc(b, dtype, k_shape, 3, "Klds");
    V_lds = rocke_b_smem_alloc(b, dtype, v_shape, 3, "Vlds");
    if(K_GROUP > 1)
    {
        k_lane_grp = DENSE_OP(div, lane_m, c(K_GROUP));
        k_sub_col = DENSE_OP(mul, DENSE_OP(mod, lane_m, c(K_GROUP)), c(D));
    }
    else
        k_lane_grp = k_sub_col = nullptr;

    // Keep Q unscaled through the QK MFMA.
    if(STRIDED)
    {
        // Q from its slab with its own token stride: the query tile start is one
        // scalar added to the lane offset. Rows past seqlen_q load row seqlen_q - 1
        // (plain loads that stay in the slab); their output is never stored.
        V q_lane = TAIL ? strided_q_row_clamped(b, s_q, lane_m, qb, BLOCK_M, wave, seqlen_q_p)
                        : dense_row_offset(b, s_q, lane_m, qb, BLOCK_M, wave);
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, c(ks * 16), d_base);
            V addr = DENSE_OP(add, q_lane, col);
            q_packs[ks] = rocke_b_global_load_vN(b, q_slab, addr, dtype, 8, 16);
        }
    }
    else
    {
        V q_tok = rocke_b_add(b, q_tok0, lane_m);
        if(Q_TAIL)
        {
            // Rows past seqlen_q would read the next batch's rows, or past the end of
            // Q: they load row seqlen_q - 1 and are never stored.
            V q_last = DENSE_OP(sub, seqlen_q_p, c(1));
            q_tok = DENSE_OP(select, DENSE_OP(cmp_lt, q_tok, q_last), q_tok, q_last);
        }
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, c(ks * 16), d_base);
            V addr = DENSE_OP(add, DENSE_OP(add, q_base, DENSE_OP(mul, q_tok, stride_q())), col);
            q_packs[ks] = rocke_b_global_load_vN(b, q, addr, dtype, 8, 16);
        }
    }

    K_BYTES_PER_BUF = k_rows * ldrow * 2;
    K_GROUP_BYTES = ldrow * 2;
    V_BYTES_PER_BUF = BN * vrow * 2;
    V_GROUP_BYTES = ROWS_PER_INSTR * vrow * 2;
    ROWS_PER_WAVE = BN / WAVES;
    assert(BN % K_GROUP == 0 && ROWS_PER_WAVE % ROWS_PER_INSTR == 0);
    LOOP_VMCNT = spec.partial_vmcnt_prefetch ? (BN * D) / (WAVES * 64 * 8) : 0;
    zero_soff = c(0);
    K_lds_addr = rocke_b_smem_addr_of(b, K_lds);
    V_lds_addr = rocke_b_smem_addr_of(b, V_lds);
    // Scalar LDS-DMA destination of the strided bodies: the byte offset of the
    // wave's first DMA group in a K / V buffer is one SGPR value, so each DMA's M0 is
    // a scalar add of the constant group offset.
    if(STRIDED)
    {
        const int groups_per_wave = ROWS_PER_WAVE / ROWS_PER_INSTR;
        lds_wave_bytes_k = DENSE_OP(mul, wave_s, c(groups_per_wave * K_GROUP_BYTES));
        lds_wave_bytes_v = V_GROUP_BYTES == K_GROUP_BYTES
                               ? lds_wave_bytes_k
                               : DENSE_OP(mul, wave_s, c(groups_per_wave * V_GROUP_BYTES));
    }

    auto row_bytes = [&]() {
        return runtime_shape ? DENSE_OP(mul, stride_k(), c(2)) : c(int64_t(Hkv) * D * 2);
    };
    // num_records counts bytes. Emit its expression afresh for each resource;
    // sharing the equivalent K/V bounds changes SSA numbering in the golden IR.
    auto make_resource = [&](V ptr, V& out_bound) {
        V bound;
        if(spec.base.paged)
            bound = c(int64_t(spec.base.num_kv_blocks) * spec.base.block_size * Hkv * D * 2);
        else
            bound = DENSE_OP(mul, kv_seq1, row_bytes()); // End of this packed sequence.
        out_bound = bound;
        return rocke_b_buffer_rsrc(b, ptr, bound);
    };
    k_buf = k;
    v_buf = v;
    if(KV_FP8)
    {
        k_rsrc = v_rsrc = nullptr;
        k_num_records = v_num_records = nullptr;
    }
    else if(STRIDED)
    {
        // One resource per (batch, KV head) slab, bounded at the slab's last valid row;
        // K and V each use their own token stride.
        k_slab_bytes = rocke_dense_slab_bytes(b, seqlen_kv_p, s_k, D, ROCKE_DENSE_ELEM_BYTES);
        if(spec.scalar_dma_offset)
        {
            // Each DMA reads through its own rebased descriptor; the lanes' voffsets
            // are within the wave's rows, which go into each DMA's descriptor.
            k_rsrc = v_rsrc = nullptr;
            v_slab_bytes = rocke_dense_slab_bytes(b, seqlen_kv_p, s_v, D, ROCKE_DENSE_ELEM_BYTES);
            kv_lane = dense_kv_lane_voffsets_in_wave(b, s_k, s_v, lane, ROWS_PER_INSTR, D);
        }
        else
        {
            k_rsrc = rocke_b_buffer_rsrc(b, k_slab, k_slab_bytes);
            v_slab_bytes = rocke_dense_slab_bytes(b, seqlen_kv_p, s_v, D, ROCKE_DENSE_ELEM_BYTES);
            v_rsrc = rocke_b_buffer_rsrc(b, v_slab, v_slab_bytes);
            kv_lane
                = dense_kv_lane_offsets(b, s_k, s_v, lane, wave, ROWS_PER_WAVE, ROWS_PER_INSTR, D);
        }
    }
    else if(spec.base.paged || varlen)
    {
        k_rsrc = make_resource(k, k_num_records);
        v_rsrc = make_resource(v, v_num_records);
    }
    else
    {
        // Packed K/V (the bias body): each buffer starts at this batch's first row (a
        // 64-bit offset, so the batch term cannot wrap) and holds its seqlen_kv rows
        // only, so a key past seqlen_kv reads 0, never the next batch's rows.
        V kv_batch_bytes = DENSE_OP(mul,
                                    DENSE_OP(mul,
                                             DENSE_OP(zext, bt, rocke_i64()),
                                             DENSE_OP(zext, seqlen_kv_p, rocke_i64())),
                                    DENSE_OP(zext, row_bytes(), rocke_i64()));
        k_buf = DENSE_OP(global_ptr_add, k, kv_batch_bytes);
        k_num_records = DENSE_OP(mul, seqlen_kv_p, row_bytes());
        k_rsrc = rocke_b_buffer_rsrc(b, k_buf, k_num_records);
        v_buf = DENSE_OP(global_ptr_add, v, kv_batch_bytes);
        v_num_records = DENSE_OP(mul, seqlen_kv_p, row_bytes());
        v_rsrc = rocke_b_buffer_rsrc(b, v_buf, v_num_records);
    }
    // Dead in the Python body, but its IR nodes survive lowering.
    DENSE_OP(zext, DENSE_OP(to_sgpr_u32, DENSE_OP(mul, wave, c(64 * 16))), rocke_i64());
    if(spec.base.paged)
        std::tie(pg_seq_base, pg_n_pages)
            = paged_seq_setup(b, bt, kv_lens, bt_stride, spec.base.block_size);
}

void Grid::load_tile(V buf_val, V tile_idx)
{
    auto c = [&](int64_t i) { return rocke_b_const_i32(b, i); };
    V tk0 = DENSE_OP(mul, tile_idx, c(BN));
    if(KV_FP8)
    {
        const int threads = WAVES * 64;
        assert((BN * D) % (threads * 8) == 0);
        auto sync_load = [&](V ptr, V lds, V scale_p, bool packed_k) {
            for(int it = 0; it < (BN * D) / (threads * 8); ++it)
            {
                V e0 = DENSE_OP(mul, DENSE_OP(add, c(it * threads), tid), c(8));
                V key = DENSE_OP(div, e0, c(D));
                V d0 = DENSE_OP(mod, e0, c(D));
                // The over-prefetched final tile uses unbounded global loads.
                // Redirect those keys to a valid row before computing the address.
                V kv_row = rocke_b_add(b, tk0, key);
                kv_row = DENSE_OP(select, DENSE_OP(cmp_lt, kv_row, seqlen_kv_p), kv_row, c(0));
                V addr
                    = DENSE_OP(add, DENSE_OP(add, k_base, DENSE_OP(mul, kv_row, stride_k())), d0);
                V raw = rocke_b_global_load_vN(b, ptr, addr, kv_dtype, 8, 0);
                V deq = rocke_dequant_fp8x8_to_dtype(b, raw, scale_p, dtype);
                V row = key, col = d0;
                if(packed_k)
                {
                    row = DENSE_OP(div, key, c(K_GROUP));
                    col = DENSE_OP(add, DENSE_OP(mul, DENSE_OP(mod, key, c(K_GROUP)), c(D)), d0);
                }
                V idx[] = {buf_val, row, col};
                rocke_b_smem_store_vN(b, lds, idx, 3, deq, 8);
            }
        };
        sync_load(k, K_lds, k_scale, K_GROUP > 1);
        sync_load(v, V_lds, v_scale, false);
        rocke_b_s_waitcnt(b, -1, 0, -1);
        return;
    }

    if(STRIDED)
    {
        // Slab-relative offsets with the tensor's own token stride: the lane part plus
        // a wave-uniform row term through a scalar register, stepping one DMA issue's
        // rows per issue; the LDS destination is the wave's scalar group offset. Under
        // scalar_dma_offset the row term rebases each DMA's descriptor over the slab
        // instead, and the lane part is the lane's voffset (bytes) within the wave's rows.
        const int step = ROWS_PER_INSTR;
        const int n_issue = ROWS_PER_WAVE / ROWS_PER_INSTR;
        auto async_load_strided = [&](V rsrc,
                                      V lds_base,
                                      int bytes_per_buf,
                                      int group_bytes,
                                      V lds_wave_bytes,
                                      V token_stride,
                                      V lane_part,
                                      V slab,
                                      V slab_bytes) {
            V buf_off = DENSE_OP(
                mul, DENSE_OP(zext, buf_val, rocke_i64()), rocke_b_const_i64(b, bytes_per_buf));
            // _lds_group_off: the wave's DMA group i of the buffer at buf_off.
            auto lds_destination_of_issue = [&](int i) {
                V group_off = DENSE_OP(
                    zext, DENSE_OP(add, lds_wave_bytes, c(i * group_bytes)), rocke_i64());
                return DENSE_OP(smem_ptr_add, lds_base, DENSE_OP(add, buf_off, group_off));
            };
            if(spec.scalar_dma_offset)
            {
                strided_rebased_dmas(
                    b,
                    n_issue,
                    lds_destination_of_issue,
                    {.slab = slab,
                     .slab_bytes = slab_bytes,
                     .token_stride = token_stride,
                     .first_row = DENSE_OP(add, tk0, DENSE_OP(mul, wave_s, c(ROWS_PER_WAVE))),
                     .rows_per_issue = step},
                    lane_part,
                    zero_soff,
                    DMA_DWORDS.narrow);
                return;
            }
            V row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(mul, tk0, token_stride));
            V step_elems = step == 1 ? token_stride : DENSE_OP(mul, token_stride, c(step));
            for(int i = 0; i < n_issue; ++i)
            {
                V dst = lds_destination_of_issue(i);
                V voff = DENSE_OP(add, lane_part, row_u);
                DENSE_OP(async_buffer_load_lds_addr,
                         rsrc,
                         dst,
                         DENSE_OP(mul, voff, c(2)),
                         zero_soff,
                         DMA_DWORDS.narrow,
                         0);
                if(i + 1 < n_issue)
                    row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(add, row_u, step_elems));
            }
        };
        async_load_strided(k_rsrc,
                           K_lds_addr,
                           K_BYTES_PER_BUF,
                           K_GROUP_BYTES,
                           lds_wave_bytes_k,
                           s_k,
                           kv_lane.k,
                           k_slab,
                           k_slab_bytes);
        async_load_strided(v_rsrc,
                           V_lds_addr,
                           V_BYTES_PER_BUF,
                           V_GROUP_BYTES,
                           lds_wave_bytes_v,
                           s_v,
                           kv_lane.v,
                           v_slab,
                           v_slab_bytes);
        return;
    }

    const int block_size = spec.base.block_size;
    auto async_load = [&](V rsrc,
                          V lds_base,
                          int bytes_per_buf,
                          int group_bytes,
                          V base_ptr,
                          V num_records) {
        V buf_off = DENSE_OP(
            mul, DENSE_OP(zext, buf_val, rocke_i64()), rocke_b_const_i64(b, bytes_per_buf));
        V phys_base = nullptr;
        if(spec.base.paged)
        {
            // Admission places each wave's entire stripe (including packed
            // sub-rows) within one page; only one table lookup per K or V DMA stripe.
            V wave_key0 = DENSE_OP(add, tk0, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)));
            phys_base = paged_wave_row_base(
                b, block_tables, pg_seq_base, pg_n_pages, wave_key0, block_size);
        }
        const bool packed = ROWS_PER_INSTR != 1;
        const int groups_per_wave = ROWS_PER_WAVE / ROWS_PER_INSTR;
        const DmaLanePosition lane_pos = narrow_dma_lane_position(b, lane, D, ROWS_PER_INSTR);
        V sub_row = nullptr, packed_col = nullptr;
        if(packed)
        {
            sub_row = lane_pos.row();
            packed_col = lane_pos.column();
        }
        if(spec.scalar_dma_offset)
        {
            V wave_s = DENSE_OP(to_sgpr_u32, wave);
            if(!packed)
            {
                V voff_bytes = DENSE_OP(mul, lane_pos.column(), c(2));
                V wave_row0 = DENSE_OP(mul, wave_s, c(ROWS_PER_WAVE));
                V stride_bytes = DENSE_OP(mul, stride_k(), c(2));
                V soff_base = DENSE_OP(add,
                                       DENSE_OP(mul, k_base, c(2)),
                                       DENSE_OP(mul, DENSE_OP(add, tk0, wave_row0), stride_bytes));
                rebased_dmas(b,
                             ROWS_PER_WAVE,
                             lds_group_destination(b, lds_base, buf_off, wave_row0, group_bytes),
                             {.base_ptr = base_ptr,
                              .num_records = num_records,
                              .first_byte = soff_base,
                              .issue_bytes = stride_bytes,
                              .lane_voffset = voff_bytes,
                              .zero_soffset = zero_soff,
                              .dwords = DMA_DWORDS.narrow});
            }
            else
            {
                V voff_bytes = DENSE_OP(
                    mul, DENSE_OP(add, DENSE_OP(mul, sub_row, stride_k()), packed_col), c(2));
                V wave_row0 = DENSE_OP(mul, wave_s, c(ROWS_PER_WAVE));
                V wave_grp0 = DENSE_OP(mul, wave_s, c(groups_per_wave));
                V stride_bytes = DENSE_OP(mul, stride_k(), c(2));
                V grp_stride_bytes = DENSE_OP(mul, stride_bytes, c(ROWS_PER_INSTR));
                V soff_base = DENSE_OP(add,
                                       DENSE_OP(mul, k_base, c(2)),
                                       DENSE_OP(mul, DENSE_OP(add, tk0, wave_row0), stride_bytes));
                rebased_dmas(b,
                             groups_per_wave,
                             lds_group_destination(b, lds_base, buf_off, wave_grp0, group_bytes),
                             {.base_ptr = base_ptr,
                              .num_records = num_records,
                              .first_byte = soff_base,
                              .issue_bytes = grp_stride_bytes,
                              .lane_voffset = voff_bytes,
                              .zero_soffset = zero_soff,
                              .dwords = DMA_DWORDS.narrow});
            }
        }
        else
        {
            for(int it = 0; it < groups_per_wave; ++it)
            {
                V row0
                    = DENSE_OP(add, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)), c(it * ROWS_PER_INSTR));
                V group
                    = packed ? DENSE_OP(add, DENSE_OP(mul, wave, c(groups_per_wave)), c(it)) : row0;
                V lds_off
                    = DENSE_OP(add,
                               buf_off,
                               DENSE_OP(zext, DENSE_OP(mul, group, c(group_bytes)), rocke_i64()));
                V dst = rocke_b_smem_ptr_add(b, lds_base, lds_off);
                V key = rocke_b_add(b, tk0, row0);
                if(packed)
                    key = rocke_b_add(b, key, sub_row);
                V col = packed ? packed_col : lane_pos.column();
                if(spec.base.paged)
                    key = paged_kv_row(b, phys_base, key, block_size);
                V voff = DENSE_OP(add, DENSE_OP(add, k_base, DENSE_OP(mul, key, stride_k())), col);
                DENSE_OP(async_buffer_load_lds_addr,
                         rsrc,
                         dst,
                         DENSE_OP(mul, voff, c(2)),
                         zero_soff,
                         DMA_DWORDS.narrow,
                         0);
            }
        }
    };
    async_load(k_rsrc, K_lds_addr, K_BYTES_PER_BUF, K_GROUP_BYTES, k_buf, k_num_records);
    async_load(v_rsrc, V_lds_addr, V_BYTES_PER_BUF, V_GROUP_BYTES, v_buf, v_num_records);
}
} // namespace rocke_dense_gfx950::grid
