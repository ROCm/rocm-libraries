// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_grid.hpp"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/instance_attention_kv_seq_tail_internal.h"
#include <cassert>

namespace rocke_dense_gfx950::grid
{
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

    // Keep Q unscaled through the QK MFMA. Only the ragged path uses a
    // bounds-checked resource; the normal aligned path loads Q directly.
    if(STRIDED)
    {
        // Q from its slab with its own token stride (never ragged): the query tile
        // start is one scalar added to the lane offset.
        V q_lane = dense_row_offset(b, s_q, lane_m, qb, BLOCK_M, wave);
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, c(ks * 16), d_base);
            V addr = DENSE_OP(add, q_lane, col);
            q_packs[ks] = rocke_b_global_load_vN(b, q_slab, addr, dtype, 8, 16);
        }
    }
    else
    {
        V q_rsrc = nullptr;
        if(RAGGED)
            q_rsrc = DENSE_OP(buffer_rsrc, q, c(int64_t(B) * Sq * Hq * D * 2));
        else if(PAGED_VARLEN)
        {
            // Bounded by the packed total cu_seqlens_q[batch]: a sequence's tail rows
            // read the next sequence's queries or zeros.
            V total_q = DENSE_OP(global_load_i32, cu_q, batch_p, 4);
            q_rsrc
                = DENSE_OP(buffer_rsrc, q, DENSE_OP(mul, total_q, DENSE_OP(mul, stride_q(), c(2))));
        }
        V q_tok = rocke_b_add(b, q_tok0, lane_m);
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, c(ks * 16), d_base);
            V addr = DENSE_OP(add, DENSE_OP(add, q_base, DENSE_OP(mul, q_tok, stride_q())), col);
            q_packs[ks]
                = q_rsrc
                      ? DENSE_OP(buffer_load_vN, q_rsrc, DENSE_OP(mul, addr, c(2)), c(0), dtype, 8)
                      : rocke_b_global_load_vN(b, q, addr, dtype, 8, 16);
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
        V bound = varlen ? DENSE_OP(mul, kv_seq1, row_bytes()) // End of this packed sequence.
                         : DENSE_OP(mul, DENSE_OP(mul, batch_p, seqlen_kv_p), row_bytes());
        out_bound = bound;
        return rocke_b_buffer_rsrc(b, ptr, bound);
    };
    V num_kv_blocks = nullptr, page_bytes = nullptr;
    if(spec.base.paged)
    {
        // Paged + ragged bakes the shape, and with it the cache size.
        if(runtime_shape)
        {
            page_bytes = paged_page_bytes_ir(b, spec.base.block_size, row_bytes());
            num_kv_blocks = num_kv_blocks_p;
        }
        else
        {
            page_bytes = c(paged_page_bytes(spec));
            num_kv_blocks = c(spec.base.num_kv_blocks);
        }
    }
    k_num_records = v_num_records = nullptr;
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
    else if(spec.base.paged)
    {
        const PagedKvRsrcs rsrcs = paged_kv_rsrcs(b, k, v, num_kv_blocks, page_bytes, PAGED_I64);
        k_rsrc = rsrcs.k_rsrc;
        v_rsrc = rsrcs.v_rsrc;
        page_bounds = rsrcs.page_bounds;
    }
    else
    {
        k_rsrc = make_resource(k, k_num_records);
        v_rsrc = make_resource(v, v_num_records);
    }
    // Dead in the Python body, but its IR nodes survive lowering.
    DENSE_OP(zext, DENSE_OP(to_sgpr_u32, DENSE_OP(mul, wave, c(64 * 16))), rocke_i64());
    if(spec.base.paged)
    {
        paged_seq = paged_seq_setup(b, bt, kv_lens, bt_stride, spec.base.block_size);
        if(PAGED_VARLEN)
            seqlen_kv_b = paged_seq.kv_len;
    }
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
                          V num_records,
                          V tail_len) {
        V buf_off = DENSE_OP(
            mul, DENSE_OP(zext, buf_val, rocke_i64()), rocke_b_const_i64(b, bytes_per_buf));
        PagedWaveView view{};
        if(spec.base.paged)
        {
            // Admission places each wave's entire stripe (including packed
            // sub-rows) within one page; only one table lookup per K or V DMA stripe.
            V wave_key0 = DENSE_OP(add, tk0, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)));
            view = paged_wave_view(b,
                                   base_ptr,
                                   rsrc,
                                   block_tables,
                                   paged_seq.seq_base,
                                   paged_seq.n_pages,
                                   wave_key0,
                                   block_size,
                                   page_bounds);
            rsrc = view.rsrc;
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
                V kv_row = spec.base.paged ? view.row_of(b, key) : key;
                V voff
                    = DENSE_OP(add, DENSE_OP(add, k_base, DENSE_OP(mul, kv_row, stride_k())), col);
                V voff_bytes = DENSE_OP(mul, voff, c(2));
                if(tail_len)
                    voff_bytes = rocke_kv_buffer_offset_in_sequence(b, voff_bytes, key, tail_len);
                DENSE_OP(async_buffer_load_lds_addr,
                         rsrc,
                         dst,
                         voff_bytes,
                         zero_soff,
                         DMA_DWORDS.narrow,
                         0);
            }
        }
    };
    async_load(k_rsrc, K_lds_addr, K_BYTES_PER_BUF, K_GROUP_BYTES, k, k_num_records, nullptr);
    // Paged varlen V keys past kv_len copy zeros: their scores are masked, but P = 0
    // times a NaN in a stale page row is still NaN in P*V.
    async_load(v_rsrc,
               V_lds_addr,
               V_BYTES_PER_BUF,
               V_GROUP_BYTES,
               v,
               v_num_records,
               PAGED_VARLEN ? paged_seq.kv_len : nullptr);
}
} // namespace rocke_dense_gfx950::grid
