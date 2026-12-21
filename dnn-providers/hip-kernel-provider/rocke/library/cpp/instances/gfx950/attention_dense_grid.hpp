// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#ifndef ROCKE_GFX950_ATTENTION_DENSE_GRID_HPP
#define ROCKE_GFX950_ATTENTION_DENSE_GRID_HPP

#include "attention_dense_internal.hpp"
#include "rocke/instance_attention_additive_bias_internal.h"
#include "rocke/instance_attention_dense_strides.h"

namespace rocke_dense_gfx950::grid
{
// Only N_SUB, D_TILES and KK_STEPS entries respectively are live.
using Scores = std::array<std::array<V, 16>, max_block_n / 32>;
// The four x4 bias loads of each N sub-tile, as issued by Grid::load_bias_x4:
// [nsub][i0 / 4]. Only N_SUB rows are live, like Scores.
using BiasVecs = std::array<std::array<V, 4>, max_block_n / 32>;
using Acc = std::array<V, max_head_size / 32>;
using Packs = std::array<V, max_block_n / 16>;

struct Grid
{
    Builder* b;
    const Spec& spec;

    Grid(Builder* builder, const Spec& s)
        : b(builder)
        , spec(s)
    {
    }

    // Host geometry and choices made once per kernel, never SSA constants.
    int B, Sq, Skv, Hq, Hkv, D, BLOCK_M, WAVES, BN, NBUF, PAD, W, Wt;
    int RIGHT, DIAG_OFF, KVS, D_TILES, K_STEPS, N_SUB, KK_STEPS, ROWS_PER_INSTR;
    int n_per, n_ktiles, K_GROUP, LOOP_VMCNT, PV_PRIORITY, PV_FENCE_MASK, IGLP;
    int64_t DIAG_TILES;
    LdsDmaDwords DMA_DWORDS;
    bool runtime_shape, causal, RAGGED, varlen, KV_FP8, WINDOW_EMPTY, EMPTY_ROWS;
    bool RAG_KBOUND, use_sinks, PV_FENCE, LAZY_RESCALE, USE_BIAS, STRIDED;
    // BIAS_X4: the bias reads come as 16-byte loads rather than per-key scalars.
    // HOIST_BIAS_LOADS: those loads are additionally issued as one group ahead of
    // the QK step instead of where their arithmetic is. Mirrors the two flags of
    // the same names in kernels/gfx950/attention_dense.py.
    bool BIAS_X4, HOIST_BIAS_LOADS;
    double LAZY_THRESHOLD;
    Type dtype, kv_dtype;

    // ABI and lane/decode results, shared by the DMA, math and phase emitters.
    V q, k, v, o, scale, k_scale, v_scale, batch_p, seqlen_q_p, seqlen_kv_p;
    V sinks = nullptr, cu_q = nullptr, cu_kv = nullptr;
    V block_tables = nullptr, kv_lens = nullptr, bt_stride = nullptr, lse = nullptr;
    V hq_p = nullptr, hkv_p = nullptr, gqa_p = nullptr, stride_q_p = nullptr, stride_k_p = nullptr;
    V tid, wave, lane, lane_m, lane_h, d_base, qk_scale, neg_inf, rcp_ln2, one_f;
    V qb, hq, bt, hkv, seg, q_tok0, q_base, k_base;
    V q_seq0, kv_seq1, seqlen_q_b, seqlen_kv_b;
    std::array<V, 3> workspace;
    rocke_additive_bias_params_t additive_bias{};
    rocke_dense_stride_params_t stride_args{};

    // Strided bodies (reads_dense_strides): the wave index as an SGPR, the four
    // (batch, head) slab bases and each tensor's own token stride.
    V wave_s = nullptr, q_slab = nullptr, k_slab = nullptr, v_slab = nullptr, o_slab = nullptr;
    V s_q = nullptr, s_k = nullptr, s_v = nullptr, s_o = nullptr;
    // Bias on: the lane's bias row, the log2 e constant, the floor, and (ragged
    // only) whether the lane's query row is a real one.
    V bias_row = nullptr, bias_log2e = nullptr, bias_row_ok = nullptr;
    rocke_bias_floor_t bias_floor{};

    // Staged K/V, lane-local Q fragments, and loop bounds.
    V K_lds, V_lds, k_lane_grp, k_sub_col, k_rsrc, v_rsrc, k_num_records, v_num_records;
    V zero_soff, K_lds_addr, V_lds_addr, pg_seq_base, pg_n_pages;
    std::array<V, max_head_size / 16> q_packs;
    int K_BYTES_PER_BUF, K_GROUP_BYTES, V_BYTES_PER_BUF, V_GROUP_BYTES, ROWS_PER_WAVE;
    V start_tile, n_upper, seg_lo1, seg_hi;
    // Strided bodies: each wave's first DMA-group byte offset in a K / V buffer (an
    // SGPR value; V shares K's when the group sizes match) and the per-lane parts of
    // the K / V tile loads.
    V lds_wave_bytes_k = nullptr, lds_wave_bytes_v = nullptr;
    KvLaneOffsets kv_lane{};
    // Strided bodies: each K / V slab's num_records (the scalar_dma_offset DMAs
    // rebase their descriptors within it).
    V k_slab_bytes = nullptr, v_slab_bytes = nullptr;

    void configure();
    void declare_params();
    void decode();
    void prepare_loads();
    void load_tile(V buf_val, V tile_idx);
    Scores do_qk(V kbuf);
    void do_mask(Scores&, V tile_idx, bool lower = false, bool upper = true);
    void do_kbound_mask(Scores&, V tile_idx);
    V bias_x4_tile_ptr(V tile_key0);
    BiasVecs load_bias_x4(V tile_idx);
    // ``vecs``, when given, are the bias loads the caller already issued for this
    // tile with load_bias_x4 (the loop body, ahead of QK). Without them add_bias
    // issues its own, as the prologue's tile 0 does.
    void add_bias(Scores&, V tile_idx, const BiasVecs* vecs = nullptr);
    V p_exp(V s, V neg_m);
    std::tuple<V, V, V> softmax_max(const Scores&, V m);
    Packs relayout_p(const Scores&);
    void do_pv(Acc&, const Packs&, V vbuf);
    void rescale_o(Acc&, V alpha);
    std::pair<Scores, V> pv_fused_exp(Acc&, const Packs&, V vbuf, const Scores&, V m);
    void run_loops(V& m, V& l, Acc& o_acc, Packs& p_prev);
    void pipeline();
    void epilogue(V m, V l, Acc& o_acc, const Packs& p_prev);

    V stride_q()
    {
        return runtime_shape ? stride_q_p : rocke_b_const_i32(b, int64_t(Hq) * D);
    }
    V stride_k()
    {
        return runtime_shape ? stride_k_p : rocke_b_const_i32(b, int64_t(Hkv) * D);
    }
    V gqa_value()
    {
        return runtime_shape ? gqa_p : rocke_b_const_i32(b, Hq / Hkv);
    }
    V hq_count()
    {
        return runtime_shape ? hq_p : rocke_b_const_i32(b, Hq);
    }
    V exp2(V a)
    {
        return spec.use_exp2_fast ? rocke_b_exp2_fast(b, a) : rocke_b_exp2(b, a);
    }
};
} // namespace rocke_dense_gfx950::grid
#endif
