// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_grid.hpp"
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h"
#include "rocke/instance_lse_store_internal.h"
#include <cassert>
#include <cstring>

namespace rocke_dense_gfx950::grid
{
// The grid body's mask sentinel. With bias on, every finite biased score sits
// strictly above it and a live row's max strictly above the live-row threshold
// (Python's check_bias_constants against _MASK_SENTINEL).
inline constexpr double mask_sentinel = -0x1p99;
static_assert(mask_sentinel < ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN
                  && ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN < ROCKE_ADDITIVE_BIAS_FLOOR * log2e,
              "bias constants must satisfy mask_sentinel < live-row min < floor * log2e");

void Grid::configure()
{
    const auto& base = checked_native_tile(b, spec).base;
    B = base.batch;
    Sq = base.seqlen_q;
    Skv = base.seqlen_kv;
    Hq = base.num_query_heads;
    Hkv = base.num_kv_heads;
    D = base.head_size;
    dtype = std::strcmp(base.dtype, "bf16") == 0 ? rocke_bf16() : rocke_f16();
    causal = base.causal;
    BLOCK_M = base.block_m;
    WAVES = BLOCK_M / 32;
    BN = base.block_n;
    NBUF = spec.lds_num_buffers;
    PAD = spec.lds_k_row_pad;
    W = base.sliding_window;
    Wt = W / BN;
    BR_RUNTIME = base.varlen && base.causal_bottom_right;
    DIAG_OFF = base.causal_bottom_right && !BR_RUNTIME ? Skv - Sq : 0;
    RIGHT = spec.right_bound;
    DIAG_TILES = rocke_floor_div(int64_t(DIAG_OFF) + RIGHT, BN);
    varlen = base.varlen;
    WINDOW_EMPTY = W > 0 && !varlen && !spec.emit_lse;
    EMPTY_ROWS = WINDOW_EMPTY && Sq > int64_t(Skv) + W - 1;
    PAGED_VARLEN = varlen && base.paged;
    KV_CLAMP = PAGED_VARLEN && causal && !base.causal_bottom_right;
    RAGGED = base.ragged;
    PAGED_I64 = base.paged && base.use_i64_kv_addr;
    KV_FP8 = rocke_gfx950_attention_dense_kv_elem_bytes(&spec) == 1;
    kv_dtype = KV_FP8 ? rocke_fp8e4m3() : dtype;
    use_sinks = base.use_sinks;
    USE_BIAS = spec.use_additive_bias;
    KVS = spec.kv_segments;
    runtime_shape = rocke_gfx950_attention_dense_runtime_shape(&spec);
    LAZY_RESCALE = base.lazy_rescale;
    LAZY_THRESHOLD = spec.lazy_rescale_threshold;
    PV_PRIORITY = spec.pv_priority;
    PV_FENCE = rocke_gfx950_attention_dense_resolved_pv_sched_fence(&spec);
    PV_FENCE_MASK = spec.pv_sched_fence_mask;
    IGLP = rocke_gfx950_attention_dense_resolved_iglp_mode(&spec);
    K_STEPS = D / 16;
    D_TILES = D / 32;
    N_SUB = BN / 32;
    KK_STEPS = BN / 16;
    // One LDS-DMA instruction moves 64 lanes x DMA_DWORDS.narrow dwords of 2-byte
    // elements: 128 elements, one D128 row or 128 / D packed rows.
    DMA_DWORDS = lds_dma_dwords(b);
    ROWS_PER_INSTR = (64 * DMA_DWORDS.narrow * 2) / D;
    STRIDED = reads_dense_strides(spec);
    n_per = BLOCK_M / BN;
    n_ktiles = RAGGED ? static_cast<int>((int64_t(Skv) + BN - 1) / BN) : Skv / BN;
    RAG_KBOUND = RAGGED && Skv % BN && (!causal || int64_t(Sq) + RIGHT > Skv);
}

void Grid::declare_params()
{
    rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", WAVES * 64);
    rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec.base.waves_per_eu);
    q = pointer_param(b, "q_ptr", dtype, false, 16);
    k = pointer_param(b, "k_ptr", kv_dtype, false, 16);
    v = pointer_param(b, "v_ptr", kv_dtype, false, 16);
    o = pointer_param(b, "o_ptr", dtype, true, 16);
    scale = rocke_b_param(b, "scale", rocke_f32(), nullptr);
    if(KV_FP8)
    {
        k_scale = rocke_b_param(b, "k_scale", rocke_f32(), nullptr);
        v_scale = rocke_b_param(b, "v_scale", rocke_f32(), nullptr);
    }
    batch_p = rocke_b_param(b, "batch", rocke_i32(), nullptr);
    seqlen_q_p = rocke_b_param(b, "seqlen_q", rocke_i32(), nullptr);
    seqlen_kv_p = rocke_b_param(b, "seqlen_kv", rocke_i32(), nullptr);
    if(runtime_shape)
    {
        hq_p = rocke_b_param(b, "num_query_heads", rocke_i32(), nullptr);
        hkv_p = rocke_b_param(b, "num_kv_heads", rocke_i32(), nullptr);
        if(spec.base.paged)
            num_kv_blocks_p = rocke_b_param(b, "num_kv_blocks", rocke_i32(), nullptr);
        gqa_p = DENSE_OP(div, hq_p, hkv_p);
        stride_q_p = DENSE_OP(mul, hq_p, DENSE_OP(const_i32, D));
        stride_k_p = DENSE_OP(mul, hkv_p, DENSE_OP(const_i32, D));
    }
    if(use_sinks)
        sinks = pointer_param(b, "sink_ptr", dtype, false, 16);
    if(varlen)
        cu_q = pointer_param(b, "cu_seqlens_q", rocke_i32(), false, 4);
    // Paged varlen takes the KV lengths from kv_lens instead.
    if(varlen && !spec.base.paged)
        cu_kv = pointer_param(b, "cu_seqlens_kv", rocke_i32(), false, 4);
    if(spec.base.paged)
    {
        block_tables = pointer_param(b, "block_tables", rocke_i32(), false, 4);
        kv_lens = pointer_param(b, "kv_lens", rocke_i32(), false, 4);
        bt_stride = rocke_b_param(b, "block_table_stride", rocke_i32(), nullptr);
    }
    if(spec.emit_lse)
        lse = pointer_param(b, "lse_ptr", rocke_f32(), true, 4);
    if(KVS > 1)
        workspace = segment_params(b);
    // After every other param; the signature appends the same four.
    if(USE_BIAS)
        additive_bias = rocke_declare_additive_bias_params(b);
    // The 12 Q/K/V/O element strides, the constant tail of every dense ABI. Only the
    // STRIDED bodies address through them; the others ignore them.
    stride_args = rocke_declare_dense_stride_params(b);
}

void Grid::decode()
{
    qk_scale = DENSE_OP(fmul, scale, DENSE_OP(const_f32, log2e));
    tid = DENSE_OP(thread_id_x);
    wave = DENSE_OP(div, tid, DENSE_OP(const_i32, 64));
    lane = DENSE_OP(mod, tid, DENSE_OP(const_i32, 64));
    lane_m = DENSE_OP(mod, lane, DENSE_OP(const_i32, 32));
    lane_h = DENSE_OP(div, lane, DENSE_OP(const_i32, 32));
    d_base = DENSE_OP(mul, lane_h, DENSE_OP(const_i32, 8));
    // Taken at kernel entry under full EXEC: the strided K/V LDS-DMA destinations
    // are formed from it.
    if(STRIDED)
        wave_s = DENSE_OP(to_sgpr_u32, wave);
    neg_inf = DENSE_OP(const_f32, mask_sentinel);
    if(use_sinks)
    {
        rcp_ln2 = DENSE_OP(const_f32, log2e);
        one_f = DENSE_OP(const_f32, 1.0);
    }

    DecodeRuntime rt;
    rt.seqlen_q = seqlen_q_p;
    if(runtime_shape)
    {
        rt.batch = batch_p;
        rt.seqlen_kv = seqlen_kv_p;
        rt.num_query_heads = hq_p;
        rt.num_kv_heads = hkv_p;
        rt.gqa = gqa_p;
    }
    V bx = DENSE_OP(block_id_x);
    if(KVS > 1)
    {
        seg = DENSE_OP(mod, bx, DENSE_OP(const_i32, KVS));
        bx = DENSE_OP(div, bx, DENSE_OP(const_i32, KVS));
    }
    V by = DENSE_OP(block_id_y);
    V bz = DENSE_OP(block_id_z);
    const Decoded ids = decode_grid(b, spec, rt, bx, by, bz);
    qb = ids.qb;
    hq = ids.hq;
    bt = ids.bt;
    // The reference recomputes hkv even for decodes that already emitted it.
    hkv = DENSE_OP(div, hq, gqa_value());
    q_tok0 = DENSE_OP(add,
                      DENSE_OP(mul, qb, DENSE_OP(const_i32, BLOCK_M)),
                      DENSE_OP(mul, wave, DENSE_OP(const_i32, 32)));
    if(STRIDED)
    {
        // Per-tensor slab bases (query head for Q and O, KV head for K and V); each
        // tensor addresses its rows with its own token stride.
        q_slab = rocke_emit_dense_slab_ptr(b, &stride_args, q, bt, hq, ROCKE_DENSE_STRIDE_Q);
        k_slab = rocke_emit_dense_slab_ptr(b, &stride_args, k, bt, hkv, ROCKE_DENSE_STRIDE_K);
        v_slab = rocke_emit_dense_slab_ptr(b, &stride_args, v, bt, hkv, ROCKE_DENSE_STRIDE_V);
        o_slab = rocke_emit_dense_slab_ptr(b, &stride_args, o, bt, hq, ROCKE_DENSE_STRIDE_O);
        s_q = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_Q, ROCKE_DENSE_STRIDE_TOKEN);
        s_k = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_K, ROCKE_DENSE_STRIDE_TOKEN);
        s_v = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_V, ROCKE_DENSE_STRIDE_TOKEN);
        s_o = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_O, ROCKE_DENSE_STRIDE_TOKEN);
    }
    else if(varlen)
    {
        q_seq0 = DENSE_OP(global_load_i32, cu_q, bt, 4);
        V q_seq1 = DENSE_OP(global_load_i32, cu_q, DENSE_OP(add, bt, DENSE_OP(const_i32, 1)), 4);
        seqlen_q_b = DENSE_OP(sub, q_seq1, q_seq0);
        V kv_seq0 = nullptr;
        if(!spec.base.paged)
        {
            kv_seq0 = DENSE_OP(global_load_i32, cu_kv, bt, 4);
            kv_seq1
                = DENSE_OP(global_load_i32, cu_kv, DENSE_OP(add, bt, DENSE_OP(const_i32, 1)), 4);
            seqlen_kv_b = DENSE_OP(sub, kv_seq1, kv_seq0);
        }
        auto guard = DENSE_OP(
            scf_if, DENSE_OP(cmp_ge, DENSE_OP(mul, qb, DENSE_OP(const_i32, BLOCK_M)), seqlen_q_b));
        rocke_b_region_enter(b, guard.then_region);
        rocke_b_ret(b);
        rocke_b_region_leave(b);
        q_base = DENSE_OP(
            add, DENSE_OP(mul, q_seq0, stride_q()), DENSE_OP(mul, hq, DENSE_OP(const_i32, D)));
        // Paged: the block table places the sequence's keys; no batch term.
        k_base = spec.base.paged ? DENSE_OP(mul, hkv, DENSE_OP(const_i32, D))
                                 : DENSE_OP(add,
                                            DENSE_OP(mul, kv_seq0, stride_k()),
                                            DENSE_OP(mul, hkv, DENSE_OP(const_i32, D)));
    }
    else
    {
        q_base = DENSE_OP(add,
                          DENSE_OP(mul, DENSE_OP(mul, bt, seqlen_q_p), stride_q()),
                          DENSE_OP(mul, hq, DENSE_OP(const_i32, D)));
        // i64 pages: the page base is in the resource; the voffset stays within the page.
        k_base = PAGED_I64 ? DENSE_OP(mul, hkv, DENSE_OP(const_i32, D))
                           : DENSE_OP(add,
                                      DENSE_OP(mul, DENSE_OP(mul, bt, seqlen_kv_p), stride_k()),
                                      DENSE_OP(mul, hkv, DENSE_OP(const_i32, D)));
    }

    if(USE_BIAS)
    {
        // The lane's bias row base: key 0 of its query, which is the lane's column of
        // the transposed QK output. Varlen indexes by the in-sequence position.
        V bias_q_row = DENSE_OP(add, q_tok0, rocke__mfma_32x32_c_col(b, lane, 0));
        bias_row = rocke_additive_bias_row(b, &additive_bias, bt, hq, bias_q_row);
        bias_log2e = DENSE_OP(const_f32, log2e);
        bias_floor = rocke_make_bias_floor(b, ROCKE_ADDITIVE_BIAS_FLOOR, log2e);
        // Only the ragged body visits rows and keys past the real extents.
        if(RAGGED)
            bias_row_ok = DENSE_OP(cmp_lt, bias_q_row, DENSE_OP(const_i32, Sq));
    }
}

void Grid::pipeline()
{
    // The host checks q_len <= kv_len per sequence under bottom-right, so the shift
    // is non-negative and the divisions below round like shifts.
    if(BR_RUNTIME)
        diag_off_rt = DENSE_OP(sub, seqlen_kv_b, seqlen_q_b);
    V tiles = PAGED_VARLEN    ? paged_ceil_tiles(b, seqlen_kv_b, BN)
              : varlen        ? DENSE_OP(div, seqlen_kv_b, DENSE_OP(const_i32, BN))
              : runtime_shape ? DENSE_OP(div, seqlen_kv_p, DENSE_OP(const_i32, BN))
                              : DENSE_OP(const_i32, n_ktiles);
    n_upper = tiles;
    if(causal)
    {
        // Under BR_RUNTIME, the +1 of the tile count is folded into the numerator.
        n_upper = DENSE_OP(
            add,
            DENSE_OP(mul, qb, DENSE_OP(const_i32, n_per)),
            BR_RUNTIME
                ? DENSE_OP(div,
                           DENSE_OP(add, diag_off_rt, DENSE_OP(const_i32, BLOCK_M - 1 + BN)),
                           DENSE_OP(const_i32, BN))
                : DENSE_OP(const_i32,
                           rocke_floor_div(int64_t(BLOCK_M) - 1 + DIAG_OFF + RIGHT, BN) + 1));
        n_upper = DENSE_OP(select, DENSE_OP(cmp_lt, n_upper, tiles), n_upper, tiles);
    }
    if(W > 0)
    {
        V diag = DENSE_OP(mul, qb, DENSE_OP(const_i32, n_per));
        V lo = DENSE_OP(sub, diag, DENSE_OP(const_i32, Wt));
        start_tile = DENSE_OP(
            select, DENSE_OP(cmp_gt, lo, DENSE_OP(const_i32, 0)), lo, DENSE_OP(const_i32, 0));
        if(runtime_shape)
        {
            V last = DENSE_OP(sub, tiles, DENSE_OP(const_i32, 1));
            // A sequence without keys can still have query rows here; its prologue
            // loads tile 0, never buffer -1.
            if(KV_CLAMP)
                last = DENSE_OP(select,
                                DENSE_OP(cmp_lt, last, DENSE_OP(const_i32, 0)),
                                DENSE_OP(const_i32, 0),
                                last);
            start_tile = DENSE_OP(select, DENSE_OP(cmp_lt, start_tile, last), start_tile, last);
        }
        else if(EMPTY_ROWS)
        {
            start_tile = DENSE_OP(select,
                                  DENSE_OP(cmp_lt, start_tile, DENSE_OP(const_i32, n_ktiles - 1)),
                                  start_tile,
                                  DENSE_OP(const_i32, n_ktiles - 1));
        }
        else if(USE_BIAS)
        {
            // The bias is a plain global load, so a start tile past the keys would read
            // past it: pin it to the last real tile (not below 0). Every key of that
            // tile fails the window compare, so its rows stay dead.
            V last = DENSE_OP(sub, tiles, DENSE_OP(const_i32, 1));
            last = DENSE_OP(select,
                            DENSE_OP(cmp_lt, last, DENSE_OP(const_i32, 0)),
                            DENSE_OP(const_i32, 0),
                            last);
            start_tile = DENSE_OP(select, DENSE_OP(cmp_lt, start_tile, last), start_tile, last);
        }
    }
    else if(KVS > 1)
    {
        std::tie(start_tile, seg_hi)
            = segment_tile_range(b, seg, DENSE_OP(const_i32, 0), n_upper, KVS);
        seg_lo1 = DENSE_OP(add, start_tile, DENSE_OP(const_i32, 1));
    }
    else
        start_tile = DENSE_OP(const_i32, 0);

    V buf = DENSE_OP(mod, start_tile, DENSE_OP(const_i32, NBUF));
    V buf1 = DENSE_OP(
        mod, DENSE_OP(add, start_tile, DENSE_OP(const_i32, 1)), DENSE_OP(const_i32, NBUF));
    load_tile(buf, start_tile);
    load_tile(buf1, DENSE_OP(add, start_tile, DENSE_OP(const_i32, 1)));
    DENSE_OP(s_waitcnt, 0, -1, -1);
    DENSE_OP(s_barrier_bare);

    Scores s0 = do_qk(buf);
    if(USE_BIAS)
        add_bias(s0, start_tile);
    do_mask(s0, start_tile, W > 0, W > 0 ? causal : true);
    if(RAG_KBOUND)
        do_kbound_mask(s0, start_tile);
    V m_init = neg_inf;
    if(use_sinks)
        m_init = DENSE_OP(
            fmul, DENSE_OP(cast_to_f32, DENSE_OP(global_load, sinks, hq, dtype, 2)), rcp_ln2);
    auto [m, alpha, skip] = softmax_max(s0, m_init);
    V neg_m = DENSE_OP(fneg, m);
    Scores p0{};
    for(int n = 0; n < N_SUB; ++n)
        for(int i = 0; i < 16; ++i)
            p0[n][i] = p_exp(s0[n][i], neg_m);
    V local = DENSE_OP(const_f32, 0.0);
    for(int n = 0; n < N_SUB; ++n)
        for(V p : p0[n])
            local = DENSE_OP(fadd, local, p);
    V l = DENSE_OP(fadd, local, DENSE_OP(warp_shuffle_xor, local, 32));
    if(use_sinks)
        l = DENSE_OP(fadd, l, DENSE_OP(fmul, one_f, alpha));
    Acc o_acc{};
    for(int d = 0; d < D_TILES; ++d)
        o_acc[d] = DENSE_OP(zero_vec_f32, 16);
    Packs packs = relayout_p(p0);
    run_loops(m, l, o_acc, packs);
    epilogue(m, l, o_acc, packs);
}

void Grid::epilogue(V m, V l, Acc& o_acc, const Packs& p_prev)
{
    // Drain the last prefetched V, also for an empty segment (whose output
    // statistics are replaced below). No pending work survives this store.
    DENSE_OP(s_waitcnt, 0, -1, -1);
    DENSE_OP(s_barrier_bare);
    V seg_nonempty = nullptr;
    V last_end = n_upper;
    if(KVS > 1)
    {
        seg_nonempty = DENSE_OP(cmp_lt, start_tile, seg_hi);
        last_end = DENSE_OP(select, seg_nonempty, seg_hi, seg_lo1);
    }
    V last_buf = DENSE_OP(
        mod, DENSE_OP(add, last_end, DENSE_OP(const_i32, NBUF - 1)), DENSE_OP(const_i32, NBUF));
    do_pv(o_acc, p_prev, last_buf);
    std::span<const V> output(o_acc.data(), D_TILES);
    if(KVS > 1)
    {
        V qtok = DENSE_OP(add, q_tok0, rocke__mfma_32x32_c_col(b, lane, 0));
        V token = DENSE_OP(add, DENSE_OP(mul, bt, seqlen_q_p), qtok);
        V heads = hq_count();
        V max_out = DENSE_OP(select, seg_nonempty, m, neg_inf);
        V denom = DENSE_OP(select, seg_nonempty, l, DENSE_OP(const_f32, 0.0));
        emit_segment_store(
            b, workspace, token, hq, heads, seg, KVS, D, output, max_out, denom, lane_h);
        DENSE_OP(ret);
        return;
    }
    V denom = l;
    if(spec.emit_lse)
    {
        V positive = DENSE_OP(fcmp, "ogt", l, DENSE_OP(const_f32, 0.0));
        denom = DENSE_OP(select, positive, l, DENSE_OP(const_f32, 1.0));
    }
    V rcp_l = DENSE_OP(rcp, denom);
    // Bias on, the live-row test below replaces this threshold on unscaled maxima.
    if(EMPTY_ROWS && !USE_BIAS && !runtime_shape)
        rcp_l = DENSE_OP(select,
                         DENSE_OP(fcmp, "ogt", m, DENSE_OP(const_f32, -0x1p33)),
                         rcp_l,
                         DENSE_OP(const_f32, 0.0));
    V bias_row_live = nullptr;
    if(USE_BIAS)
    {
        // A row with no live key stores zeros (and LSE -inf). A NaN l keeps a row of
        // NaN keys live, so its output and LSE stay NaN.
        bias_row_live
            = DENSE_OP(fcmp, "ogt", m, DENSE_OP(const_f32, ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN));
        bias_row_live = DENSE_OP(lor, bias_row_live, DENSE_OP(fcmp, "uno", l, l));
        if(!spec.emit_lse)
            rcp_l = DENSE_OP(select, bias_row_live, rcp_l, DENSE_OP(const_f32, 0.0));
    }
    V o_ptr = o, qtok, row;
    if(STRIDED)
    {
        // O from its own slab with its own token stride; qtok still names the row
        // for the LSE and key predicates.
        V o_row = rocke__mfma_32x32_c_col(b, lane, 0);
        qtok = DENSE_OP(add, q_tok0, o_row);
        row = dense_row_offset(b, s_o, o_row, qb, BLOCK_M, wave);
        o_ptr = o_slab;
    }
    else
    {
        V base
            = DENSE_OP(add,
                       DENSE_OP(mul, varlen ? q_seq0 : DENSE_OP(mul, bt, seqlen_q_p), stride_q()),
                       DENSE_OP(mul, hq, DENSE_OP(const_i32, D)));
        qtok = DENSE_OP(add, q_tok0, rocke__mfma_32x32_c_col(b, lane, 0));
        row = DENSE_OP(add, base, DENSE_OP(mul, qtok, stride_q()));
    }
    V d_half = DENSE_OP(mul, lane_h, DENSE_OP(const_i32, 4));
    V has_key = nullptr;
    // Top-left paged varlen can leave a row without keys at run time (SEM-010:
    // O = 0); bottom-right has q_len <= kv_len, so every row sees its diagonal key.
    const bool paged_keyless = PAGED_VARLEN && !spec.base.causal_bottom_right;
    if(spec.emit_lse || (WINDOW_EMPTY && runtime_shape) || paged_keyless)
    {
        V kv_length = varlen ? seqlen_kv_b : seqlen_kv_p;
        has_key = BR_RUNTIME
                      ? rocke_dense_row_has_key_runtime_diagonal(
                            b, qtok, kv_length, causal, diag_off_rt, W, RIGHT)
                      : rocke_dense_row_has_key(b, qtok, kv_length, causal, DIAG_OFF, W, RIGHT);
        if(USE_BIAS)
            has_key = DENSE_OP(land, has_key, bias_row_live);
    }
    V exists = nullptr;
    if(spec.emit_lse)
    {
        V index
            = varlen
                  ? DENSE_OP(add, DENSE_OP(mul, DENSE_OP(add, q_seq0, qtok), hq_count()), hq)
                  : DENSE_OP(
                        add,
                        DENSE_OP(mul, DENSE_OP(add, DENSE_OP(mul, bt, hq_count()), hq), seqlen_q_p),
                        qtok);
        exists = DENSE_OP(cmp_lt, qtok, varlen ? seqlen_q_b : seqlen_q_p);
        dense_lse_output(
            b, lse, index, m, l, exists, has_key, lane_h, use_sinks ? sinks : nullptr, hq, dtype);
    }
    rocke_region_t* guard = nullptr;
    if(RAGGED)
        guard = DENSE_OP(scf_if, DENSE_OP(cmp_lt, qtok, DENSE_OP(const_i32, Sq))).then_region;
    if(spec.emit_lse && varlen)
        guard = DENSE_OP(scf_if, exists).then_region;
    // The sequence's partial last q-block: its tail rows are the next sequence's tokens.
    if(PAGED_VARLEN)
        guard = DENSE_OP(scf_if, DENSE_OP(cmp_lt, qtok, seqlen_q_b)).then_region;
    if(guard)
        rocke_b_region_enter(b, guard);
    emit_o_store(b, o_ptr, row, d_half, output, rcp_l, dtype, spec.o_store_width, has_key);
    if(guard)
        rocke_b_region_leave(b);
    DENSE_OP(ret);
}
} // namespace rocke_dense_gfx950::grid

void rocke_dense_gfx950::build_grid(Builder* b, const Spec& s)
{
    grid::Grid state{b, s};
    state.configure();
    state.declare_params();
    state.decode();
    state.prepare_loads();
    state.pipeline();
}
