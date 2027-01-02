// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Native mirror of _build_attention_dense_single_buffer in
// library/kernels/gfx942/attention_dense.py.
#include "attention_dense_internal.hpp"

#include "rocke/helper_helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.attention.h"
#include "rocke/instance_attention_additive_bias_internal.h"
#include "rocke/instance_attention_dense_strides.h"
#include "rocke/instance_attention_kv_seq_tail_internal.h"
#include "rocke/instance_lse_store_internal.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocke_dense_gfx942
{
namespace
{
inline constexpr double kMaskSentinel = -1e30;
static_assert(kMaskSentinel < ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN
                  && ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN < ROCKE_ADDITIVE_BIAS_FLOOR * log2e
                  && ROCKE_ADDITIVE_BIAS_FLOOR * log2e < 0.0,
              "additive bias sentinel/threshold/floor ordering violated");

struct CfvstItem
{
    V d0, t0, x0, x1;
};

struct WaveLds
{
    V row = nullptr;
    V grp = nullptr;
};

struct MaskSpec
{
    enum Mode
    {
        None,
        All,
        Pair
    } mode
        = All;
    bool lower = false;
    bool upper = true;
};

struct Body
{
    Builder* b;
    const Spec& spec;
    const rocke_attention_dense_spec_t& p;

    int B, Sq, Skv, Hq, Hkv, D;
    bool causal;
    Type dtype;
    int BLOCK_M, WAVES, BN, N_SUB, D_TILES, K_STEPS, KK_STEPS, gqa;
    int stride_q_tok, stride_k_tok, ROWS_PER_INSTR;
    int DMA_DWORDS;
    int PV_PRIORITY;
    bool has_pv_fence_mask;
    int PV_FENCE_MASK;
    bool DIAG_SPLIT;
    bool runtime_shape;
    int KVS;
    bool USE_BIAS;
    bool STRIDED;
    bool USE_CFVST;
    bool PACK_P_BF16;
    bool USE_KDB;
    bool USE_VPF;
    bool USE_PIPELINE;
    int K_BUFS;
    int LDROW;
    bool KPAD_D64;
    int K_GROUP = 1;
    int K_GROUP_STRIDE = 0;
    int V_LDROW = 0;
    bool SWZ_V = false;
    int V_SWZ_MASK = 0;
    int n_ktiles, n_per, SW, SWt;
    bool BR;
    bool varlen, BR_RUNTIME, KV_CLAMP;
    int K_LDROW_BYTES, ROWS_PER_WAVE, THREADS;
    int V_TOK_PAIRS = 0, V_DIM_PAIRS = 0, V_BLOCKS = 0, V_ITEMS = 0;
    bool LDS_ROW_VGPR = false;
    bool LDS_BASE_PER_KERNEL = false;
    bool BIAS_X4 = false;
    bool USE_EXP2_FAST = false;
    bool KV_FP8 = false;
    Type kv_dtype = {};
    int KV_ELEM_BYTES = 2;

    std::vector<std::pair<int, int>> PV_STEPS;

    // Kernel-level IR values
    V q = nullptr, k = nullptr, v = nullptr, o = nullptr;
    V k_scale_p = nullptr, v_scale_p = nullptr;
    DecodeRuntime rt{};
    V stride_q_p = nullptr, stride_k_p = nullptr;
    V sinks = nullptr;
    V cu_q = nullptr;
    V block_tables = nullptr, kv_lens = nullptr, bt_stride = nullptr;
    V lse = nullptr;
    std::array<V, 3> segment_ws{};
    rocke_additive_bias_params_t additive_bias{};
    rocke_dense_stride_params_t stride_args{};
    V qk_scale = nullptr;
    V tid = nullptr, wave = nullptr, lane = nullptr, lane_m = nullptr, lane_h = nullptr;
    V d_base = nullptr, neg_inf = nullptr;
    V K_lds = nullptr, V_lds = nullptr;
    V zero_soff = nullptr, K_lds_addr = nullptr, V_lds_addr = nullptr;
    std::optional<WaveLds> kernel_wave_lds;
    V k_rsrc = nullptr, v_rsrc = nullptr;
    PageBounds page_bounds{};

    Body(Builder* builder, const Spec& s)
        : b(builder)
        , spec(checked_native_tile(builder, s))
        , p(spec.base)
        , B(p.batch)
        , Sq(p.seqlen_q)
        , Skv(p.seqlen_kv)
        , Hq(p.num_query_heads)
        , Hkv(p.num_kv_heads)
        , D(p.head_size)
        , causal(p.causal)
        , dtype(std::strcmp(p.dtype, "bf16") == 0 ? rocke_bf16() : rocke_f16())
        , BLOCK_M(p.block_m)
        , WAVES(BLOCK_M / 32)
        , BN(p.block_n)
        , N_SUB(BN / 32)
        , D_TILES(D / 32)
        , K_STEPS(D / 8)
        , KK_STEPS(BN / 8)
        , gqa(Hq / Hkv)
        , stride_q_tok(Hq * D)
        , stride_k_tok(Hkv * D)
        , ROWS_PER_INSTR(rocke_gfx942_dense_rows_per_instr(D))
        , DMA_DWORDS(lds_dma_dwords(builder))
        , PV_PRIORITY(spec.pv_priority)
        , has_pv_fence_mask(spec.has_pv_sched_fence_mask)
        , PV_FENCE_MASK(spec.pv_sched_fence_mask)
        , DIAG_SPLIT(spec.causal_diag_split)
        , runtime_shape(rocke_gfx942_attention_dense_runtime_shape(&spec))
        , KVS(spec.kv_segments)
        , USE_BIAS(spec.use_additive_bias)
        , STRIDED(rocke_gfx942_dense_reads_strides(&spec))
        , USE_CFVST(rocke_gfx942_attention_dense_resolved_use_cfvst(&spec))
        , PACK_P_BF16(USE_CFVST && std::strcmp(p.dtype, "bf16") == 0)
        , USE_KDB(rocke_gfx942_dense_use_kdb(&spec))
        , USE_VPF(rocke_gfx942_dense_use_vpf(&spec))
        , USE_PIPELINE(rocke_gfx942_dense_uses_pipeline(&spec))
        , K_BUFS(spec.lds_num_buffers)
        , LDROW(static_cast<int>(rocke_gfx942_dense_lds_row_stride(&spec)))
        , KPAD_D64(rocke_gfx942_dense_k_group_pad_active(&p))
        , n_ktiles(Skv / BN)
        , n_per(BLOCK_M / BN)
        , SW(p.sliding_window)
        , SWt(SW / BN)
        , BR(causal && p.causal_bottom_right)
        , varlen(p.varlen)
        , BR_RUNTIME(BR && varlen)
        , KV_CLAMP(p.paged && varlen && causal && !p.causal_bottom_right)
        , K_LDROW_BYTES(LDROW * 2)
        , ROWS_PER_WAVE(BN / WAVES)
        , THREADS(WAVES * 64)
        , BIAS_X4(rocke_gfx942_attention_dense_resolved_use_bias_x4(&spec))
        , USE_EXP2_FAST(rocke_gfx942_attention_dense_resolved_use_exp2_fast(&spec))
        , KV_FP8(spec.kv_storage_dtype != nullptr
                 && std::strcmp(spec.kv_storage_dtype, "fp8e4m3") == 0)
        , kv_dtype(KV_FP8 ? rocke_fp8e4m3() : dtype)
        , KV_ELEM_BYTES(KV_FP8 ? 1 : 2)
    {
        if(std::strcmp(spec.pv_loop_order, "k_major") == 0)
        {
            for(int kk = 0; kk < KK_STEPS; ++kk)
                for(int dt = 0; dt < D_TILES; ++dt)
                    PV_STEPS.emplace_back(dt, kk);
        }
        else
        {
            for(int dt = 0; dt < D_TILES; ++dt)
                for(int kk = 0; kk < KK_STEPS; ++kk)
                    PV_STEPS.emplace_back(dt, kk);
        }
        if(KPAD_D64)
        {
            K_GROUP = ROWS_PER_INSTR;
            K_GROUP_STRIDE = static_cast<int>(rocke_gfx942_dense_k_group_stride(&p));
        }
        if(USE_CFVST)
        {
            V_LDROW = static_cast<int>(rocke_gfx942_dense_v_row_stride(&spec));
            SWZ_V = rocke_gfx942_attention_dense_resolved_use_v_swizzle(&spec);
            V_SWZ_MASK = V_LDROW / 4 - 1;
            V_TOK_PAIRS = BN / 2;
            V_DIM_PAIRS = D / 2;
            V_BLOCKS = V_TOK_PAIRS * V_DIM_PAIRS;
            V_ITEMS = V_BLOCKS / THREADS;
        }
        LDS_ROW_VGPR
            = STRIDED && D == 128 && !p.persistent && std::strcmp(p.dtype, "bf16") == 0 && !causal;
        LDS_BASE_PER_KERNEL = STRIDED && !LDS_ROW_VGPR && SW == 0;
    }

    V c(int64_t n)
    {
        return rocke_b_const_i32(b, n);
    }
    V f(double x)
    {
        return rocke_b_const_f32(b, x);
    }
    V stride_q()
    {
        return runtime_shape ? stride_q_p : c(stride_q_tok);
    }
    V stride_k()
    {
        return runtime_shape ? stride_k_p : c(stride_k_tok);
    }
    V diag_off_expr()
    {
        return runtime_shape ? DENSE_OP(sub, rt.seqlen_kv, rt.seqlen_q) : c(Skv - Sq);
    }
    V exp2(V x)
    {
        return USE_EXP2_FAST ? rocke_b_exp2_fast(b, x) : rocke_b_exp2(b, x);
    }

    V pack_p_bf16(const V elems[4])
    {
        V words[2];
        for(int h = 0; h < 2; ++h)
        {
            V rounded[2];
            for(int j = 0; j < 2; ++j)
            {
                V bits = rocke_b_bitcast(b, elems[h * 2 + j], rocke_i32());
                V lsb = DENSE_OP(land, DENSE_OP(lshr, bits, c(16)), c(1));
                rounded[j] = DENSE_OP(add, DENSE_OP(add, bits, c(0x7FFF)), lsb);
            }
            words[h] = DENSE_OP(perm_b32, rounded[0], rounded[1], c(0x03020706));
        }
        V packed_i32 = rocke_b_vec_pack(b, words, 2, rocke_i32());
        return rocke_b_bitcast(b, packed_i32, rocke_vector_type(b, rocke_bf16(), 4));
    }

    WaveLds lds_wave_bases()
    {
        V wave_s = DENSE_OP(div, DENSE_OP(to_sgpr_u32, tid), c(64));
        V row = DENSE_OP(mul, wave_s, c(ROWS_PER_WAVE * K_LDROW_BYTES));
        V grp
            = KPAD_D64
                  ? DENSE_OP(mul, wave_s, c((ROWS_PER_WAVE / ROWS_PER_INSTR) * K_GROUP_STRIDE * 2))
                  : nullptr;
        return {row, grp};
    }

    // Admission bounds BN, LDROW and K_GROUP_STRIDE through the total LDS footprint
    // before this body is constructed. The row/group/buffer byte offsets below are
    // therefore nonnegative and fit i32 before zext; widening is for the pointer ABI,
    // not an overflow repair. The CPU IR walk exercises the largest admitted values.
    V scalar_lds_off(V first_bytes, int step_bytes)
    {
        return DENSE_OP(zext, DENSE_OP(add, first_bytes, c(step_bytes)), rocke_i64());
    }

    V kv_slab_rsrc(V ptr, rocke_dense_stride_tensor_t t, V bt, V hkv)
    {
        V s_tok = rocke_dense_stride(&stride_args, t, ROCKE_DENSE_STRIDE_TOKEN);
        V nrec = rocke_dense_slab_bytes(b, rt.seqlen_kv, s_tok, D, ROCKE_DENSE_ELEM_BYTES);
        V slab = rocke_emit_dense_slab_ptr(b, &stride_args, ptr, bt, hkv, t);
        return rocke_b_buffer_rsrc(b, slab, nrec);
    }

    void strided_async_load(V rsrc,
                            V lds_base,
                            V tile_key0,
                            bool group_pad,
                            rocke_dense_stride_tensor_t t,
                            const WaveLds* wave_lds)
    {
        V s_tok = rocke_dense_stride(&stride_args, t, ROCKE_DENSE_STRIDE_TOKEN);
        if(ROWS_PER_INSTR == 1)
        {
            V row0 = DENSE_OP(mul, wave, c(ROWS_PER_WAVE));
            V lane_off = DENSE_OP(add, DENSE_OP(mul, row0, s_tok), DENSE_OP(mul, lane, c(2)));
            V row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(mul, tile_key0, s_tok));
            for(int r = 0; r < ROWS_PER_WAVE; ++r)
            {
                V row_lds_off;
                if(wave_lds == nullptr)
                {
                    V row = DENSE_OP(add, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)), c(r));
                    row_lds_off = DENSE_OP(zext, DENSE_OP(mul, row, c(K_LDROW_BYTES)), rocke_i64());
                }
                else
                {
                    row_lds_off = scalar_lds_off(wave_lds->row, r * K_LDROW_BYTES);
                }
                V row_base = rocke_b_smem_ptr_add(b, lds_base, row_lds_off);
                if(r)
                    row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(add, row_u, s_tok));
                V voff = rocke_b_add(b, lane_off, row_u);
                DENSE_OP(async_buffer_load_lds_addr,
                         rsrc,
                         row_base,
                         DENSE_OP(mul, voff, c(2)),
                         zero_soff,
                         DMA_DWORDS,
                         0);
            }
            return;
        }
        assert(wave_lds != nullptr);
        const int lanes_per_row = D / 2;
        V sub_row = DENSE_OP(div, lane, c(lanes_per_row));
        V col = DENSE_OP(mul, DENSE_OP(mod, lane, c(lanes_per_row)), c(2));
        V wave_row0 = DENSE_OP(mul, wave, c(ROWS_PER_WAVE));
        V lane_off = DENSE_OP(add, DENSE_OP(mul, DENSE_OP(add, wave_row0, sub_row), s_tok), col);
        V row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(mul, tile_key0, s_tok));
        for(int it = 0; it < ROWS_PER_WAVE / ROWS_PER_INSTR; ++it)
        {
            V row_lds_off
                = group_pad ? scalar_lds_off(wave_lds->grp, it * K_GROUP_STRIDE * 2)
                            : scalar_lds_off(wave_lds->row, it * ROWS_PER_INSTR * K_LDROW_BYTES);
            V row_base = rocke_b_smem_ptr_add(b, lds_base, row_lds_off);
            if(it)
                row_u = DENSE_OP(to_sgpr_u32,
                                 DENSE_OP(add, row_u, DENSE_OP(mul, s_tok, c(ROWS_PER_INSTR))));
            V voff = rocke_b_add(b, lane_off, row_u);
            DENSE_OP(async_buffer_load_lds_addr,
                     rsrc,
                     row_base,
                     DENSE_OP(mul, voff, c(2)),
                     zero_soff,
                     DMA_DWORDS,
                     0);
        }
    }

    std::vector<CfvstItem> strided_cfvst_load_v(V rsrc, V tile_idx)
    {
        assert(V_DIM_PAIRS == 64 && THREADS == 64 * WAVES);
        V s_v = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_V, ROCKE_DENSE_STRIDE_TOKEN);
        V tile_tok0 = DENSE_OP(mul, tile_idx, c(BN));
        V lane_off = DENSE_OP(
            add, DENSE_OP(mul, DENSE_OP(mul, wave, c(2)), s_v), DENSE_OP(mul, lane, c(2)));
        V item_rows = DENSE_OP(mul, s_v, c(2 * WAVES));
        V row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(mul, tile_tok0, s_v));
        std::vector<CfvstItem> payload;
        payload.reserve(V_ITEMS);
        for(int it = 0; it < V_ITEMS; ++it)
        {
            V blk = DENSE_OP(add, DENSE_OP(mul, c(it), c(THREADS)), tid);
            V tg = DENSE_OP(div, blk, c(V_DIM_PAIRS));
            V dg = DENSE_OP(mod, blk, c(V_DIM_PAIRS));
            V t0 = DENSE_OP(mul, tg, c(2));
            V d0 = DENSE_OP(mul, dg, c(2));
            if(it)
                row_u = DENSE_OP(to_sgpr_u32, DENSE_OP(add, row_u, item_rows));
            V row_u1 = DENSE_OP(to_sgpr_u32, DENSE_OP(add, row_u, s_v));
            V x0 = DENSE_OP(buffer_load_vN,
                            rsrc,
                            DENSE_OP(mul, DENSE_OP(add, lane_off, row_u), c(2)),
                            zero_soff,
                            dtype,
                            2);
            V x1 = DENSE_OP(buffer_load_vN,
                            rsrc,
                            DENSE_OP(mul, DENSE_OP(add, lane_off, row_u1), c(2)),
                            zero_soff,
                            dtype,
                            2);
            V bx0 = rocke_b_bitcast(b, x0, rocke_i32());
            V bx1 = rocke_b_bitcast(b, x1, rocke_i32());
            payload.push_back({d0, t0, bx0, bx1});
        }
        return payload;
    }

    void cfvst_store_v(const std::vector<CfvstItem>& payload)
    {
        Type vec2 = rocke_vector_type(b, dtype, 2);
        for(const auto& item : payload)
        {
            V row_d0 = DENSE_OP(perm_b32, item.x0, item.x1, c(0x01000504));
            V row_d1 = DENSE_OP(perm_b32, item.x0, item.x1, c(0x03020706));
            V d1 = DENSE_OP(add, item.d0, c(1));
            V c0 = item.t0, c1 = item.t0;
            if(SWZ_V)
            {
                V m0 = DENSE_OP(land, item.d0, c(V_SWZ_MASK));
                V s0 = DENSE_OP(shl, m0, c(2));
                c0 = rocke_b_xor(b, item.t0, s0);
                V m1 = DENSE_OP(land, d1, c(V_SWZ_MASK));
                V s1 = DENSE_OP(shl, m1, c(2));
                c1 = rocke_b_xor(b, item.t0, s1);
            }
            {
                V idx[3] = {c(0), item.d0, c0};
                V val = rocke_b_bitcast(b, row_d0, vec2);
                rocke_b_smem_store_vN(b, V_lds, idx, 3, val, 2);
            }
            {
                V idx[3] = {c(0), d1, c1};
                V val = rocke_b_bitcast(b, row_d1, vec2);
                rocke_b_smem_store_vN(b, V_lds, idx, 3, val, 2);
            }
        }
    }

    V read_v(int dt, int kk)
    {
        if(USE_CFVST)
        {
            V dim_row = DENSE_OP(add, c(dt * 32), lane_m);
            V key0 = DENSE_OP(add, c(kk * 8), d_base);
            V col = key0;
            if(SWZ_V)
            {
                V m = DENSE_OP(land, dim_row, c(V_SWZ_MASK));
                V s = DENSE_OP(shl, m, c(2));
                col = rocke_b_xor(b, key0, s);
            }
            V idx[3] = {c(0), dim_row, col};
            return rocke_b_smem_load_vN(b, V_lds, idx, 3, dtype, 4);
        }
        V dim_col = DENSE_OP(add, c(dt * 32), lane_m);
        V elems[4];
        for(int j = 0; j < 4; ++j)
        {
            V key = DENSE_OP(add, DENSE_OP(add, c(kk * 8), d_base), c(j));
            V idx[3] = {c(0), key, dim_col};
            V vv = rocke_b_smem_load_vN(b, V_lds, idx, 3, dtype, 1);
            elems[j] = rocke_b_vec_extract(b, vv, 0);
        }
        return rocke_b_vec_pack(b, elems, 4, dtype);
    }

    void do_pv(std::vector<V>& o_acc, const std::vector<V>& p_packs)
    {
        for(const auto& [dt, kk] : PV_STEPS)
        {
            V v_op = read_v(dt, kk);
            o_acc[dt] = rocke_mfma_32x32x8_for_dtype(b, dtype, v_op, p_packs[kk], o_acc[dt]);
        }
    }

    void setup_cta()
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", WAVES * 64);
        rocke_attr_set_int(b,
                           &b->kernel->attrs,
                           "waves_per_eu",
                           rocke_gfx942_attention_dense_resolved_waves_per_eu(&spec));

        q = pointer_param(b, "q_ptr", dtype, false, 16);
        k = pointer_param(b, "k_ptr", kv_dtype, false, 16);
        v = pointer_param(b, "v_ptr", kv_dtype, false, 16);
        o = pointer_param(b, "o_ptr", dtype, true, 16);
        V scale = rocke_b_param(b, "scale", rocke_f32(), nullptr);
        if(KV_FP8)
        {
            k_scale_p = rocke_b_param(b, "k_scale", rocke_f32(), nullptr);
            v_scale_p = rocke_b_param(b, "v_scale", rocke_f32(), nullptr);
        }

        if(runtime_shape)
        {
            rocke_attention_dense_fields_t fields{};
            rocke_gfx942_attention_dense_runtime_kernarg_fields(&spec, &fields);
            rocke_dense_common::declare_runtime_kernargs(
                b, fields.names, fields.count, D, rt, stride_q_p, stride_k_p);
        }

        if(p.use_sinks)
            sinks = pointer_param(b, "sink_ptr", dtype, false, 16);
        // Paged only: each sequence's KV length is its kv_lens entry.
        if(varlen)
            cu_q = pointer_param(b, "cu_seqlens_q", rocke_i32(), false, 4);
        if(p.paged)
        {
            block_tables = pointer_param(b, "block_tables", rocke_i32(), false, 4);
            kv_lens = pointer_param(b, "kv_lens", rocke_i32(), false, 4);
            bt_stride = rocke_b_param(b, "block_table_stride", rocke_i32(), nullptr);
        }
        if(spec.emit_lse)
            lse = pointer_param(b, "lse_ptr", rocke_f32(), true, 4);
        if(KVS > 1)
            segment_ws = segment_params(b);
        if(USE_BIAS)
            additive_bias = rocke_declare_additive_bias_params(b);
        stride_args = rocke_declare_dense_stride_params(b);
        qk_scale = DENSE_OP(fmul, scale, f(log2e));

        tid = rocke_b_thread_id_x(b);
        wave = USE_PIPELINE ? DENSE_OP(div, DENSE_OP(to_sgpr_u32, tid), c(64))
                            : DENSE_OP(div, tid, c(64));
        lane = DENSE_OP(mod, tid, c(64));
        lane_m = DENSE_OP(mod, lane, c(32));
        lane_h = DENSE_OP(div, lane, c(32));
        d_base = DENSE_OP(mul, lane_h, c(4));
        neg_inf = f(kMaskSentinel);

        if(KPAD_D64)
        {
            const int k_shape[3] = {1, BN / K_GROUP, K_GROUP_STRIDE};
            K_lds = rocke_b_smem_alloc(b, dtype, k_shape, 3, "Klds");
        }
        else
        {
            const int k_shape[3] = {K_BUFS, BN, LDROW};
            K_lds = rocke_b_smem_alloc(b, dtype, k_shape, 3, "Klds");
        }
        if(USE_CFVST)
        {
            const int v_shape[3] = {1, D, V_LDROW};
            V_lds = rocke_b_smem_alloc(b, dtype, v_shape, 3, "VldsT");
        }
        else
        {
            const int v_shape[3] = {1, BN, LDROW};
            V_lds = rocke_b_smem_alloc(b, dtype, v_shape, 3, "Vlds");
        }

        zero_soff = c(0);
        K_lds_addr = rocke_b_smem_addr_of(b, K_lds);
        V_lds_addr = USE_CFVST ? nullptr : rocke_b_smem_addr_of(b, V_lds);
        if(LDS_BASE_PER_KERNEL)
            kernel_wave_lds = lds_wave_bases();

        if(STRIDED)
        {
            k_rsrc = v_rsrc = nullptr;
        }
        else if(p.paged)
        {
            // The spec refuses ragged, so paged always runs the runtime-shape body.
            assert(runtime_shape);
            V page_bytes
                = paged_page_bytes_ir(b, p.block_size, DENSE_OP(mul, rt.num_kv_heads, c(D * 2)));
            const PagedKvRsrcs rsrcs
                = paged_kv_rsrcs(b, k, v, rt.num_kv_blocks, page_bytes, p.use_i64_kv_addr);
            k_rsrc = rsrcs.k_rsrc;
            v_rsrc = rsrcs.v_rsrc;
            page_bounds = rsrcs.page_bounds;
        }
        else if(runtime_shape)
        {
            V kv_bytes
                = DENSE_OP(mul,
                           DENSE_OP(mul, DENSE_OP(mul, rt.batch, rt.seqlen_kv), rt.num_kv_heads),
                           c(D * KV_ELEM_BYTES));
            k_rsrc = rocke_b_buffer_rsrc(b, k, kv_bytes);
            v_rsrc = rocke_b_buffer_rsrc(b, v, kv_bytes);
        }
        else
        {
            const int64_t total_bytes = static_cast<int64_t>(B) * Skv * Hkv * D * KV_ELEM_BYTES;
            k_rsrc = DENSE_OP(buffer_rsrc, k, c(total_bytes));
            v_rsrc = DENSE_OP(buffer_rsrc, v, c(total_bytes));
        }
    }

    void run_work_item(V qb, V hq, V bt, V hkv, V seg)
    {
        if(hkv == nullptr)
            hkv = DENSE_OP(div, hq, runtime_shape ? rt.gqa : c(gqa));
        V diag_off = BR && !BR_RUNTIME ? diag_off_expr() : nullptr;
        V q_tok0 = DENSE_OP(add, DENSE_OP(mul, qb, c(BLOCK_M)), DENSE_OP(mul, wave, c(32)));

        V kr = nullptr, vr = nullptr;
        V q_slab = nullptr, s_q = nullptr;
        V q_base = nullptr, k_base = nullptr;
        PagedSeq pg{};
        V q_seq0 = nullptr, seqlen_q_b = nullptr, seqlen_kv_b = nullptr;

        if(STRIDED)
        {
            kr = kv_slab_rsrc(k, ROCKE_DENSE_STRIDE_K, bt, hkv);
            vr = kv_slab_rsrc(v, ROCKE_DENSE_STRIDE_V, bt, hkv);
            q_slab = rocke_emit_dense_slab_ptr(b, &stride_args, q, bt, hq, ROCKE_DENSE_STRIDE_Q);
            s_q = rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_Q, ROCKE_DENSE_STRIDE_TOKEN);
        }
        else
        {
            kr = k_rsrc;
            vr = v_rsrc;
            if(varlen)
            {
                // Query blocks past this sequence's length exit early.
                q_seq0 = DENSE_OP(global_load_i32, cu_q, bt, 4);
                V q_seq1 = DENSE_OP(global_load_i32, cu_q, DENSE_OP(add, bt, c(1)), 4);
                seqlen_q_b = DENSE_OP(sub, q_seq1, q_seq0);
                rocke_if_t past = rocke_b_scf_if(
                    b, DENSE_OP(cmp_ge, DENSE_OP(mul, qb, c(BLOCK_M)), seqlen_q_b));
                rocke_b_region_enter(b, past.then_region);
                rocke_b_ret(b);
                rocke_b_region_leave(b);
                q_base = DENSE_OP(add, DENSE_OP(mul, q_seq0, stride_q()), DENSE_OP(mul, hq, c(D)));
            }
            else
            {
                q_base = DENSE_OP(add,
                                  DENSE_OP(mul,
                                           DENSE_OP(mul, bt, runtime_shape ? rt.seqlen_q : c(Sq)),
                                           stride_q()),
                                  DENSE_OP(mul, hq, c(D)));
            }
            if(p.paged)
            {
                // The block table places the sequence's keys; no batch term.
                k_base = DENSE_OP(mul, hkv, c(D));
                pg = paged_seq_setup(b, bt, kv_lens, bt_stride, p.block_size);
                if(varlen)
                    seqlen_kv_b = pg.kv_len;
                // The host checks q_len <= kv_len per sequence under bottom-right, so
                // the shift is non-negative and the tile divides round like shifts.
                if(BR_RUNTIME)
                    diag_off = DENSE_OP(sub, seqlen_kv_b, seqlen_q_b);
            }
            else
            {
                k_base = DENSE_OP(add,
                                  DENSE_OP(mul,
                                           DENSE_OP(mul, bt, runtime_shape ? rt.seqlen_kv : c(Skv)),
                                           stride_k()),
                                  DENSE_OP(mul, hkv, c(D)));
            }
        }

        V q_tok = rocke_b_add(b, q_tok0, lane_m);
        // The sequence's tail rows (output dropped) re-read its last row, so the last
        // sequence never reads past the packed Q.
        V q_row = varlen ? DENSE_OP(smin, q_tok, DENSE_OP(sub, seqlen_q_b, c(1))) : q_tok;
        std::vector<V> q_packs;
        q_packs.reserve(K_STEPS);
        for(int ks = 0; ks < K_STEPS; ++ks)
        {
            V col = DENSE_OP(add, c(ks * 8), d_base);
            if(STRIDED)
            {
                V addr = DENSE_OP(add, DENSE_OP(mul, q_tok, s_q), col);
                q_packs.push_back(rocke_b_global_load_vN(b, q_slab, addr, dtype, 4, 8));
            }
            else
            {
                V addr
                    = DENSE_OP(add, DENSE_OP(add, q_base, DENSE_OP(mul, q_row, stride_q())), col);
                q_packs.push_back(rocke_b_global_load_vN(b, q, addr, dtype, 4, 8));
            }
        }

        // With tail_len, keys at or past it copy zeros: their scores are masked, but
        // P = 0 times a NaN V row is still NaN.
        auto async_load = [&](V src,
                              V rsrc,
                              V lds_base,
                              V tile_key0,
                              bool group_pad,
                              V kbuf,
                              rocke_dense_stride_tensor_t t,
                              const WaveLds* wave_lds,
                              V tail_len) {
            if(STRIDED)
            {
                strided_async_load(rsrc, lds_base, tile_key0, group_pad, t, wave_lds);
                return;
            }
            V buf_off = kbuf != nullptr
                            ? DENSE_OP(zext, DENSE_OP(mul, kbuf, c(BN * LDROW * 2)), rocke_i64())
                            : nullptr;
            PagedWaveView view{};
            if(p.paged)
            {
                // A wave's rows of the tile sit in one page (spec paged validation).
                V wkey0 = DENSE_OP(add, tile_key0, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)));
                view = paged_wave_view(b,
                                       src,
                                       rsrc,
                                       block_tables,
                                       pg.seq_base,
                                       pg.n_pages,
                                       wkey0,
                                       p.block_size,
                                       page_bounds);
                rsrc = view.rsrc;
            }
            auto byte_offset = [&](V voff, V key) {
                V bytes = DENSE_OP(mul, voff, c(2));
                return tail_len ? rocke_kv_buffer_offset_in_sequence(b, bytes, key, tail_len)
                                : bytes;
            };
            if(ROWS_PER_INSTR == 1)
            {
                for(int r = 0; r < ROWS_PER_WAVE; ++r)
                {
                    V row = DENSE_OP(add, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)), c(r));
                    V row_lds_off
                        = DENSE_OP(zext, DENSE_OP(mul, row, c(K_LDROW_BYTES)), rocke_i64());
                    if(buf_off != nullptr)
                        row_lds_off = rocke_b_add(b, buf_off, row_lds_off);
                    V row_base = rocke_b_smem_ptr_add(b, lds_base, row_lds_off);
                    V gkey = rocke_b_add(b, tile_key0, row);
                    V gcol = DENSE_OP(mul, lane, c(2));
                    V kv_row = p.paged ? view.row_of(b, gkey) : gkey;
                    V voff = DENSE_OP(
                        add, DENSE_OP(add, k_base, DENSE_OP(mul, kv_row, stride_k())), gcol);
                    DENSE_OP(async_buffer_load_lds_addr,
                             rsrc,
                             row_base,
                             byte_offset(voff, gkey),
                             zero_soff,
                             DMA_DWORDS,
                             0);
                }
            }
            else
            {
                const int lanes_per_row = D / 2;
                V sub_row = DENSE_OP(div, lane, c(lanes_per_row));
                V col = DENSE_OP(mul, DENSE_OP(mod, lane, c(lanes_per_row)), c(2));
                for(int it = 0; it < ROWS_PER_WAVE / ROWS_PER_INSTR; ++it)
                {
                    V row0 = DENSE_OP(
                        add, DENSE_OP(mul, wave, c(ROWS_PER_WAVE)), c(it * ROWS_PER_INSTR));
                    V row_lds_off;
                    if(group_pad)
                    {
                        V grp = DENSE_OP(
                            add, DENSE_OP(mul, wave, c(ROWS_PER_WAVE / ROWS_PER_INSTR)), c(it));
                        row_lds_off = DENSE_OP(
                            zext, DENSE_OP(mul, grp, c(K_GROUP_STRIDE * 2)), rocke_i64());
                    }
                    else
                    {
                        row_lds_off
                            = DENSE_OP(zext, DENSE_OP(mul, row0, c(K_LDROW_BYTES)), rocke_i64());
                    }
                    V row_base = rocke_b_smem_ptr_add(b, lds_base, row_lds_off);
                    V key = DENSE_OP(add, DENSE_OP(add, tile_key0, row0), sub_row);
                    V gkey = p.paged ? view.row_of(b, key) : key;
                    V voff = DENSE_OP(
                        add, DENSE_OP(add, k_base, DENSE_OP(mul, gkey, stride_k())), col);
                    DENSE_OP(async_buffer_load_lds_addr,
                             rsrc,
                             row_base,
                             byte_offset(voff, key),
                             zero_soff,
                             DMA_DWORDS,
                             0);
                }
            }
        };

        auto sync_fp8_load = [&](V ptr, V lds, V scale_p, V tile_key0, int packed_group) {
            V buf_val = c(0);
            V seqlen_kv_val = runtime_shape ? rt.seqlen_kv : c(Skv);
            issue_fp8_kv_dequant_tile_load(b,
                                           {.ptr = ptr,
                                            .lds = lds,
                                            .buf_val = buf_val,
                                            .tile_key0 = tile_key0,
                                            .scale = scale_p,
                                            .kv_base = k_base,
                                            .kv_row_stride = [&]() { return stride_k(); },
                                            .seqlen_kv = seqlen_kv_val,
                                            .tid = tid,
                                            .threads = THREADS,
                                            .block_n = BN,
                                            .head_size = D,
                                            .kv_dtype = kv_dtype,
                                            .dtype = dtype,
                                            .packed_group = packed_group});
        };

        auto load_tile = [&](V tile_idx) {
            V tk0 = DENSE_OP(mul, tile_idx, c(BN));
            if(KV_FP8)
            {
                sync_fp8_load(k, K_lds, k_scale_p, tk0, KPAD_D64 ? K_GROUP : 1);
                sync_fp8_load(v, V_lds, v_scale_p, tk0, 1);
                rocke_b_s_waitcnt(b, -1, 0, -1);
                return;
            }
            WaveLds tile_wave_lds{};
            const WaveLds* wlds = nullptr;
            if(!STRIDED || LDS_ROW_VGPR)
                wlds = nullptr;
            else if(kernel_wave_lds.has_value())
                wlds = &(*kernel_wave_lds);
            else
            {
                tile_wave_lds = lds_wave_bases();
                wlds = &tile_wave_lds;
            }
            async_load(
                k, kr, K_lds_addr, tk0, KPAD_D64, nullptr, ROCKE_DENSE_STRIDE_K, wlds, nullptr);
            if(!USE_CFVST)
                async_load(v,
                           vr,
                           V_lds_addr,
                           tk0,
                           false,
                           nullptr,
                           ROCKE_DENSE_STRIDE_V,
                           wlds,
                           varlen ? pg.kv_len : nullptr);
        };

        auto load_pipeline_k = [&](V kbuf, V tile_idx) {
            V tk0 = DENSE_OP(mul, tile_idx, c(BN));
            async_load(k, kr, K_lds_addr, tk0, false, kbuf, ROCKE_DENSE_STRIDE_K, nullptr, nullptr);
        };

        // cfvst_load_v for paged K/V: wave w loads the keys its async K copy takes, two
        // per item with the lane as the dim pair, so one block-table lookup per wave
        // serves them.
        auto cfvst_load_v_paged = [&](V tile_tok0) -> std::vector<CfvstItem> {
            assert(V_DIM_PAIRS == 64);
            V w_row0 = DENSE_OP(mul, wave, c(ROWS_PER_WAVE));
            V wave_key0 = rocke_b_add(b, tile_tok0, w_row0);
            const PagedWaveView view = paged_wave_view(b,
                                                       v,
                                                       v_rsrc,
                                                       block_tables,
                                                       pg.seq_base,
                                                       pg.n_pages,
                                                       wave_key0,
                                                       p.block_size,
                                                       page_bounds);
            V d0 = DENSE_OP(mul, lane, c(2));
            std::vector<CfvstItem> payload;
            payload.reserve(V_ITEMS);
            for(int it = 0; it < V_ITEMS; ++it)
            {
                V t0 = DENSE_OP(add, w_row0, c(2 * it));
                V gk0 = rocke_b_add(b, tile_tok0, t0);
                V gks[2] = {gk0, DENSE_OP(add, gk0, c(1))};
                V xs[2];
                for(int j = 0; j < 2; ++j)
                {
                    V eoff = DENSE_OP(
                        add,
                        DENSE_OP(add, k_base, DENSE_OP(mul, view.row_of(b, gks[j]), stride_k())),
                        d0);
                    V off = DENSE_OP(mul, eoff, c(2));
                    if(varlen)
                        off = rocke_kv_buffer_offset_in_sequence(b, off, gks[j], pg.kv_len);
                    V x = rocke_b_buffer_load_vN(b, view.rsrc, off, zero_soff, dtype, 2);
                    xs[j] = rocke_b_bitcast(b, x, rocke_i32());
                }
                payload.push_back({d0, t0, xs[0], xs[1]});
            }
            return payload;
        };

        auto cfvst_load_v = [&](V tile_idx) -> std::vector<CfvstItem> {
            if(STRIDED)
                return strided_cfvst_load_v(vr, tile_idx);
            V tile_tok0 = DENSE_OP(mul, tile_idx, c(BN));
            if(p.paged)
                return cfvst_load_v_paged(tile_tok0);
            std::vector<CfvstItem> payload;
            payload.reserve(V_ITEMS);
            for(int it = 0; it < V_ITEMS; ++it)
            {
                V blk = DENSE_OP(add, DENSE_OP(mul, c(it), c(THREADS)), tid);
                V tg = DENSE_OP(div, blk, c(V_DIM_PAIRS));
                V dg = DENSE_OP(mod, blk, c(V_DIM_PAIRS));
                V t0 = DENSE_OP(mul, tg, c(2));
                V d0 = DENSE_OP(mul, dg, c(2));
                V gk0 = rocke_b_add(b, tile_tok0, t0);
                V gk1 = DENSE_OP(add, gk0, c(1));
                V eoff0 = DENSE_OP(add, DENSE_OP(add, k_base, DENSE_OP(mul, gk0, stride_k())), d0);
                V eoff1 = DENSE_OP(add, DENSE_OP(add, k_base, DENSE_OP(mul, gk1, stride_k())), d0);
                V x0 = DENSE_OP(
                    buffer_load_vN, v_rsrc, DENSE_OP(mul, eoff0, c(2)), zero_soff, dtype, 2);
                V x1 = DENSE_OP(
                    buffer_load_vN, v_rsrc, DENSE_OP(mul, eoff1, c(2)), zero_soff, dtype, 2);
                V bx0 = rocke_b_bitcast(b, x0, rocke_i32());
                V bx1 = rocke_b_bitcast(b, x1, rocke_i32());
                payload.push_back({d0, t0, bx0, bx1});
            }
            return payload;
        };

        auto cfvst_load_v_pipeline = [&](V tile_idx) -> std::vector<std::pair<V, V>> {
            assert(D == 128 && V_DIM_PAIRS == 64);
            V wave_key0 = DENSE_OP(add, DENSE_OP(mul, tile_idx, c(BN)), DENSE_OP(mul, wave, c(2)));
            V soff0 = DENSE_OP(
                to_sgpr_u32,
                DENSE_OP(mul, DENSE_OP(add, k_base, DENSE_OP(mul, wave_key0, stride_k())), c(2)));
            V stride_bytes = DENSE_OP(mul, stride_k(), c(2));
            V lane_byte = DENSE_OP(mul, lane, c(4));
            std::vector<std::pair<V, V>> values;
            values.reserve(V_ITEMS);
            for(int it = 0; it < V_ITEMS; ++it)
            {
                V soff_it
                    = it == 0
                          ? soff0
                          : DENSE_OP(add, soff0, DENSE_OP(mul, stride_bytes, c(it * 2 * WAVES)));
                V x0 = rocke_b_buffer_load_vN(b, v_rsrc, lane_byte, soff_it, dtype, 2);
                V x1 = DENSE_OP(buffer_load_vN,
                                v_rsrc,
                                lane_byte,
                                DENSE_OP(add, soff_it, stride_bytes),
                                dtype,
                                2);
                V bx0 = rocke_b_bitcast(b, x0, rocke_i32());
                V bx1 = rocke_b_bitcast(b, x1, rocke_i32());
                values.emplace_back(bx0, bx1);
            }
            return values;
        };

        using Scores = std::vector<std::array<V, 16>>;
        auto do_qk = [&](V kbuf) -> Scores {
            Scores s_reg(N_SUB);
            for(int nsub = 0; nsub < N_SUB; ++nsub)
            {
                V acc = rocke_b_zero_vec_f32(b, 16);
                V krow = DENSE_OP(add, c(nsub * 32), lane_m);
                V k_group = nullptr, k_within_off = nullptr;
                if(KPAD_D64)
                {
                    k_group = DENSE_OP(lshr, krow, c(1));
                    k_within_off = DENSE_OP(mul, DENSE_OP(land, krow, c(1)), c(D));
                }
                for(int ks = 0; ks < K_STEPS; ++ks)
                {
                    V col = DENSE_OP(add, c(ks * 8), d_base);
                    V k_pack;
                    if(KPAD_D64)
                    {
                        V idx0 = kbuf == nullptr ? c(0) : kbuf;
                        V idx2 = rocke_b_add(b, k_within_off, col);
                        V idx[3] = {idx0, k_group, idx2};
                        k_pack = rocke_b_smem_load_vN(b, K_lds, idx, 3, dtype, 4);
                    }
                    else
                    {
                        V idx0 = kbuf == nullptr ? c(0) : kbuf;
                        V idx[3] = {idx0, krow, col};
                        k_pack = rocke_b_smem_load_vN(b, K_lds, idx, 3, dtype, 4);
                    }
                    acc = rocke_mfma_32x32x8_for_dtype(b, dtype, k_pack, q_packs[ks], acc);
                }
                for(int i = 0; i < 16; ++i)
                    s_reg[nsub][i] = DENSE_OP(fmul, DENSE_OP(vec_extract, acc, i), qk_scale);
            }
            return s_reg;
        };

        auto do_mask = [&](Scores& s_reg, V tile_idx, bool lower, bool upper) {
            if(!causal)
                return;
            V tile_key0 = DENSE_OP(mul, tile_idx, c(BN));
            V query_tok = DENSE_OP(add, q_tok0, rocke_mfma_32x32_c_col(b, lane, 0));
            if(BR)
                query_tok = rocke_b_add(b, query_tok, diag_off);
            V win_lo = lower ? DENSE_OP(sub, query_tok, c(SW)) : nullptr;
            V up_tok = KV_CLAMP ? DENSE_OP(smin, query_tok, DENSE_OP(sub, seqlen_kv_b, c(1)))
                                : query_tok;
            for(int nsub = 0; nsub < N_SUB; ++nsub)
            {
                V sub_base = DENSE_OP(add, tile_key0, c(nsub * 32));
                for(int i = 0; i < 16; ++i)
                {
                    V ktok = DENSE_OP(add, sub_base, rocke_mfma_32x32_c_row(b, lane, i));
                    if(upper)
                        s_reg[nsub][i] = DENSE_OP(
                            select, DENSE_OP(cmp_le, ktok, up_tok), s_reg[nsub][i], neg_inf);
                    if(lower)
                        s_reg[nsub][i] = DENSE_OP(
                            select, DENSE_OP(cmp_gt, ktok, win_lo), s_reg[nsub][i], neg_inf);
                }
            }
        };

        V n_ktiles_c = varlen          ? paged_ceil_tiles(b, seqlen_kv_b, BN)
                       : runtime_shape ? DENSE_OP(div, rt.seqlen_kv, c(BN))
                                       : c(n_ktiles);
        // Keeps the partial last KV tile out of the phases without the causal mask.
        auto below_kv_tail = [&](V tile) {
            return KV_CLAMP ? paged_kv_tail_tile(b, tile, seqlen_kv_b, BN) : tile;
        };
        V n_up;
        if(BR)
        {
            n_up = DENSE_OP(add,
                            DENSE_OP(div,
                                     DENSE_OP(add,
                                              DENSE_OP(mul, qb, c(BLOCK_M)),
                                              DENSE_OP(add, diag_off, c(BLOCK_M - 1))),
                                     c(BN)),
                            c(1));
            n_up = DENSE_OP(select, DENSE_OP(cmp_lt, n_up, n_ktiles_c), n_up, n_ktiles_c);
        }
        else if(causal)
        {
            n_up = DENSE_OP(add, DENSE_OP(mul, qb, c(n_per)), c(n_per));
            n_up = DENSE_OP(select, DENSE_OP(cmp_lt, n_up, n_ktiles_c), n_up, n_ktiles_c);
        }
        else
        {
            n_up = n_ktiles_c;
        }

        V start_tile = nullptr;
        if(SW)
        {
            V diag_start = DENSE_OP(mul, qb, c(n_per));
            V lo_raw = DENSE_OP(sub, diag_start, c(SWt));
            start_tile = DENSE_OP(select, DENSE_OP(cmp_gt, lo_raw, c(0)), lo_raw, c(0));
            if(p.persistent)
            {
                V last = DENSE_OP(sub, n_up, c(1));
                start_tile = DENSE_OP(select, DENSE_OP(cmp_lt, start_tile, last), start_tile, last);
            }
        }

        V m0, l0;
        if(p.use_sinks)
        {
            V sink_h = rocke_b_global_load(b, sinks, hq, dtype, 2);
            m0 = DENSE_OP(fmul, DENSE_OP(cast_to_f32, sink_h), f(log2e));
            l0 = f(1.0);
        }
        else
        {
            m0 = neg_inf;
            l0 = f(0.0);
        }
        std::vector<V> o0(D_TILES);
        for(int dt = 0; dt < D_TILES; ++dt)
            o0[dt] = rocke_b_zero_vec_f32(b, 16);

        std::vector<std::string> base_arg_names;
        base_arg_names.push_back("m");
        base_arg_names.push_back("l");
        for(int dt = 0; dt < D_TILES; ++dt)
            base_arg_names.push_back("o" + std::to_string(dt));

        auto make_iter_args
            = [&](const std::vector<std::string>& names, const std::vector<V>& vals) {
                  std::vector<rocke_iter_arg_t> out(names.size());
                  for(size_t i = 0; i < names.size(); ++i)
                      out[i] = {names[i].c_str(), vals[i]};
                  return out;
              };

        std::vector<V> init_vals;
        init_vals.push_back(m0);
        init_vals.push_back(l0);
        for(int dt = 0; dt < D_TILES; ++dt)
            init_vals.push_back(o0[dt]);

        V bias_row = nullptr, bias_log2e = nullptr;
        rocke_bias_floor_t bias_floor{};
        if(USE_BIAS)
        {
            V c_col = rocke_mfma_32x32_c_col(b, lane, 0);
            V bias_q_row = rocke_b_add(b, q_tok0, c_col);
            bias_row = rocke_additive_bias_row(b, &additive_bias, bt, hq, bias_q_row);
            bias_log2e = f(log2e);
            bias_floor = rocke_make_bias_floor(b, ROCKE_ADDITIVE_BIAS_FLOOR, log2e);
        }

        auto add_bias = [&](Scores& s_reg, V tile_idx) {
            V bn_c = c(BN);
            V tile_key0 = rocke_b_mul(b, tile_idx, bn_c);
            V tile_ptr = nullptr;
            if(BIAS_X4)
            {
                V c_row_lane = rocke_mfma_32x32_c_row(b, lane, 0);
                V key0 = rocke_b_add(b, tile_key0, c_row_lane);
                tile_ptr = rocke_additive_bias_elem_ptr(b, &additive_bias, bias_row, key0);
            }
            for(int nsub = 0; nsub < N_SUB; ++nsub)
            {
                if(BIAS_X4)
                {
                    for(int i0 = 0; i0 < 16; i0 += 4)
                    {
                        V group[4];
                        std::copy_n(s_reg[nsub].begin() + i0, 4, group);
                        rocke_add_additive_bias_x4_at(
                            b, group, tile_ptr, nsub * 32 + (i0 / 4) * 8, bias_log2e, &bias_floor);
                        std::copy_n(group, 4, s_reg[nsub].begin() + i0);
                    }
                }
                else
                {
                    V nsub_off = c(nsub * 32);
                    V sub_base = rocke_b_add(b, tile_key0, nsub_off);
                    for(int i = 0; i < 16; ++i)
                    {
                        V c_row = rocke_mfma_32x32_c_row(b, lane, i);
                        V ktok = rocke_b_add(b, sub_base, c_row);
                        s_reg[nsub][i] = rocke_add_additive_bias_at(b,
                                                                    s_reg[nsub][i],
                                                                    &additive_bias,
                                                                    bias_row,
                                                                    ktok,
                                                                    nullptr,
                                                                    bias_log2e,
                                                                    &bias_floor);
                    }
                }
            }
        };

        auto softmax_pv
            = [&](Scores& s, V j, V m_i, V l_i, std::vector<V>& o_acc, const MaskSpec& masked)
            -> std::pair<V, V> {
            if(USE_BIAS)
                add_bias(s, j);
            if(masked.mode == MaskSpec::All)
                do_mask(s, j, SW > 0, true);
            else if(masked.mode == MaskSpec::Pair && (masked.lower || masked.upper))
                do_mask(s, j, masked.lower, masked.upper);

            V local_max = neg_inf;
            for(int nsub = 0; nsub < N_SUB; ++nsub)
                for(int i = 0; i < 16; ++i)
                    local_max = rocke_b_fmax(b, local_max, s[nsub][i]);
            V tile_max = DENSE_OP(fmax, local_max, DENSE_OP(warp_shuffle_xor, local_max, 32));
            V m_new = rocke_b_fmax(b, m_i, tile_max);
            V alpha = exp2(rocke_b_fsub(b, m_i, m_new));

            const bool pv_in_issue_order
                = STRIDED && USE_CFVST && !has_pv_fence_mask && !PV_PRIORITY;

            auto rescale_o = [&]() {
                for(int dt = 0; dt < D_TILES; ++dt)
                {
                    V scaled[16];
                    for(int i = 0; i < 16; ++i)
                        scaled[i] = DENSE_OP(fmul, DENSE_OP(vec_extract, o_acc[dt], i), alpha);
                    o_acc[dt] = rocke_b_vec_pack(b, scaled, 16, rocke_f32());
                }
            };

            if(pv_in_issue_order)
                rescale_o();

            V l_local = f(0.0);
            std::vector<V> p_packs;
            p_packs.reserve(KK_STEPS);
            size_t n_pv = 0;
            for(int kk = 0; kk < KK_STEPS; ++kk)
            {
                const int nsub = kk / 4;
                const int base_i = (kk % 4) * 4;
                V elems[4];
                for(int j2 = 0; j2 < 4; ++j2)
                {
                    V pv = exp2(rocke_b_fsub(b, s[nsub][base_i + j2], m_new));
                    l_local = rocke_b_fadd(b, l_local, pv);
                    elems[j2] = PACK_P_BF16 ? pv : rocke_b_cast_f32_to(b, pv, dtype);
                }
                p_packs.push_back(PACK_P_BF16 ? pack_p_bf16(elems)
                                              : rocke_b_vec_pack(b, elems, 4, dtype));
                while(pv_in_issue_order && n_pv < PV_STEPS.size() && PV_STEPS[n_pv].second <= kk)
                {
                    const auto [dt, k2] = PV_STEPS[n_pv];
                    V v_op = read_v(dt, k2);
                    o_acc[dt]
                        = rocke_mfma_32x32x8_for_dtype(b, dtype, v_op, p_packs[k2], o_acc[dt]);
                    ++n_pv;
                }
            }
            V l_tile = DENSE_OP(fadd, l_local, DENSE_OP(warp_shuffle_xor, l_local, 32));
            V l_new = DENSE_OP(fadd, DENSE_OP(fmul, l_i, alpha), l_tile);
            if(pv_in_issue_order)
                return {m_new, l_new};

            rescale_o();
            if(has_pv_fence_mask)
                rocke_b_sched_barrier(b, PV_FENCE_MASK);
            if(PV_PRIORITY)
                rocke_b_s_setprio(b, PV_PRIORITY);
            do_pv(o_acc, p_packs);
            if(PV_PRIORITY)
                rocke_b_s_setprio(b, 0);
            return {m_new, l_new};
        };

        auto tile_compute = [&](V j, rocke_value_t* const* carry_vals, const MaskSpec& masked) {
            V m_i = carry_vals[0];
            V l_i = carry_vals[1];
            std::vector<V> o_acc(D_TILES);
            for(int dt = 0; dt < D_TILES; ++dt)
                o_acc[dt] = carry_vals[2 + dt];
            Scores s = do_qk(nullptr);
            auto [m_new, l_new] = softmax_pv(s, j, m_i, l_i, o_acc, masked);
            std::vector<V> out;
            out.reserve(2 + D_TILES);
            out.push_back(m_new);
            out.push_back(l_new);
            for(int dt = 0; dt < D_TILES; ++dt)
                out.push_back(o_acc[dt]);
            return out;
        };

        const bool WAVE_SKIP = spec.window_wave_skip;
        int skip_ctr = 0;

        auto tile_body = [&](V j, rocke_value_t* const* carry, const MaskSpec& masked) {
            V m_i = carry[0];
            V l_i = carry[1];
            std::vector<V> o_acc(D_TILES);
            for(int dt = 0; dt < D_TILES; ++dt)
                o_acc[dt] = carry[2 + dt];

            if(spec.iglp)
                rocke_b_iglp_opt(b, spec.iglp_mode);

            if(USE_CFVST)
            {
                load_tile(j);
                auto v_payload = cfvst_load_v(j);
                rocke_b_s_waitcnt(b, 0, -1, -1);
                cfvst_store_v(v_payload);
                rocke_b_sync_lds_only(b);
            }
            else
            {
                load_tile(j);
                rocke_b_s_waitcnt(b, 0, -1, -1);
                rocke_b_s_barrier_bare(b);
            }

            std::vector<V> next_carry;
            if(WAVE_SKIP)
            {
                V key0 = DENSE_OP(mul, j, c(BN));
                V past_diag = DENSE_OP(cmp_gt, key0, DENSE_OP(add, q_tok0, c(31)));
                V behind_window = DENSE_OP(
                    cmp_le, DENSE_OP(add, key0, c(BN - 1)), DENSE_OP(sub, q_tok0, c(SW)));
                V trips = DENSE_OP(
                    readfirstlane,
                    DENSE_OP(select, DENSE_OP(lor, past_diag, behind_window), c(0), c(1)));
                ++skip_ctr;
                std::vector<std::string> sk_names;
                sk_names.push_back("wm" + std::to_string(skip_ctr));
                sk_names.push_back("wl" + std::to_string(skip_ctr));
                for(int dt = 0; dt < D_TILES; ++dt)
                    sk_names.push_back("wo" + std::to_string(dt) + "_t" + std::to_string(skip_ctr));
                std::vector<V> sk_inits;
                sk_inits.push_back(m_i);
                sk_inits.push_back(l_i);
                for(int dt = 0; dt < D_TILES; ++dt)
                    sk_inits.push_back(o_acc[dt]);
                auto sk_args = make_iter_args(sk_names, sk_inits);
                const std::string iv_name = "ws" + std::to_string(skip_ctr);
                V z0 = c(0);
                V one = c(1);
                rocke_for_t sk = rocke_b_scf_for_iter(b,
                                                      z0,
                                                      trips,
                                                      one,
                                                      sk_args.data(),
                                                      static_cast<int>(sk_args.size()),
                                                      iv_name.c_str(),
                                                      false,
                                                      true);
                rocke_b_region_enter(b, sk.body);
                auto res = tile_compute(j, sk.iter_vars, masked);
                rocke_b_scf_yield(b, res.data(), static_cast<int>(res.size()));
                rocke_b_region_leave(b);
                next_carry.assign(sk.op->results, sk.op->results + (2 + D_TILES));
            }
            else
            {
                next_carry = tile_compute(j, carry, masked);
            }
            rocke_b_sync_lds_only(b);
            rocke_b_scf_yield(b, next_carry.data(), static_cast<int>(next_carry.size()));
        };

        V loop_lo = nullptr, loop_hi = nullptr;
        if(KVS > 1)
            std::tie(loop_lo, loop_hi) = segment_tile_range(b, seg, c(0), n_up, KVS);

        V m_i = nullptr, l_i = nullptr;
        std::vector<V> o_acc(D_TILES);
        rocke_for_t final_loop{};

        if(USE_PIPELINE)
        {
            auto publish_prefetched_v = [&](const std::vector<std::pair<V, V>>& values) {
                std::vector<CfvstItem> payload;
                payload.reserve(values.size());
                for(size_t it = 0; it < values.size(); ++it)
                {
                    V t0 = DENSE_OP(
                        add, DENSE_OP(mul, wave, c(2)), c(static_cast<int64_t>(it) * 2 * WAVES));
                    V d0 = DENSE_OP(mul, lane, c(2));
                    payload.push_back({d0, t0, values[it].first, values[it].second});
                }
                cfvst_store_v(payload);
            };

            V zero = c(0);
            load_pipeline_k(zero, zero);
            auto v0 = cfvst_load_v_pipeline(zero);
            rocke_b_s_waitcnt(b, 0, -1, -1);
            publish_prefetched_v(v0);
            rocke_b_sync_lds_only(b);

            V last_j = DENSE_OP(sub, n_up, c(1));

            auto pipeline_step = [&](V j, rocke_value_t* const* carry, bool masked_flag) {
                V cm = carry[0], cl = carry[1];
                std::vector<V> co(D_TILES);
                for(int dt = 0; dt < D_TILES; ++dt)
                    co[dt] = carry[2 + dt];
                if(spec.iglp)
                    rocke_b_iglp_opt(b, spec.iglp_mode);
                V kbuf = DENSE_OP(mod, j, c(K_BUFS));
                Scores s = do_qk(kbuf);
                V next_j = DENSE_OP(add, j, c(1));
                V next_kbuf = DENSE_OP(mod, next_j, c(K_BUFS));
                if(USE_KDB)
                    load_pipeline_k(next_kbuf, next_j);
                std::vector<std::pair<V, V>> v_next;
                if(USE_VPF)
                    v_next = cfvst_load_v_pipeline(next_j);
                MaskSpec ms{masked_flag ? MaskSpec::All : MaskSpec::None, false, true};
                auto [mn, ln] = softmax_pv(s, j, cm, cl, co, ms);
                rocke_b_sync_lds_only(b);
                if(!USE_KDB)
                    load_pipeline_k(next_kbuf, next_j);
                if(!USE_VPF)
                    v_next = cfvst_load_v_pipeline(next_j);
                rocke_b_s_waitcnt(b, 0, -1, -1);
                publish_prefetched_v(v_next);
                rocke_b_sync_lds_only(b);
                std::vector<V> y;
                y.reserve(2 + D_TILES);
                y.push_back(mn);
                y.push_back(ln);
                for(int dt = 0; dt < D_TILES; ++dt)
                    y.push_back(co[dt]);
                rocke_b_scf_yield(b, y.data(), static_cast<int>(y.size()));
            };

            if(causal && DIAG_SPLIT)
            {
                V diag_start = DENSE_OP(mul, qb, c(n_per));
                V body_upper
                    = DENSE_OP(select, DENSE_OP(cmp_lt, diag_start, last_j), diag_start, last_j);
                auto ia = make_iter_args(base_arg_names, init_vals);
                rocke_for_t body = rocke_b_scf_for_iter(b,
                                                        zero,
                                                        body_upper,
                                                        c(1),
                                                        ia.data(),
                                                        static_cast<int>(ia.size()),
                                                        "kbp",
                                                        false,
                                                        false);
                rocke_b_region_enter(b, body.body);
                pipeline_step(body.iv, body.iter_vars, false);
                rocke_b_region_leave(b);

                std::vector<std::string> tail_names;
                std::vector<V> tail_vals(body.op->results, body.op->results + (2 + D_TILES));
                for(const auto& nm : base_arg_names)
                    tail_names.push_back(nm + "_t");
                auto ta = make_iter_args(tail_names, tail_vals);
                final_loop = rocke_b_scf_for_iter(b,
                                                  body_upper,
                                                  last_j,
                                                  c(1),
                                                  ta.data(),
                                                  static_cast<int>(ta.size()),
                                                  "ktp",
                                                  false,
                                                  false);
                rocke_b_region_enter(b, final_loop.body);
                pipeline_step(final_loop.iv, final_loop.iter_vars, true);
                rocke_b_region_leave(b);
            }
            else
            {
                auto ia = make_iter_args(base_arg_names, init_vals);
                final_loop = rocke_b_scf_for_iter(b,
                                                  zero,
                                                  last_j,
                                                  c(1),
                                                  ia.data(),
                                                  static_cast<int>(ia.size()),
                                                  "ktp",
                                                  false,
                                                  false);
                rocke_b_region_enter(b, final_loop.body);
                pipeline_step(final_loop.iv, final_loop.iter_vars, true);
                rocke_b_region_leave(b);
            }

            m_i = final_loop.op->results[0];
            l_i = final_loop.op->results[1];
            for(int dt = 0; dt < D_TILES; ++dt)
                o_acc[dt] = final_loop.op->results[2 + dt];
            V last_kbuf = DENSE_OP(mod, last_j, c(K_BUFS));
            Scores s = do_qk(last_kbuf);
            std::tie(m_i, l_i)
                = softmax_pv(s, last_j, m_i, l_i, o_acc, MaskSpec{MaskSpec::All, false, true});
            rocke_b_sync_lds_only(b);
        }
        else if(causal && !SW && DIAG_SPLIT)
        {
            V diag_start
                = BR ? DENSE_OP(div, DENSE_OP(add, DENSE_OP(mul, qb, c(BLOCK_M)), diag_off), c(BN))
                     : below_kv_tail(DENSE_OP(mul, qb, c(n_per)));
            V body_lower = nullptr, body_upper = nullptr, tail_upper = nullptr;
            if(KVS > 1)
            {
                body_lower = loop_lo;
                body_upper
                    = DENSE_OP(select, DENSE_OP(cmp_gt, diag_start, loop_lo), diag_start, loop_lo);
                body_upper
                    = DENSE_OP(select, DENSE_OP(cmp_lt, body_upper, loop_hi), body_upper, loop_hi);
                tail_upper = loop_hi;
            }
            else
            {
                body_upper = DENSE_OP(select, DENSE_OP(cmp_lt, diag_start, n_up), diag_start, n_up);
                tail_upper = n_up;
            }
            auto ia = make_iter_args(base_arg_names, init_vals);
            V lo_v = KVS > 1 ? body_lower : c(0);
            V step_v = c(1);
            rocke_for_t body = rocke_b_scf_for_iter(b,
                                                    lo_v,
                                                    body_upper,
                                                    step_v,
                                                    ia.data(),
                                                    static_cast<int>(ia.size()),
                                                    "kb",
                                                    false,
                                                    false);
            rocke_b_region_enter(b, body.body);
            tile_body(body.iv, body.iter_vars, MaskSpec{MaskSpec::None, false, false});
            rocke_b_region_leave(b);

            std::vector<std::string> tail_names;
            std::vector<V> tail_vals(body.op->results, body.op->results + (2 + D_TILES));
            for(const auto& nm : base_arg_names)
                tail_names.push_back(nm + "_t");
            auto ta = make_iter_args(tail_names, tail_vals);
            final_loop = rocke_b_scf_for_iter(b,
                                              body_upper,
                                              tail_upper,
                                              c(1),
                                              ta.data(),
                                              static_cast<int>(ta.size()),
                                              "kt",
                                              false,
                                              false);
            rocke_b_region_enter(b, final_loop.body);
            tile_body(final_loop.iv, final_loop.iter_vars, MaskSpec{MaskSpec::All, false, true});
            rocke_b_region_leave(b);
        }
        else if(causal && SW && SWt >= n_per)
        {
            V diag_start = DENSE_OP(mul, qb, c(n_per));
            V left_end = DENSE_OP(add, diag_start, c(n_per - SWt));
            auto clamp = [&](V x, V lo, V hi) {
                x = DENSE_OP(select, DENSE_OP(cmp_lt, x, lo), lo, x);
                return DENSE_OP(select, DENSE_OP(cmp_lt, x, hi), x, hi);
            };
            V mid_lo = clamp(left_end, start_tile, n_up);
            V mid_hi = clamp(below_kv_tail(diag_start), mid_lo, n_up);
            struct Phase
            {
                const char* iv;
                V lo, hi;
                bool lower, upper;
            };
            const Phase phases[3] = {
                // The window-edge tiles can hold the partial last KV tile too.
                {"kl", start_tile, mid_lo, true, KV_CLAMP},
                {"km", mid_lo, mid_hi, false, false},
                {"kt", mid_hi, n_up, false, true},
            };
            std::vector<std::string> cur_names = base_arg_names;
            std::vector<V> cur_vals = init_vals;
            for(const auto& ph : phases)
            {
                auto ia = make_iter_args(cur_names, cur_vals);
                final_loop = rocke_b_scf_for_iter(b,
                                                  ph.lo,
                                                  ph.hi,
                                                  c(1),
                                                  ia.data(),
                                                  static_cast<int>(ia.size()),
                                                  ph.iv,
                                                  false,
                                                  false);
                rocke_b_region_enter(b, final_loop.body);
                tile_body(final_loop.iv,
                          final_loop.iter_vars,
                          MaskSpec{MaskSpec::Pair, ph.lower, ph.upper});
                rocke_b_region_leave(b);
                cur_names.clear();
                for(const auto& nm : base_arg_names)
                    cur_names.push_back(nm + "_" + ph.iv);
                cur_vals.assign(final_loop.op->results, final_loop.op->results + (2 + D_TILES));
            }
        }
        else
        {
            auto ia = make_iter_args(base_arg_names, init_vals);
            V lo_v = KVS > 1 ? loop_lo : (SW ? start_tile : c(0));
            V hi_v = KVS > 1 ? loop_hi : n_up;
            V step_v = c(1);
            final_loop = rocke_b_scf_for_iter(
                b, lo_v, hi_v, step_v, ia.data(), static_cast<int>(ia.size()), "kt", false, false);
            rocke_b_region_enter(b, final_loop.body);
            tile_body(final_loop.iv, final_loop.iter_vars, MaskSpec{MaskSpec::All, false, true});
            rocke_b_region_leave(b);
        }

        if(!USE_PIPELINE)
        {
            m_i = final_loop.op->results[0];
            l_i = final_loop.op->results[1];
            for(int dt = 0; dt < D_TILES; ++dt)
                o_acc[dt] = final_loop.op->results[2 + dt];
        }

        if(KVS > 1)
        {
            V token = DENSE_OP(add,
                               DENSE_OP(mul, bt, rt.seqlen_q),
                               DENSE_OP(add, q_tok0, rocke_mfma_32x32_c_col(b, lane, 0)));
            emit_segment_store(
                b, segment_ws, token, hq, rt.num_query_heads, seg, KVS, D, o_acc, m_i, l_i, lane_h);
            return;
        }

        V rcp_l;
        if(spec.emit_lse)
        {
            V positive_l = DENSE_OP(fcmp, "ogt", l_i, f(0.0));
            rcp_l = DENSE_OP(rcp, DENSE_OP(select, positive_l, l_i, f(1.0)));
        }
        else
        {
            rcp_l = rocke_b_rcp(b, l_i);
        }

        V bias_row_live = nullptr;
        if(USE_BIAS)
        {
            V live_row_min = f(ROCKE_ADDITIVE_BIAS_LIVE_ROW_MIN);
            bias_row_live = rocke_b_fcmp(b, "ogt", m_i, live_row_min);
            bias_row_live = DENSE_OP(lor, bias_row_live, DENSE_OP(fcmp, "uno", l_i, l_i));
            if(!spec.emit_lse)
            {
                V rcp_zero = f(0.0);
                rcp_l = rocke_b_select(b, bias_row_live, rcp_l, rcp_zero);
            }
        }

        V o_dst = nullptr, qtok = nullptr, q_row_byte = nullptr;
        if(STRIDED)
        {
            o_dst = rocke_emit_dense_slab_ptr(b, &stride_args, o, bt, hq, ROCKE_DENSE_STRIDE_O);
            qtok = DENSE_OP(add, q_tok0, rocke_mfma_32x32_c_col(b, lane, 0));
            q_row_byte = rocke_b_mul(
                b,
                qtok,
                rocke_dense_stride(&stride_args, ROCKE_DENSE_STRIDE_O, ROCKE_DENSE_STRIDE_TOKEN));
        }
        else
        {
            o_dst = o;
            V o_base
                = varlen ? DENSE_OP(add, DENSE_OP(mul, q_seq0, stride_q()), DENSE_OP(mul, hq, c(D)))
                         : DENSE_OP(add,
                                    DENSE_OP(mul,
                                             DENSE_OP(mul, bt, runtime_shape ? rt.seqlen_q : c(Sq)),
                                             stride_q()),
                                    DENSE_OP(mul, hq, c(D)));
            qtok = DENSE_OP(add, q_tok0, rocke_mfma_32x32_c_col(b, lane, 0));
            q_row_byte = DENSE_OP(add, o_base, DENSE_OP(mul, varlen ? q_row : qtok, stride_q()));
        }
        V d_half = DENSE_OP(mul, lane_h, c(4));

        V row_has_key = nullptr;
        // Top-left paged varlen can leave a row without keys at run time; bottom-right
        // has q_len <= kv_len, so every row sees its diagonal key.
        const bool paged_keyless = varlen && !p.causal_bottom_right;
        if(spec.emit_lse || (SW && !p.use_sinks) || paged_keyless)
        {
            V kv_len = varlen ? seqlen_kv_b : runtime_shape ? rt.seqlen_kv : c(Skv);
            row_has_key = rocke_dense_row_has_key(b, qtok, kv_len, causal, 0, SW, 0);
            if(USE_BIAS)
                row_has_key = rocke_b_land(b, row_has_key, bias_row_live);
        }

        if(spec.emit_lse)
        {
            V lse_index = DENSE_OP(
                add,
                DENSE_OP(mul,
                         DENSE_OP(add,
                                  DENSE_OP(mul, bt, runtime_shape ? rt.num_query_heads : c(Hq)),
                                  hq),
                         runtime_shape ? rt.seqlen_q : c(Sq)),
                qtok);
            V row_has_mass = p.use_sinks ? DENSE_OP(cmp_eq, c(1), c(1)) : row_has_key;
            rocke_if_t guard = rocke_b_scf_if(b, DENSE_OP(cmp_eq, lane_h, c(0)));
            rocke_b_region_enter(b, guard.then_region);
            rocke_lse_store(b, lse, lse_index, m_i, l_i, row_has_mass);
            rocke_b_region_leave(b);
        }

        // The sequence's partial last q-block: its tail rows are the next sequence's tokens.
        rocke_region_t* live_rows
            = varlen ? rocke_b_scf_if(b, DENSE_OP(cmp_lt, qtok, seqlen_q_b)).then_region : nullptr;
        if(live_rows)
            rocke_b_region_enter(b, live_rows);
        emit_o_store(
            b, o_dst, q_row_byte, d_half, o_acc, rcp_l, dtype, spec.o_store_width, row_has_key);
        if(live_rows)
            rocke_b_region_leave(b);
    }

    void emit()
    {
        setup_cta();
        if(p.persistent)
        {
            if(!runtime_shape)
                rocke_i_set_err(b,
                                ROCKE_ERR_VALUE,
                                "gfx942 attention_dense: the persistent grid needs runtime_shape "
                                "(ragged and contiguous varlen are not supported)");
            const int NP = p.num_persistent;
            rt.nqb = DENSE_OP(div, rt.seqlen_q, c(BLOCK_M));
            rt.w = DENSE_OP(mul, DENSE_OP(mul, rt.nqb, rt.num_query_heads), rt.batch);
            V cta_id = rocke_b_block_id_x(b);
            rocke_for_t outer = rocke_b_scf_for(b, cta_id, rt.w, c(NP), "wi");
            rocke_b_region_enter(b, outer.body);
            rocke_b_s_waitcnt(b, 0, -1, -1);
            rocke_b_s_barrier_bare(b);
            Decoded d = decode_persistent(b, spec, rt, outer.iv);
            V hkv_v = d.hkv != nullptr ? d.hkv : decode_hkv(b, spec, rt, d.hq);
            run_work_item(d.qb, d.hq, d.bt, hkv_v, nullptr);
            rocke_b_region_leave(b);
        }
        else if(KVS > 1)
        {
            V raw_x = rocke_b_block_id_x(b);
            V seg_id = DENSE_OP(mod, raw_x, c(KVS));
            V bx = DENSE_OP(div, raw_x, c(KVS));
            V by = rocke_b_block_id_y(b);
            V bz = rocke_b_block_id_z(b);
            Decoded d = decode_grid(b, spec, rt, bx, by, bz);
            run_work_item(d.qb, d.hq, d.bt, nullptr, seg_id);
        }
        else
        {
            V bx = rocke_b_block_id_x(b);
            V by = rocke_b_block_id_y(b);
            V bz = rocke_b_block_id_z(b);
            Decoded d = decode_grid(b, spec, rt, bx, by, bz);
            run_work_item(d.qb, d.hq, d.bt, nullptr, nullptr);
        }
        rocke_b_ret(b);
    }
};
} // namespace

void build_single_buffer(Builder* b, const Spec& s)
{
    Body(b, s).emit();
}
} // namespace rocke_dense_gfx942
