// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// End-to-end C++ compilation, linkage (including standalone 8-wave D64 M256xN128 TUs, M128/M64,
// FP16 linear, BF16 linear/vectorized, and FP8 linear/vectorized instances), runtime dispatch,
// dual-track split workspace, launch-contract refusal, and custom-epilogue preservation test for
// the generated gfx1250 fmha_batch_prefill API.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <thread>
#include <vector>

#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_qr_tdm_page_tile_kernel.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd_runner.hpp"
#include "fmha_fwd.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"
#include "gtest/gtest.h"

namespace {

using ck_tile::index_t;
namespace ref = ck_tile::test::reference;

template <typename Data>
std::vector<Data> VectorizePool(
    const std::vector<Data>& linear, int pages, int page_size, int heads, int dim, bool is_k)
{
    const int X = 16 / static_cast<int>(sizeof(Data));
    std::vector<Data> out(linear.size());
    for(int p = 0; p < pages; ++p)
        for(int t = 0; t < page_size; ++t)
            for(int h = 0; h < heads; ++h)
                for(int d = 0; d < dim; ++d)
                {
                    const int base = (p * heads + h) * page_size * dim;
                    const int dst  = is_k ? base + ((d / X) * page_size + t) * X + d % X
                                          : base + ((t / X) * dim + d) * X + t % X;
                    out[dst]       = linear[((p * page_size + t) * heads + h) * dim + d];
                }
    return out;
}

std::size_t
ExpectedSplitWorkspaceBytes(int batch, int nhead_q, int dim_v, int ws_seq_stride, int splits)
{
    const std::size_t ws_rows  = static_cast<std::size_t>(batch) * ws_seq_stride;
    const std::size_t sp_str_o = ws_rows * nhead_q * dim_v;
    const std::size_t sp_lse   = static_cast<std::size_t>(nhead_q) * ws_rows;
    const std::size_t o_bytes =
        ((static_cast<std::size_t>(splits) * sp_str_o * sizeof(float)) + 255u) & ~std::size_t{255u};
    const std::size_t lse_bytes =
        ((static_cast<std::size_t>(splits) * sp_lse * sizeof(float)) + 255u) & ~std::size_t{255u};
    return o_bytes + lse_bytes;
}

fmha_batch_prefill_traits MakeBpTraits(int dim,
                                       const char* dtype,
                                       int page_size,
                                       ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kv_layout,
                                       ck_tile::BlockAttentionKVCacheLookupTableEnum kv_table,
                                       mask_enum mask_type,
                                       bias_enum bias_type      = bias_enum::no_bias,
                                       bool has_lse             = false,
                                       quant_scale_enum qscale  = quant_scale_enum::no_scale,
                                       bool has_logits_soft_cap = false,
                                       bool has_sink            = false)
{
    fmha_batch_prefill_traits t{};
    t.hdim_q              = dim;
    t.hdim_v              = dim;
    t.data_type           = dtype;
    t.is_group_mode       = true;
    t.is_v_rowmajor       = true;
    t.has_logits_soft_cap = has_logits_soft_cap;
    t.mask_type           = mask_type;
    t.bias_type           = bias_type;
    t.has_lse             = has_lse;
    t.has_dropout         = false;
    t.qscale_type         = qscale;
    t.has_sink            = has_sink;
    t.kv_memory_layout    = kv_layout;
    t.kv_lookup_table     = kv_table;
    t.page_size           = page_size;
    return t;
}

template <typename QType, typename KVType, typename OType>
void VerifyPagedBatchAgainstReference(const std::vector<QType>& h_q,
                                      const std::vector<KVType>& h_k_lin,
                                      const std::vector<KVType>& h_v_lin,
                                      const std::vector<OType>& h_o,
                                      const std::vector<int32_t>& seqstart_q,
                                      const std::vector<int32_t>& seqlen_k,
                                      const std::vector<int32_t>& block_table,
                                      int bt_stride,
                                      int page_size,
                                      int hq,
                                      int hkv,
                                      int dim,
                                      int stride_q,
                                      int nhead_stride_q,
                                      int stride_o,
                                      int nhead_stride_o,
                                      float scale_s,
                                      bool bottom_right_causal,
                                      const std::vector<std::size_t>& sampled_rows = {},
                                      int mantissa_bits                            = 7,
                                      float q_descale                              = 1.0f,
                                      float k_descale                              = 1.0f,
                                      float v_descale                              = 1.0f,
                                      std::optional<ref::QuantizedP> quantized_p   = std::nullopt,
                                      float soft_cap                               = 0.0f,
                                      const std::vector<float>& alibi_slopes       = {},
                                      int alibi_batch_stride                       = 0,
                                      int sink_size                                = 0,
                                      const std::vector<float>& sink_logits        = {},
                                      const std::vector<float>* h_lse              = nullptr,
                                      int window_size_left                         = -1)
{
    const int batch = static_cast<int>(seqlen_k.size());
    std::vector<float> q_f32(h_q.size(), 0.0f);
    for(std::size_t i = 0; i < h_q.size(); ++i)
        q_f32[i] = ck_tile::type_convert<float>(h_q[i]);

    std::vector<float> o_f32(h_o.size(), 0.0f);
    for(std::size_t i = 0; i < h_o.size(); ++i)
        o_f32[i] = ck_tile::type_convert<float>(h_o[i]);

    std::vector<std::vector<float>> k_seqs(batch), v_seqs(batch);
    for(int b = 0; b < batch; ++b)
    {
        const int kl = seqlen_k[b];
        k_seqs[b].resize(static_cast<std::size_t>(hkv) * kl * dim);
        v_seqs[b].resize(static_cast<std::size_t>(hkv) * kl * dim);
        for(int key = 0; key < kl; ++key)
        {
            const int phys_page = block_table[b * bt_stride + key / page_size];
            const int tok       = key % page_size;
            for(int h = 0; h < hkv; ++h)
            {
                const std::size_t src =
                    ((static_cast<std::size_t>(phys_page) * page_size + tok) * hkv + h) * dim;
                const std::size_t dst = (static_cast<std::size_t>(h) * kl + key) * dim;
                for(int d = 0; d < dim; ++d)
                {
                    k_seqs[b][dst + d] = ck_tile::type_convert<float>(h_k_lin[src + d]);
                    v_seqs[b][dst + d] = ck_tile::type_convert<float>(h_v_lin[src + d]);
                }
            }
        }
    }

    std::vector<ref::Sequence> sequences;
    std::vector<ref::Output> outputs;
    sequences.reserve(batch);
    outputs.reserve(batch);
    for(int b = 0; b < batch; ++b)
    {
        const int q0 = seqstart_q[b];
        const int ql = seqstart_q[b + 1] - q0;
        const int kl = seqlen_k[b];
        ref::Sequence seq{};
        seq.q               = ref::FloatView{q_f32.data(),
                               q_f32.size(),
                               static_cast<std::size_t>(q0) * stride_q,
                               static_cast<std::size_t>(nhead_stride_q),
                               static_cast<std::size_t>(stride_q),
                               1};
        seq.k               = ref::FloatView{k_seqs[b].data(),
                               k_seqs[b].size(),
                               0,
                               static_cast<std::size_t>(kl) * dim,
                               static_cast<std::size_t>(dim),
                               1};
        seq.v               = ref::FloatView{v_seqs[b].data(),
                               v_seqs[b].size(),
                               0,
                               static_cast<std::size_t>(kl) * dim,
                               static_cast<std::size_t>(dim),
                               1};
        seq.query_length    = static_cast<std::size_t>(ql);
        seq.key_length      = static_cast<std::size_t>(kl);
        seq.query_heads     = static_cast<std::size_t>(hq);
        seq.kv_heads        = static_cast<std::size_t>(hkv);
        seq.query_dimension = static_cast<std::size_t>(dim);
        seq.value_dimension = static_cast<std::size_t>(dim);
        seq.score_scale     = scale_s;
        seq.q_descale       = q_descale;
        seq.k_descale       = k_descale;
        seq.v_descale       = v_descale;
        if(bottom_right_causal)
        {
            const int64_t offset = static_cast<int64_t>(kl) - static_cast<int64_t>(ql);
            const int64_t s_sz   = sink_size;
            const int64_t w_left = window_size_left;
            seq.is_masked = [offset, s_sz, w_left, ql, kl](std::size_t q_idx, std::size_t k_idx) {
                const int64_t k       = static_cast<int64_t>(k_idx);
                const int64_t diag    = static_cast<int64_t>(q_idx) + offset;
                const bool past_right = k > diag;
                const bool past_left  = w_left >= 0 && k < diag - w_left;
                const bool in_window  = !past_right && !past_left;
                const bool in_sink_range =
                    k < s_sz && !past_right && static_cast<int64_t>(q_idx) < kl;
                (void)ql;
                return !(in_window || in_sink_range);
            };
        }
        if(!sink_logits.empty())
            seq.sink_logits = sink_logits;
        if(soft_cap > 0.0f)
        {
            seq.score_transform = [soft_cap](std::size_t, std::size_t, std::size_t, float x) {
                return soft_cap * std::tanh(x / soft_cap);
            };
        }
        else if(!alibi_slopes.empty())
        {
            const std::size_t s_off = static_cast<std::size_t>(b) * alibi_batch_stride;
            const int64_t offset    = static_cast<int64_t>(kl) - static_cast<int64_t>(ql);
            const bool vertical     = bottom_right_causal;
            seq.score_transform     = [alibi_slopes, s_off, offset, vertical](std::size_t h_idx,
                                                                          std::size_t q_idx,
                                                                          std::size_t k_idx,
                                                                          float x) {
                const float slope = alibi_slopes[s_off + h_idx];
                if(vertical)
                    return x + slope * static_cast<float>(k_idx);
                const int64_t dist =
                    static_cast<int64_t>(q_idx) + offset - static_cast<int64_t>(k_idx);
                return x - slope * static_cast<float>(dist < 0 ? -dist : dist);
            };
        }
        for(std::size_t r : sampled_rows)
            if(r < static_cast<std::size_t>(ql))
                seq.sampled_query_rows.push_back(r);
        sequences.push_back(std::move(seq));
        std::optional<ref::FloatView> lse_view = std::nullopt;
        if(h_lse != nullptr)
        {
            lse_view = ref::FloatView{h_lse->data(),
                                      h_lse->size(),
                                      static_cast<std::size_t>(q0),
                                      static_cast<std::size_t>(seqstart_q.back()),
                                      1,
                                      1};
        }
        outputs.push_back(ref::Output{ref::FloatView{o_f32.data(),
                                                     o_f32.size(),
                                                     static_cast<std::size_t>(q0) * stride_o,
                                                     static_cast<std::size_t>(nhead_stride_o),
                                                     static_cast<std::size_t>(stride_o),
                                                     1},
                                      lse_view});
    }

    const auto gold = ref::Compute(sequences, 128, quantized_p);
    const ref::Thresholds thresholds{};
    const ref::AccuracyContract contract{mantissa_bits, 128, quantized_p};
    const auto metrics = ref::Compare(sequences, gold, outputs, thresholds, contract);
    ASSERT_EQ(metrics.nonfinite_output_count, 0u);
    ASSERT_TRUE(metrics.passed) << "max_abs=" << metrics.max_abs_error
                                << " max_comp_ratio=" << metrics.max_component_ratio
                                << " min_cos=" << metrics.min_row_cosine
                                << " mismatch_rows=" << metrics.component_mismatch_rows;
}

TEST(BatchPrefillCodegenApi, DispatchesGeneratedM256RuntimeSplitWorkspaceAndGraphCapture)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    // B = 1, Hq = 16, Hkv = 2 (GQA = 8), D = 64, P = 64, Q = 512, K = 16384:
    // m256_wgs = 1 * (16 / 8) * (512 / 32) = 32 (16 <= 32 <= wgps on both 96-CU and 256-CU
    // gfx1250, prefix = 15872 >= 12288), so the generated API dispatches to the standalone
    // 8-wave D64 M256xN128 (r8x1x1) TU and activates runtime Small-Grid Split!
    const int Hq = 16, Hkv = 2, D = 64, P = 64;
    const int Q     = 512;
    const int K     = 16384;
    const int pages = K / P;

    std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D);
    for(int q = 0; q < Q; ++q)
        for(int h = 0; h < Hq; ++h)
            for(int d = 0; d < D; ++d)
            {
                const int code = ((q * 7 + h * 13 + d * 3) % 9) - 4;
                h_q[(static_cast<std::size_t>(q) * Hq + h) * D + d] =
                    ck_tile::type_convert<ck_tile::bf16_t>(0.125f * static_cast<float>(code));
            }
    // Non-degenerate K and V varying across physical page, token-in-page, KV head, and dim.
    std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
    std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
    for(int p = 0; p < pages; ++p)
        for(int t = 0; t < P; ++t)
            for(int h = 0; h < Hkv; ++h)
                for(int d = 0; d < D; ++d)
                {
                    const int k_code = ((p * 11 + t * 5 + h * 17 + d * 3) % 9) - 4;
                    const int v_code = ((p * 13 + t * 7 + h * 19 + d * 5) % 11) - 5;
                    const std::size_t idx =
                        ((static_cast<std::size_t>(p) * P + t) * Hkv + h) * D + d;
                    h_k_lin[idx] =
                        ck_tile::type_convert<ck_tile::bf16_t>(0.125f * static_cast<float>(k_code));
                    h_v_lin[idx] =
                        ck_tile::type_convert<ck_tile::bf16_t>(0.125f * static_cast<float>(v_code));
                }
    const auto h_k_vec = VectorizePool(h_k_lin, pages, P, Hkv, D, true);
    const auto h_v_vec = VectorizePool(h_v_lin, pages, P, Hkv, D, false);

    const std::vector<int32_t> h_seqstart_q{0, Q};
    const std::vector<int32_t> h_seqlen_k{K};
    // Non-identity physical page permutation so page-table indexing errors cannot hide.
    std::vector<int32_t> h_block_table(pages);
    for(int i = 0; i < pages; ++i)
        h_block_table[i] = (i * 73 + 19) % pages;

    ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_k_vec(h_k_vec.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_v_vec(h_v_vec.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_k_lin(h_k_lin.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_v_lin(h_v_lin.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o_internal(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o_external(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o_lin(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o_graph_ext(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o_graph_fallback(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_seqstart_q(h_seqstart_q.size() * sizeof(int32_t));
    ck_tile::DeviceMem d_seqlen_k(h_seqlen_k.size() * sizeof(int32_t));
    ck_tile::DeviceMem d_bt(h_block_table.size() * sizeof(int32_t));

    d_q.ToDevice(h_q.data());
    d_k_vec.ToDevice(h_k_vec.data());
    d_v_vec.ToDevice(h_v_vec.data());
    d_k_lin.ToDevice(h_k_lin.data());
    d_v_lin.ToDevice(h_v_lin.data());
    d_seqstart_q.ToDevice(h_seqstart_q.data());
    d_seqlen_k.ToDevice(h_seqlen_k.data());
    d_bt.ToDevice(h_block_table.data());

    fmha_batch_prefill_traits traits{};
    traits.hdim_q              = D;
    traits.hdim_v              = D;
    traits.data_type           = "bf16";
    traits.is_group_mode       = true;
    traits.is_v_rowmajor       = true;
    traits.has_logits_soft_cap = false;
    traits.mask_type           = mask_enum::mask_bottom_right;
    traits.bias_type           = bias_enum::no_bias;
    traits.has_lse             = false;
    traits.has_dropout         = false;
    traits.qscale_type         = quant_scale_enum::no_scale;
    traits.has_sink            = false;
    traits.kv_memory_layout    = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
    traits.kv_lookup_table     = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    traits.page_size           = P;

    fmha_batch_prefill_args args{};
    args.q_ptr                    = d_q.GetDeviceBuffer();
    args.k_ptr                    = d_k_vec.GetDeviceBuffer();
    args.v_ptr                    = d_v_vec.GetDeviceBuffer();
    args.o_ptr                    = d_o_internal.GetDeviceBuffer();
    args.seqstart_q_ptr           = d_seqstart_q.GetDeviceBuffer();
    args.seqlen_k_ptr             = d_seqlen_k.GetDeviceBuffer();
    args.kv_page_indices          = d_bt.GetDeviceBuffer();
    args.batch                    = 1;
    args.seqlen_q                 = Q;
    args.seqlen_k                 = K;
    args.max_seqlen_q             = Q;
    args.hdim_q                   = D;
    args.hdim_v                   = D;
    args.nhead_q                  = Hq;
    args.nhead_k                  = Hkv;
    args.num_total_pages          = pages;
    args.page_block_size          = P;
    args.kv_memory_layout         = traits.kv_memory_layout;
    args.kv_lookup_table          = traits.kv_lookup_table;
    args.batch_stride_block_table = pages;
    args.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
    args.stride_q                 = Hq * D;
    args.stride_k                 = P;
    args.stride_v                 = D;
    args.stride_o                 = Hq * D;
    args.nhead_stride_q           = D;
    args.nhead_stride_k           = P * D;
    args.nhead_stride_v           = P * D;
    args.nhead_stride_o           = D;
    args.batch_stride_k           = P * Hkv * D;
    args.batch_stride_v           = P * Hkv * D;
    args.window_size_left         = -1;
    args.window_size_right        = 0;
    args.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
    args.num_splits               = 1;

    const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(traits, args);
    ASSERT_GT(ws_bytes, 0u);
    // Generic mask with bottom-right causal window (a.mask_type == MASK_FROM_BOTTOM_RIGHT == 2)
    // routes to the 8-wave M256 arm on Q=512, K=16384, Hq=16, Hkv=2, whereas NO_MASK (0) on a
    // masked trait reports 0 workspace bytes and refuses with -1.
    {
        auto gen_traits      = traits;
        gen_traits.mask_type = mask_enum::window_generic;
        auto gen_args        = args;
        gen_args.mask_type =
            static_cast<int>(ck_tile::GenericAttentionMaskEnum::MASK_FROM_BOTTOM_RIGHT);
        ck_tile::DeviceMem d_o_gen(h_q.size() * sizeof(ck_tile::bf16_t));
        d_o_gen.SetZero();
        gen_args.o_ptr = d_o_gen.GetDeviceBuffer();
        const ck_tile::stream_config sc_gen{nullptr, false, 0, 0, 1};
        ASSERT_GE(fmha_batch_prefill(gen_traits, gen_args, sc_gen), 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        std::vector<ck_tile::bf16_t> h_o_gen(h_q.size());
        d_o_gen.FromDevice(h_o_gen.data());
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o_gen,
                                         h_seqstart_q,
                                         h_seqlen_k,
                                         h_block_table,
                                         pages,
                                         P,
                                         Hq,
                                         Hkv,
                                         D,
                                         Hq * D,
                                         D,
                                         Hq * D,
                                         D,
                                         args.scale_s,
                                         true,
                                         {0, 1, 31, 127, 255, 511});

        auto bad_no_mask_args      = gen_args;
        bad_no_mask_args.mask_type = static_cast<int>(ck_tile::GenericAttentionMaskEnum::NO_MASK);
        EXPECT_EQ(fmha_batch_prefill_get_workspace_size(gen_traits, bad_no_mask_args), 0u);
        EXPECT_LT(fmha_batch_prefill(gen_traits, bad_no_mask_args, sc_gen), 0.0f);

        gen_args.max_seqlen_q = 64;
        EXPECT_GT(fmha_batch_prefill_get_workspace_size(gen_traits, gen_args), 0u);
    }
    ck_tile::DeviceMem d_ws(ws_bytes + 16);

    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
    // 1. Track 2 (internal workspace pool when o_acc_ptr == nullptr).
    ASSERT_GE(fmha_batch_prefill(traits, args, sc), 0.0f);

    // 2. Track 1 (caller-owned external workspace via o_acc_ptr + o_acc_bytes).
    auto ext_args        = args;
    ext_args.o_ptr       = d_o_external.GetDeviceBuffer();
    ext_args.o_acc_ptr   = d_ws.GetDeviceBuffer();
    ext_args.o_acc_bytes = ws_bytes;
    ASSERT_GE(fmha_batch_prefill(traits, ext_args, sc), 0.0f);

    // 3. Standalone 8-wave M256 linear KV layout must match vectorized KV layout.
    auto lin_traits             = traits;
    lin_traits.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    auto lin_args               = ext_args;
    lin_args.k_ptr              = d_k_lin.GetDeviceBuffer();
    lin_args.v_ptr              = d_v_lin.GetDeviceBuffer();
    lin_args.o_ptr              = d_o_lin.GetDeviceBuffer();
    lin_args.kv_memory_layout   = lin_traits.kv_memory_layout;
    lin_args.stride_k           = Hkv * D;
    lin_args.stride_v           = Hkv * D;
    lin_args.nhead_stride_k     = D;
    lin_args.nhead_stride_v     = D;
    ASSERT_GE(fmha_batch_prefill(lin_traits, lin_args, sc), 0.0f);

    // 4. HIP Graph Capture safety on both tracks (caller workspace vs null workspace fallback).
    hipStream_t cap_stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&cap_stream), hipSuccess);
    const ck_tile::stream_config cap_sc{cap_stream, false, 0, 0, 1};

    // 4a. With caller-owned o_acc_ptr: captures runtime split + merge cleanly.
    {
        auto graph_ext_args  = ext_args;
        graph_ext_args.o_ptr = d_o_graph_ext.GetDeviceBuffer();
        hipGraph_t graph     = nullptr;
        hipGraphExec_t exec  = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal), hipSuccess);
        ASSERT_GE(fmha_batch_prefill(traits, graph_ext_args, cap_sc), 0.0f);
        ASSERT_EQ(hipStreamEndCapture(cap_stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
        ASSERT_EQ(hipGraphLaunch(exec, cap_stream), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(cap_stream), hipSuccess);
        ASSERT_EQ(hipGraphExecDestroy(exec), hipSuccess);
        ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
    }

    // 4b. With o_acc_ptr == nullptr: IsStreamCapturing safely captures the unsplit fallback
    // without calling hipMalloc during stream capture.
    {
        auto graph_fb_args      = args;
        graph_fb_args.o_ptr     = d_o_graph_fallback.GetDeviceBuffer();
        graph_fb_args.o_acc_ptr = nullptr;
        hipGraph_t graph        = nullptr;
        hipGraphExec_t exec     = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal), hipSuccess);
        ASSERT_GE(fmha_batch_prefill(traits, graph_fb_args, cap_sc), 0.0f);
        ASSERT_EQ(hipStreamEndCapture(cap_stream, &graph), hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), hipSuccess);
        ASSERT_EQ(hipGraphLaunch(exec, cap_stream), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(cap_stream), hipSuccess);
        ASSERT_EQ(hipGraphExecDestroy(exec), hipSuccess);
        ASSERT_EQ(hipGraphDestroy(graph), hipSuccess);
    }
    ASSERT_EQ(hipStreamDestroy(cap_stream), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<ck_tile::bf16_t> o_int(h_q.size()), o_ext(h_q.size()), o_lin(h_q.size()),
        o_gext(h_q.size()), o_gfb(h_q.size());
    d_o_internal.FromDevice(o_int.data());
    d_o_external.FromDevice(o_ext.data());
    d_o_lin.FromDevice(o_lin.data());
    d_o_graph_ext.FromDevice(o_gext.data());
    d_o_graph_fallback.FromDevice(o_gfb.data());

    const std::vector<std::size_t> m256_sample_rows{
        0, 1, 15, 16, 31, 32, 63, 64, 127, 255, 256, 383, 510, 511};
    for(const auto* cand : {&o_int, &o_ext, &o_lin, &o_gext, &o_gfb})
    {
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         *cand,
                                         h_seqstart_q,
                                         h_seqlen_k,
                                         h_block_table,
                                         pages,
                                         P,
                                         Hq,
                                         Hkv,
                                         D,
                                         Hq * D,
                                         D,
                                         Hq * D,
                                         D,
                                         args.scale_s,
                                         true,
                                         m256_sample_rows,
                                         7);
    }

    for(std::size_t i = 0; i < o_int.size(); i += 79)
    {
        const float fi   = ck_tile::type_convert<float>(o_int[i]);
        const float fe   = ck_tile::type_convert<float>(o_ext[i]);
        const float fl   = ck_tile::type_convert<float>(o_lin[i]);
        const float fge  = ck_tile::type_convert<float>(o_gext[i]);
        const float fgfb = ck_tile::type_convert<float>(o_gfb[i]);
        ASSERT_TRUE(std::isfinite(fi) && std::isfinite(fe) && std::isfinite(fl) &&
                    std::isfinite(fge) && std::isfinite(fgfb))
            << "idx=" << i << " fi=" << fi << " fe=" << fe << " fl=" << fl << " fge=" << fge
            << " fgfb=" << fgfb;
        EXPECT_EQ(fi, fe) << "idx=" << i;
        EXPECT_EQ(fi, fge) << "idx=" << i;
        EXPECT_NEAR(fi, fl, 1e-2f) << "idx=" << i;
        EXPECT_NEAR(fi, fgfb, 1e-2f) << "idx=" << i;
    }

    // Launch-contract refusals return -1 cleanly without crashing.
    auto bad_splits       = args;
    bad_splits.num_splits = 2;
    EXPECT_LT(fmha_batch_prefill(traits, bad_splits, sc), 0.0f);

    for(std::size_t bad_off : {std::size_t{2}, std::size_t{4}, std::size_t{8}})
    {
        auto misaligned_ws        = ext_args;
        misaligned_ws.o_acc_ptr   = static_cast<char*>(d_ws.GetDeviceBuffer()) + bad_off;
        EXPECT_LT(fmha_batch_prefill(traits, misaligned_ws, sc), 0.0f) << "bad_off=" << bad_off;
        misaligned_ws.o_acc_bytes = 0u;
        EXPECT_LT(fmha_batch_prefill(traits, misaligned_ws, sc), 0.0f)
            << "bad_off=" << bad_off << " o_acc_bytes=0";
    }

    auto undersized_ws        = ext_args;
    undersized_ws.o_acc_bytes = ws_bytes - 1u;
    EXPECT_LT(fmha_batch_prefill(traits, undersized_ws, sc), 0.0f);

    auto null_with_bytes        = args;
    null_with_bytes.o_acc_ptr   = nullptr;
    null_with_bytes.o_acc_bytes = ws_bytes;
    EXPECT_LT(fmha_batch_prefill(traits, null_with_bytes, sc), 0.0f);

    auto bad_gqa    = args;
    bad_gqa.nhead_q = 6;
    bad_gqa.nhead_k = 4;
    EXPECT_LT(fmha_batch_prefill(traits, bad_gqa, sc), 0.0f);

    auto unmasked_traits      = traits;
    unmasked_traits.mask_type = mask_enum::no_mask;
    auto bad_sink             = args;
    bad_sink.mask_type        = static_cast<int>(mask_enum::no_mask);
    bad_sink.sink_size        = 4;
    EXPECT_LT(fmha_batch_prefill(unmasked_traits, bad_sink, sc), 0.0f);
}

TEST(BatchPrefillCodegenApi, DispatchesFp8LinearAndVectorizedGeneratedKernels)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    const int Q = 96, K = 192, Hq = 16, Hkv = 2, D = 64, P = 64;
    const int pages = K / P;
    std::vector<ck_tile::fp8_t> h_q(static_cast<std::size_t>(Q) * Hq * D);
    std::vector<ck_tile::fp8_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
    std::vector<ck_tile::fp8_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
    for(std::size_t i = 0; i < h_q.size(); ++i)
        h_q[i] = ck_tile::type_convert<ck_tile::fp8_t>(
            0.25f * static_cast<float>(static_cast<int>(i % 3) - 1));
    for(std::size_t i = 0; i < h_k_lin.size(); ++i)
    {
        h_k_lin[i] = ck_tile::type_convert<ck_tile::fp8_t>(
            0.25f * static_cast<float>(static_cast<int>((i * 5) % 3) - 1));
        h_v_lin[i] = ck_tile::type_convert<ck_tile::fp8_t>(
            0.5f * static_cast<float>(static_cast<int>(i % 5) - 2));
    }
    const auto h_k_vec = VectorizePool(h_k_lin, pages, P, Hkv, D, true);
    const auto h_v_vec = VectorizePool(h_v_lin, pages, P, Hkv, D, false);
    const std::vector<int32_t> h_seqstart_q{0, Q};
    const std::vector<int32_t> h_seqlen_k{K};
    const std::vector<int32_t> h_bt{2, 0, 1};
    const std::vector<float> h_descales{0.75f, 1.25f, 0.5f};

    ck_tile::DeviceMem d_q(h_q.size()), d_k_lin(h_k_lin.size()), d_v_lin(h_v_lin.size()),
        d_k_vec(h_k_vec.size()), d_v_vec(h_v_vec.size()), d_o_lin(h_q.size() * 2),
        d_o_vec(h_q.size() * 2), d_sq(8), d_sk(4), d_bt(12), d_ds(12);
    d_q.ToDevice(h_q.data());
    d_k_lin.ToDevice(h_k_lin.data());
    d_v_lin.ToDevice(h_v_lin.data());
    d_k_vec.ToDevice(h_k_vec.data());
    d_v_vec.ToDevice(h_v_vec.data());
    d_sq.ToDevice(h_seqstart_q.data());
    d_sk.ToDevice(h_seqlen_k.data());
    d_bt.ToDevice(h_bt.data());
    d_ds.ToDevice(h_descales.data());

    auto run_layout = [&](bool vec, void* k_buf, void* v_buf, void* o_buf, int max_q) {
        fmha_batch_prefill_traits t{};
        t.hdim_q           = D;
        t.hdim_v           = D;
        t.data_type        = "fp8bf16";
        t.is_group_mode    = true;
        t.is_v_rowmajor    = true;
        t.mask_type        = mask_enum::mask_bottom_right;
        t.bias_type        = bias_enum::no_bias;
        t.qscale_type      = quant_scale_enum::pertensor;
        t.kv_memory_layout = vec ? ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT
                                 : ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        t.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        t.page_size        = P;

        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = k_buf;
        a.v_ptr                    = v_buf;
        a.o_ptr                    = o_buf;
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.q_descale_ptr            = static_cast<const float*>(d_ds.GetDeviceBuffer()) + 0;
        a.k_descale_ptr            = static_cast<const float*>(d_ds.GetDeviceBuffer()) + 1;
        a.v_descale_ptr            = static_cast<const float*>(d_ds.GetDeviceBuffer()) + 2;
        a.batch                    = 1;
        a.seqlen_q                 = Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = max_q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = Hq;
        a.nhead_k                  = Hkv;
        a.num_total_pages          = pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = t.kv_memory_layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = pages;
        a.scale_s                  = 0.125f;
        a.stride_q                 = Hq * D;
        a.stride_k                 = vec ? P : Hkv * D;
        a.stride_v                 = vec ? D : Hkv * D;
        a.stride_o                 = Hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = vec ? P * D : D;
        a.nhead_stride_v           = vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * Hkv * D;
        a.batch_stride_v           = P * Hkv * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;
        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        return fmha_batch_prefill(t, a, sc);
    };

    const std::vector<ck_tile::bf16_t> h_o_nan(
        h_q.size(), ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
    for(int max_q : {Q, 8192})
    {
        d_o_lin.ToDevice(h_o_nan.data());
        d_o_vec.ToDevice(h_o_nan.data());
        ASSERT_GE(run_layout(false,
                             d_k_lin.GetDeviceBuffer(),
                             d_v_lin.GetDeviceBuffer(),
                             d_o_lin.GetDeviceBuffer(),
                             max_q),
                  0.0f);
        ASSERT_GE(run_layout(true,
                             d_k_vec.GetDeviceBuffer(),
                             d_v_vec.GetDeviceBuffer(),
                             d_o_vec.GetDeviceBuffer(),
                             max_q),
                  0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        std::vector<ck_tile::bf16_t> o_lin(h_q.size()), o_vec(h_q.size());
        d_o_lin.FromDevice(o_lin.data());
        d_o_vec.FromDevice(o_vec.data());
        for(std::size_t i = 0; i < o_lin.size(); ++i)
        {
            const float fl = ck_tile::type_convert<float>(o_lin[i]);
            const float fv = ck_tile::type_convert<float>(o_vec[i]);
            ASSERT_TRUE(std::isfinite(fl) && std::isfinite(fv));
            EXPECT_EQ(fl, fv) << "max_q=" << max_q << " idx=" << i;
        }
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         o_lin,
                                         h_seqstart_q,
                                         h_seqlen_k,
                                         h_bt,
                                         pages,
                                         P,
                                         Hq,
                                         Hkv,
                                         D,
                                         Hq * D,
                                         D,
                                         Hq * D,
                                         D,
                                         0.125f,
                                         true,
                                         {},
                                         7,
                                         h_descales[0],
                                         h_descales[1],
                                         h_descales[2],
                                         ref::QuantizedP{});
    }
}

TEST(BatchPrefillCodegenApi, DispatchesRuntimeUltraLongKvSixWaySplitAndTwoDimWaveTailSplit)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    int dev     = 0;
    int raw_cus = 0;
    ASSERT_EQ(hipGetDevice(&dev), hipSuccess);
    ASSERT_EQ(hipDeviceGetAttribute(&raw_cus, hipDeviceAttributeMultiprocessorCount, dev),
              hipSuccess);
    ASSERT_GT(raw_cus, 0);
    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};

    // 1. Branch 2: Ultra-Long KV 6-Way Chunk-Outer Split (K = 98304, use_gm1 == true).
    // Odd GQA ratio keeps pack_shift == 0 and skips M256, while 1.5 * cus < base_wgs <= 3 * cus
    // skips M64 and Branch 1 so M128 ComputeRuntimeSplitPlan Branch 2 (6 splits) fires on any CU
    // count (e.g. 96-CU DPX or 256-CU SPX).
    {
        const int D     = 64;
        const int P     = 64;
        const int Hkv   = 2;
        const int ratio = ((2 * raw_cus + 15) / 16) | 1;
        const int Hq    = Hkv * ratio;
        const int Q     = 1024;
        const int K     = 98304;
        const int pages = K / P;

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D);
        for(int q = 0; q < Q; ++q)
            for(int h = 0; h < Hq; ++h)
                for(int d = 0; d < D; ++d)
                    h_q[(static_cast<std::size_t>(q) * Hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f * static_cast<float>(((q * 5 + h * 11 + d * 3) % 7) - 3));

        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
        std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
        for(int p = 0; p < pages; ++p)
            for(int t = 0; t < P; ++t)
                for(int h = 0; h < Hkv; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(p) * P + t) * Hkv + h) * D + d;
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 7 + t * 3 + h * 13 + d * 5) % 7) - 3));
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 11 + t * 5 + h * 17 + d * 7) % 9) - 4));
                    }

        const std::vector<int32_t> h_sq{0, Q};
        const std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(pages);
        for(int i = 0; i < pages; ++i)
            h_bt[i] = (i * 97 + 31) % pages;

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_lin.data());
        d_v.ToDevice(h_v_lin.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_traits t{};
        t.hdim_q           = D;
        t.hdim_v           = D;
        t.data_type        = "bf16";
        t.is_group_mode    = true;
        t.is_v_rowmajor    = true;
        t.mask_type        = mask_enum::mask_bottom_right;
        t.bias_type        = bias_enum::no_bias;
        t.qscale_type      = quant_scale_enum::no_scale;
        t.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        t.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        t.page_size        = P;

        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = 1;
        a.seqlen_q                 = Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = Hq;
        a.nhead_k                  = Hkv;
        a.num_total_pages          = pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = t.kv_memory_layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = pages;
        a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
        a.stride_q                 = Hq * D;
        a.stride_k                 = Hkv * D;
        a.stride_v                 = Hkv * D;
        a.stride_o                 = Hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = D;
        a.nhead_stride_v           = D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * Hkv * D;
        a.batch_stride_v           = P * Hkv * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;

        const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
        ASSERT_EQ(ws_bytes, ExpectedSplitWorkspaceBytes(1, Hq, D, Q, 6));
        ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         pages,
                                         P,
                                         Hq,
                                         Hkv,
                                         D,
                                         Hq * D,
                                         D,
                                         Hq * D,
                                         D,
                                         a.scale_s,
                                         true,
                                         {0, 1, 127, 128, 511, 512, 1022, 1023},
                                         7);
    }

    // 2. Branch 3: Occ=3 2D Wave-Tail Split (plan.kind == 2, MainOffsetKernel + q_row_limit > 0).
    // Choose Hq dividing slots_occ3 = (3 * cus) / 2 and num_m = slots_occ3 / Hq + 1 so
    // base_wgs = slots_occ3 + Hq (tail_q_tiles == 1, tail_rows == 128, main_q_tiles >= 6).
    {
        const int slots_occ3 = std::max((3 * raw_cus) / 2, 1);
        int Hq               = 16;
        for(int cand : {32, 24, 16, 12, 8, 6, 4, 2, 1})
        {
            if(slots_occ3 % cand == 0 && slots_occ3 / cand >= 4)
            {
                Hq = cand;
                break;
            }
        }
        const int Hkv         = (Hq % 3 == 0) ? (Hq / 3) : Hq; // ratio 3 or 1 -> pack_shift == 0
        const int main_tiles  = slots_occ3 / Hq;
        const int num_m       = main_tiles + 1;
        const int D           = 64;
        const int P           = 64;
        const int Q           = num_m * 128;
        const int K           = Q + 20480; // prefix = 20480 >= 16384, K < 98304
        const int pages       = K / P;
        const int tail_splits = std::min(slots_occ3 / Hq, std::min(6, (K / 128) / 8));
        ASSERT_GE(tail_splits, 2);

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D);
        for(int q = 0; q < Q; ++q)
            for(int h = 0; h < Hq; ++h)
                for(int d = 0; d < D; ++d)
                    h_q[(static_cast<std::size_t>(q) * Hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f * static_cast<float>(((q * 7 + h * 5 + d * 3) % 9) - 4));

        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
        std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D);
        for(int p = 0; p < pages; ++p)
            for(int t = 0; t < P; ++t)
                for(int h = 0; h < Hkv; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(p) * P + t) * Hkv + h) * D + d;
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 5 + t * 11 + h * 7 + d * 3) % 9) - 4));
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 13 + t * 3 + h * 11 + d * 5) % 11) - 5));
                    }

        const std::vector<int32_t> h_sq{0, Q};
        const std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(pages);
        for(int i = 0; i < pages; ++i)
            h_bt[i] = (i * 41 + 7) % pages;

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_lin.data());
        d_v.ToDevice(h_v_lin.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_traits t{};
        t.hdim_q           = D;
        t.hdim_v           = D;
        t.data_type        = "bf16";
        t.is_group_mode    = true;
        t.is_v_rowmajor    = true;
        t.bias_type        = bias_enum::no_bias;
        t.qscale_type      = quant_scale_enum::no_scale;
        t.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        t.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        t.page_size        = P;

        // Test both bottom-right causal (reversed LPT tile order) and unmasked no_mask (forward
        // i_tile_m0 + q_tile_off partitioning between SplitKernel and MainOffsetKernel).
        for(bool causal : {true, false})
        {
            SCOPED_TRACE(causal);
            t.mask_type = causal ? mask_enum::mask_bottom_right : mask_enum::no_mask;
            d_o.SetZero();

            fmha_batch_prefill_args a{};
            a.q_ptr                    = d_q.GetDeviceBuffer();
            a.k_ptr                    = d_k.GetDeviceBuffer();
            a.v_ptr                    = d_v.GetDeviceBuffer();
            a.o_ptr                    = d_o.GetDeviceBuffer();
            a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
            a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
            a.kv_page_indices          = d_bt.GetDeviceBuffer();
            a.batch                    = 1;
            a.seqlen_q                 = Q;
            a.seqlen_k                 = K;
            a.max_seqlen_q             = Q;
            a.hdim_q                   = D;
            a.hdim_v                   = D;
            a.nhead_q                  = Hq;
            a.nhead_k                  = Hkv;
            a.num_total_pages          = pages;
            a.page_block_size          = P;
            a.kv_memory_layout         = t.kv_memory_layout;
            a.kv_lookup_table          = t.kv_lookup_table;
            a.batch_stride_block_table = pages;
            a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
            a.stride_q                 = Hq * D;
            a.stride_k                 = Hkv * D;
            a.stride_v                 = Hkv * D;
            a.stride_o                 = Hq * D;
            a.nhead_stride_q           = D;
            a.nhead_stride_k           = D;
            a.nhead_stride_v           = D;
            a.nhead_stride_o           = D;
            a.batch_stride_k           = P * Hkv * D;
            a.batch_stride_v           = P * Hkv * D;
            a.window_size_left         = -1;
            a.window_size_right        = causal ? 0 : -1;
            a.mask_type                = static_cast<int>(t.mask_type);
            a.num_splits               = 1;

            // Workspace is sized strictly for the 128-row tail tile (not full Q), proving
            // plan.kind == 2 on both causal and no_mask.
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ASSERT_EQ(ws_bytes, ExpectedSplitWorkspaceBytes(1, Hq, D, 128, tail_splits));
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<ck_tile::bf16_t> h_o(h_q.size());
            d_o.FromDevice(h_o.data());
            VerifyPagedBatchAgainstReference(h_q,
                                             h_k_lin,
                                             h_v_lin,
                                             h_o,
                                             h_sq,
                                             h_sk,
                                             h_bt,
                                             pages,
                                             P,
                                             Hq,
                                             Hkv,
                                             D,
                                             Hq * D,
                                             D,
                                             Hq * D,
                                             D,
                                             a.scale_s,
                                             causal,
                                             {0,
                                              1,
                                              63,
                                              127,
                                              128,
                                              129,
                                              255,
                                              static_cast<std::size_t>(Q / 2),
                                              static_cast<std::size_t>(Q - 2),
                                              static_cast<std::size_t>(Q - 1)},
                                             7);
        }
    }
}

TEST(BatchPrefillCodegenApi, DispatchesStridedRank3QPackGridMode1AndConcurrentStreams)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    // 1. Multi-batch (B = 3) + 2D GQA packing (ratio = 4 -> pack_shift = 2) + strided Q heads
    //    (nhead_stride_q = D + 16 != D, exercising rank-3 TDM Q descriptor) + grid_mode == 1
    //    (B * Hkv * max_K * 2 * D * 2 = 3 * 8 * 3072 * 128 * 2 = 18 MiB >= 16 MiB, while
    //    max_K = 3072 < 4096 keeps execution on the unsplit grid_mode == 1 path).
    {
        const int B              = 3;
        const int Hkv            = 8;
        const int Hq             = 32;
        const int D              = 64;
        const int P              = 64;
        const int nhead_stride_q = D + 16; // 80 (8-element aligned, != D -> rank-3 TDM Q window)
        const int stride_q       = Hq * nhead_stride_q + 8;
        const int nhead_stride_o = D + 8;
        const int stride_o       = Hq * nhead_stride_o + 8;
        const std::vector<int32_t> h_sq{0, 20, 56, 84}; // Q_b = {20, 36, 28}, max_q = 36
        const std::vector<int32_t> h_sk{3072, 2944, 3008};
        const int total_q     = h_sq.back();
        const int max_q       = 36;
        const int max_k       = 3072;
        const int pages_per_b = max_k / P;
        const int total_pages = B * pages_per_b;

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(total_q) * stride_q,
                                         ck_tile::type_convert<ck_tile::bf16_t>(0.0f));
        for(int r = 0; r < total_q; ++r)
            for(int h = 0; h < Hq; ++h)
                for(int d = 0; d < D; ++d)
                    h_q[static_cast<std::size_t>(r) * stride_q + h * nhead_stride_q + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f * static_cast<float>(((r * 7 + h * 11 + d * 3) % 9) - 4));

        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(total_pages) * P * Hkv * D);
        std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(total_pages) * P * Hkv * D);
        for(int p = 0; p < total_pages; ++p)
            for(int t = 0; t < P; ++t)
                for(int h = 0; h < Hkv; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(p) * P + t) * Hkv + h) * D + d;
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 5 + t * 7 + h * 13 + d * 3) % 9) - 4));
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(
                            0.125f *
                            static_cast<float>(((p * 11 + t * 3 + h * 17 + d * 5) % 11) - 5));
                    }

        std::vector<int32_t> h_bt(total_pages);
        for(int i = 0; i < total_pages; ++i)
            h_bt[i] = (i * 29 + 11) % total_pages;

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_lin.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(static_cast<std::size_t>(total_q) * stride_o *
                               sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_lin.data());
        d_v.ToDevice(h_v_lin.data());
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_traits t{};
        t.hdim_q           = D;
        t.hdim_v           = D;
        t.data_type        = "bf16";
        t.is_group_mode    = true;
        t.is_v_rowmajor    = true;
        t.mask_type        = mask_enum::mask_bottom_right;
        t.bias_type        = bias_enum::no_bias;
        t.qscale_type      = quant_scale_enum::no_scale;
        t.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        t.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        t.page_size        = P;

        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = total_q;
        a.seqlen_k                 = max_k;
        a.max_seqlen_q             = max_q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = Hq;
        a.nhead_k                  = Hkv;
        a.num_total_pages          = total_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = t.kv_memory_layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = pages_per_b;
        a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
        a.stride_q                 = stride_q;
        a.stride_k                 = Hkv * D;
        a.stride_v                 = Hkv * D;
        a.stride_o                 = stride_o;
        a.nhead_stride_q           = nhead_stride_q;
        a.nhead_stride_k           = D;
        a.nhead_stride_v           = D;
        a.nhead_stride_o           = nhead_stride_o;
        a.batch_stride_k           = P * Hkv * D;
        a.batch_stride_v           = P * Hkv * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;

        ASSERT_EQ(fmha_batch_prefill_get_workspace_size(t, a), 0u);
        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_o(static_cast<std::size_t>(total_q) * stride_o);
        d_o.FromDevice(h_o.data());
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         pages_per_b,
                                         P,
                                         Hq,
                                         Hkv,
                                         D,
                                         stride_q,
                                         nhead_stride_q,
                                         stride_o,
                                         nhead_stride_o,
                                         a.scale_s,
                                         true,
                                         {},
                                         7);
    }

    // 2. Multi-stream + multi-thread concurrent runtime-split launches with o_acc_ptr == nullptr:
    //    distinct V buffers per stream catch any HBM workspace aliasing across streams/threads.
    {
        constexpr int kStreams = 4;
        const int Hq = 8, Hkv = 2, D = 64, P = 64, Q = 128, K = 8192;
        const int pages = K / P;
        const std::vector<int32_t> h_sq{0, Q};
        const std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(pages);
        std::iota(h_bt.begin(), h_bt.end(), 0);

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D);
        std::vector<ck_tile::bf16_t> h_k(static_cast<std::size_t>(pages) * P * Hkv * D);
        for(std::size_t i = 0; i < h_q.size(); ++i)
            h_q[i] = ck_tile::type_convert<ck_tile::bf16_t>(
                0.125f * static_cast<float>(static_cast<int>((i * 7) % 9) - 4));
        for(std::size_t i = 0; i < h_k.size(); ++i)
            h_k[i] = ck_tile::type_convert<ck_tile::bf16_t>(
                0.125f * static_cast<float>(static_cast<int>((i * 5) % 9) - 4));

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        std::vector<std::vector<ck_tile::bf16_t>> h_vs(kStreams);
        std::vector<std::unique_ptr<ck_tile::DeviceMem>> d_vs(kStreams), d_os(kStreams);
        std::vector<hipStream_t> streams(kStreams, nullptr);
        for(int s = 0; s < kStreams; ++s)
        {
            ASSERT_EQ(hipStreamCreateWithFlags(&streams[s], hipStreamNonBlocking), hipSuccess);
            h_vs[s].resize(h_k.size());
            const float bias = 0.25f * static_cast<float>(s + 1);
            for(std::size_t i = 0; i < h_k.size(); ++i)
                h_vs[s][i] = ck_tile::type_convert<ck_tile::bf16_t>(
                    bias + 0.125f * static_cast<float>(static_cast<int>((i * 11 + s * 3) % 7) - 3));
            d_vs[s] = std::make_unique<ck_tile::DeviceMem>(h_k.size() * sizeof(ck_tile::bf16_t));
            d_os[s] = std::make_unique<ck_tile::DeviceMem>(h_q.size() * sizeof(ck_tile::bf16_t));
            d_vs[s]->ToDevice(h_vs[s].data());
        }

        fmha_batch_prefill_traits t{};
        t.hdim_q           = D;
        t.hdim_v           = D;
        t.data_type        = "bf16";
        t.is_group_mode    = true;
        t.is_v_rowmajor    = true;
        t.mask_type        = mask_enum::mask_bottom_right;
        t.bias_type        = bias_enum::no_bias;
        t.qscale_type      = quant_scale_enum::no_scale;
        t.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        t.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        t.page_size        = P;

        std::vector<float> times(kStreams, -1.0f);
        std::vector<std::thread> workers;
        for(int s = 0; s < kStreams; ++s)
        {
            workers.emplace_back([&, s]() {
                fmha_batch_prefill_args a{};
                a.q_ptr                    = d_q.GetDeviceBuffer();
                a.k_ptr                    = d_k.GetDeviceBuffer();
                a.v_ptr                    = d_vs[s]->GetDeviceBuffer();
                a.o_ptr                    = d_os[s]->GetDeviceBuffer();
                a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
                a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
                a.kv_page_indices          = d_bt.GetDeviceBuffer();
                a.batch                    = 1;
                a.seqlen_q                 = Q;
                a.seqlen_k                 = K;
                a.max_seqlen_q             = Q;
                a.hdim_q                   = D;
                a.hdim_v                   = D;
                a.nhead_q                  = Hq;
                a.nhead_k                  = Hkv;
                a.num_total_pages          = pages;
                a.page_block_size          = P;
                a.kv_memory_layout         = t.kv_memory_layout;
                a.kv_lookup_table          = t.kv_lookup_table;
                a.batch_stride_block_table = pages;
                a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
                a.stride_q                 = Hq * D;
                a.stride_k                 = Hkv * D;
                a.stride_v                 = Hkv * D;
                a.stride_o                 = Hq * D;
                a.nhead_stride_q           = D;
                a.nhead_stride_k           = D;
                a.nhead_stride_v           = D;
                a.nhead_stride_o           = D;
                a.batch_stride_k           = P * Hkv * D;
                a.batch_stride_v           = P * Hkv * D;
                a.window_size_left         = -1;
                a.window_size_right        = 0;
                a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
                a.num_splits               = 1;
                a.o_acc_ptr                = nullptr;
                const ck_tile::stream_config sc_s{streams[s], false, 0, 0, 1};
                float last = -1.0f;
                for(int rep = 0; rep < 3; ++rep)
                    last = fmha_batch_prefill(t, a, sc_s);
                times[s] = last;
            });
        }
        for(auto& th : workers)
            th.join();
        for(int s = 0; s < kStreams; ++s)
        {
            ASSERT_GE(times[s], 0.0f) << "stream=" << s;
            ASSERT_EQ(hipStreamSynchronize(streams[s]), hipSuccess);
            ASSERT_EQ(hipStreamDestroy(streams[s]), hipSuccess);
            std::vector<ck_tile::bf16_t> h_o(h_q.size());
            d_os[s]->FromDevice(h_o.data());
            VerifyPagedBatchAgainstReference(h_q,
                                             h_k,
                                             h_vs[s],
                                             h_o,
                                             h_sq,
                                             h_sk,
                                             h_bt,
                                             pages,
                                             P,
                                             Hq,
                                             Hkv,
                                             D,
                                             Hq * D,
                                             D,
                                             Hq * D,
                                             D,
                                             1.0f / std::sqrt(static_cast<float>(D)),
                                             true,
                                             {0, 1, 63, 127},
                                             7);
        }
    }
}

// Custom EpiloguePipeline_ wrapper that scales output by 2.0f: verifies kUseAsyncLdsOStore does
// not bypass non-default epilogues on 16-byte-aligned outputs (M-10c).
template <typename Problem>
struct ScaleTwoEpilogue
{
    using Base      = ck_tile::Default2DEpilogue<Problem>;
    using ODataType = typename Base::ODataType;
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return Base::GetSmemSize(); }

    template <typename ODramWindow, typename OAccTile>
    CK_TILE_DEVICE auto
    operator()(ODramWindow& o_dram_window, const OAccTile& o_acc_tile, void* smem) const
    {
        auto scaled = o_acc_tile;
        ck_tile::tile_elementwise_inout([](auto& x) { x *= 2.0f; }, scaled);
        return Base{}(o_dram_window, scaled, smem);
    }
};

TEST(BatchPrefillCodegenApi, CustomEpilogueIsPreservedOnAlignedOutput)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    using TypeConfig = FmhaFwdTypeConfig<FmhaFwdBf16>;
    using Shape      = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, 64, 32, 64>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              true,
                                              false>;
    using Traits     = ck_tile::TileFmhaBatchPrefillTraits<
            true,
            true,
            false,
            false,
            false,
            ck_tile::BlockAttentionBiasEnum::NO_BIAS,
            false,
            false,
            false,
            ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
            1,
            false,
            false,
            64,
            ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
            ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
            ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
    using Problem = ck_tile::BlockFmhaBatchPrefillPipelineProblem<
        typename TypeConfig::QDataType,
        typename TypeConfig::KDataType,
        typename TypeConfig::VDataType,
        typename TypeConfig::SaccDataType,
        typename TypeConfig::SMPLComputeDataType,
        typename TypeConfig::BiasDataType,
        typename TypeConfig::RandValOutputDataType,
        typename TypeConfig::LSEDataType,
        typename TypeConfig::PDataType,
        typename TypeConfig::OaccDataType,
        typename TypeConfig::ODataType,
        Shape,
        true,
        ck_tile::ComposedAttention<0u, CK_TILE_FMHA_FWD_FAST_EXP2>,
        ck_tile::SimplifiedGenericAttentionMask<false>,
        false,
        64,
        Traits>;
    using Pipeline        = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<Problem>;
    using EpilogueProblem = ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>;
    using DefaultKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline,
                                                     ck_tile::Default2DEpilogue<EpilogueProblem>>;
    using CustomKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, ScaleTwoEpilogue<EpilogueProblem>>;

    const int Q = 64, K = 64, D = 64, P = 64;
    std::vector<ck_tile::bf16_t> h_q(Q * D, ck_tile::type_convert<ck_tile::bf16_t>(0.25f));
    std::vector<ck_tile::bf16_t> h_k(K * D, ck_tile::type_convert<ck_tile::bf16_t>(0.25f));
    std::vector<ck_tile::bf16_t> h_v(K * D, ck_tile::type_convert<ck_tile::bf16_t>(0.75f));
    const std::vector<int32_t> seqstart_q{0, Q};
    const std::vector<int32_t> seqlen_k{K};
    const std::vector<int32_t> bt{0};

    ck_tile::DeviceMem d_q(h_q.size() * 2), d_k(h_k.size() * 2), d_v(h_v.size() * 2);
    ck_tile::DeviceMem d_o1(h_q.size() * 2), d_o2(h_q.size() * 2);
    ck_tile::DeviceMem d_sq(8), d_sk(4), d_bt(4);
    d_q.ToDevice(h_q.data());
    d_k.ToDevice(h_k.data());
    d_v.ToDevice(h_v.data());
    d_sq.ToDevice(seqstart_q.data());
    d_sk.ToDevice(seqlen_k.data());
    d_bt.ToDevice(bt.data());

    fmha_batch_prefill_args a{};
    a.q_ptr                    = d_q.GetDeviceBuffer();
    a.k_ptr                    = d_k.GetDeviceBuffer();
    a.v_ptr                    = d_v.GetDeviceBuffer();
    a.o_ptr                    = d_o1.GetDeviceBuffer();
    a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
    a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
    a.kv_page_indices          = d_bt.GetDeviceBuffer();
    a.batch                    = 1;
    a.seqlen_q                 = Q;
    a.seqlen_k                 = K;
    a.max_seqlen_q             = Q;
    a.hdim_q                   = D;
    a.hdim_v                   = D;
    a.nhead_q                  = 1;
    a.nhead_k                  = 1;
    a.num_total_pages          = 1;
    a.page_block_size          = P;
    a.kv_memory_layout         = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    a.kv_lookup_table          = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    a.batch_stride_block_table = 1;
    a.scale_s                  = 0.125f;
    a.stride_q                 = D;
    a.stride_k                 = D;
    a.stride_v                 = D;
    a.stride_o                 = D;
    a.nhead_stride_q           = D;
    a.nhead_stride_k           = D;
    a.nhead_stride_v           = D;
    a.nhead_stride_o           = D;
    a.batch_stride_k           = P * D;
    a.batch_stride_v           = P * D;
    a.mask_type                = static_cast<int>(mask_enum::no_mask);

    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(d_o2.GetDeviceBuffer()) % 16, 0u);
    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
    {
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<DefaultKernel>(a);
        ck_tile::launch_kernel(sc, DefaultKernel::MakeCheckedKernel(kargs, grids));
    }
    a.o_ptr = d_o2.GetDeviceBuffer();
    {
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<CustomKernel>(a);
        ck_tile::launch_kernel(sc, CustomKernel::MakeCheckedKernel(kargs, grids));
    }
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<ck_tile::bf16_t> o1(h_q.size()), o2(h_q.size());
    d_o1.FromDevice(o1.data());
    d_o2.FromDevice(o2.data());
    for(int i = 0; i < Q * D; i += 17)
    {
        EXPECT_NEAR(
            ck_tile::type_convert<float>(o2[i]), 2.0f * ck_tile::type_convert<float>(o1[i]), 1e-2f);
    }
}

TEST(BatchPrefillCodegenApi, RuntimeSplitAndMergeCheckLaunchContracts)
{
    int dev_cnt = 0;
    if(hipGetDeviceCount(&dev_cnt) == hipSuccess && dev_cnt > 0 &&
       ck_tile::get_device_name() != "gfx1250")
    {
        GTEST_SKIP() << "Non-gfx1250 GPU present; non-gfx1250 refusal applies first";
    }

    using TypeConfig = FmhaFwdTypeConfig<FmhaFwdBf16>;
    using Shape      = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, 64, 32, 64>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              true,
                                              false>;
    using Traits     = ck_tile::TileFmhaBatchPrefillTraits<
            true,
            true,
            false,
            false,
            false,
            ck_tile::BlockAttentionBiasEnum::NO_BIAS,
            false,
            false,
            false,
            ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
            1,
            false,
            false,
            64,
            ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
            ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
            ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
    using Problem = ck_tile::BlockFmhaBatchPrefillPipelineProblem<
        typename TypeConfig::QDataType,
        typename TypeConfig::KDataType,
        typename TypeConfig::VDataType,
        typename TypeConfig::SaccDataType,
        typename TypeConfig::SMPLComputeDataType,
        typename TypeConfig::BiasDataType,
        typename TypeConfig::RandValOutputDataType,
        typename TypeConfig::LSEDataType,
        typename TypeConfig::PDataType,
        typename TypeConfig::OaccDataType,
        typename TypeConfig::ODataType,
        Shape,
        true,
        ck_tile::ComposedAttention<0u, CK_TILE_FMHA_FWD_FAST_EXP2>,
        ck_tile::SimplifiedGenericAttentionMask<true>,
        false,
        64,
        Traits>;
    using Pipeline = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<Problem>;
    using Epilogue = ck_tile::Default2DEpilogue<
        ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>>;
    using BaseKernel = ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, Epilogue>;
    using OffsetKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, Epilogue, 1, 0, true, false>;
    using SplitKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, Epilogue, 1, 0, false, true>;
    using MergeNKernel   = ck_tile::FmhaBatchPrefillSplitMergeNKernel<ck_tile::bf16_t, 64>;
    using MergeNKernelR2 = ck_tile::FmhaBatchPrefillSplitMergeNKernel<ck_tile::bf16_t, 64, 2>;

    auto fake = [](std::uintptr_t addr) { return reinterpret_cast<void*>(addr); };
    fmha_batch_prefill_args a{};
    a.q_ptr                    = fake(0x10000);
    a.k_ptr                    = fake(0x20000);
    a.v_ptr                    = fake(0x30000);
    a.o_ptr                    = fake(0x40000);
    a.seqstart_q_ptr           = fake(0x50000);
    a.seqlen_k_ptr             = fake(0x60000);
    a.kv_page_indices          = fake(0x70000);
    a.batch                    = 1;
    a.seqlen_q                 = 128;
    a.seqlen_k                 = 4096;
    a.max_seqlen_q             = 128;
    a.hdim_q                   = 64;
    a.hdim_v                   = 64;
    a.nhead_q                  = 8;
    a.nhead_k                  = 2;
    a.num_total_pages          = 64;
    a.page_block_size          = 64;
    a.kv_memory_layout         = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    a.kv_lookup_table          = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    a.batch_stride_block_table = 64;
    a.scale_s                  = 0.125f;
    a.stride_q                 = 512;
    a.stride_k                 = 128;
    a.stride_v                 = 128;
    a.stride_o                 = 512;
    a.nhead_stride_q           = 64;
    a.nhead_stride_k           = 64;
    a.nhead_stride_v           = 64;
    a.nhead_stride_o           = 64;
    a.batch_stride_k           = 64 * 128;
    a.batch_stride_v           = 64 * 128;
    a.window_size_left         = -1;
    a.window_size_right        = 0;
    a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);

    auto [base_k, base_g] = fmha_batch_prefill_create_kargs_and_grids<BaseKernel>(a);
    const auto smem       = BaseKernel::GetLaunchDynamicSmemSize();
    EXPECT_NE(static_cast<uint32_t>(base_k.seqlen_q) & 0xFFFF0000u, 0u);
    (void)BaseKernel::GridSize(1, 8, 128, 64, base_k);
    EXPECT_EQ(base_k.seqlen_q, -1);

    typename OffsetKernel::Kargs off_ok{base_k, 2};
    EXPECT_NO_THROW(OffsetKernel::CheckLaunch(off_ok, smem, 8));
    typename OffsetKernel::Kargs off_bad{base_k, -1};
    EXPECT_THROW(OffsetKernel::CheckLaunch(off_bad, smem, 8), std::invalid_argument);

    typename SplitKernel::Kargs sp_ok{base_k,
                                      static_cast<float*>(fake(0x80000)),
                                      static_cast<float*>(fake(0x90000)),
                                      4,
                                      128,
                                      0,
                                      512,
                                      64,
                                      65536,
                                      128,
                                      1024};
    EXPECT_NO_THROW(SplitKernel::CheckLaunch(sp_ok, smem, 8));
    auto sp_null            = sp_ok;
    sp_null.partial_lse_ptr = nullptr;
    EXPECT_THROW(SplitKernel::CheckLaunch(sp_null, smem, 8), std::invalid_argument);
    auto sp_swa             = sp_ok;
    sp_swa.window_size_left = 128;
    EXPECT_THROW(SplitKernel::CheckLaunch(sp_swa, smem, 8), std::invalid_argument);

    typename MergeNKernel::Kargs mk_ok{static_cast<const float*>(fake(0x80000)),
                                       static_cast<const float*>(fake(0x90000)),
                                       fake(0x40000),
                                       static_cast<const index_t*>(fake(0x50000)),
                                       8,
                                       4,
                                       128,
                                       0,
                                       512,
                                       64,
                                       65536,
                                       128,
                                       1024,
                                       512,
                                       64};
    EXPECT_NO_THROW(MergeNKernel::CheckLaunch(mk_ok, 1, 128));
    EXPECT_THROW(MergeNKernel::CheckLaunch(mk_ok, 1, 256),
                 std::invalid_argument); // ws_seq_stride < merge_rows
    auto mk_bad_head           = mk_ok;
    mk_bad_head.nhead_stride_o = 32;
    EXPECT_THROW(MergeNKernel::CheckLaunch(mk_bad_head, 1, 128), std::invalid_argument);
    EXPECT_THROW(MergeNKernel::CheckLaunch(mk_ok, 65536, 128), std::invalid_argument);
    typename MergeNKernelR2::Kargs mk_r2{mk_ok.partial_o,
                                         mk_ok.lse,
                                         mk_ok.o_ptr,
                                         mk_ok.seqstart_q,
                                         mk_ok.nhead,
                                         mk_ok.num_splits,
                                         mk_ok.ws_seq_stride,
                                         mk_ok.q_row_limit,
                                         mk_ok.stride_o_acc,
                                         mk_ok.nhead_stride_o_acc,
                                         mk_ok.split_stride_o_acc,
                                         mk_ok.nhead_stride_lse_acc,
                                         mk_ok.split_stride_lse_acc,
                                         mk_ok.stride_o,
                                         mk_ok.nhead_stride_o};
    EXPECT_NO_THROW(MergeNKernelR2::CheckLaunch(mk_r2, 1, 128));
    EXPECT_THROW(MergeNKernelR2::CheckLaunch(mk_r2, 65536, 128), std::invalid_argument);
    auto mk_big_q          = mk_ok;
    mk_big_q.ws_seq_stride = 65536 * 8;
    EXPECT_THROW(MergeNKernel::CheckLaunch(mk_big_q, 1, 65536 * 8), std::invalid_argument);
    auto mk_r2_big_q          = mk_r2;
    mk_r2_big_q.ws_seq_stride = 65536 * 8;
    EXPECT_NO_THROW(MergeNKernelR2::CheckLaunch(mk_r2_big_q, 1, 65536 * 8));
    mk_r2_big_q.ws_seq_stride = 65536 * 16;
    EXPECT_THROW(MergeNKernelR2::CheckLaunch(mk_r2_big_q, 1, 65536 * 16), std::invalid_argument);

    // F23 / F4 / F24: unsplit multi-head nhead_stride_o refusal, non-divisible GQA ratio refusal,
    // negative batch / max_seqlen_q refusal, untagged MakeKargs workspace agreement (F3), and
    // pre-allocation CheckLaunch validation before AcquireFmhaBatchPrefillSplitWorkspace (F3).
    auto k_bad_nho           = base_k;
    k_bad_nho.nhead_stride_o = 0;
    EXPECT_THROW(BaseKernel::CheckLaunch(k_bad_nho, smem, 8), std::invalid_argument);
    auto k_bad_ratio           = base_k;
    k_bad_ratio.nhead_ratio_qk = 3; // 8 % 3 != 0
    EXPECT_THROW(BaseKernel::CheckLaunch(k_bad_ratio, smem, 8), std::invalid_argument);

    auto a_neg_b  = a;
    a_neg_b.batch = -1;
    auto [kb, gb] = fmha_batch_prefill_create_kargs_and_grids<BaseKernel>(a_neg_b);
    EXPECT_THROW((void)BaseKernel::MakeCheckedKernel(kb, gb), std::invalid_argument);
    auto a_neg_q         = a;
    a_neg_q.max_seqlen_q = -1;
    auto [kq, gq]        = fmha_batch_prefill_create_kargs_and_grids<BaseKernel>(a_neg_q);
    EXPECT_THROW((void)BaseKernel::MakeCheckedKernel(kq, gq), std::invalid_argument);
    EXPECT_THROW((void)BaseKernel::MakeCheckedKernel(base_k, dim3(0u, 1u, 1u)),
                 std::invalid_argument);
    EXPECT_THROW((void)BaseKernel::MakeCheckedKernel(base_k, dim3(1u, 0u, 1u)),
                 std::invalid_argument);
    EXPECT_THROW((void)BaseKernel::MakeCheckedKernel(base_k, dim3(1u, 1u, 0u)),
                 std::invalid_argument);

    if(dev_cnt > 0)
    {
        const auto t_neg =
            MakeBpTraits(64,
                         "bf16",
                         64,
                         ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_enum::mask_bottom_right);
        const ck_tile::stream_config sc_chk{nullptr, false, 0, 0, 1};
        EXPECT_LT(fmha_batch_prefill(t_neg, a_neg_b, sc_chk), 0.0f);
        EXPECT_LT(fmha_batch_prefill(t_neg, a_neg_q, sc_chk), 0.0f);
        EXPECT_EQ(fmha_batch_prefill_get_workspace_size(t_neg, a_neg_b), 0u);
        EXPECT_EQ(fmha_batch_prefill_get_workspace_size(t_neg, a_neg_q), 0u);
        auto a_zero_b  = a;
        a_zero_b.batch = 0;
        EXPECT_LT(fmha_batch_prefill(t_neg, a_zero_b, sc_chk), 0.0f);
        auto a_zero_q         = a;
        a_zero_q.max_seqlen_q = 0;
        EXPECT_LT(fmha_batch_prefill(t_neg, a_zero_q, sc_chk), 0.0f);

        // Untagged MakeKargs must agree with tagged GridSize on runtime-split workspace & decision.
        auto a_untagged         = a;
        a_untagged.batch        = 20;
        a_untagged.nhead_q      = 16;
        a_untagged.nhead_k      = 2;
        a_untagged.max_seqlen_q = 32;
        a_untagged.seqlen_k     = 8192;
        a_untagged.stride_q     = 16 * 64;
        a_untagged.stride_o     = 16 * 64;
        auto [k_tagged, _gt]    = fmha_batch_prefill_create_kargs_and_grids<BaseKernel>(a_untagged);
        auto k_untagged         = k_tagged;
        (void)BaseKernel::GridSize(20, 16, 32, 64, k_untagged);
        ASSERT_EQ(k_untagged.seqlen_q, -1);
        EXPECT_EQ(BaseKernel::ShouldLaunchRuntimeSplit(k_untagged, 20, 32, 8192),
                  BaseKernel::ShouldLaunchRuntimeSplit(k_tagged, 20, 32, 8192));
        EXPECT_EQ(BaseKernel::GetRuntimeSplitWorkspaceBytes(k_untagged, 20, 32, 8192),
                  BaseKernel::GetRuntimeSplitWorkspaceBytes(k_tagged, 20, 32, 8192));

        // Invalid q_ptr on runtime split with o_acc_ptr == nullptr must throw before workspace
        // allocation.
        auto k_bad_split  = k_tagged;
        k_bad_split.q_ptr = nullptr;
        EXPECT_THROW((void)BaseKernel::LaunchRuntimeSplitEntry(sc_chk, k_bad_split, 20, 32, 8192),
                     std::invalid_argument);
    }
}

__global__ __launch_bounds__(128, 4) void LdsWriteQDirectCopyContractKernel(
    const uint32_t* __restrict__ global_in,
    uint32_t* __restrict__ global_out,
    uint32_t* __restrict__ step2_errors,
    int iters)
{
    constexpr uint32_t kLeadElems = 16u;
    alignas(64) __shared__ uint32_t smem[kLeadElems + 2048u + 16u];
    const uint32_t tid        = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave       = tid / 32u;
    const uint32_t lane       = tid % 32u;
    const uint32_t wg_elems   = 2048u;
    const uint32_t lds_base   = static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(smem));
    const uint32_t stage_base = lds_base + kLeadElems * static_cast<uint32_t>(sizeof(uint32_t));
    if(tid < kLeadElems)
        smem[tid] = 0xa5a5a5a5u;
    __syncthreads();

    for(int it = 0; it < iters; ++it)
    {
        uint32_t* iter_out =
            global_out + (static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(iters) +
                          static_cast<std::size_t>(it)) *
                             wg_elems;
        // 1. DS stores of wave-owned 512-dword region -> value-preserving flush -> async global
        // store from LDS. Keep low 18 bits of base_val zero so a clobbering ds_or_b32 %1, %1 at
        // non-zero stage_base + wave * 2048 unconditionally flips bits on every wave 0..3.
        const uint32_t base_val = ((static_cast<uint32_t>(it + 1) * 0x9e37u) ^ (blockIdx.x * 131u))
                                  << 18u;
        for(uint32_t s = 0; s < 4u; ++s)
        {
            const uint32_t elem          = wave * 512u + (s * 32u + lane) * 4u;
            smem[kLeadElems + elem + 0u] = base_val ^ elem;
            smem[kLeadElems + elem + 1u] = base_val ^ (elem + 1u);
            smem[kLeadElems + elem + 2u] = base_val ^ (elem + 2u);
            smem[kLeadElems + elem + 3u] = base_val ^ (elem + 3u);
        }
        ck_tile::s_wait_dscnt<0>();
        ck_tile::lds_flush(smem + kLeadElems + wave * 512u);

        uint32_t goff[4];
        uint32_t laddr[4];
        for(uint32_t s = 0; s < 4u; ++s)
        {
            const uint32_t elem = wave * 512u + (s * 32u + lane) * 4u;
            goff[s]             = elem * static_cast<uint32_t>(sizeof(uint32_t));
            laddr[s]            = stage_base + elem * static_cast<uint32_t>(sizeof(uint32_t));
        }
        ck_tile::amd_async_global_store_from_lds_b128_x4(iter_out, goff, laddr);
        ck_tile::amd_async_global_store_from_lds_wait();

        // 2. DS write to metadata slot -> dedicated scratch flush -> async global load to LDS.
        constexpr uint32_t kMetaBase = kLeadElems + 2048u;
        if(wave == 0u && lane < 4u)
            smem[kMetaBase + lane] = 0xffffffffu;
        ck_tile::s_wait_dscnt<0>();
        ck_tile::amd_gfx1250_lds_flush_scratch_direct_copy(
            lds_base + (kMetaBase + 8u + wave) * static_cast<uint32_t>(sizeof(uint32_t)));
        if(wave == 0u && lane < 4u)
        {
            ck_tile::amd_async_global_load_to_lds<int32_t, 1>(
                reinterpret_cast<CK_TILE_LDS_ADDR int32_t*>(smem + kMetaBase + lane),
                reinterpret_cast<const CK_TILE_GLOBAL_ADDR int32_t*>(global_in),
                static_cast<ck_tile::index_t>(lane),
                true);
        }
        ck_tile::fmha_page_tile_wait_page_id_dma();
        __syncthreads();
        if(smem[kMetaBase + (tid & 3u)] != global_in[tid & 3u] ||
           (tid < kLeadElems && smem[tid] != 0xa5a5a5a5u))
            atomicAdd(step2_errors, 1u);
        __syncthreads();
    }
}

TEST(BatchPrefillCodegenApi, Gfx1250LdsWriteQFlushHelpersPreserveStagedAndAsyncData)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    constexpr std::size_t kWgs   = 64;
    constexpr std::size_t kElems = 2048;
    constexpr int kIters         = 16;
    const std::vector<uint32_t> h_in{0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff00u};
    std::vector<uint32_t> h_out(kWgs * static_cast<std::size_t>(kIters) * kElems, 0u);
    ck_tile::DeviceMem d_in(h_in.size() * sizeof(uint32_t));
    ck_tile::DeviceMem d_out(h_out.size() * sizeof(uint32_t));
    ck_tile::DeviceMem d_err(sizeof(uint32_t));
    d_in.ToDevice(h_in.data());
    d_out.SetZero();
    d_err.SetZero();

    LdsWriteQDirectCopyContractKernel<<<dim3(kWgs), dim3(128)>>>(
        static_cast<const uint32_t*>(d_in.GetDeviceBuffer()),
        static_cast<uint32_t*>(d_out.GetDeviceBuffer()),
        static_cast<uint32_t*>(d_err.GetDeviceBuffer()),
        kIters);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    uint32_t step2_err = 0u;
    d_err.FromDevice(&step2_err);
    ASSERT_EQ(step2_err, 0u);

    d_out.FromDevice(h_out.data());
    for(std::size_t wg = 0; wg < kWgs; ++wg)
    {
        for(int it = 0; it < kIters; ++it)
        {
            const uint32_t base_val =
                ((static_cast<uint32_t>(it + 1) * 0x9e37u) ^ (static_cast<uint32_t>(wg) * 131u))
                << 18u;
            const std::size_t slice =
                (wg * static_cast<std::size_t>(kIters) + static_cast<std::size_t>(it)) * kElems;
            for(std::size_t e = 0; e < kElems; ++e)
                ASSERT_EQ(h_out[slice + e], base_val ^ static_cast<uint32_t>(e))
                    << "wg=" << wg << " it=" << it << " elem=" << e;
        }
    }
}

TEST(BatchPrefillCodegenApi, DispatchesGeneratedD128Fp16NoMaskPagesSglangAndModifiers)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};

    // 1. D128 BF16 & FP16 across no_mask (both unsplit and runtime Small-Grid Split) and
    //    mask_bottom_right.
    {
        const int B = 2, Hq = 4, Hkv = 2, D = 128, P = 64;
        const std::vector<int32_t> seqstart_q{0, 67, 200};
        const int total_q = seqstart_q.back();
        const int max_q   = 133;
        const std::vector<int32_t> seqlen_k{4300, 4480};
        const int max_k     = 4480;
        const int bt_stride = (max_k + P - 1) / P;
        const int num_pages = B * bt_stride;
        std::vector<int32_t> bt(num_pages);
        std::iota(bt.begin(), bt.end(), 0);

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(total_q) * Hq * D);
        std::vector<ck_tile::bf16_t> h_k(static_cast<std::size_t>(num_pages) * P * Hkv * D);
        std::vector<ck_tile::bf16_t> h_v(h_k.size());
        std::mt19937 rng128(20261208u);
        std::uniform_real_distribution<float> dist_qk(-0.5f, 0.5f);
        std::uniform_real_distribution<float> dist_v(-1.0f, 1.0f);
        for(std::size_t i = 0; i < h_q.size(); ++i)
            h_q[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist_qk(rng128));
        for(std::size_t i = 0; i < h_k.size(); ++i)
        {
            h_k[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist_qk(rng128));
            h_v[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist_v(rng128));
        }
        const auto h_k_vec = VectorizePool(h_k, num_pages, P, Hkv, D, true);
        const auto h_v_vec = VectorizePool(h_v, num_pages, P, Hkv, D, false);

        ck_tile::DeviceMem d_q(h_q.size() * 2), d_k_lin(h_k.size() * 2), d_v_lin(h_v.size() * 2);
        ck_tile::DeviceMem d_k_vec(h_k.size() * 2), d_v_vec(h_v.size() * 2);
        ck_tile::DeviceMem d_o(h_q.size() * 2), d_sq(seqstart_q.size() * 4),
            d_sk(seqlen_k.size() * 4), d_bt(bt.size() * 4);
        d_q.ToDevice(h_q.data());
        d_k_lin.ToDevice(h_k.data());
        d_v_lin.ToDevice(h_v.data());
        d_k_vec.ToDevice(h_k_vec.data());
        d_v_vec.ToDevice(h_v_vec.data());
        d_sq.ToDevice(seqstart_q.data());
        d_sk.ToDevice(seqlen_k.data());
        d_bt.ToDevice(bt.data());

        for(bool vec_kv : {false, true})
        {
            for(bool causal : {false, true})
            {
                for(int run_max_k : {384, max_k})
                {
                    const std::vector<int32_t> cur_sk =
                        (run_max_k == max_k) ? seqlen_k : std::vector<int32_t>{320, 384};
                    d_sk.ToDevice(cur_sk.data());
                    d_o.SetZero();
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        vec_kv ? ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT
                               : ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                        causal ? mask_enum::mask_bottom_right : mask_enum::no_mask);
                    fmha_batch_prefill_args a{};
                    a.q_ptr = d_q.GetDeviceBuffer();
                    a.k_ptr = vec_kv ? d_k_vec.GetDeviceBuffer() : d_k_lin.GetDeviceBuffer();
                    a.v_ptr = vec_kv ? d_v_vec.GetDeviceBuffer() : d_v_lin.GetDeviceBuffer();
                    a.o_ptr = d_o.GetDeviceBuffer();
                    a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
                    a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
                    a.kv_page_indices          = d_bt.GetDeviceBuffer();
                    a.batch                    = B;
                    a.max_seqlen_q             = max_q;
                    a.seqlen_k                 = run_max_k;
                    a.hdim_q                   = D;
                    a.hdim_v                   = D;
                    a.nhead_q                  = Hq;
                    a.nhead_k                  = Hkv;
                    a.num_total_pages          = num_pages;
                    a.page_block_size          = P;
                    a.kv_memory_layout         = t.kv_memory_layout;
                    a.kv_lookup_table          = t.kv_lookup_table;
                    a.batch_stride_block_table = bt_stride;
                    a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
                    a.stride_q                 = Hq * D;
                    a.stride_k                 = Hkv * D;
                    a.stride_v                 = Hkv * D;
                    a.stride_o                 = Hq * D;
                    a.nhead_stride_q           = D;
                    a.nhead_stride_k           = vec_kv ? P * D : D;
                    a.nhead_stride_v           = vec_kv ? P * D : D;
                    a.nhead_stride_o           = D;
                    a.batch_stride_k           = P * Hkv * D;
                    a.batch_stride_v           = P * Hkv * D;
                    a.window_size_left         = -1;
                    a.window_size_right        = causal ? 0 : -1;
                    a.mask_type                = static_cast<int>(t.mask_type);

                    const std::size_t ws = fmha_batch_prefill_get_workspace_size(t, a);
                    if(run_max_k < 4096)
                        EXPECT_EQ(ws, 0u);
                    else
                        EXPECT_GT(ws, 0u);
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    d_o.FromDevice(h_o.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     cur_sk,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     causal,
                                                     {0, 1, 31, 66, 127, 132});
                }
            }
        }
        d_sk.ToDevice(seqlen_k.data());

        // FP16 D128 linear no_mask & mask_bottom_right via generated fmha_batch_prefill API.
        std::vector<ck_tile::half_t> h_q16(h_q.size()), h_k16(h_k.size()), h_v16(h_v.size());
        for(std::size_t i = 0; i < h_q.size(); ++i)
            h_q16[i] = ck_tile::type_convert<ck_tile::half_t>(ck_tile::type_convert<float>(h_q[i]));
        for(std::size_t i = 0; i < h_k.size(); ++i)
        {
            h_k16[i] = ck_tile::type_convert<ck_tile::half_t>(ck_tile::type_convert<float>(h_k[i]));
            h_v16[i] = ck_tile::type_convert<ck_tile::half_t>(ck_tile::type_convert<float>(h_v[i]));
        }
        ck_tile::DeviceMem d_q16(h_q16.size() * 2), d_k16(h_k16.size() * 2),
            d_v16(h_v16.size() * 2), d_o16(h_q16.size() * 2);
        d_q16.ToDevice(h_q16.data());
        d_k16.ToDevice(h_k16.data());
        d_v16.ToDevice(h_v16.data());
        for(bool causal : {false, true})
        {
            d_o16.SetZero();
            const auto t16 =
                MakeBpTraits(D,
                             "fp16",
                             P,
                             ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                             ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                             causal ? mask_enum::mask_bottom_right : mask_enum::no_mask);
            fmha_batch_prefill_args a16{};
            a16.q_ptr                    = d_q16.GetDeviceBuffer();
            a16.k_ptr                    = d_k16.GetDeviceBuffer();
            a16.v_ptr                    = d_v16.GetDeviceBuffer();
            a16.o_ptr                    = d_o16.GetDeviceBuffer();
            a16.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
            a16.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
            a16.kv_page_indices          = d_bt.GetDeviceBuffer();
            a16.batch                    = B;
            a16.max_seqlen_q             = max_q;
            a16.seqlen_k                 = max_k;
            a16.hdim_q                   = D;
            a16.hdim_v                   = D;
            a16.nhead_q                  = Hq;
            a16.nhead_k                  = Hkv;
            a16.num_total_pages          = num_pages;
            a16.page_block_size          = P;
            a16.kv_memory_layout         = t16.kv_memory_layout;
            a16.kv_lookup_table          = t16.kv_lookup_table;
            a16.batch_stride_block_table = bt_stride;
            a16.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
            a16.stride_q                 = Hq * D;
            a16.stride_k                 = Hkv * D;
            a16.stride_v                 = Hkv * D;
            a16.stride_o                 = Hq * D;
            a16.nhead_stride_q           = D;
            a16.nhead_stride_k           = D;
            a16.nhead_stride_v           = D;
            a16.nhead_stride_o           = D;
            a16.batch_stride_k           = P * Hkv * D;
            a16.batch_stride_v           = P * Hkv * D;
            a16.window_size_left         = -1;
            a16.window_size_right        = causal ? 0 : -1;
            a16.mask_type                = static_cast<int>(t16.mask_type);
            ASSERT_GE(fmha_batch_prefill(t16, a16, sc), 0.0f);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<ck_tile::half_t> h_o16(h_q16.size());
            d_o16.FromDevice(h_o16.data());
            VerifyPagedBatchAgainstReference(h_q16,
                                             h_k16,
                                             h_v16,
                                             h_o16,
                                             seqstart_q,
                                             seqlen_k,
                                             bt,
                                             bt_stride,
                                             P,
                                             Hq,
                                             Hkv,
                                             D,
                                             Hq * D,
                                             D,
                                             Hq * D,
                                             D,
                                             a16.scale_s,
                                             causal,
                                             {0, 1, 31, 66, 127, 132},
                                             10);
        }
    }

    // 2. D64 P16, P64, P128 (including the SMALL_GRID_D64 num_cus < blocks <= 1.5*num_cus
    //    boundary where P64 selects M64 and P128 selects M128), SGLang 1D page table, ALiBi,
    //    soft-cap, finite-window sink, and LSE.
    {
        int dev_id  = 0;
        int raw_cus = 96;
        ASSERT_EQ(hipGetDevice(&dev_id), hipSuccess);
        ASSERT_EQ(hipDeviceGetAttribute(&raw_cus, hipDeviceAttributeMultiprocessorCount, dev_id),
                  hipSuccess);
        {
            // MHA (Hq == Hkv == 8 -> pack_shift == 0) with num_m chosen so
            // num_cus < get_num_blocks(128) <= (3 * num_cus) / 2: P=64 dispatches to M64 while
            // P=128 dispatches to M128.
            const int bnd_hq    = 8;
            const int bnd_num_m = (5 * raw_cus) / (4 * bnd_hq);
            const int bnd_blks  = bnd_num_m * bnd_hq;
            ASSERT_GT(bnd_blks, raw_cus);
            ASSERT_LE(2 * bnd_blks, 3 * raw_cus);
            const int bnd_q = bnd_num_m * 128;
            const int bnd_k = 256;
            const int bnd_d = 64;
            for(int bnd_p : {64, 128})
            {
                SCOPED_TRACE(bnd_p);
                const int bnd_pages = bnd_k / bnd_p;
                std::vector<int32_t> bnd_sq{0, bnd_q}, bnd_sk{bnd_k}, bnd_bt(bnd_pages);
                std::iota(bnd_bt.begin(), bnd_bt.end(), 0);
                std::vector<ck_tile::bf16_t> bq(static_cast<std::size_t>(bnd_q) * bnd_hq * bnd_d);
                std::vector<ck_tile::bf16_t> bk(static_cast<std::size_t>(bnd_pages) * bnd_p *
                                                bnd_hq * bnd_d);
                std::vector<ck_tile::bf16_t> bv(bk.size());
                for(std::size_t i = 0; i < bq.size(); ++i)
                    bq[i] = ck_tile::type_convert<ck_tile::bf16_t>(
                        0.125f * static_cast<float>(static_cast<int>(i % 7) - 3));
                for(std::size_t i = 0; i < bk.size(); ++i)
                {
                    bk[i] = ck_tile::type_convert<ck_tile::bf16_t>(
                        0.125f * static_cast<float>(static_cast<int>((i * 3) % 7) - 3));
                    bv[i] = ck_tile::type_convert<ck_tile::bf16_t>(
                        0.125f * static_cast<float>(static_cast<int>((i * 5) % 9) - 4));
                }
                ck_tile::DeviceMem dq(bq.size() * 2), dk(bk.size() * 2), dv(bv.size() * 2),
                    do_out(bq.size() * 2), dsq(8), dsk(4), dbt(bnd_pages * 4);
                std::vector<ck_tile::bf16_t> ho_init(
                    bq.size(), ck_tile::bit_cast<ck_tile::bf16_t>(std::uint16_t{0x7fc0u}));
                dq.ToDevice(bq.data());
                dk.ToDevice(bk.data());
                dv.ToDevice(bv.data());
                do_out.ToDevice(ho_init.data());
                dsq.ToDevice(bnd_sq.data());
                dsk.ToDevice(bnd_sk.data());
                dbt.ToDevice(bnd_bt.data());
                const auto tb =
                    MakeBpTraits(bnd_d,
                                 "bf16",
                                 bnd_p,
                                 ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                                 ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                                 mask_enum::mask_bottom_right);
                fmha_batch_prefill_args ab{};
                ab.q_ptr                    = dq.GetDeviceBuffer();
                ab.k_ptr                    = dk.GetDeviceBuffer();
                ab.v_ptr                    = dv.GetDeviceBuffer();
                ab.o_ptr                    = do_out.GetDeviceBuffer();
                ab.seqstart_q_ptr           = dsq.GetDeviceBuffer();
                ab.seqlen_k_ptr             = dsk.GetDeviceBuffer();
                ab.kv_page_indices          = dbt.GetDeviceBuffer();
                ab.batch                    = 1;
                ab.max_seqlen_q             = bnd_q;
                ab.seqlen_k                 = bnd_k;
                ab.hdim_q                   = bnd_d;
                ab.hdim_v                   = bnd_d;
                ab.nhead_q                  = bnd_hq;
                ab.nhead_k                  = bnd_hq;
                ab.num_total_pages          = bnd_pages;
                ab.page_block_size          = bnd_p;
                ab.kv_memory_layout         = tb.kv_memory_layout;
                ab.kv_lookup_table          = tb.kv_lookup_table;
                ab.batch_stride_block_table = bnd_pages;
                ab.scale_s                  = 0.125f;
                ab.stride_q                 = bnd_hq * bnd_d;
                ab.stride_k                 = bnd_hq * bnd_d;
                ab.stride_v                 = bnd_hq * bnd_d;
                ab.stride_o                 = bnd_hq * bnd_d;
                ab.nhead_stride_q           = bnd_d;
                ab.nhead_stride_k           = bnd_d;
                ab.nhead_stride_v           = bnd_d;
                ab.nhead_stride_o           = bnd_d;
                ab.batch_stride_k           = bnd_p * bnd_hq * bnd_d;
                ab.batch_stride_v           = bnd_p * bnd_hq * bnd_d;
                ab.window_size_left         = -1;
                ab.window_size_right        = 0;
                ab.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
                const ck_tile::stream_config sc_log{nullptr, false, 1, 0, 1};
                testing::internal::CaptureStdout();
                const float bnd_ms        = fmha_batch_prefill(tb, ab, sc_log);
                const std::string bnd_log = testing::internal::GetCapturedStdout();
                ASSERT_GE(bnd_ms, 0.0f);
                EXPECT_NE(bnd_log.find(bnd_p == 64 ? "_b64x128" : "_b128x128"), std::string::npos)
                    << bnd_log;
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                std::vector<ck_tile::bf16_t> ho(bq.size());
                do_out.FromDevice(ho.data());
                VerifyPagedBatchAgainstReference(bq,
                                                 bk,
                                                 bv,
                                                 ho,
                                                 bnd_sq,
                                                 bnd_sk,
                                                 bnd_bt,
                                                 bnd_pages,
                                                 bnd_p,
                                                 bnd_hq,
                                                 bnd_hq,
                                                 bnd_d,
                                                 bnd_hq * bnd_d,
                                                 bnd_d,
                                                 bnd_hq * bnd_d,
                                                 bnd_d,
                                                 ab.scale_s,
                                                 true,
                                                 {0,
                                                  static_cast<std::size_t>(bnd_q - 193),
                                                  static_cast<std::size_t>(bnd_q - 192),
                                                  static_cast<std::size_t>(bnd_q - 129),
                                                  static_cast<std::size_t>(bnd_q - 128),
                                                  static_cast<std::size_t>(bnd_q - 65),
                                                  static_cast<std::size_t>(bnd_q - 64),
                                                  static_cast<std::size_t>(bnd_q - 1)});
            }
        }

        const int D = 64, Hq = 4, Hkv = 2;
        for(int P : {16, 64, 128})
        {
            SCOPED_TRACE(P);
            const int B = 2;
            const std::vector<int32_t> seqstart_q{0, 75, 208};
            const int total_q = seqstart_q.back();
            const int max_q   = 133;
            const std::vector<int32_t> seqlen_k{290, 410};
            const int max_k     = 410;
            const int bt_stride = (max_k + P - 1) / P;
            const int num_pages = B * bt_stride;
            std::vector<int32_t> bt(num_pages);
            for(int i = 0; i < num_pages; ++i)
                bt[i] = num_pages - 1 - i;

            // SGLang 1D page list for the same physical mapping.
            std::vector<int32_t> kv_indptr{0}, kv_indices, kv_last_lens;
            for(int b = 0; b < B; ++b)
            {
                const int pages = (seqlen_k[b] + P - 1) / P;
                for(int p = 0; p < pages; ++p)
                    kv_indices.push_back(bt[b * bt_stride + p]);
                kv_indptr.push_back(static_cast<int32_t>(kv_indices.size()));
                kv_last_lens.push_back(seqlen_k[b] - (pages - 1) * P);
            }

            std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(total_q) * Hq * D);
            std::vector<ck_tile::bf16_t> h_k(static_cast<std::size_t>(num_pages) * P * Hkv * D);
            std::vector<ck_tile::bf16_t> h_v(h_k.size());
            std::mt19937 rng64(20261209u + static_cast<unsigned>(P));
            std::uniform_real_distribution<float> dist64_qk(-0.5f, 0.5f);
            std::uniform_real_distribution<float> dist64_v(-1.0f, 1.0f);
            for(std::size_t i = 0; i < h_q.size(); ++i)
                h_q[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist64_qk(rng64));
            for(std::size_t i = 0; i < h_k.size(); ++i)
            {
                h_k[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist64_qk(rng64));
                h_v[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist64_v(rng64));
            }

            ck_tile::DeviceMem d_q(h_q.size() * 2), d_k(h_k.size() * 2), d_v(h_v.size() * 2),
                d_o(h_q.size() * 2), d_sq(seqstart_q.size() * 4), d_sk(seqlen_k.size() * 4),
                d_bt(bt.size() * 4), d_ind(kv_indptr.size() * 4), d_idx(kv_indices.size() * 4),
                d_last(kv_last_lens.size() * 4);
            d_q.ToDevice(h_q.data());
            d_k.ToDevice(h_k.data());
            d_v.ToDevice(h_v.data());
            d_sq.ToDevice(seqstart_q.data());
            d_sk.ToDevice(seqlen_k.data());
            d_bt.ToDevice(bt.data());
            d_ind.ToDevice(kv_indptr.data());
            d_idx.ToDevice(kv_indices.data());
            d_last.ToDevice(kv_last_lens.data());

            auto make_base_args = [&]() {
                fmha_batch_prefill_args a{};
                a.q_ptr            = d_q.GetDeviceBuffer();
                a.k_ptr            = d_k.GetDeviceBuffer();
                a.v_ptr            = d_v.GetDeviceBuffer();
                a.o_ptr            = d_o.GetDeviceBuffer();
                a.seqstart_q_ptr   = d_sq.GetDeviceBuffer();
                a.seqlen_k_ptr     = d_sk.GetDeviceBuffer();
                a.kv_page_indices  = d_bt.GetDeviceBuffer();
                a.batch            = B;
                a.max_seqlen_q     = max_q;
                a.seqlen_k         = max_k;
                a.hdim_q           = D;
                a.hdim_v           = D;
                a.nhead_q          = Hq;
                a.nhead_k          = Hkv;
                a.num_total_pages  = num_pages;
                a.page_block_size  = P;
                a.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
                a.kv_lookup_table =
                    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
                a.batch_stride_block_table = bt_stride;
                a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
                a.stride_q                 = Hq * D;
                a.stride_k                 = Hkv * D;
                a.stride_v                 = Hkv * D;
                a.stride_o                 = Hq * D;
                a.nhead_stride_q           = D;
                a.nhead_stride_k           = D;
                a.nhead_stride_v           = D;
                a.nhead_stride_o           = D;
                a.batch_stride_k           = P * Hkv * D;
                a.batch_stride_v           = P * Hkv * D;
                a.window_size_left         = -1;
                a.window_size_right        = 0;
                a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
                return a;
            };

            // Base vLLM causal at P16, P64, P128.
            {
                d_o.SetZero();
                const auto t =
                    MakeBpTraits(D,
                                 "bf16",
                                 P,
                                 ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                                 ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                                 mask_enum::mask_bottom_right);
                auto a = make_base_args();
                ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                std::vector<ck_tile::bf16_t> h_o(h_q.size());
                d_o.FromDevice(h_o.data());
                VerifyPagedBatchAgainstReference(h_q,
                                                 h_k,
                                                 h_v,
                                                 h_o,
                                                 seqstart_q,
                                                 seqlen_k,
                                                 bt,
                                                 bt_stride,
                                                 P,
                                                 Hq,
                                                 Hkv,
                                                 D,
                                                 Hq * D,
                                                 D,
                                                 Hq * D,
                                                 D,
                                                 a.scale_s,
                                                 true);
            }

            if(P == 64)
            {
                // SGLang 1D page table.
                {
                    d_o.SetZero();
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D,
                        mask_enum::mask_bottom_right);
                    auto a              = make_base_args();
                    a.kv_lookup_table   = t.kv_lookup_table;
                    a.kv_indptr         = d_ind.GetDeviceBuffer();
                    a.kv_page_indices   = d_idx.GetDeviceBuffer();
                    a.kv_last_page_lens = d_last.GetDeviceBuffer();
                    a.seqlen_k_ptr      = nullptr;
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    d_o.FromDevice(h_o.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     seqlen_k,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     true);
                }

                // ALiBi with 2D per-batch slopes (stride_bias = Hq).
                {
                    d_o.SetZero();
                    const auto base_slopes = ck_tile::get_alibi_slopes<float>(Hq);
                    std::vector<float> slopes_2d(B * Hq);
                    for(int b = 0; b < B; ++b)
                        for(int h = 0; h < Hq; ++h)
                            slopes_2d[b * Hq + h] = base_slopes[h] * (1.0f + 0.3f * b);
                    ck_tile::DeviceMem d_slopes(slopes_2d.size() * sizeof(float));
                    d_slopes.ToDevice(slopes_2d.data());
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                        mask_enum::mask_bottom_right,
                        bias_enum::alibi);
                    auto a        = make_base_args();
                    a.bias_ptr    = d_slopes.GetDeviceBuffer();
                    a.stride_bias = Hq;
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    d_o.FromDevice(h_o.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     seqlen_k,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     true,
                                                     {},
                                                     7,
                                                     1.0f,
                                                     1.0f,
                                                     1.0f,
                                                     std::nullopt,
                                                     0.0f,
                                                     slopes_2d,
                                                     Hq);
                }

                // Tanh logits soft-cap.
                {
                    d_o.SetZero();
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                        mask_enum::mask_bottom_right,
                        bias_enum::no_bias,
                        false,
                        quant_scale_enum::no_scale,
                        true);
                    auto a            = make_base_args();
                    a.logits_soft_cap = 20.0f;
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    d_o.FromDevice(h_o.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     seqlen_k,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     true,
                                                     {},
                                                     7,
                                                     1.0f,
                                                     1.0f,
                                                     1.0f,
                                                     std::nullopt,
                                                     20.0f);
                }

                // StreamingLLM sink tokens + sink logits.
                {
                    d_o.SetZero();
                    const std::vector<float> sink_logits{
                        -0.5f, 0.25f, 1.0f, -std::numeric_limits<float>::infinity()};
                    ck_tile::DeviceMem d_sink(sink_logits.size() * sizeof(float));
                    d_sink.ToDevice(sink_logits.data());
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                        mask_enum::mask_bottom_right,
                        bias_enum::no_bias,
                        false,
                        quant_scale_enum::no_scale,
                        false,
                        true);
                    auto a             = make_base_args();
                    a.window_size_left = 32;
                    a.sink_size        = 4;
                    a.sink_ptr         = d_sink.GetDeviceBuffer();
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    d_o.FromDevice(h_o.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     seqlen_k,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     true,
                                                     {},
                                                     7,
                                                     1.0f,
                                                     1.0f,
                                                     1.0f,
                                                     std::nullopt,
                                                     0.0f,
                                                     {},
                                                     0,
                                                     4,
                                                     sink_logits,
                                                     nullptr,
                                                     32);
                }

                // LSE output verification.
                {
                    d_o.SetZero();
                    ck_tile::DeviceMem d_lse(static_cast<std::size_t>(Hq) * total_q *
                                             sizeof(float));
                    d_lse.SetZero();
                    const auto t = MakeBpTraits(
                        D,
                        "bf16",
                        P,
                        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                        mask_enum::mask_bottom_right,
                        bias_enum::no_bias,
                        true);
                    auto a             = make_base_args();
                    a.lse_ptr          = d_lse.GetDeviceBuffer();
                    a.nhead_stride_lse = total_q;
                    ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
                    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                    std::vector<ck_tile::bf16_t> h_o(h_q.size());
                    std::vector<float> h_lse(static_cast<std::size_t>(Hq) * total_q);
                    d_o.FromDevice(h_o.data());
                    d_lse.FromDevice(h_lse.data());
                    VerifyPagedBatchAgainstReference(h_q,
                                                     h_k,
                                                     h_v,
                                                     h_o,
                                                     seqstart_q,
                                                     seqlen_k,
                                                     bt,
                                                     bt_stride,
                                                     P,
                                                     Hq,
                                                     Hkv,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     Hq * D,
                                                     D,
                                                     a.scale_s,
                                                     true,
                                                     {},
                                                     7,
                                                     1.0f,
                                                     1.0f,
                                                     1.0f,
                                                     std::nullopt,
                                                     0.0f,
                                                     {},
                                                     0,
                                                     0,
                                                     {},
                                                     &h_lse);
                }
            }
        }
    }
}

TEST(BatchPrefillCodegenApi, StoreEpilogueRebasesPast2GiBSequenceOutputSpan)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    std::size_t free_mem = 0, total_mem = 0;
    ASSERT_EQ(hipMemGetInfo(&free_mem, &total_mem), hipSuccess);
    constexpr std::size_t kStrideO = 8192; // 16 KiB/row -> row 131072 sits at exact 2 GiB
    constexpr index_t kTileOffset  = 1024; // i_m0 = 1024 * 128 = 131072
    constexpr index_t kTailRows    = 19;
    constexpr index_t kSeqlenQ     = kTileOffset * 128 + kTailRows;
    constexpr std::size_t kTotalBytes =
        static_cast<std::size_t>(kSeqlenQ) * kStrideO * sizeof(ck_tile::bf16_t);
    if(free_mem < kTotalBytes + (256ull << 20))
        GTEST_SKIP() << "Insufficient free GPU memory for >2 GiB O span test";

    using TypeConfig = FmhaFwdTypeConfig<FmhaFwdBf16>;
    using Shape      = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, 64, 32, 64>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              ck_tile::sequence<4, 1, 1>,
                                              ck_tile::sequence<16, 16, 32>,
                                              true,
                                              false>;
    using Traits     = ck_tile::TileFmhaBatchPrefillTraits<
            true,
            true,
            false,
            false,
            false,
            ck_tile::BlockAttentionBiasEnum::NO_BIAS,
            false,
            false,
            false,
            ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
            1,
            false,
            false,
            64,
            ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
            ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
            ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
    using Problem = ck_tile::BlockFmhaBatchPrefillPipelineProblem<
        typename TypeConfig::QDataType,
        typename TypeConfig::KDataType,
        typename TypeConfig::VDataType,
        typename TypeConfig::SaccDataType,
        typename TypeConfig::SMPLComputeDataType,
        typename TypeConfig::BiasDataType,
        typename TypeConfig::RandValOutputDataType,
        typename TypeConfig::LSEDataType,
        typename TypeConfig::PDataType,
        typename TypeConfig::OaccDataType,
        typename TypeConfig::ODataType,
        Shape,
        true,
        ck_tile::ComposedAttention<0u, CK_TILE_FMHA_FWD_FAST_EXP2>,
        ck_tile::SimplifiedGenericAttentionMask<false>,
        false,
        64,
        Traits>;
    using Pipeline        = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<Problem>;
    using EpilogueProblem = ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>;
    // ScaleTwoEpilogue forces kUseAsyncLdsOStore == false (and nhead_q == 1 forces pack_shift == 0)
    // so execution unconditionally takes store_epilogue at i_m0 = 131072 (>= 2 GiB byte offset).
    using OffsetCustomKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline,
                                                     ScaleTwoEpilogue<EpilogueProblem>,
                                                     1,
                                                     0,
                                                     true,
                                                     false>;

    const int D = 64, P = 64, K = 64;
    std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(kSeqlenQ) * D,
                                     ck_tile::type_convert<ck_tile::bf16_t>(0.0f));
    for(int r = 0; r < kTailRows; ++r)
        for(int d = 0; d < D; ++d)
            h_q[static_cast<std::size_t>(131072 + r) * D + d] =
                ck_tile::type_convert<ck_tile::bf16_t>(0.25f);
    std::vector<ck_tile::bf16_t> h_k(K * D, ck_tile::type_convert<ck_tile::bf16_t>(0.25f));
    std::vector<ck_tile::bf16_t> h_v(K * D);
    for(int t = 0; t < K; ++t)
        for(int d = 0; d < D; ++d)
            h_v[t * D + d] =
                ck_tile::type_convert<ck_tile::bf16_t>(0.5f + 0.01f * static_cast<float>(d));

    const std::vector<int32_t> seqstart_q{0, kSeqlenQ};
    const std::vector<int32_t> seqlen_k{K};
    const std::vector<int32_t> bt{0};

    ck_tile::DeviceMem d_q(h_q.size() * 2), d_k(h_k.size() * 2), d_v(h_v.size() * 2);
    ck_tile::DeviceMem d_o(kTotalBytes), d_sq(8), d_sk(4), d_bt(4);
    d_q.ToDevice(h_q.data());
    d_k.ToDevice(h_k.data());
    d_v.ToDevice(h_v.data());
    d_o.SetZero();
    const ck_tile::bf16_t row0_canary = ck_tile::type_convert<ck_tile::bf16_t>(-77.0f);
    std::vector<ck_tile::bf16_t> h_canary(D, row0_canary);
    ASSERT_EQ(hipMemcpy(d_o.GetDeviceBuffer(), h_canary.data(), D * 2, hipMemcpyHostToDevice),
              hipSuccess);
    d_sq.ToDevice(seqstart_q.data());
    d_sk.ToDevice(seqlen_k.data());
    d_bt.ToDevice(bt.data());

    fmha_batch_prefill_args a{};
    a.q_ptr                    = d_q.GetDeviceBuffer();
    a.k_ptr                    = d_k.GetDeviceBuffer();
    a.v_ptr                    = d_v.GetDeviceBuffer();
    a.o_ptr                    = d_o.GetDeviceBuffer();
    a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
    a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
    a.kv_page_indices          = d_bt.GetDeviceBuffer();
    a.batch                    = 1;
    a.seqlen_q                 = kSeqlenQ;
    a.seqlen_k                 = K;
    a.max_seqlen_q             = kSeqlenQ;
    a.hdim_q                   = D;
    a.hdim_v                   = D;
    a.nhead_q                  = 1;
    a.nhead_k                  = 1;
    a.num_total_pages          = 1;
    a.page_block_size          = P;
    a.kv_memory_layout         = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    a.kv_lookup_table          = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    a.batch_stride_block_table = 1;
    a.scale_s                  = 0.125f;
    a.stride_q                 = D;
    a.stride_k                 = D;
    a.stride_v                 = D;
    a.stride_o                 = static_cast<index_t>(kStrideO);
    a.nhead_stride_q           = D;
    a.nhead_stride_k           = D;
    a.nhead_stride_v           = D;
    a.nhead_stride_o           = D;
    a.batch_stride_k           = P * D;
    a.batch_stride_v           = P * D;
    a.mask_type                = static_cast<int>(mask_enum::no_mask);

    using BaseKernel =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, ScaleTwoEpilogue<EpilogueProblem>>;
    auto [base_kargs, _g] = fmha_batch_prefill_create_kargs_and_grids<BaseKernel>(a);
    typename OffsetCustomKernel::Kargs off_kargs{base_kargs, kTileOffset};
    {
        auto off_huge     = off_kargs;
        off_huge.stride_o = 9000000; // 127 * 9e6 * 2 > 2 GiB single-tile span -> refused
        EXPECT_THROW(OffsetCustomKernel::CheckLaunch(
                         off_huge, OffsetCustomKernel::GetLaunchDynamicSmemSize(), 1),
                     std::invalid_argument);
    }
    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
    ck_tile::launch_kernel(sc, OffsetCustomKernel::MakeCheckedKernel(off_kargs, dim3(1u, 1u, 1u)));
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<ck_tile::bf16_t> h_row0(D);
    ASSERT_EQ(hipMemcpy(h_row0.data(), d_o.GetDeviceBuffer(), D * 2, hipMemcpyDeviceToHost),
              hipSuccess);
    for(int d = 0; d < D; ++d)
        EXPECT_FLOAT_EQ(ck_tile::type_convert<float>(h_row0[d]), -77.0f);

    // Uniform Q=0.25, K=0.25 -> uniform softmax weights 1/K -> ScaleTwoEpilogue outputs 2 *
    // mean(V).
    std::vector<ck_tile::bf16_t> h_tail(static_cast<std::size_t>(kTailRows) * kStrideO);
    const char* dev_tail = static_cast<const char*>(d_o.GetDeviceBuffer()) +
                           static_cast<std::size_t>(131072) * kStrideO * sizeof(ck_tile::bf16_t);
    ASSERT_EQ(hipMemcpy(h_tail.data(),
                        dev_tail,
                        h_tail.size() * sizeof(ck_tile::bf16_t),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    for(int r = 0; r < kTailRows; ++r)
        for(int d = 0; d < D; ++d)
        {
            const float want = 2.0f * (0.5f + 0.01f * static_cast<float>(d));
            EXPECT_NEAR(
                ck_tile::type_convert<float>(h_tail[static_cast<std::size_t>(r) * kStrideO + d]),
                want,
                1.5e-2f)
                << "r=" << r << " d=" << d;
        }
}

TEST(BatchPrefillCodegenApi, FmhaFwdRunnerBatchPrefillEndToEndAndRefusals)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
    auto call_runner = [&](auto tag,
                           mode_enum mode,
                           int page_size,
                           bool i_perm,
                           const std::string& qscale_str,
                           const std::string& init_method             = "uf",
                           float p_drop                               = 0.0f,
                           bool is_v_rowmajor                         = true,
                           const std::vector<ck_tile::index_t>& qpads = {}) {
        using Config = decltype(tag);
        return fmha_fwd_run<Config>(mode,
                                    2,          // batch
                                    4,          // nhead
                                    2,          // nhead_k
                                    {53, 131},  // seqlen_qs
                                    {190, 310}, // seqlen_ks
                                    64,         // hdim_q
                                    64,         // hdim_v
                                    0,          // seqlen_knew
                                    qpads,      // seqlen_qpads
                                    {},         // seqlen_kpads
                                    {},         // q_eff_lens_per_batch
                                    {},         // kv_eff_lens_per_batch
                                    0,          // rotary_dim
                                    i_perm,     // i_perm
                                    i_perm,     // o_perm
                                    0.0f,       // scale_s (auto)
                                    0.0f,       // logits_soft_cap
                                    is_v_rowmajor,
                                    false,       // lse
                                    page_size,   // page_block_size
                                    false,       // use_cache_batch_idx
                                    "n",         // bias_str
                                    p_drop,      // p_drop
                                    0,           // drop_seed
                                    0,           // drop_offset
                                    false,       // drop_prefs
                                    "2",         // mask_str (bottom-right causal)
                                    qscale_str,  // qscale_str
                                    true,        // is_rotary_interleaved
                                    1,           // num_splits
                                    init_method, // init_method
                                    20261208u,   // seed
                                    1,           // do_validation
                                    0,           // init_sink_value
                                    0,           // pack_gqa
                                    sc);
    };

    // P16 & P64 BF16 across both bshd (i_perm=false) and bhsd (i_perm=true).
    for(int psize : {16, 64})
    {
        for(bool i_perm : {false, true})
        {
            EXPECT_EQ(call_runner(FmhaFwdBf16{}, mode_enum::group, psize, i_perm, "n"),
                      fwd_result::success)
                << "psize=" << psize << " i_perm=" << i_perm;
        }
    }

#if CK_TILE_USE_OCP_FP8
    // FP8 (fp8bf16) pertensor at P64 across bshd and bhsd.
    for(bool i_perm : {false, true})
    {
        EXPECT_EQ(call_runner(FmhaFwdFp8Bf16{}, mode_enum::group, 64, i_perm, "pt", "3"),
                  fwd_result::success)
            << "fp8 i_perm=" << i_perm;
    }
    // kv_blockscale without paged KV is invalid_args; with paged KV on gfx1250 cleanly returns
    // no_instance after multi-page descale allocation without OOB or silent fallback.
    EXPECT_EQ(call_runner(FmhaFwdFp8Bf16{}, mode_enum::group, 0, false, "kvbs", "3"),
              fwd_result::invalid_args);
    EXPECT_EQ(call_runner(FmhaFwdFp8Bf16{}, mode_enum::group, 64, false, "kvbs", "3"),
              fwd_result::no_instance);
#endif

    // Batch mode with paged KV (unhandled when SPLITKV/PAGEDKV=0) and unsupported page_block_size
    // visibly return no_instance rather than falling through to unpaged fmha_fwd.
    EXPECT_EQ(call_runner(FmhaFwdBf16{}, mode_enum::batch, 64, false, "n"),
              fwd_result::no_instance);
    EXPECT_EQ(call_runner(FmhaFwdBf16{}, mode_enum::group, 32, false, "n"),
              fwd_result::no_instance);
    // Unsupported dropout, col-major V, and padded group offsets must not be silently coerced or
    // misrouted into unpadded batch_prefill.
    EXPECT_EQ(call_runner(FmhaFwdBf16{}, mode_enum::group, 64, false, "n", "uf", 0.2f),
              fwd_result::no_instance);
    EXPECT_EQ(call_runner(FmhaFwdBf16{}, mode_enum::group, 64, false, "n", "uf", 0.0f, false),
              fwd_result::no_instance);
    EXPECT_EQ(
        call_runner(FmhaFwdBf16{}, mode_enum::group, 64, false, "n", "uf", 0.0f, true, {64, 160}),
        fwd_result::invalid_args);
}

TEST(BatchPrefillCodegenApi, StreamKeyedTopologyOverrideRoutesWorkspacePerStream)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    hipStream_t stream_256 = nullptr;
    hipStream_t stream_96  = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream_256, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(hipStreamCreateWithFlags(&stream_96, hipStreamNonBlocking), hipSuccess);
    struct StreamGuard
    {
        hipStream_t s;
        ~StreamGuard()
        {
            if(s)
                (void)hipStreamDestroy(s);
        }
    } g256{stream_256}, g96{stream_96};

    // base_wgs = 16 * 8 = 128, kv_tiles = 64, prefix = 8128: splits on 256-CU stream (128 < 256),
    // stays unsplit on 96-CU stream (128 >= 96, single Q tile).
    const auto traits =
        MakeBpTraits(64,
                     "bf16",
                     64,
                     ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                     ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                     mask_enum::mask_bottom_right);
    auto fake = [](std::uintptr_t addr) { return reinterpret_cast<void*>(addr); };
    fmha_batch_prefill_args args{};
    args.q_ptr            = fake(0x10000);
    args.k_ptr            = fake(0x20000);
    args.v_ptr            = fake(0x30000);
    args.o_ptr            = fake(0x40000);
    args.seqstart_q_ptr   = fake(0x50000);
    args.seqlen_k_ptr     = fake(0x60000);
    args.kv_page_indices  = fake(0x70000);
    args.batch            = 16;
    args.seqlen_q         = 64;
    args.seqlen_k         = 8192;
    args.max_seqlen_q     = 64;
    args.hdim_q           = 64;
    args.hdim_v           = 64;
    args.nhead_q          = 8;
    args.nhead_k          = 8;
    args.num_total_pages  = 16 * 128;
    args.page_block_size  = 64;
    args.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    args.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    args.batch_stride_block_table = 128;
    args.scale_s                  = 0.125f;
    args.stride_q                 = 8 * 64;
    args.stride_k                 = 8 * 64;
    args.stride_v                 = 8 * 64;
    args.stride_o                 = 8 * 64;
    args.nhead_stride_q           = 64;
    args.nhead_stride_k           = 64;
    args.nhead_stride_v           = 64;
    args.nhead_stride_o           = 64;
    args.batch_stride_k           = 64 * 8 * 64;
    args.batch_stride_v           = 64 * 8 * 64;
    args.window_size_left         = -1;
    args.window_size_right        = 0;
    args.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);

    ck_tile::ScopedFmhaFwdTestTopologyOverride base_96(96u, 8u);
    ck_tile::ScopedFmhaFwdTestStreamTopologyOverride ov_256(stream_256, 256u, 8u);

    const ck_tile::stream_config sc_256{stream_256, false, 0, 0, 1};
    const ck_tile::stream_config sc_96{stream_96, false, 0, 0, 1};

    EXPECT_GT(fmha_batch_prefill_get_workspace_size(traits, args, sc_256), 0u);
    EXPECT_EQ(fmha_batch_prefill_get_workspace_size(traits, args, sc_96), 0u);
}

TEST(BatchPrefillCodegenApi, Wave2TopologyMappingSelectionAndGpuBitwiseParity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    using Mask     = ck_tile::SimplifiedGenericAttentionMask<true>;
    using Variant  = ck_tile::ComposedAttention<false, 1>;
    using Epilogue = ck_tile::Default2DEpilogue<
        ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>>;
    auto make_kernel_type = [](auto dim_c) {
        constexpr int D = decltype(dim_c)::value;
        using Shape     = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, D, 32, D>,
                                                 ck_tile::sequence<4, 1, 1>,
                                                 ck_tile::sequence<16, 16, 32>,
                                                 ck_tile::sequence<4, 1, 1>,
                                                 ck_tile::sequence<16, 16, 32>,
                                                 true>;
        using Traits    = ck_tile::TileFmhaBatchPrefillTraits<
               true,
               true,
               false,
               false,
               false,
               ck_tile::BlockAttentionBiasEnum::NO_BIAS,
               false,
               false,
               false,
               ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
               1,
               false,
               false,
               64,
               ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
               ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
               ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
        using Problem  = ck_tile::BlockFmhaBatchPrefillPipelineProblem<ck_tile::bf16_t,
                                                                       ck_tile::bf16_t,
                                                                       ck_tile::bf16_t,
                                                                       float,
                                                                       float,
                                                                       ck_tile::bf16_t,
                                                                       uint8_t,
                                                                       float,
                                                                       ck_tile::bf16_t,
                                                                       float,
                                                                       ck_tile::bf16_t,
                                                                       Shape,
                                                                       true,
                                                                       Variant,
                                                                       Mask,
                                                                       false,
                                                                       64,
                                                                       Traits>;
        using Pipeline = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<Problem>;
        return ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<Pipeline, Epilogue>{};
    };
    using KernelD128 = decltype(make_kernel_type(ck_tile::number<128>{}));
    using KernelD64  = decltype(make_kernel_type(ck_tile::number<64>{}));

    auto make_probe_args = [](int b, int hq, int hk, int sq, int sk, int d) {
        auto fake = [](std::uintptr_t addr) { return reinterpret_cast<void*>(addr); };
        fmha_batch_prefill_args a{};
        a.q_ptr            = fake(0x10000);
        a.k_ptr            = fake(0x20000);
        a.v_ptr            = fake(0x30000);
        a.o_ptr            = fake(0x40000);
        a.seqstart_q_ptr   = fake(0x50000);
        a.seqlen_k_ptr     = fake(0x60000);
        a.kv_page_indices  = fake(0x70000);
        a.batch            = b;
        a.seqlen_q         = sq;
        a.seqlen_k         = sk;
        a.max_seqlen_q     = sq;
        a.hdim_q           = d;
        a.hdim_v           = d;
        a.nhead_q          = hq;
        a.nhead_k          = hk;
        a.num_total_pages  = b * ((sk + 63) / 64);
        a.page_block_size  = 64;
        a.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        a.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        a.batch_stride_block_table = (sk + 63) / 64;
        a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(d));
        a.stride_q                 = hq * d;
        a.stride_k                 = hk * d;
        a.stride_v                 = hk * d;
        a.stride_o                 = hq * d;
        a.nhead_stride_q           = d;
        a.nhead_stride_k           = d;
        a.nhead_stride_v           = d;
        a.nhead_stride_o           = d;
        a.batch_stride_k           = 64 * hk * d;
        a.batch_stride_v           = 64 * hk * d;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        return a;
    };
    auto tag_gm = [](const auto& k) {
        return static_cast<int>((static_cast<uint32_t>(k.seqlen_q) >> 8u) & 0xFFu);
    };

    // 1. Host grid_mode selection: 256-CU / 8-XCC GroupWgpL2 vs 96-CU / 3-XCC preservation.
    {
        ck_tile::ScopedFmhaFwdTestTopologyOverride ov_256(256u, 8u);
        auto [k_wgp, g_wgp] = fmha_batch_prefill_create_kargs_and_grids<KernelD128>(
            make_probe_args(1, 32, 4, 2048, 2048, 128));
        EXPECT_EQ(tag_gm(k_wgp), KernelD128::kGridModeGroupWgpL2);
        EXPECT_EQ(g_wgp.x, 32u);
        EXPECT_EQ(g_wgp.y, 16u);
        EXPECT_EQ(g_wgp.z, 1u);

        // 1024-WG single-tile GQA (D128SingleTileGqa multi-wave GroupWgpL2).
        auto [k_mw, g_mw] = fmha_batch_prefill_create_kargs_and_grids<KernelD128>(
            make_probe_args(32, 32, 4, 128, 128, 128));
        EXPECT_EQ(tag_gm(k_mw), KernelD128::kGridModeGroupWgpL2);
        EXPECT_EQ(g_mw.x, 32u);
        EXPECT_EQ(g_mw.y, 1u);
        EXPECT_EQ(g_mw.z, 32u);

        // Multi-wave high-Q causal retains Global LPT (grid_mode == 0).
        auto [k_lpt128, _g128] = fmha_batch_prefill_create_kargs_and_grids<KernelD128>(
            make_probe_args(4, 32, 4, 4096, 4096, 128));
        EXPECT_EQ(tag_gm(k_lpt128), KernelD128::kGridModeDefault);
        auto [k_d64_wgp, g_d64_wgp] = fmha_batch_prefill_create_kargs_and_grids<KernelD64>(
            make_probe_args(1, 32, 4, 2048, 2048, 64));
        EXPECT_EQ(tag_gm(k_d64_wgp), KernelD64::kGridModeGroupWgpL2);
        EXPECT_EQ(g_d64_wgp.y, 16u);
    }
    {
        ck_tile::ScopedFmhaFwdTestTopologyOverride ov_96(96u, 3u);
        for(auto [b, hq, hk, sq, sk] : std::vector<std::tuple<int, int, int, int, int>>{
                {1, 32, 4, 2048, 2048}, {1, 32, 4, 4096, 4096}, {4, 32, 4, 4096, 4096}})
        {
            auto [k, _g] = fmha_batch_prefill_create_kargs_and_grids<KernelD128>(
                make_probe_args(b, hq, hk, sq, sk, 128));
            EXPECT_LE(tag_gm(k), KernelD128::kGridModeKvSliceLpt);
        }
    }

    // 2. Real GPU bitwise parity (256-CU/8-XCC GroupWgpL2 uniform & jagged varlen vs 96-CU/3-XCC
    //    unmapped Global LPT) through generated fmha_batch_prefill API.
    auto check_gpu_parity =
        [&](const std::vector<int>& q_lens, const std::vector<int>& k_lens, int hq, int hk) {
            const int B = static_cast<int>(q_lens.size());
            const int D = 128;
            const int P = 64;
            int max_q   = 0;
            int max_k   = 0;
            int total_q = 0;
            std::vector<int32_t> h_sq(B + 1, 0), h_sk(B, 0);
            for(int i = 0; i < B; ++i)
            {
                max_q   = std::max(max_q, q_lens[i]);
                max_k   = std::max(max_k, k_lens[i]);
                h_sk[i] = k_lens[i];
                total_q += q_lens[i];
                h_sq[i + 1] = total_q;
            }
            const int pps              = (max_k + P - 1) / P;
            const int num_pages        = B * pps;
            const std::size_t q_elems  = static_cast<std::size_t>(total_q) * hq * D;
            const std::size_t kv_elems = static_cast<std::size_t>(num_pages) * P * hk * D;
            std::vector<ck_tile::bf16_t> h_q(q_elems), h_k(kv_elems), h_v(kv_elems);
            uint32_t rng = 0x20261214u;
            for(auto* buf : {&h_q, &h_k, &h_v})
            {
                for(auto& e : *buf)
                {
                    rng = rng * 1664525u + 1013904223u;
                    e   = ck_tile::type_convert<ck_tile::bf16_t>(
                        ((static_cast<int32_t>(rng >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.4f);
                }
            }
            std::vector<int32_t> h_bt(num_pages);
            for(int i = 0; i < num_pages; ++i)
                h_bt[i] = (i * 13 + 5) % num_pages;

            ck_tile::DeviceMem d_q(q_elems * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_k(kv_elems * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_v(kv_elems * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_o_ref(q_elems * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_o_w2(q_elems * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
            d_q.ToDevice(h_q.data());
            d_k.ToDevice(h_k.data());
            d_v.ToDevice(h_v.data());
            d_sq.ToDevice(h_sq.data());
            d_sk.ToDevice(h_sk.data());
            d_bt.ToDevice(h_bt.data());
            const std::vector<ck_tile::bf16_t> h_o_nan(
                q_elems,
                ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
            d_o_ref.ToDevice(h_o_nan.data());
            d_o_w2.ToDevice(h_o_nan.data());

            const auto t =
                MakeBpTraits(D,
                             "bf16",
                             P,
                             ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                             ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                             mask_enum::mask_bottom_right);
            auto a            = make_probe_args(B, hq, hk, max_q, max_k, D);
            a.q_ptr           = d_q.GetDeviceBuffer();
            a.k_ptr           = d_k.GetDeviceBuffer();
            a.v_ptr           = d_v.GetDeviceBuffer();
            a.seqstart_q_ptr  = d_sq.GetDeviceBuffer();
            a.seqlen_k_ptr    = d_sk.GetDeviceBuffer();
            a.kv_page_indices = d_bt.GetDeviceBuffer();
            const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};

            {
                ck_tile::ScopedFmhaFwdTestTopologyOverride ov_96(96u, 3u);
                a.o_ptr = d_o_ref.GetDeviceBuffer();
                ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
            }
            {
                ck_tile::ScopedFmhaFwdTestTopologyOverride ov_256(256u, 8u);
                a.o_ptr = d_o_w2.GetDeviceBuffer();
                ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<ck_tile::bf16_t> h_ref(q_elems), h_w2(q_elems);
            d_o_ref.FromDevice(h_ref.data());
            d_o_w2.FromDevice(h_w2.data());
            for(std::size_t i = 0; i < q_elems; ++i)
                ASSERT_TRUE(std::isfinite(ck_tile::type_convert<float>(h_ref[i])))
                    << "non-finite Wave2 output at idx=" << i;
            EXPECT_EQ(std::memcmp(h_ref.data(), h_w2.data(), q_elems * sizeof(ck_tile::bf16_t)), 0)
                << "B=" << B << " max_q=" << max_q << " hq=" << hq << " hk=" << hk;
            VerifyPagedBatchAgainstReference(h_q,
                                             h_k,
                                             h_v,
                                             h_ref,
                                             h_sq,
                                             h_sk,
                                             h_bt,
                                             pps,
                                             P,
                                             hq,
                                             hk,
                                             D,
                                             hq * D,
                                             D,
                                             hq * D,
                                             D,
                                             1.0f / std::sqrt(static_cast<float>(D)),
                                             true,
                                             std::vector<std::size_t>{0u, 1u, 63u, 127u},
                                             7);
        };

    // grid_mode == 2: 512-WG uniform & jagged varlen GroupWgpL2, plus 1024-WG D128SingleTileGqa.
    check_gpu_parity({2048}, {2048}, 32, 4);
    check_gpu_parity({1024, 300}, {1024, 1024}, 32, 4);
    check_gpu_parity(std::vector<int>(32, 128), std::vector<int>(32, 128), 32, 4);
}

TEST(BatchPrefillCodegenApi, Wave3D128M256ThreeSlotRoutingAndGpuCorrectness)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    using TypeConfig  = FmhaFwdTypeConfig<FmhaFwdBf16>;
    using ShapeM256   = ck_tile::TileFmhaShape<ck_tile::sequence<256, 128, 32, 128, 32, 128>,
                                               ck_tile::sequence<8, 1, 1>,
                                               ck_tile::sequence<16, 16, 32>,
                                               ck_tile::sequence<8, 1, 1>,
                                               ck_tile::sequence<16, 16, 32>,
                                               true,
                                               false>;
    using TraitsLin64 = ck_tile::TileFmhaBatchPrefillTraits<
        true,
        true,
        false,
        false,
        false,
        ck_tile::BlockAttentionBiasEnum::NO_BIAS,
        false,
        false,
        false,
        ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
        1,
        false,
        false,
        64,
        ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
        ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
        ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
    using ProbMask = ck_tile::BlockFmhaBatchPrefillPipelineProblem<
        typename TypeConfig::QDataType,
        typename TypeConfig::KDataType,
        typename TypeConfig::VDataType,
        typename TypeConfig::SaccDataType,
        typename TypeConfig::SMPLComputeDataType,
        typename TypeConfig::BiasDataType,
        typename TypeConfig::RandValOutputDataType,
        typename TypeConfig::LSEDataType,
        typename TypeConfig::PDataType,
        typename TypeConfig::OaccDataType,
        typename TypeConfig::ODataType,
        ShapeM256,
        true,
        ck_tile::ComposedAttention<0u, CK_TILE_FMHA_FWD_FAST_EXP2>,
        ck_tile::SimplifiedGenericAttentionMask<true>,
        false,
        64,
        TraitsLin64>;
    using PipelineMask = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<ProbMask>;
    using EpiProb      = ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>;
    using KernelM256 =
        ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<PipelineMask,
                                                     ck_tile::Default2DEpilogue<EpiProb>>;

    static_assert(KernelM256::kIsM256ThreeSlot);
    static_assert(!KernelM256::kCanPackGqaHeads);
    static_assert(!KernelM256::kSupportsRuntimeSplitLaunch);
    static_assert(KernelM256::kSupportsM256StreamOrder);
    EXPECT_EQ(PipelineMask::GetSmemSize(), 215088);

    // 1. Host dispatch predicate (CanUseFmhaPageTileD128M256W8) & grid_mode 5/6 selection.
    using ck_tile::detail::CanUseFmhaPageTileD128M256W8;
    // Dense 8K >= 2-wave and 16K >= 1-wave route to M256; 8K 1-wave stays on M128.
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, true, false, -1, -1, 256u, 2, 8192, 8192, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, true, false, -1, -1, 256u, 1, 8192, 8192, 8));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, true, false, -1, -1, 256u, 1, 8192, 16384, 8));
    // Causal 32K, high-wave 16K (>= 20*CU), chunked long-prefix (>= 24576 prefix, > 512 WGs on
    // 256-CU), and wide SWA-16K route to M256; short/low-wave/narrow-SWA stay on M128.
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 1, 32768, 32768, 32));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 4, 16384, 16384, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 1, 16384, 16384, 32));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 4, 2048, 32768, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 2, 2048, 32768, 32));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 96u, 2, 2048, 32768, 32));
    EXPECT_TRUE(
        CanUseFmhaPageTileD128M256W8(true, false, true, 16384, 0, 256u, 1, 32768, 32768, 32));
    EXPECT_FALSE(
        CanUseFmhaPageTileD128M256W8(true, false, true, 1024, 0, 256u, 1, 32768, 32768, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 4, 4096, 4096, 32));

    auto tag_gm = [](const auto& k) {
        return static_cast<int>((static_cast<uint32_t>(k.seqlen_q) >> 8u) & 0xFFu);
    };
    {
        fmha_batch_prefill_args a{};
        a.batch            = 1;
        a.seqlen_q         = 32768;
        a.seqlen_k         = 32768;
        a.max_seqlen_q     = 32768;
        a.hdim_q           = 128;
        a.hdim_v           = 128;
        a.nhead_q          = 32;
        a.nhead_k          = 4;
        a.num_total_pages  = 512;
        a.page_block_size  = 64;
        a.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        a.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        a.batch_stride_block_table = 512;
        a.scale_s                  = 1.0f / std::sqrt(128.0f);
        a.stride_q                 = 32 * 128;
        a.stride_k                 = 4 * 128;
        a.stride_v                 = 4 * 128;
        a.stride_o                 = 32 * 128;
        a.nhead_stride_q           = 128;
        a.nhead_stride_k           = 128;
        a.nhead_stride_v           = 128;
        a.nhead_stride_o           = 128;
        a.batch_stride_k           = 64 * 4 * 128;
        a.batch_stride_v           = 64 * 4 * 128;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;

        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov_256(256u, 8u);
            auto [k256, g256] = fmha_batch_prefill_create_kargs_and_grids<KernelM256>(a);
            EXPECT_EQ(tag_gm(k256), KernelM256::kGridModeM256Stream256Cu);
            EXPECT_EQ(g256.x, 32u);
            EXPECT_EQ(g256.y, 128u);
            EXPECT_EQ(g256.z, 1u);
        }
        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov_96(96u, 3u);
            auto [k96, g96] = fmha_batch_prefill_create_kargs_and_grids<KernelM256>(a);
            EXPECT_EQ(tag_gm(k96), KernelM256::kGridModeM256Stream);
            EXPECT_EQ(g96.x, 32u);
            EXPECT_EQ(g96.y, 128u);
            EXPECT_EQ(g96.z, 1u);
        }
    }

    // 2. End-to-end GPU correctness through generated fmha_batch_prefill API across:
    //    - BF16 vectorized/linear & FP16 linear, P64 & P128, LSE on/off
    //    - grid_mode 6 (256-CU) & grid_mode 5 (96-CU)
    //    - jagged varlen hitting num_total_loop == 0, 1, 2, 5 (3-slot wrap), 35 (32-tile pf_batch
    //      reload), 129, and 257 with non-multiple-of-8/64/128 odd seqlen_q and seqlen_k
    //    - Dense (no_mask), Chunked Long-Prefix Causal, and Wide SWA-16K.
    auto run_m256_case = [&](const char* dtype,
                             int P,
                             ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kv_layout,
                             mask_enum mask_type,
                             bool has_lse,
                             int window_size_left,
                             unsigned topo_cus,
                             unsigned topo_xccs,
                             const std::vector<int>& q_lens,
                             const std::vector<int>& k_lens,
                             int hq,
                             int hk,
                             const std::vector<std::size_t>& sampled_rows) {
        const int B = static_cast<int>(q_lens.size());
        const int D = 128;
        int max_q   = 0;
        int max_k   = 0;
        int total_q = 0;
        std::vector<int32_t> h_sq(B + 1, 0), h_sk(B, 0);
        for(int i = 0; i < B; ++i)
        {
            max_q   = std::max(max_q, q_lens[i]);
            max_k   = std::max(max_k, k_lens[i]);
            h_sk[i] = k_lens[i];
            total_q += q_lens[i];
            h_sq[i + 1] = total_q;
        }
        const int bt_stride = (max_k + P - 1) / P;
        std::vector<int32_t> h_bt(static_cast<std::size_t>(B) * bt_stride, 0);
        int total_pages = 0;
        for(int b = 0; b < B; ++b)
            total_pages += (k_lens[b] + P - 1) / P;
        std::vector<int32_t> perm(total_pages);
        for(int i = 0; i < total_pages; ++i)
            perm[i] = i;
        // Deterministic non-identity page permutation across physical pool.
        std::mt19937 shuf(0x17530u + static_cast<uint32_t>(P + (has_lse ? 17 : 0)));
        std::shuffle(perm.begin(), perm.end(), shuf);
        int cur_p = 0;
        for(int b = 0; b < B; ++b)
        {
            const int bp = (k_lens[b] + P - 1) / P;
            for(int i = 0; i < bp; ++i)
                h_bt[static_cast<std::size_t>(b) * bt_stride + i] = perm[cur_p++];
        }

        const bool is_fp16 = std::string(dtype) == "fp16";
        const bool is_vec =
            kv_layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
        const bool is_causal    = mask_type == mask_enum::mask_bottom_right;
        const float scale_s     = 1.0f / std::sqrt(static_cast<float>(D));
        const std::size_t q_el  = static_cast<std::size_t>(total_q) * hq * D;
        const std::size_t kv_el = static_cast<std::size_t>(total_pages) * P * hk * D;

        auto dispatch_typed = [&]<typename DataT>(int mantissa_bits) {
            std::vector<DataT> h_q(q_el), h_k_lin(kv_el), h_v_lin(kv_el);
            uint32_t rng = 0x20261214u ^ static_cast<uint32_t>(P * 97 + (is_causal ? 3 : 1));
            for(auto* buf : {&h_q, &h_k_lin, &h_v_lin})
            {
                for(auto& e : *buf)
                {
                    rng = rng * 1664525u + 1013904223u;
                    e   = ck_tile::type_convert<DataT>(
                        ((static_cast<int32_t>(rng >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.35f);
                }
            }
            const auto h_k_dev =
                is_vec ? VectorizePool(h_k_lin, total_pages, P, hk, D, true) : h_k_lin;
            const auto h_v_dev =
                is_vec ? VectorizePool(h_v_lin, total_pages, P, hk, D, false) : h_v_lin;

            ck_tile::DeviceMem d_q(q_el * sizeof(DataT));
            ck_tile::DeviceMem d_k(kv_el * sizeof(DataT));
            ck_tile::DeviceMem d_v(kv_el * sizeof(DataT));
            ck_tile::DeviceMem d_o(q_el * sizeof(DataT));
            ck_tile::DeviceMem d_lse(
                has_lse ? static_cast<std::size_t>(hq) * total_q * sizeof(float) : sizeof(float));
            ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
            d_q.ToDevice(h_q.data());
            d_k.ToDevice(h_k_dev.data());
            d_v.ToDevice(h_v_dev.data());
            d_o.SetZero();
            d_lse.SetZero();
            d_sq.ToDevice(h_sq.data());
            d_sk.ToDevice(h_sk.data());
            d_bt.ToDevice(h_bt.data());

            const auto t =
                MakeBpTraits(D,
                             dtype,
                             P,
                             kv_layout,
                             ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                             mask_type,
                             bias_enum::no_bias,
                             has_lse);
            fmha_batch_prefill_args a{};
            a.q_ptr                    = d_q.GetDeviceBuffer();
            a.k_ptr                    = d_k.GetDeviceBuffer();
            a.v_ptr                    = d_v.GetDeviceBuffer();
            a.o_ptr                    = d_o.GetDeviceBuffer();
            a.lse_ptr                  = has_lse ? d_lse.GetDeviceBuffer() : nullptr;
            a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
            a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
            a.kv_page_indices          = d_bt.GetDeviceBuffer();
            a.batch                    = B;
            a.seqlen_q                 = total_q;
            a.seqlen_k                 = max_k;
            a.max_seqlen_q             = max_q;
            a.hdim_q                   = D;
            a.hdim_v                   = D;
            a.nhead_q                  = hq;
            a.nhead_k                  = hk;
            a.num_total_pages          = total_pages;
            a.page_block_size          = P;
            a.kv_memory_layout         = kv_layout;
            a.kv_lookup_table          = t.kv_lookup_table;
            a.batch_stride_block_table = bt_stride;
            a.scale_s                  = scale_s;
            a.stride_q                 = hq * D;
            a.stride_k                 = hk * D;
            a.stride_v                 = hk * D;
            a.stride_o                 = hq * D;
            a.nhead_stride_q           = D;
            a.nhead_stride_k           = is_vec ? P * D : D;
            a.nhead_stride_v           = is_vec ? P * D : D;
            a.nhead_stride_o           = D;
            a.nhead_stride_lse         = has_lse ? total_q : 0;
            a.batch_stride_k           = P * hk * D;
            a.batch_stride_v           = P * hk * D;
            a.window_size_left         = window_size_left;
            a.window_size_right        = is_causal ? 0 : -1;
            a.mask_type                = static_cast<int>(mask_type);
            a.num_splits               = 1;

            ASSERT_TRUE(CanUseFmhaPageTileD128M256W8(true,
                                                     !is_causal,
                                                     is_causal,
                                                     window_size_left,
                                                     a.window_size_right,
                                                     topo_cus,
                                                     B,
                                                     max_q,
                                                     max_k,
                                                     hq));
            {
                ck_tile::ScopedFmhaFwdTestTopologyOverride ov(topo_cus, topo_xccs);
                const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
                ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<DataT> h_o(q_el);
            d_o.FromDevice(h_o.data());
            std::vector<float> h_lse;
            if(has_lse)
            {
                h_lse.resize(static_cast<std::size_t>(hq) * total_q);
                d_lse.FromDevice(h_lse.data());
            }
            VerifyPagedBatchAgainstReference(h_q,
                                             h_k_lin,
                                             h_v_lin,
                                             h_o,
                                             h_sq,
                                             h_sk,
                                             h_bt,
                                             bt_stride,
                                             P,
                                             hq,
                                             hk,
                                             D,
                                             hq * D,
                                             D,
                                             hq * D,
                                             D,
                                             scale_s,
                                             is_causal,
                                             sampled_rows,
                                             mantissa_bits,
                                             1.0f,
                                             1.0f,
                                             1.0f,
                                             std::nullopt,
                                             0.0f,
                                             {},
                                             0,
                                             0,
                                             {},
                                             has_lse ? &h_lse : nullptr,
                                             window_size_left);
        };
        if(is_fp16)
            dispatch_typed.template operator()<ck_tile::fp16_t>(10);
        else
            dispatch_typed.template operator()<ck_tile::bf16_t>(7);
    };

    const std::vector<std::size_t> jagged_rows{
        0, 1, 63, 76, 127, 198, 255, 256, 257, 299, 511, 512, 599, 602, 1023, 2046, 2047};
    // Dense jagged varlen (num_total_loop = 1, 2, 5, 35 [pf_batch reload], 129), BF16 vec P64 LSE.
    run_m256_case("bf16",
                  64,
                  ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,
                  mask_enum::no_mask,
                  true,
                  -1,
                  256u,
                  8u,
                  {257, 513, 300, 1024, 2048},
                  {77, 199, 603, 4357, 16397},
                  32,
                  4,
                  jagged_rows);
    // Dense jagged varlen, BF16 linear P128, nlse (256-CU grid_mode 6).
    run_m256_case("bf16",
                  128,
                  ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                  mask_enum::no_mask,
                  false,
                  -1,
                  256u,
                  8u,
                  {257, 513, 300, 1024, 2048},
                  {77, 199, 603, 4357, 16397},
                  32,
                  4,
                  jagged_rows);
    // Dense jagged varlen, FP16 linear P64, LSE (96-CU grid_mode 5).
    run_m256_case("fp16",
                  64,
                  ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                  mask_enum::no_mask,
                  true,
                  -1,
                  96u,
                  3u,
                  {257, 513, 300, 1024, 2048},
                  {77, 199, 603, 4357, 16397},
                  32,
                  4,
                  jagged_rows);
    // Chunked long-prefix causal jagged varlen (num_total_loop = 0 [q=600,k=100], 1, 2, 5, 35,
    // 257), BF16 vectorized P64 LSE.
    run_m256_case("bf16",
                  64,
                  ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,
                  mask_enum::mask_bottom_right,
                  true,
                  -1,
                  256u,
                  8u,
                  {600, 77, 199, 603, 1024, 2048},
                  {100, 77, 199, 603, 4357, 32781},
                  32,
                  4,
                  jagged_rows);
    // Wide SWA-16K (non-zero k_start on upper Q tiles), BF16 linear P128 LSE.
    run_m256_case("bf16",
                  128,
                  ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                  mask_enum::mask_bottom_right,
                  true,
                  16384,
                  256u,
                  8u,
                  {32768},
                  {32781},
                  8,
                  2,
                  {0, 1, 127, 255, 256, 16384, 16512, 32766, 32767});
}

TEST(BatchPrefillCodegenApi, DispatchesD64M128N64ShortKvSpecialistAndGpuCorrectness)
{
    using ck_tile::detail::CanUseFmhaPageTileD64M128N64;

    // 1. Host dispatch predicate unit checks (Full + effective-causal SWA-2048 on KV <= 512,
    //    plus negative controls for narrow SWA, prefix > 128, Q > 512, and GQA < 8).
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 64, 128, 128, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, 2047, 0, 96u, 64, 128, 128, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, 2047, 0, 256u, 16, 512, 512, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 32, 128, 256, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, 64, 0, 96u, 64, 128, 128, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 32, 128, 384, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 8, 1024, 1024, 16, 2, 64, 64, 1024, 64, 1024, 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 64, 128, 128, 16, 4, 64, 64, 1024, 64, 1024, 64));

    int dev_count = 0;
    if(hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0)
        GTEST_SKIP() << "No HIP device available";
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250-only generated batch_prefill test";

    // 2. Real GPU execution across P64 & P128, vectorized & linear, jagged odd lengths + G3
    //    (verifying _b128x64_..._o4_ kernel selection via log_level_ = 1 capture + CPU FP32 ref).
    auto run_n64_gpu = [&](int P,
                           ck_tile::BlockAttentionKVCacheMemoryLayoutEnum kv_layout,
                           int window_left) {
        const int B  = 32;
        const int D  = 64;
        const int hq = 16;
        const int hk = 2;
        std::vector<int32_t> q_lens(B, 128);
        std::vector<int32_t> k_lens(B, 200);
        q_lens[0] = 77;
        k_lens[0] = 139;
        q_lens[1] = 19;
        k_lens[1] = 24;
        q_lens[2] = 128;
        k_lens[2] = 128;

        std::vector<int32_t> h_sq(B + 1, 0);
        int total_q = 0, max_q = 0, max_k = 0, total_pages = 0, bt_stride = 0;
        for(int b = 0; b < B; ++b)
        {
            total_q += q_lens[b];
            h_sq[b + 1]  = total_q;
            max_q        = std::max<int>(max_q, q_lens[b]);
            max_k        = std::max<int>(max_k, k_lens[b]);
            const int np = (k_lens[b] + P - 1) / P;
            bt_stride    = std::max(bt_stride, np);
            total_pages += np;
        }
        std::vector<int32_t> h_bt(static_cast<std::size_t>(B) * bt_stride, 0);
        int pg_cur = 0;
        for(int b = 0; b < B; ++b)
        {
            const int np = (k_lens[b] + P - 1) / P;
            for(int i = 0; i < np; ++i)
                h_bt[static_cast<std::size_t>(b) * bt_stride + i] = pg_cur++;
        }

        std::mt19937 rng(
            20261214u + static_cast<unsigned>(P) +
            (kv_layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT ? 7u
                                                                                            : 0u));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const std::size_t q_el  = static_cast<std::size_t>(total_q) * hq * D;
        const std::size_t kv_el = static_cast<std::size_t>(total_pages) * P * hk * D;
        std::vector<ck_tile::bf16_t> h_q(q_el), h_k_lin(kv_el), h_v_lin(kv_el);
        for(auto& x : h_q)
            x = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));
        for(auto& x : h_k_lin)
            x = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));
        for(auto& x : h_v_lin)
            x = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));

        const bool is_vec =
            kv_layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, total_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev =
            is_vec ? VectorizePool(h_v_lin, total_pages, P, hk, D, false) : h_v_lin;

        ck_tile::DeviceMem d_q(q_el * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(kv_el * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(kv_el * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(q_el * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(k_lens.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(k_lens.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         kv_layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_enum::mask_bottom_right);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = total_q;
        a.seqlen_k                 = max_k;
        a.max_seqlen_q             = max_q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = total_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = kv_layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = 0.125f;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = window_left;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(t.mask_type);
        a.num_splits               = 1;

        ASSERT_EQ(fmha_batch_prefill_get_workspace_size(t, a), 0u);
        testing::internal::CaptureStdout();
        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov(96u, 3u);
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
        }
        const std::string log_out = testing::internal::GetCapturedStdout();
        EXPECT_NE(log_out.find("_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_"),
                  std::string::npos)
            << "Expected M128xN64 o4 specialist dispatch, got: " << log_out;
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_o(q_el);
        d_o.FromDevice(h_o.data());
        const std::vector<std::size_t> rows{
            0, 1, 15, 16, 76, 77, 95, 96, 100, 223, 224, static_cast<std::size_t>(total_q - 1)};
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         k_lens,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         0.125f,
                                         true,
                                         rows,
                                         7,
                                         1.0f,
                                         1.0f,
                                         1.0f,
                                         std::nullopt,
                                         0.0f,
                                         {},
                                         0,
                                         0,
                                         {},
                                         nullptr,
                                         window_left);
    };

    run_n64_gpu(64, ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT, -1);
    run_n64_gpu(64, ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT, 2047);
    run_n64_gpu(128, ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT, 2047);
    run_n64_gpu(128, ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT, -1);
}

TEST(BatchPrefillCodegenApi, D64OnlineSoftmaxSteadyAndPostWarmupSpikeParity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    auto run_anchor_case = [](ck_tile::BlockAttentionKVCacheMemoryLayoutEnum layout,
                              bool post_warmup_jump,
                              bool force_runtime_split) {
        const bool is_vec =
            (layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT);
        const int B  = 1;
        const int hq = 8;
        const int hk = 2;
        const int D  = 64;
        const int P  = 64;
        // force_runtime_split uses Q = 128, K = 16440 (> 16384 runtime-split threshold with
        // non-aligned tail 16440 % 128 == 56) on small grid so SplitKernel runs with lse_out_ptr
        // != nullptr and >= 8 tiles per split; unsplit uses Q = 512, K = 1340 (>= 8 tiles,
        // non-aligned tail 1340 % 128 == 60).
        const int Q         = force_runtime_split ? 128 : 512;
        const int K         = force_runtime_split ? 16440 : 1340;
        const int bt_stride = (K + P - 1) / P;
        const int num_pages = B * bt_stride;
        const std::vector<int32_t> h_sq{0, Q};
        const std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 29 + 5) % num_pages;

        // Build reverse logical-page lookup for deterministic post-warmup logit spike construction.
        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(post_warmup_jump ? 20261215u : 20261216u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());

        // Scale 1.0f with D=64 dot product over 64 dims: setting Q[:, :, 0] = 8.0f and
        // K[t < 768, :, 0] = -4.0f (score ~ -32) vs K[t >= K - 256, :, 0] = +8.0f (score ~ +64)
        // creates a +96 natural-unit (+138.5 log2-unit > 127) late logit spike across distant KV
        // tiles (both unsplit and runtime Split-KV), verifying exact online softmax rescale parity.
        const float scale_s = post_warmup_jump ? 1.0f : 0.125f;
        for(int q = 0; q < Q; ++q)
        {
            for(int h = 0; h < hq; ++h)
            {
                for(int d = 0; d < D; ++d)
                {
                    float v = dist(rng);
                    if(post_warmup_jump && d == 0)
                        v = 8.0f;
                    else if(post_warmup_jump)
                        v *= 0.05f;
                    h_q[(static_cast<std::size_t>(q) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(v);
                }
            }
        }
        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int lp = phys_to_logical[pp];
            for(int t = 0; t < P; ++t)
            {
                const int global_t = lp * P + t;
                for(int h = 0; h < hk; ++h)
                {
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = dist(rng);
                        if(post_warmup_jump && d == 0)
                        {
                            // Place spike past tile 3 in both unsplit (t >= 640) and late KV splits
                            // (t >= K - 256), while keeping early keys strongly negative.
                            kv = (global_t >= K - 256) ? 8.0f : -4.0f;
                        }
                        else if(post_warmup_jump)
                        {
                            kv *= 0.05f;
                        }
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        // Distinct V distribution on early vs late keys so omitting rerun or stale
                        // o_acc accumulation produces > 1.0f output error.
                        const float vv =
                            post_warmup_jump
                                ? ((global_t >= K - 256) ? 0.75f : -0.75f) + 0.1f * dist(rng)
                                : dist(rng);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
                }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        const std::vector<ck_tile::bf16_t> h_o_nan(
            h_q.size(), ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_o.ToDevice(h_o_nan.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_enum::mask_bottom_right);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = scale_s;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(t.mask_type);
        a.num_splits               = 1;

        const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
        if(force_runtime_split)
            ASSERT_GT(ws_bytes, 0u);
        else
            ASSERT_EQ(ws_bytes, 0u);
        ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
        if(ws_bytes > 0u)
        {
            a.o_acc_ptr   = d_ws.GetDeviceBuffer();
            a.o_acc_bytes = ws_bytes;
        }
        const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
        testing::internal::CaptureStdout();
        const float launch_ms        = fmha_batch_prefill(t, a, sc);
        const std::string launch_log = testing::internal::GetCapturedStdout();
        ASSERT_GE(launch_ms, 0.0f) << launch_log;
        EXPECT_NE(launch_log.find("fmha_batch_prefill_d64_bf16_"), std::string::npos)
            << "unexpected dispatched kernel log: " << launch_log;
        EXPECT_NE(launch_log.find("b128x64"), std::string::npos)
            << "expected D64 M128xN64 ASM kernel for GQA=4 Q=" << Q << " log=" << launch_log;
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        std::vector<std::size_t> rows{0, 1, 63, 127};
        if(Q > 128)
        {
            rows.push_back(128);
            rows.push_back(255);
            rows.push_back(static_cast<std::size_t>(Q - 1));
        }
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         scale_s,
                                         true,
                                         rows,
                                         7);
    };

    for(auto layout : {ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,
                       ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT})
    {
        run_anchor_case(layout, false, false);
        run_anchor_case(layout, true, false);
        run_anchor_case(layout, false, true);
        run_anchor_case(layout, true, true);
    }
}

TEST(BatchPrefillCodegenApi, D64M256N64AsmDispatchSplitAndExactSoftmaxParity)
{
    using ck_tile::detail::CanUseFmhaPageTileD64M256N64Asm;
    const auto* const p16 = reinterpret_cast<const void*>(std::uintptr_t{0x10000});
    const auto* const p8  = reinterpret_cast<const void*>(std::uintptr_t{0x10008});

    // 1. Host dispatch predicate unit checks (GQA-8/4/2, dense/causal/SWA, edge & fallback gates).
    EXPECT_TRUE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                true,
                                                false,
                                                true,
                                                -1,
                                                96u,
                                                1,
                                                512,
                                                16384,
                                                16,
                                                2,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                2 * 64,
                                                64 * 64,
                                                2 * 64,
                                                64 * 64,
                                                16 * 64,
                                                64,
                                                64 * 2 * 64,
                                                64 * 2 * 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                false,
                                                true,
                                                false,
                                                -1,
                                                96u,
                                                1,
                                                1024,
                                                8256,
                                                16,
                                                4,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                4 * 64,
                                                64,
                                                4 * 64,
                                                64,
                                                16 * 64,
                                                64,
                                                64 * 4 * 64,
                                                64 * 4 * 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                true,
                                                false,
                                                true,
                                                2047,
                                                96u,
                                                4,
                                                1024,
                                                3200,
                                                16,
                                                8,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                8 * 64,
                                                64 * 64,
                                                8 * 64,
                                                64 * 64,
                                                16 * 64,
                                                64,
                                                64 * 8 * 64,
                                                64 * 8 * 64));
    // Saturated short-KV (m256_wgs = 256 > 2 * 96) stays on M256xN64 ASM.
    EXPECT_TRUE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                true,
                                                false,
                                                true,
                                                -1,
                                                96u,
                                                1,
                                                4096,
                                                8192,
                                                16,
                                                2,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                2 * 64,
                                                64 * 64,
                                                2 * 64,
                                                64 * 64,
                                                16 * 64,
                                                64,
                                                64 * 2 * 64,
                                                64 * 2 * 64));
    // Short-KV (<= 8192) small-grid (<= 2 * num_cus) non-SWA falls back to C++ M64/M128.
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 2048,
                                                 6144,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 256u,
                                                 1,
                                                 8192,
                                                 8192,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    // Small-grid SWA, short K (< 2048), P=0 K<=2048, m256_wgs < 16, odd GQA, BHSD head stride,
    // misaligned pointer, and oversized linear KV stride must all fall back cleanly.
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 2047,
                                                 96u,
                                                 1,
                                                 512,
                                                 16384,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 4,
                                                 512,
                                                 1024,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 4,
                                                 2048,
                                                 2048,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 128,
                                                 16384,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 4,
                                                 512,
                                                 16384,
                                                 12,
                                                 4,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 12 * 64,
                                                 64,
                                                 4 * 64,
                                                 64 * 64,
                                                 4 * 64,
                                                 64 * 64,
                                                 12 * 64,
                                                 64,
                                                 64 * 4 * 64,
                                                 64 * 4 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 512,
                                                 16384,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 64,
                                                 512 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 64,
                                                 512 * 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 512,
                                                 16384,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p8,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 false,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 512,
                                                 16384,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 33554432,
                                                 64,
                                                 2 * 64,
                                                 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));

    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    constexpr int D = 64;
    constexpr int P = 64;

    auto run_api_case = [&](const char* tag,
                            ck_tile::BlockAttentionKVCacheMemoryLayoutEnum layout,
                            mask_enum mask_type,
                            int hq,
                            int hk,
                            const std::vector<int32_t>& h_sq,
                            const std::vector<int32_t>& h_sk,
                            int win_left,
                            bool dynamic_jump,
                            std::optional<std::size_t> expect_ws_bytes,
                            const std::vector<std::size_t>& sample_rows,
                            bool force_96cu = false) {
        SCOPED_TRACE(tag);
        const bool is_vec =
            (layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT);
        const int B       = static_cast<int>(h_sk.size());
        const int total_q = h_sq.back();
        int max_q         = 0;
        int max_k         = 0;
        for(int b = 0; b < B; ++b)
        {
            max_q = std::max(max_q, h_sq[b + 1] - h_sq[b]);
            max_k = std::max(max_k, h_sk[b]);
        }
        const int bt_stride = (max_k + P - 1) / P;
        const int num_pages = B * bt_stride;
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 37 + 11) % num_pages;
        std::vector<int> phys_to_logical_in_batch(num_pages, 0);
        for(int b = 0; b < B; ++b)
            for(int lp = 0; lp < bt_stride; ++lp)
                phys_to_logical_in_batch[h_bt[b * bt_stride + lp]] = lp;

        std::mt19937 rng(dynamic_jump ? 20261219u : 20261218u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const float scale_s = dynamic_jump ? 1.0f : (1.0f / std::sqrt(static_cast<float>(D)));
        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(total_q) * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());
        for(int q = 0; q < total_q; ++q)
            for(int h = 0; h < hq; ++h)
                for(int d = 0; d < D; ++d)
                {
                    float v = dist(rng);
                    if(dynamic_jump)
                        v = (d == 0) ? 8.0f : (v * 0.05f);
                    h_q[(static_cast<std::size_t>(q) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(v);
                }
        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int lp = phys_to_logical_in_batch[pp];
            for(int t = 0; t < P; ++t)
            {
                const int gt = lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = dist(rng);
                        if(dynamic_jump)
                            kv = (d == 0) ? ((gt >= max_k - 256) ? 8.0f : -4.0f) : (kv * 0.05f);
                        const float vv =
                            dynamic_jump
                                ? (((gt >= max_k - 256) ? 0.75f : -0.75f) + 0.1f * dist(rng))
                                : dist(rng);
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }
        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_type);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = max_q;
        a.seqlen_k                 = max_k;
        a.max_seqlen_q             = max_q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = scale_s;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = win_left;
        a.window_size_right        = (mask_type == mask_enum::no_mask) ? -1 : 0;
        a.mask_type                = static_cast<int>(mask_type);
        a.num_splits               = 1;

        std::size_t ws_bytes = 0;
        std::string log_out;
        {
            std::optional<ck_tile::ScopedFmhaFwdTestTopologyOverride> ov;
            if(force_96cu)
                ov.emplace(96u, 3u);
            ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            if(expect_ws_bytes.has_value())
                ASSERT_EQ(ws_bytes, *expect_ws_bytes);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            const float elapsed = fmha_batch_prefill(t, a, sc);
            log_out             = testing::internal::GetCapturedStdout();
            ASSERT_GE(elapsed, 0.0f) << log_out;
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(log_out.find("_b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_"),
                  std::string::npos)
            << log_out;

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        if(mask_type == mask_enum::mask_top_left)
        {
            std::vector<float> q_f32(h_q.size()), o_f32(h_o.size());
            for(std::size_t i = 0; i < h_q.size(); ++i)
            {
                q_f32[i] = ck_tile::type_convert<float>(h_q[i]);
                o_f32[i] = ck_tile::type_convert<float>(h_o[i]);
            }
            const int ql = h_sq[1] - h_sq[0];
            const int kl = h_sk[0];
            std::vector<float> k_seq(static_cast<std::size_t>(hk) * kl * D);
            std::vector<float> v_seq(k_seq.size());
            for(int key = 0; key < kl; ++key)
            {
                const int pp  = h_bt[key / P];
                const int tok = key % P;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t src =
                            ((static_cast<std::size_t>(pp) * P + tok) * hk + h) * D + d;
                        const std::size_t dst = (static_cast<std::size_t>(h) * kl + key) * D + d;
                        k_seq[dst]            = ck_tile::type_convert<float>(h_k_lin[src]);
                        v_seq[dst]            = ck_tile::type_convert<float>(h_v_lin[src]);
                    }
            }
            ref::Sequence seq{};
            seq.q = ref::FloatView{
                q_f32.data(), q_f32.size(), 0, D, static_cast<std::size_t>(hq * D), 1};
            seq.k = ref::FloatView{
                k_seq.data(), k_seq.size(), 0, static_cast<std::size_t>(kl * D), D, 1};
            seq.v = ref::FloatView{
                v_seq.data(), v_seq.size(), 0, static_cast<std::size_t>(kl * D), D, 1};
            seq.query_length       = static_cast<std::size_t>(ql);
            seq.key_length         = static_cast<std::size_t>(kl);
            seq.query_heads        = static_cast<std::size_t>(hq);
            seq.kv_heads           = static_cast<std::size_t>(hk);
            seq.query_dimension    = D;
            seq.value_dimension    = D;
            seq.score_scale        = scale_s;
            seq.is_masked          = [](std::size_t qi, std::size_t ki) { return ki > qi; };
            seq.sampled_query_rows = sample_rows;
            std::vector<ref::Sequence> seqs{std::move(seq)};
            std::vector<ref::Output> outs{ref::Output{
                ref::FloatView{
                    o_f32.data(), o_f32.size(), 0, D, static_cast<std::size_t>(hq * D), 1},
                std::nullopt}};
            const auto gold    = ref::Compute(seqs, 128, std::nullopt);
            const auto metrics = ref::Compare(
                seqs, gold, outs, ref::Thresholds{}, ref::AccuracyContract{7, 128, std::nullopt});
            ASSERT_EQ(metrics.nonfinite_output_count, 0u);
            ASSERT_TRUE(metrics.passed)
                << "max_abs=" << metrics.max_abs_error << " min_cos=" << metrics.min_row_cosine;
        }
        else
        {
            VerifyPagedBatchAgainstReference(h_q,
                                             h_k_lin,
                                             h_v_lin,
                                             h_o,
                                             h_sq,
                                             h_sk,
                                             h_bt,
                                             bt_stride,
                                             P,
                                             hq,
                                             hk,
                                             D,
                                             hq * D,
                                             D,
                                             hq * D,
                                             D,
                                             scale_s,
                                             mask_type != mask_enum::no_mask,
                                             sample_rows,
                                             7,
                                             1.0f,
                                             1.0f,
                                             1.0f,
                                             std::nullopt,
                                             0.0f,
                                             {},
                                             0,
                                             0,
                                             {},
                                             nullptr,
                                             win_left);
        }
    };

    // 1b. Host-only 96-CU & 256-CU ASM runtime-split policy checks (exact-fill, non-divisor
    // S=4/5/9).
    {
        auto check_topo_ws =
            [&](unsigned cus, unsigned xccs, int q_len, int prefix_len, std::size_t expect_ws) {
                ck_tile::ScopedFmhaFwdTestTopologyOverride ov(cus, xccs);
                const int k_len     = q_len + prefix_len;
                const int num_pages = (k_len + P - 1) / P;
                const auto layout =
                    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
                const auto t =
                    MakeBpTraits(D,
                                 "bf16",
                                 P,
                                 layout,
                                 ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                                 mask_enum::mask_bottom_right);

                fmha_batch_prefill_args a{};
                a.q_ptr                    = p16;
                a.k_ptr                    = p16;
                a.v_ptr                    = p16;
                a.o_ptr                    = const_cast<void*>(p16);
                a.seqstart_q_ptr           = p16;
                a.seqlen_k_ptr             = const_cast<void*>(p16);
                a.kv_page_indices          = const_cast<void*>(p16);
                a.batch                    = 1;
                a.seqlen_q                 = q_len;
                a.seqlen_k                 = k_len;
                a.max_seqlen_q             = q_len;
                a.nhead_q                  = 16;
                a.nhead_k                  = 2;
                a.hdim_q                   = D;
                a.hdim_v                   = D;
                a.num_total_pages          = num_pages;
                a.page_block_size          = P;
                a.kv_memory_layout         = layout;
                a.kv_lookup_table          = t.kv_lookup_table;
                a.batch_stride_block_table = num_pages;
                a.stride_q                 = 16 * D;
                a.nhead_stride_q           = D;
                a.stride_k                 = 2 * D;
                a.nhead_stride_k           = P * D;
                a.stride_v                 = 2 * D;
                a.nhead_stride_v           = P * D;
                a.stride_o                 = 16 * D;
                a.nhead_stride_o           = D;
                a.batch_stride_k           = P * 2 * D;
                a.batch_stride_v           = P * 2 * D;
                a.window_size_left         = -1;
                a.window_size_right        = 0;
                a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
                a.num_splits               = 1;
                EXPECT_EQ(fmha_batch_prefill_get_workspace_size(t, a), expect_ws)
                    << "cus=" << cus << " q=" << q_len << " prefix=" << prefix_len;
            };
        check_topo_ws(96u, 3u, 2048, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 3));
        // Wave 5: 96-CU exact splits on base_wgs < slots avoid S=6 oversplitting (S=3 fills 1-2 waves).
        check_topo_ws(96u, 3u, 1024, 130048, ExpectedSplitWorkspaceBytes(1, 16, D, 1024, 3));
        check_topo_ws(96u, 3u, 2048, 129024, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 3));
        // Wave 5: prefix >= 2 * max_seqlen_q enables 2D Tail-Split on q=16384, prefix=32768.
        check_topo_ws(96u, 3u, 16384, 32768, ExpectedSplitWorkspaceBytes(1, 16, D, 1024, 3));
        check_topo_ws(96u, 3u, 4096, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 4096, 3));
        check_topo_ws(96u, 3u, 4096, 16384, ExpectedSplitWorkspaceBytes(1, 16, D, 4096, 3));
        check_topo_ws(96u, 3u, 4464, 65536, 0u);
        check_topo_ws(96u, 3u, 8192, 16384, 0u);
        // 96-CU base_wgs=512 (>= 2 main waves): 2D Tail-Split (tail_rows=2048, S=3) cuts workspace 4x.
        check_topo_ws(96u, 3u, 8192, 32768, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 3));
        check_topo_ws(96u, 3u, 8192, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 3));
        check_topo_ws(96u, 3u, 8192, 131072, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 3));
        // Non-divisor pick_exact_splits fallback: 106/192 -> S=5, 140/192 -> S=4, 20/192 -> S=9.
        check_topo_ws(96u, 3u, 1696, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 1696, 5));
        check_topo_ws(96u, 3u, 2240, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 2240, 4));
        check_topo_ws(96u, 3u, 320, 32768, ExpectedSplitWorkspaceBytes(1, 16, D, 320, 9));
        // 256-CU non-divisor fallback: 280/512 (54.7%) -> S=5 (ceil(1400/512)=3 waves, 0.60x).
        check_topo_ws(256u, 8u, 4464, 65536, ExpectedSplitWorkspaceBytes(1, 16, D, 4464, 5));
    }

    // 2. End-to-end GPU parity across vec & lin layouts.
    for(auto layout : {ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,
                       ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT})
    {
        run_api_case("dense_gqa4_unsplit",
                     layout,
                     mask_enum::no_mask,
                     16,
                     4,
                     {0, 1024, 2048},
                     {8260, 8260},
                     -1,
                     false,
                     0u,
                     {0, 1, 63, 64, 511, 1023},
                     true);
        run_api_case("ragged_causal_unsplit",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 317, 700, 1724},
                     {2340, 2600, 8340},
                     -1,
                     false,
                     0u,
                     {0, 1, 31, 32, 127, 316, 382},
                     true);
        run_api_case("top_left_causal_unsplit",
                     layout,
                     mask_enum::mask_top_left,
                     16,
                     2,
                     {0, 512},
                     {8340},
                     -1,
                     false,
                     0u,
                     {0, 1, 31, 32, 127, 511});
        run_api_case("large_grid_swa2048",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 1024, 2048, 3072, 4096},
                     {3200, 3200, 3200, 3200},
                     2047,
                     false,
                     0u,
                     {0, 31, 32, 511, 1023},
                     true);
        run_api_case("jump_cold_handler_unsplit",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 1536},
                     {8340},
                     -1,
                     true,
                     0u,
                     {0, 1, 31, 32, 255, 511},
                     true);
        run_api_case("jump_cold_handler_full_split_s6",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 512},
                     {16440},
                     -1,
                     true,
                     ExpectedSplitWorkspaceBytes(1, 16, D, 512, 6),
                     {0, 1, 31, 32, 255, 511},
                     true);
        run_api_case("tail_split_2d_kind2",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 3840},
                     {3840 + 24576},
                     -1,
                     false,
                     ExpectedSplitWorkspaceBytes(1, 16, D, 768, 4),
                     {0, 31, 767, 768, 1535, 3839},
                     true);
        run_api_case("nondiv_split_s5",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     2,
                     {0, 1696},
                     {1696 + 16384},
                     -1,
                     false,
                     ExpectedSplitWorkspaceBytes(1, 16, D, 1696, 5),
                     {0, 31, 32, 511, 1023, 1695},
                     true);
        run_api_case("gqa2_swa2048_perwave_bounds",
                     layout,
                     mask_enum::mask_bottom_right,
                     16,
                     8,
                     {0, 4096},
                     {6144},
                     2047,
                     false,
                     0u,
                     {0, 31, 32, 63, 64, 127, 2047, 4095},
                     true);
    }

    // 3. Direct kernel instantiation for pack_shift == 0 BHSD (non-contiguous head strides).
    {
        constexpr int B = 1, Q = 300, K = 2048, hq = 4, hk = 4;
        constexpr int pages = K / P;
        using Traits        = ck_tile::TileFmhaBatchPrefillTraits<
                   true,
                   true,
                   false,
                   false,
                   false,
                   ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                   false,
                   false,
                   false,
                   ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                   2,
                   false,
                   false,
                   P,
                   ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,
                   ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                   ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;
        using Shape = ck_tile::TileFmhaShape<ck_tile::sequence<256, 64, 32, 64, 32, 64>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             ck_tile::sequence<4, 1, 1>,
                                             ck_tile::sequence<16, 16, 32>,
                                             true,
                                             false>;
        using Mask  = ck_tile::SimplifiedGenericAttentionMask<true>;
        using Problem =
            ck_tile::BlockFmhaBatchPrefillPipelineProblem<ck_tile::bf16_t,
                                                          ck_tile::bf16_t,
                                                          ck_tile::bf16_t,
                                                          float,
                                                          float,
                                                          ck_tile::bf16_t,
                                                          uint8_t,
                                                          float,
                                                          ck_tile::bf16_t,
                                                          float,
                                                          ck_tile::bf16_t,
                                                          Shape,
                                                          true,
                                                          ck_tile::ComposedAttention<0u, 1>,
                                                          Mask,
                                                          false,
                                                          P,
                                                          Traits>;
        using Pipeline = ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile<Problem>;
        using EpilogueProblem =
            ck_tile::Default2DEpilogueProblem<float, ck_tile::bf16_t, true, false>;
        using Kernel = ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<
            Pipeline,
            ck_tile::Default2DEpilogue<EpilogueProblem>>;
        static_assert(Kernel::kUseAsmD64M256N64);

        std::mt19937 rng(20261220u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        // BHSD layout: [hq, Q, D] -> stride_q = D, nhead_stride_q = Q * D.
        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(hq) * Q * D);
        std::vector<ck_tile::bf16_t> h_k(static_cast<std::size_t>(pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v(h_k.size());
        for(auto& x : h_q)
            x = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));
        for(std::size_t i = 0; i < h_k.size(); ++i)
        {
            h_k[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));
            h_v[i] = ck_tile::type_convert<ck_tile::bf16_t>(dist(rng));
        }
        const std::vector<int32_t> h_sq{0, Q};
        const std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(pages);
        std::iota(h_bt.begin(), h_bt.end(), 0);

        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k.data());
        d_v.ToDevice(h_v.data());
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_args a{};
        a.q_ptr            = d_q.GetDeviceBuffer();
        a.k_ptr            = d_k.GetDeviceBuffer();
        a.v_ptr            = d_v.GetDeviceBuffer();
        a.o_ptr            = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr   = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr     = d_sk.GetDeviceBuffer();
        a.kv_page_indices  = d_bt.GetDeviceBuffer();
        a.batch            = B;
        a.seqlen_q         = Q;
        a.seqlen_k         = K;
        a.max_seqlen_q     = Q;
        a.hdim_q           = D;
        a.hdim_v           = D;
        a.nhead_q          = hq;
        a.nhead_k          = hk;
        a.num_total_pages  = pages;
        a.page_block_size  = P;
        a.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        a.kv_lookup_table  = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
        a.batch_stride_block_table = pages;
        a.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
        a.stride_q                 = D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = D;
        a.nhead_stride_q           = Q * D;
        a.nhead_stride_k           = D;
        a.nhead_stride_v           = D;
        a.nhead_stride_o           = Q * D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;

        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<Kernel>(a);
        ck_tile::launch_kernel(sc, Kernel::MakeCheckedKernel(kargs, grids));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k,
                                         h_v,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         pages,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         D,
                                         Q * D,
                                         D,
                                         Q * D,
                                         a.scale_s,
                                         true,
                                         {0, 1, 127, 255, 256, 299},
                                         7);
    }
}

TEST(BatchPrefillCodegenApi, D64M128N64AsmDispatchSplitAndExactSoftmaxParity)
{
    using ck_tile::detail::CanUseFmhaPageTileD64M128N64Asm;
    using ck_tile::detail::CanUseFmhaPageTileD64M256N64Asm;
    const auto* const p16 = reinterpret_cast<const void*>(std::uintptr_t{0x10000});
    const auto* const p8  = reinterpret_cast<const void*>(std::uintptr_t{0x10008});

    // 1. Host dispatch predicate checks: P=0 Q=4096 hands off from M256xN64 ASM to M128xN64 ASM
    //    on 96-CU, while GQA-8/4/2 dense/causal/SWA enter M128xN64 ASM and MHA/unaligned reject.
    EXPECT_FALSE(CanUseFmhaPageTileD64M256N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 4096,
                                                 4096,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64Asm(true,
                                                true,
                                                false,
                                                true,
                                                -1,
                                                96u,
                                                1,
                                                4096,
                                                4096,
                                                16,
                                                2,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                2 * 64,
                                                64 * 64,
                                                2 * 64,
                                                64 * 64,
                                                16 * 64,
                                                64,
                                                64 * 2 * 64,
                                                64 * 2 * 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64Asm(true,
                                                false,
                                                true,
                                                false,
                                                -1,
                                                96u,
                                                1,
                                                128,
                                                4224,
                                                16,
                                                4,
                                                64,
                                                64,
                                                p16,
                                                p16,
                                                p16,
                                                p16,
                                                16 * 64,
                                                64,
                                                4 * 64,
                                                64,
                                                4 * 64,
                                                64,
                                                16 * 64,
                                                64,
                                                64 * 4 * 64,
                                                64 * 4 * 64));
    // Reject MHA (num_head_q == num_head_k) and misaligned pointers.
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 1024,
                                                 1024,
                                                 8,
                                                 8,
                                                 64,
                                                 64,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 8 * 64,
                                                 64,
                                                 8 * 64,
                                                 64 * 64,
                                                 8 * 64,
                                                 64 * 64,
                                                 8 * 64,
                                                 64,
                                                 64 * 8 * 64,
                                                 64 * 8 * 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64Asm(true,
                                                 true,
                                                 false,
                                                 true,
                                                 -1,
                                                 96u,
                                                 1,
                                                 1024,
                                                 1024,
                                                 16,
                                                 2,
                                                 64,
                                                 64,
                                                 p8,
                                                 p16,
                                                 p16,
                                                 p16,
                                                 16 * 64,
                                                 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 2 * 64,
                                                 64 * 64,
                                                 16 * 64,
                                                 64,
                                                 64 * 2 * 64,
                                                 64 * 2 * 64));

    int dev_count = 0;
    if(hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0)
        GTEST_SKIP() << "No HIP device available";
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250-only generated batch_prefill test";

    constexpr int D = 64;
    constexpr int P = 64;

    // 1b. Host-only 96-CU & 256-CU M128xN64 ASM Split-KV policy checks (full causal & SWA).
    {
        auto check_m128_ws = [&](unsigned cus,
                                 unsigned xccs,
                                 int q_len,
                                 int prefix_len,
                                 int win_left,
                                 std::size_t expect_ws) {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov(cus, xccs);
            const int k_len     = q_len + prefix_len;
            const int num_pages = (k_len + P - 1) / P;
            const auto layout   = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
            const auto t =
                MakeBpTraits(D,
                             "bf16",
                             P,
                             layout,
                             ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                             mask_enum::mask_bottom_right);
            fmha_batch_prefill_args a{};
            a.q_ptr                    = p16;
            a.k_ptr                    = p16;
            a.v_ptr                    = p16;
            a.o_ptr                    = const_cast<void*>(p16);
            a.seqstart_q_ptr           = p16;
            a.seqlen_k_ptr             = const_cast<void*>(p16);
            a.kv_page_indices          = const_cast<void*>(p16);
            a.batch                    = 1;
            a.seqlen_q                 = q_len;
            a.seqlen_k                 = k_len;
            a.max_seqlen_q             = q_len;
            a.nhead_q                  = 16;
            a.nhead_k                  = 2;
            a.hdim_q                   = D;
            a.hdim_v                   = D;
            a.num_total_pages          = num_pages;
            a.page_block_size          = P;
            a.kv_memory_layout         = layout;
            a.kv_lookup_table          = t.kv_lookup_table;
            a.batch_stride_block_table = num_pages;
            a.stride_q                 = 16 * D;
            a.nhead_stride_q           = D;
            a.stride_k                 = 2 * D;
            a.nhead_stride_k           = P * D;
            a.stride_v                 = 2 * D;
            a.nhead_stride_v           = P * D;
            a.stride_o                 = 16 * D;
            a.nhead_stride_o           = D;
            a.batch_stride_k           = P * 2 * D;
            a.batch_stride_v           = P * 2 * D;
            a.window_size_left         = win_left;
            a.window_size_right        = 0;
            a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
            a.num_splits               = 1;
            EXPECT_EQ(fmha_batch_prefill_get_workspace_size(t, a), expect_ws)
                << "cus=" << cus << " q=" << q_len << " prefix=" << prefix_len
                << " win_left=" << win_left;
        };
        // 96-CU: q128_p4096 -> S=6, q128_p16384 -> S=12, q512_p4096 -> S=3, q1024_p4096 -> S=3,
        // q2048_p4096 -> unsplit, q128_swa -> S=6, q512_swa -> S=3, q1024_swa (p>=4k) -> S=3,
        // q1024_p0_swa -> unsplit, q2048_p4096_swa -> unsplit.
        check_m128_ws(96u, 3u, 128, 4096, -1, ExpectedSplitWorkspaceBytes(1, 16, D, 128, 6));
        check_m128_ws(96u, 3u, 128, 16384, -1, ExpectedSplitWorkspaceBytes(1, 16, D, 128, 12));
        check_m128_ws(96u, 3u, 512, 4096, -1, ExpectedSplitWorkspaceBytes(1, 16, D, 512, 3));
        check_m128_ws(96u, 3u, 1024, 4096, -1, ExpectedSplitWorkspaceBytes(1, 16, D, 1024, 3));
        check_m128_ws(96u, 3u, 2048, 4096, -1, 0u);
        check_m128_ws(96u, 3u, 128, 16384, 2047, ExpectedSplitWorkspaceBytes(1, 16, D, 128, 6));
        check_m128_ws(96u, 3u, 512, 16384, 2047, ExpectedSplitWorkspaceBytes(1, 16, D, 512, 3));
        check_m128_ws(96u, 3u, 1024, 16384, 2047, ExpectedSplitWorkspaceBytes(1, 16, D, 1024, 3));
        check_m128_ws(96u, 3u, 1024, 0, 2047, 0u);
        check_m128_ws(96u, 3u, 2048, 4096, 2047, 0u);
        // 256-CU: q1024_swa -> S=2, q2048_p4096_full -> S=2.
        check_m128_ws(256u, 8u, 1024, 16384, 2047, ExpectedSplitWorkspaceBytes(1, 16, D, 1024, 2));
        check_m128_ws(256u, 8u, 2048, 4096, -1, ExpectedSplitWorkspaceBytes(1, 16, D, 2048, 2));
    }

    // 2. Real GPU execution across unsplit, SWA per-WG split, full-causal split, dense unmasked,
    //    jagged partial tiles, and extreme post-warmup logit spike (100% Exact Online Softmax).
    auto run_m128_gpu = [&](ck_tile::BlockAttentionKVCacheMemoryLayoutEnum layout,
                            mask_enum mask_type,
                            int B,
                            int Q,
                            int K,
                            int hq,
                            int hk,
                            int win_left,
                            bool post_warmup_spike,
                            bool force_96cu,
                            std::vector<std::size_t> sample_rows) {
        const bool is_vec =
            layout == ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
        const int bt_stride = (K + P - 1) / P;
        const int num_pages = B * bt_stride;
        std::vector<int32_t> h_sq(B + 1, 0), h_sk(B, K);
        for(int b = 0; b < B; ++b)
            h_sq[b + 1] = h_sq[b] + Q;
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 31 + 7) % num_pages;

        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(20261221u + static_cast<unsigned>(Q + K + (is_vec ? 17 : 0)));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const float scale_s = post_warmup_spike ? 1.0f : (1.0f / std::sqrt(static_cast<float>(D)));
        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(B) * Q * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());
        for(int row = 0; row < B * Q; ++row)
            for(int h = 0; h < hq; ++h)
                for(int d = 0; d < D; ++d)
                {
                    float v = dist(rng);
                    if(post_warmup_spike)
                        v = (d == 0) ? 8.0f : (v * 0.05f);
                    h_q[(static_cast<std::size_t>(row) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(v);
                }
        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int local_lp = phys_to_logical[pp] % bt_stride;
            for(int t = 0; t < P; ++t)
            {
                const int global_t = local_lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = dist(rng);
                        if(post_warmup_spike)
                            kv = (d == 0) ? ((global_t >= K - 192) ? 8.0f : -4.0f) : (kv * 0.05f);
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        const float vv =
                            post_warmup_spike
                                ? ((global_t >= K - 192) ? 0.75f : -0.75f) + 0.1f * dist(rng)
                                : dist(rng);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;
        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_type);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = B * Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = scale_s;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = win_left;
        a.window_size_right        = (mask_type == mask_enum::no_mask) ? -1 : 0;
        a.mask_type                = static_cast<int>(mask_type);
        a.num_splits               = 1;

        std::string log_out;
        {
            std::optional<ck_tile::ScopedFmhaFwdTestTopologyOverride> ov;
            if(force_96cu)
                ov.emplace(96u, 3u);
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f);
            log_out = testing::internal::GetCapturedStdout();
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(log_out.find("_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_"),
                  std::string::npos)
            << log_out;

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         scale_s,
                                         mask_type != mask_enum::no_mask,
                                         sample_rows,
                                         7,
                                         1.0f,
                                         1.0f,
                                         1.0f,
                                         std::nullopt,
                                         0.0f,
                                         {},
                                         0,
                                         0,
                                         {},
                                         nullptr,
                                         win_left);
    };

    const auto vec = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
    const auto lin = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
    // Unsplit causal + extreme post-warmup logit spike (SHF & LIN)
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 512,
                 1340,
                 16,
                 2,
                 -1,
                 true,
                 true,
                 {0, 1, 31, 32, 255, 511});
    run_m128_gpu(lin,
                 mask_enum::mask_bottom_right,
                 1,
                 512,
                 1340,
                 16,
                 2,
                 -1,
                 true,
                 true,
                 {0, 1, 31, 32, 255, 511});
    // Full-causal Split-K S=6 (q128_p4096) & S=3 (q1024_p4096) + spike
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 128,
                 4224,
                 16,
                 2,
                 -1,
                 true,
                 true,
                 {0, 1, 31, 64, 127});
    run_m128_gpu(lin,
                 mask_enum::mask_bottom_right,
                 1,
                 1024,
                 5120,
                 16,
                 2,
                 -1,
                 false,
                 true,
                 {0, 1, 31, 512, 1023});
    // SWA-2048 per-WG active-KV Split-K: S=6 (q128_p16384_swa, R=1) & S=3 (q1024_p4096_swa, R=2)
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 128,
                 16512,
                 16,
                 2,
                 2047,
                 false,
                 true,
                 {0, 1, 31, 64, 127});
    run_m128_gpu(lin,
                 mask_enum::mask_bottom_right,
                 1,
                 1024,
                 5120,
                 16,
                 2,
                 2047,
                 false,
                 true,
                 {0, 1, 31, 512, 1023});
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 1024,
                 5120,
                 16,
                 2,
                 2047,
                 true,
                 true,
                 {0, 1, 31, 512, 1023});
    // Odd-row tail fallbacks under Split-K SWA-2048: R=1 (Sq=17) & R=2 (Sq=1025)
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 17,
                 4113,
                 16,
                 2,
                 2047,
                 false,
                 true,
                 {0, 1, 7, 15, 16});
    run_m128_gpu(vec,
                 mask_enum::mask_bottom_right,
                 1,
                 1025,
                 5121,
                 16,
                 2,
                 2047,
                 false,
                 true,
                 {0, 1, 511, 1023, 1024});
    // Unmasked dense (s_no) + odd partial Q/K (Sq=53, Sk=317, GQA=4)
    run_m128_gpu(vec, mask_enum::no_mask, 1, 53, 317, 16, 4, -1, false, true, {0, 1, 31, 52});
    run_m128_gpu(lin, mask_enum::no_mask, 1, 53, 317, 16, 4, -1, false, true, {0, 1, 31, 52});
}

TEST(BatchPrefillCodegenApi, SplitMergeNKernel3DGridAdaptiveR1R2Parity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    constexpr int D            = 64;
    constexpr int H            = 16;
    const std::vector<int> sqs = {127, 513, 1025};
    const int B                = static_cast<int>(sqs.size());
    const int ws_seq           = 1025;
    std::vector<int32_t> h_seqstart(B + 1, 0);
    for(int b = 0; b < B; ++b)
        h_seqstart[b + 1] = h_seqstart[b] + sqs[b];
    const int tot_q = h_seqstart.back();

    ck_tile::DeviceMem d_seqstart(h_seqstart.size() * sizeof(int32_t));
    d_seqstart.ToDevice(h_seqstart.data());

    auto run_merge = [&](auto tag_rows, int num_splits) {
        constexpr int R = decltype(tag_rows)::value;
        using MergeK    = ck_tile::FmhaBatchPrefillSplitMergeNKernel<ck_tile::bf16_t, D, R>;
        const std::size_t stride_o_acc    = H * D;
        const std::size_t nhead_stride_oa = D;
        const std::size_t sp_stride_o     = static_cast<std::size_t>(B) * ws_seq * stride_o_acc;
        const std::size_t nh_stride_lse   = static_cast<std::size_t>(B) * ws_seq;
        const std::size_t sp_stride_lse   = static_cast<std::size_t>(H) * nh_stride_lse;

        std::vector<float> h_po(static_cast<std::size_t>(num_splits) * sp_stride_o, 0.0f);
        std::vector<float> h_lse(static_cast<std::size_t>(num_splits) * sp_stride_lse,
                                 -std::numeric_limits<float>::infinity());
        std::mt19937 rng(20261221u + static_cast<unsigned>(R * 31 + num_splits));
        std::uniform_real_distribution<float> d_po(-2.0f, 2.0f);
        std::uniform_real_distribution<float> d_lse(-18.0f, 18.0f);

        for(int b = 0; b < B; ++b)
            for(int q = 0; q < sqs[b]; ++q)
                for(int h = 0; h < H; ++h)
                {
                    const std::size_t ws_row = static_cast<std::size_t>(b) * ws_seq + q;
                    for(int s = 0; s < num_splits; ++s)
                    {
                        // Exercise all-inactive (-inf), single-inactive, and extreme LSE spread.
                        const bool all_dead = (b == 0 && q == 5 && h == 3);
                        const bool one_dead = (s == 0 && ((q + h) % 19 == 0));
                        if(!all_dead && !one_dead)
                            h_lse[s * sp_stride_lse + h * nh_stride_lse + ws_row] = d_lse(rng);
                        const std::size_t ob = s * sp_stride_o + ws_row * stride_o_acc + h * D;
                        for(int d = 0; d < D; ++d)
                            h_po[ob + d] = d_po(rng);
                    }
                }

        ck_tile::DeviceMem d_po_buf(h_po.size() * sizeof(float));
        ck_tile::DeviceMem d_lse_buf(h_lse.size() * sizeof(float));
        ck_tile::DeviceMem d_out(static_cast<std::size_t>(tot_q) * H * D * sizeof(ck_tile::bf16_t));
        d_po_buf.ToDevice(h_po.data());
        d_lse_buf.ToDevice(h_lse.data());
        std::vector<ck_tile::bf16_t> h_nan(
            static_cast<std::size_t>(tot_q) * H * D,
            ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_out.ToDevice(h_nan.data());

        typename MergeK::Kargs mk{static_cast<const float*>(d_po_buf.GetDeviceBuffer()),
                                  static_cast<const float*>(d_lse_buf.GetDeviceBuffer()),
                                  d_out.GetDeviceBuffer(),
                                  static_cast<const int32_t*>(d_seqstart.GetDeviceBuffer()),
                                  H,
                                  num_splits,
                                  ws_seq,
                                  0,
                                  static_cast<ck_tile::index_t>(stride_o_acc),
                                  static_cast<ck_tile::index_t>(nhead_stride_oa),
                                  static_cast<ck_tile::long_index_t>(sp_stride_o),
                                  static_cast<ck_tile::long_index_t>(nh_stride_lse),
                                  static_cast<ck_tile::long_index_t>(sp_stride_lse),
                                  H * D,
                                  D};
        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        ck_tile::launch_kernel(sc, MergeK::MakeCheckedKernel(mk, B, ws_seq));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<ck_tile::bf16_t> h_out(static_cast<std::size_t>(tot_q) * H * D);
        d_out.FromDevice(h_out.data());

        double worst_err = 0.0;
        for(int b = 0; b < B; ++b)
            for(int q = 0; q < sqs[b]; ++q)
                for(int h = 0; h < H; ++h)
                {
                    const std::size_t ws_row = static_cast<std::size_t>(b) * ws_seq + q;
                    double max_lse           = -std::numeric_limits<double>::infinity();
                    for(int s = 0; s < num_splits; ++s)
                        max_lse = std::max<double>(
                            max_lse, h_lse[s * sp_stride_lse + h * nh_stride_lse + ws_row]);
                    double denom = 0.0;
                    std::vector<double> w(num_splits, 0.0);
                    if(std::isfinite(max_lse))
                        for(int s = 0; s < num_splits; ++s)
                        {
                            const double lv = h_lse[s * sp_stride_lse + h * nh_stride_lse + ws_row];
                            if(std::isfinite(lv))
                            {
                                w[s] = std::exp(lv - max_lse);
                                denom += w[s];
                            }
                        }
                    const std::size_t out_base =
                        static_cast<std::size_t>(h_seqstart[b] + q) * H * D + h * D;
                    for(int d = 0; d < D; ++d)
                    {
                        double ref = 0.0;
                        if(denom > 0.0)
                        {
                            for(int s = 0; s < num_splits; ++s)
                                if(w[s] > 0.0)
                                    ref +=
                                        w[s] *
                                        h_po[s * sp_stride_o + ws_row * stride_o_acc + h * D + d];
                            ref /= denom;
                        }
                        const float got = ck_tile::type_convert<float>(h_out[out_base + d]);
                        ASSERT_FALSE(std::isnan(got)) << "R=" << R << " S=" << num_splits;
                        const double err = std::abs(static_cast<double>(got) - ref);
                        worst_err        = std::max(worst_err, err);
                    }
                }
        // BF16 rounding is 0.5 ULP (~0.008 at mag 2.0) + tiny exp2f/rcp tolerance.
        EXPECT_LE(worst_err, 0.016) << "R=" << R << " S=" << num_splits;
    };

    for(int s : {2, 3, 4, 5, 6, 8})
    {
        run_merge(std::integral_constant<int, 1>{}, s);
        run_merge(std::integral_constant<int, 2>{}, s);
    }
}

TEST(BatchPrefillCodegenApi, D64M256N64QPrescaledDualLoopSpikeSafeAndHc4Parity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";
    using Layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum;
    constexpr int D = 64;
    constexpr int P = 64;

    auto run_case = [&](int B,
                        int Q,
                        int K,
                        int hq,
                        int hk,
                        Layout layout,
                        mask_enum mask_type,
                        int win_left,
                        const std::string& mode,
                        bool force_96cu) {
        const bool is_vec       = (layout == Layout::VECTORIZED_LAYOUT);
        const int pages_per_seq = (K + P - 1) / P;
        const int num_pages     = B * pages_per_seq;
        const int bt_stride     = pages_per_seq;

        std::vector<int32_t> h_sq(B + 1, 0), h_sk(B, K);
        for(int b = 0; b < B; ++b)
            h_sq[b + 1] = h_sq[b] + Q;
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 31 + 7) % num_pages;

        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(20261222u + static_cast<unsigned>(Q + K + (is_vec ? 17 : 0)));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const float raw_scale   = 1.0f / std::sqrt(static_cast<float>(D));
        const float qpre_factor = raw_scale * ck_tile::log2e_v<float>;

        std::vector<ck_tile::bf16_t> h_q_pre(static_cast<std::size_t>(B) * Q * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());

        const bool is_late_spike   = (mode == "late_spike");
        const bool is_t0_spike     = (mode == "t0_spike");
        const bool is_t0_underflow = (mode == "t0_underflow");
        const bool is_hc4_div      = (mode == "hc4_divergent_spike");

        for(int row = 0; row < B * Q; ++row)
            for(int h = 0; h < hq; ++h)
                for(int d = 0; d < D; ++d)
                {
                    float v = dist(rng) * qpre_factor;
                    if((is_late_spike || is_t0_spike) && d == 0)
                        v = 12.0f;
                    else if(is_t0_underflow && d == 0)
                        v = 12.0f;
                    else if(is_hc4_div && h == 0 && d == 0)
                        v = 12.0f; // ONLY WG 0 of the 4-WG hc4 cluster hits spike -> divergent Fast/Exact!
                    h_q_pre[(static_cast<std::size_t>(row) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(v);
                }

        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int local_lp = phys_to_logical[pp] % bt_stride;
            for(int t = 0; t < P; ++t)
            {
                const int global_t = local_lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = dist(rng);
                        float vv = dist(rng);
                        if(is_late_spike && d == 0)
                        {
                            // S_log2 = 12 * 13 = +156 (> 127, overflows exp2(S) without LazyMax guard!).
                            kv = (global_t >= K - 256 && global_t < K - 192) ? 13.0f : 0.0f;
                            vv = (global_t >= K - 256 && global_t < K - 192) ? 0.85f : -0.65f;
                        }
                        else if(is_t0_spike && d == 0)
                        {
                            kv = (global_t < 64) ? 13.0f : 0.0f;
                            vv = (global_t < 64) ? 0.80f : -0.40f;
                        }
                        else if(is_t0_underflow && d == 0)
                        {
                            // S_log2 = 12 * (-12.5) = -150 (< -126, would flush all exp2(S) to 0 without Tile-0 check!).
                            kv = -12.5f + 0.01f * static_cast<float>(global_t & 7);
                            vv = 0.6f + 0.2f * dist(rng);
                        }
                        else if(is_hc4_div && h == 0 && d == 0)
                        {
                            // Late spike at K-1024..K-960 for kv_head=0 -> ONLY q_head=0 overflows, q_heads 1..7 stay Fast!
                            kv = (global_t >= K - 1024 && global_t < K - 960) ? 13.0f : 0.0f;
                            vv = (global_t >= K - 1024 && global_t < K - 960) ? 0.9f : -0.5f;
                        }
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;
        ck_tile::DeviceMem d_q(h_q_pre.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q_pre.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q_pre.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        std::vector<ck_tile::bf16_t> h_nan(
            h_q_pre.size(),
            ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_o.ToDevice(h_nan.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_type);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = B * Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = raw_scale;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = win_left;
        a.window_size_right        = (mask_type == mask_enum::no_mask) ? -1 : 0;
        a.mask_type                = static_cast<int>(mask_type);
        a.num_splits               = 1;
        a.q_prescaled              = true;

        std::string log_out;
        {
            std::optional<ck_tile::ScopedFmhaFwdTestTopologyOverride> ov;
            if(force_96cu)
                ov.emplace(96u, 3u);
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << "mode=" << mode;
            log_out = testing::internal::GetCapturedStdout();
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << "mode=" << mode;
        if(mode == "m128_fallback")
            EXPECT_NE(log_out.find("_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_"),
                      std::string::npos)
                << "mode=" << mode << " log=" << log_out;
        else
        {
            EXPECT_NE(log_out.find("_b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_"),
                      std::string::npos)
                << "mode=" << mode << " log=" << log_out;
            EXPECT_NE(log_out.find("[asm_qpre]"), std::string::npos)
                << "expected [asm_qpre] tag for mode=" << mode << " log=" << log_out;
        }

        std::vector<ck_tile::bf16_t> h_o(h_q_pre.size());
        d_o.FromDevice(h_o.data());
        for(std::size_t i = 0; i < h_o.size(); ++i)
        {
            const float fv = ck_tile::type_convert<float>(h_o[i]);
            ASSERT_TRUE(std::isfinite(fv)) << "Non-finite output in mode=" << mode << " idx=" << i;
        }
        VerifyPagedBatchAgainstReference(h_q_pre,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         ck_tile::log2e_rcp_v<float>,
                                         mask_type != mask_enum::no_mask,
                                         std::vector<std::size_t>{
                                             0u, 1u, 15u, 63u, 127u, 255u,
                                             static_cast<std::size_t>(Q / 2),
                                             static_cast<std::size_t>(Q - 1)},
                                         7,
                                         1.0f,
                                         1.0f,
                                         1.0f,
                                         std::nullopt,
                                         0.0f,
                                         {},
                                         0,
                                         0,
                                         {},
                                         nullptr,
                                         win_left);
    };

    for(auto layout : {Layout::VECTORIZED_LAYOUT, Layout::LINEAR_LAYOUT})
    {
        // 1. Normal Fast Loop: unsplit M256N64 (causal, dense, SWA2048) + split M256N64
        run_case(1, 2048, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "normal", true);
        run_case(1, 512, 10240, 32, 4, layout, mask_enum::no_mask, -1, "normal_dense", true);
        run_case(1, 2048, 4096, 32, 4, layout, mask_enum::mask_bottom_right, 2048, "normal_swa", true);
        // 2. Late Spike: Fast Loop -> LazyMax Guard -> Cold Exact Handler -> v_pk_add Exact Loop
        run_case(1, 2048, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "late_spike", true);
        // 3. Tile-0 Overflow Spike -> direct Exact v_pk_add Loop
        run_case(1, 512, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "t0_spike", true);
        // 4. Tile-0 Severe Negative Underflow (-150 log2) -> direct Exact v_pk_add Loop
        run_case(1, 512, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "t0_underflow", true);
        // 5. Divergent Fast/Exact WGs inside 4-WG hc4 Cluster + Runtime Split-K (GQA=8, K=16384)
        run_case(1, 512, 16384, 32, 4, layout, mask_enum::mask_bottom_right, -1,
                 "hc4_divergent_spike", true);
        // 6. Non-M256N64 fallback (M128N64 ASM): q_prescaled keeps kargs.scale_s = 1.0f exact parity
        run_case(1, 512, 4096, 16, 2, layout, mask_enum::mask_bottom_right, -1, "m128_fallback", true);
    }

    // 6. Contract refusal with valid buffers + positive control: logits_soft_cap succeeds when
    //    q_prescaled=false and is refused solely when toggling q_prescaled=true.
    {
        constexpr int rQ = 256, rK = 1024, rHq = 8, rHk = 1, rPages = rK / P;
        auto t = MakeBpTraits(D,
                              "bf16",
                              P,
                              Layout::LINEAR_LAYOUT,
                              ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                              mask_enum::mask_bottom_right);
        t.has_logits_soft_cap = true;
        std::vector<int32_t> h_sq{0, rQ}, h_sk{rK}, h_bt(rPages);
        for(int i = 0; i < rPages; ++i)
            h_bt[i] = i;
        ck_tile::DeviceMem d_q(static_cast<std::size_t>(rQ) * rHq * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(static_cast<std::size_t>(rPages) * P * rHk * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(static_cast<std::size_t>(rPages) * P * rHk * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(static_cast<std::size_t>(rQ) * rHq * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.SetZero();
        d_k.SetZero();
        d_v.SetZero();
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = 1;
        a.seqlen_q                 = rQ;
        a.max_seqlen_q             = rQ;
        a.seqlen_k                 = rK;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = rHq;
        a.nhead_k                  = rHk;
        a.num_total_pages          = rPages;
        a.page_block_size          = P;
        a.kv_memory_layout         = Layout::LINEAR_LAYOUT;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = rPages;
        a.scale_s                  = 0.125f;
        a.stride_q                 = rHq * D;
        a.stride_k                 = rHk * D;
        a.stride_v                 = rHk * D;
        a.stride_o                 = rHq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = D;
        a.nhead_stride_v           = D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * rHk * D;
        a.batch_stride_v           = P * rHk * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.logits_soft_cap          = 30.0f;
        a.num_splits               = 1;
        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        a.q_prescaled              = false;
        ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << "positive control (softcap without q_prescaled) must succeed";
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        a.q_prescaled = true;
        EXPECT_LT(fmha_batch_prefill(t, a, sc), 0.0f) << "softcap + q_prescaled must be refused";
    }
}


TEST(BatchPrefillCodegenApi, D64M256N64DefaultNoLMAndGuardedMaxParity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";
    using Layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum;
    constexpr int D = 64;
    constexpr int P = 64;

    auto run_case = [&](int B,
                        int Q,
                        int K,
                        int hq,
                        int hk,
                        Layout layout,
                        mask_enum mask_type,
                        int win_left,
                        const std::string& mode,
                        bool force_96cu,
                        bool use_guarded_max = false) {
        const bool is_vec       = (layout == Layout::VECTORIZED_LAYOUT);
        const int pages_per_seq = (K + P - 1) / P;
        const int num_pages     = B * pages_per_seq;
        const int bt_stride     = pages_per_seq;

        std::vector<int32_t> h_sq(B + 1, 0), h_sk(B, K);
        for(int b = 0; b < B; ++b)
            h_sq[b + 1] = h_sq[b] + Q;
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 31 + 7) % num_pages;

        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(20261223u + static_cast<unsigned>(Q + K + (is_vec ? 19 : 0)));
        std::normal_distribution<float> ndist(0.0f, (mode == "sigma18_spike") ? 1.8f : 1.0f);
        const float raw_scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(B) * Q * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());

        for(std::size_t i = 0; i < h_q.size(); ++i)
            h_q[i] = ck_tile::type_convert<ck_tile::bf16_t>(ndist(rng));
        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int local_lp = phys_to_logical[pp] % bt_stride;
            for(int t = 0; t < P; ++t)
            {
                const int global_t = local_lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = ndist(rng);
                        float vv = ndist(rng) * 0.5f;
                        if(mode == "sigma18_spike" && global_t == K - 192)
                            kv = 12.0f * (d == 0 ? 1.0f : 0.0f);
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;
        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        std::vector<ck_tile::bf16_t> h_nan(
            h_q.size(),
            ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_o.ToDevice(h_nan.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_type);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = B;
        a.seqlen_q                 = B * Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = raw_scale;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = win_left;
        a.window_size_right        = (mask_type == mask_enum::no_mask) ? -1 : 0;
        a.mask_type                = static_cast<int>(mask_type);
        a.num_splits               = 1;
        a.guarded_max              = use_guarded_max;

        std::string log_out;
        {
            std::optional<ck_tile::ScopedFmhaFwdTestTopologyOverride> ov;
            if(force_96cu)
                ov.emplace(96u, 3u);
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << "mode=" << mode;
            log_out = testing::internal::GetCapturedStdout();
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << "mode=" << mode;
        EXPECT_NE(log_out.find("_b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_"),
                  std::string::npos)
            << "mode=" << mode << " log=" << log_out;
        const std::string expected_tag = use_guarded_max ? "[asm_guarded_max]" : "[asm_nolm]";
        EXPECT_NE(log_out.find(expected_tag), std::string::npos)
            << "expected " << expected_tag << " for mode=" << mode << " log=" << log_out;

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        for(std::size_t i = 0; i < h_o.size(); ++i)
        {
            const float fv = ck_tile::type_convert<float>(h_o[i]);
            ASSERT_TRUE(std::isfinite(fv)) << "Non-finite output in mode=" << mode << " idx=" << i;
        }
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         raw_scale,
                                         mask_type != mask_enum::no_mask,
                                         std::vector<std::size_t>{
                                             0u, 1u, 15u, 63u, 127u, 255u,
                                             static_cast<std::size_t>(Q / 2),
                                             static_cast<std::size_t>(Q - 1)},
                                         7,
                                         1.0f,
                                         1.0f,
                                         1.0f,
                                         std::nullopt,
                                         0.0f,
                                         {},
                                         0,
                                         0,
                                         {},
                                         nullptr,
                                         win_left);
    };

    for(auto layout : {Layout::VECTORIZED_LAYOUT, Layout::LINEAR_LAYOUT})
    {
        // 1. Unsplit Causal, Unmasked Dense, Prefix-SWA, and P=0 SWA (Default-LPT)
        run_case(1, 2048, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "causal", true);
        run_case(1, 512, 10240, 32, 4, layout, mask_enum::no_mask, -1, "dense", true);
        run_case(1, 2048, 4096, 32, 4, layout, mask_enum::mask_bottom_right, 2048, "swa_pref", true);
        run_case(2, 4096, 4096, 16, 2, layout, mask_enum::mask_bottom_right, 2048, "swa_p0_lpt", true);
        // 2. High-variance sigma=1.8 + late spike + 4-WG hc4 + Runtime Split-KV (GQA=8, K=16384)
        run_case(1, 512, 16384, 32, 4, layout, mask_enum::mask_bottom_right, -1, "sigma18_spike", true);
        // 3. Opt-in guarded_max=true (LazyMax-Exact L<=4096 + Cold Exact Handler): causal + dense + spike
        run_case(1, 2048, 10240, 32, 4, layout, mask_enum::mask_bottom_right, -1, "guarded_causal", true, true);
        run_case(1, 512, 10240, 32, 4, layout, mask_enum::no_mask, -1, "guarded_dense", true, true);
        run_case(1, 512, 16384, 32, 4, layout, mask_enum::mask_bottom_right, -1, "guarded_sigma18_spike", true, true);
    }

    // 4. Contract refusal with valid buffers + positive controls: q_prescaled and guarded_max
    //    each succeed individually on the M256xN64 ASM arm and are refused when both are set.
    {
        constexpr int rQ = 512, rK = 10240, rHq = 32, rHk = 4, rPages = rK / P;
        auto t = MakeBpTraits(D,
                              "bf16",
                              P,
                              Layout::VECTORIZED_LAYOUT,
                              ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                              mask_enum::mask_bottom_right);
        std::vector<int32_t> h_sq{0, rQ}, h_sk{rK}, h_bt(rPages);
        for(int i = 0; i < rPages; ++i)
            h_bt[i] = i;
        ck_tile::DeviceMem d_q(static_cast<std::size_t>(rQ) * rHq * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(static_cast<std::size_t>(rPages) * P * rHk * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(static_cast<std::size_t>(rPages) * P * rHk * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(static_cast<std::size_t>(rQ) * rHq * D * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.SetZero();
        d_k.SetZero();
        d_v.SetZero();
        d_o.SetZero();
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = 1;
        a.seqlen_q                 = rQ;
        a.max_seqlen_q             = rQ;
        a.seqlen_k                 = rK;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = rHq;
        a.nhead_k                  = rHk;
        a.num_total_pages          = rPages;
        a.page_block_size          = P;
        a.kv_memory_layout         = Layout::VECTORIZED_LAYOUT;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = rPages;
        a.scale_s                  = 0.125f;
        a.stride_q                 = rHq * D;
        a.stride_k                 = rHk * D;
        a.stride_v                 = rHk * D;
        a.stride_o                 = rHq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = P * D;
        a.nhead_stride_v           = P * D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * rHk * D;
        a.batch_stride_v           = P * rHk * D;
        a.window_size_left         = -1;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;
        ck_tile::ScopedFmhaFwdTestTopologyOverride ov_96(96u, 3u);
        const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
        a.q_prescaled = false;
        a.guarded_max = true;
        ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << "positive control (guarded_max only) must succeed";
        a.q_prescaled = true;
        a.guarded_max = false;
        ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << "positive control (q_prescaled only) must succeed";
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        a.q_prescaled = true;
        a.guarded_max = true;
        EXPECT_LT(fmha_batch_prefill(t, a, sc), 0.0f) << "q_prescaled + guarded_max must be refused";
    }
}

TEST(BatchPrefillCodegenApi, D64AsmSwaLeftEdgePoisonKeyParity)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";
    using Layout    = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum;
    constexpr int D = 64;
    constexpr int P = 64;

    auto run_swa_poison = [&](int Q,
                              int K,
                              int hq,
                              int hk,
                              Layout layout,
                              int win_left,
                              bool expect_m256,
                              bool use_guarded_max,
                              bool use_q_prescaled,
                              const std::string& tag) {
        const bool is_vec       = (layout == Layout::VECTORIZED_LAYOUT);
        const int pages_per_seq = (K + P - 1) / P;
        const int num_pages     = pages_per_seq;
        const int bt_stride     = pages_per_seq;
        const int offset        = K - Q;

        // Place poison keys strictly at k_lo(q) - 1 on unaligned (non-64-multiple) left window
        // edges inside active 64-token KV tiles:
        //  - k_poison_all = k_lo(0) - 1: masked out for EVERY query row q >= 0, so extreme K/V
        //    values must produce zero leakage into q = 0 (or any row).
        //  - k_poison_q32 = k_lo(32) - 1 and k_poison_q128 = k_lo(128) - 1: valid & dominant for
        //    q = 31 / q = 127, strictly masked out at k_lo - 1 for q = 32 / q = 128.
        const int k_poison_all  = offset - win_left - 1;
        const int k_poison_q32  = 32 + offset - win_left - 1;
        const int k_poison_q128 = 128 + offset - win_left - 1;
        ASSERT_GE(k_poison_all, 0) << tag;
        ASSERT_NE((offset - win_left) % 64, 0) << "expected unaligned SWA left edge: " << tag;

        std::vector<int32_t> h_sq{0, Q};
        std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 19 + 5) % num_pages;

        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(20261226u + static_cast<unsigned>(Q + K + win_left + (is_vec ? 23 : 0)));
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        const float raw_scale   = 1.0f / std::sqrt(static_cast<float>(D));
        const float qpre_factor = raw_scale * ck_tile::log2e_v<float>;

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());

        for(int row = 0; row < Q; ++row)
            for(int h = 0; h < hq; ++h)
                for(int d = 0; d < D; ++d)
                {
                    const float qv = (d == 0) ? 8.0f : dist(rng);
                    const float q_stored = use_q_prescaled ? (qv * qpre_factor) : qv;
                    h_q[(static_cast<std::size_t>(row) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(q_stored);
                }

        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int local_lp = phys_to_logical[pp];
            for(int t = 0; t < P; ++t)
            {
                const int global_t = local_lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = (d == 0) ? 0.0f : dist(rng);
                        float vv = dist(rng);
                        if(global_t == k_poison_all)
                        {
                            kv = (d == 0) ? 60.0f : 0.0f;
                            vv = 80.0f;
                        }
                        else if(global_t == k_poison_q32 || global_t == k_poison_q128)
                        {
                            kv = (d == 0) ? 16.0f : 0.0f;
                            vv = 6.0f;
                        }
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;
        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        std::vector<ck_tile::bf16_t> h_nan(
            h_q.size(),
            ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_o.ToDevice(h_nan.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_enum::mask_bottom_right);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = 1;
        a.seqlen_q                 = Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = raw_scale;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = win_left;
        a.window_size_right        = 0;
        a.mask_type                = static_cast<int>(mask_enum::mask_bottom_right);
        a.num_splits               = 1;
        a.guarded_max              = use_guarded_max;
        a.q_prescaled              = use_q_prescaled;

        std::string log_out;
        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov(96u, 3u);
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << tag;
            log_out = testing::internal::GetCapturedStdout();
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << tag;
        const std::string expected_kernel =
            expect_m256 ? "_b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_"
                        : "_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_";
        EXPECT_NE(log_out.find(expected_kernel), std::string::npos) << tag << " log=" << log_out;
        if(expect_m256)
        {
            const std::string expected_tag =
                use_q_prescaled ? "[asm_qpre]" : (use_guarded_max ? "[asm_guarded_max]" : "[asm_nolm]");
            EXPECT_NE(log_out.find(expected_tag), std::string::npos) << tag << " log=" << log_out;
        }

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        for(std::size_t i = 0; i < h_o.size(); ++i)
        {
            const float fv = ck_tile::type_convert<float>(h_o[i]);
            ASSERT_TRUE(std::isfinite(fv)) << "Non-finite output in " << tag << " idx=" << i;
        }
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         use_q_prescaled ? ck_tile::log2e_rcp_v<float> : raw_scale,
                                         true,
                                         std::vector<std::size_t>{0u,
                                                                  1u,
                                                                  15u,
                                                                  31u,
                                                                  32u,
                                                                  33u,
                                                                  63u,
                                                                  64u,
                                                                  127u,
                                                                  128u,
                                                                  129u,
                                                                  255u,
                                                                  static_cast<std::size_t>(Q / 2),
                                                                  static_cast<std::size_t>(Q / 2 + 1),
                                                                  static_cast<std::size_t>(Q - 1)},
                                         7,
                                         1.0f,
                                         1.0f,
                                         1.0f,
                                         std::nullopt,
                                         0.0f,
                                         {},
                                         0,
                                         0,
                                         {},
                                         nullptr,
                                         win_left);
    };

    for(auto layout : {Layout::VECTORIZED_LAYOUT, Layout::LINEAR_LAYOUT})
    {
        for(int win_left : {301, 319})
        {
            // M256xN64 ASM: default nolm, guarded_max, and q_prescaled
            run_swa_poison(2048, 4096, 32, 4, layout, win_left, true, false, false, "m256_nolm");
            run_swa_poison(2048, 4096, 32, 4, layout, win_left, true, true, false, "m256_guarded");
            run_swa_poison(2048, 4096, 32, 4, layout, win_left, true, false, true, "m256_qpre");
            // M128xN64 ASM: Bank-0 occ=4 exact online softmax
            run_swa_poison(512, 2048, 16, 2, layout, win_left, false, false, false, "m128_asm");
        }
    }
}

TEST(BatchPrefillCodegenApi, D64AsmTwoStageEscalatingRowMaxOverflowStress)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";
    using Layout    = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum;
    constexpr int D = 64;
    constexpr int P = 64;

    auto run_escalating = [&](int Q,
                              int K,
                              int hq,
                              int hk,
                              Layout layout,
                              mask_enum mask_type,
                              bool expect_m256,
                              bool use_guarded_max,
                              const std::string& tag) {
        const bool is_vec       = (layout == Layout::VECTORIZED_LAYOUT);
        const int pages_per_seq = (K + P - 1) / P;
        const int num_pages     = pages_per_seq;
        const int bt_stride     = pages_per_seq;

        std::vector<int32_t> h_sq{0, Q};
        std::vector<int32_t> h_sk{K};
        std::vector<int32_t> h_bt(num_pages);
        for(int i = 0; i < num_pages; ++i)
            h_bt[i] = (i * 29 + 11) % num_pages;

        std::vector<int> phys_to_logical(num_pages, 0);
        for(int lp = 0; lp < num_pages; ++lp)
            phys_to_logical[h_bt[lp]] = lp;

        std::mt19937 rng(20261227u + static_cast<unsigned>(Q + K + (is_vec ? 37 : 0)));
        std::uniform_real_distribution<float> tiny(-0.08f, 0.08f);
        const float raw_scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * hq * D);
        std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(num_pages) * P * hk * D);
        std::vector<ck_tile::bf16_t> h_v_lin(h_k_lin.size());

        // Q[d=0] = 8.0 => Q_0 * (1/sqrt(64)) * log2(e) = 1.44269504 per unit of K[d=0]:
        //  - Early tiles [0, 512): K[d=0] = 0 -> S_log2 ~ 0
        //  - Stage-1 distant tile [512, 576): K[d=0] = 62.5 -> S_log2 ~ +90.17 (< 127)
        //  - Quiet gap [576, K-512): K[d=0] = 0 -> S_log2 ~ 0
        //  - Stage-2 distant tile [K-512, K-448): K[d=0] = 125.0 / 124.5 -> S_log2 ~ +180.34 /
        //    +179.62 (> 127; stale old_m ~ 0 overflows exp2 to +inf/NaN, and dual peaks force a
        //    non-trivial ~62%/38% softmax blend at +180 log2 scale).
        for(int row = 0; row < Q; ++row)
            for(int h = 0; h < hq; ++h)
                for(int d = 0; d < D; ++d)
                {
                    const float qv = (d == 0) ? 8.0f : tiny(rng);
                    h_q[(static_cast<std::size_t>(row) * hq + h) * D + d] =
                        ck_tile::type_convert<ck_tile::bf16_t>(qv);
                }

        for(int pp = 0; pp < num_pages; ++pp)
        {
            const int local_lp = phys_to_logical[pp];
            for(int t = 0; t < P; ++t)
            {
                const int global_t = local_lp * P + t;
                for(int h = 0; h < hk; ++h)
                    for(int d = 0; d < D; ++d)
                    {
                        const std::size_t idx =
                            ((static_cast<std::size_t>(pp) * P + t) * hk + h) * D + d;
                        float kv = (d == 0) ? 0.0f : tiny(rng);
                        float vv = -0.65f + tiny(rng);
                        if(global_t >= 512 && global_t < 576)
                        {
                            kv = (d == 0) ? 62.5f : tiny(rng);
                            vv = 0.25f + tiny(rng);
                        }
                        else if(global_t >= K - 512 && global_t < K - 448)
                        {
                            const bool even_tok = ((global_t & 1) == 0);
                            kv                  = (d == 0) ? (even_tok ? 125.0f : 124.5f) : tiny(rng);
                            vv                  = (even_tok ? 0.90f : -0.35f) + tiny(rng);
                        }
                        h_k_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(kv);
                        h_v_lin[idx] = ck_tile::type_convert<ck_tile::bf16_t>(vv);
                    }
            }
        }

        const auto h_k_dev = is_vec ? VectorizePool(h_k_lin, num_pages, P, hk, D, true) : h_k_lin;
        const auto h_v_dev = is_vec ? VectorizePool(h_v_lin, num_pages, P, hk, D, false) : h_v_lin;
        ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_k(h_k_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_v(h_v_dev.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
        ck_tile::DeviceMem d_sq(h_sq.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_sk(h_sk.size() * sizeof(int32_t));
        ck_tile::DeviceMem d_bt(h_bt.size() * sizeof(int32_t));
        d_q.ToDevice(h_q.data());
        d_k.ToDevice(h_k_dev.data());
        d_v.ToDevice(h_v_dev.data());
        std::vector<ck_tile::bf16_t> h_nan(
            h_q.size(),
            ck_tile::type_convert<ck_tile::bf16_t>(std::numeric_limits<float>::quiet_NaN()));
        d_o.ToDevice(h_nan.data());
        d_sq.ToDevice(h_sq.data());
        d_sk.ToDevice(h_sk.data());
        d_bt.ToDevice(h_bt.data());

        const auto t =
            MakeBpTraits(D,
                         "bf16",
                         P,
                         layout,
                         ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,
                         mask_type);
        fmha_batch_prefill_args a{};
        a.q_ptr                    = d_q.GetDeviceBuffer();
        a.k_ptr                    = d_k.GetDeviceBuffer();
        a.v_ptr                    = d_v.GetDeviceBuffer();
        a.o_ptr                    = d_o.GetDeviceBuffer();
        a.seqstart_q_ptr           = d_sq.GetDeviceBuffer();
        a.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
        a.kv_page_indices          = d_bt.GetDeviceBuffer();
        a.batch                    = 1;
        a.seqlen_q                 = Q;
        a.seqlen_k                 = K;
        a.max_seqlen_q             = Q;
        a.hdim_q                   = D;
        a.hdim_v                   = D;
        a.nhead_q                  = hq;
        a.nhead_k                  = hk;
        a.num_total_pages          = num_pages;
        a.page_block_size          = P;
        a.kv_memory_layout         = layout;
        a.kv_lookup_table          = t.kv_lookup_table;
        a.batch_stride_block_table = bt_stride;
        a.scale_s                  = raw_scale;
        a.stride_q                 = hq * D;
        a.stride_k                 = hk * D;
        a.stride_v                 = hk * D;
        a.stride_o                 = hq * D;
        a.nhead_stride_q           = D;
        a.nhead_stride_k           = is_vec ? P * D : D;
        a.nhead_stride_v           = is_vec ? P * D : D;
        a.nhead_stride_o           = D;
        a.batch_stride_k           = P * hk * D;
        a.batch_stride_v           = P * hk * D;
        a.window_size_left         = -1;
        a.window_size_right        = (mask_type == mask_enum::no_mask) ? -1 : 0;
        a.mask_type                = static_cast<int>(mask_type);
        a.num_splits               = 1;
        a.guarded_max              = use_guarded_max;

        std::string log_out;
        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride ov(96u, 3u);
            const std::size_t ws_bytes = fmha_batch_prefill_get_workspace_size(t, a);
            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws_bytes, 16u));
            if(ws_bytes > 0u)
            {
                a.o_acc_ptr   = d_ws.GetDeviceBuffer();
                a.o_acc_bytes = ws_bytes;
            }
            testing::internal::CaptureStdout();
            const ck_tile::stream_config sc{nullptr, false, 1, 0, 1};
            ASSERT_GE(fmha_batch_prefill(t, a, sc), 0.0f) << tag;
            log_out = testing::internal::GetCapturedStdout();
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << tag;
        const std::string expected_kernel =
            expect_m256 ? "_b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_"
                        : "_b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_";
        EXPECT_NE(log_out.find(expected_kernel), std::string::npos) << tag << " log=" << log_out;
        if(expect_m256)
        {
            const std::string expected_tag = use_guarded_max ? "[asm_guarded_max]" : "[asm_nolm]";
            EXPECT_NE(log_out.find(expected_tag), std::string::npos) << tag << " log=" << log_out;
        }

        std::vector<ck_tile::bf16_t> h_o(h_q.size());
        d_o.FromDevice(h_o.data());
        for(std::size_t i = 0; i < h_o.size(); ++i)
        {
            const float fv = ck_tile::type_convert<float>(h_o[i]);
            ASSERT_TRUE(std::isfinite(fv)) << "Non-finite output in " << tag << " idx=" << i;
        }
        VerifyPagedBatchAgainstReference(h_q,
                                         h_k_lin,
                                         h_v_lin,
                                         h_o,
                                         h_sq,
                                         h_sk,
                                         h_bt,
                                         bt_stride,
                                         P,
                                         hq,
                                         hk,
                                         D,
                                         hq * D,
                                         D,
                                         hq * D,
                                         D,
                                         raw_scale,
                                         mask_type != mask_enum::no_mask,
                                         std::vector<std::size_t>{
                                             0u,
                                             1u,
                                             63u,
                                             127u,
                                             255u,
                                             static_cast<std::size_t>(Q / 2),
                                             static_cast<std::size_t>((Q * 3) / 4),
                                             static_cast<std::size_t>(Q - 65),
                                             static_cast<std::size_t>(Q - 1)},
                                         7);
    };

    for(auto layout : {Layout::VECTORIZED_LAYOUT, Layout::LINEAR_LAYOUT})
    {
        for(auto mask_type : {mask_enum::mask_bottom_right, mask_enum::no_mask})
        {
            // M256xN64 ASM default nolm & opt-in guarded_max (causal + dense)
            run_escalating(2048, 4096, 32, 4, layout, mask_type, true, false, "m256_nolm");
            run_escalating(2048, 4096, 32, 4, layout, mask_type, true, true, "m256_guarded");
            // M128xN64 ASM (causal + dense)
            run_escalating(512, 4096, 16, 2, layout, mask_type, false, false, "m128_asm");
        }
    }
}


TEST(BatchPrefillCodegenApi, DirectCppRoutingPredicatesContract)
{
    using ck_tile::detail::CanUseFmhaPageTileD128M256W8;
    using ck_tile::detail::CanUseFmhaPageTileD64M128N64;
    using ck_tile::detail::CanUseFmhaPageTileM256W8;
    using ck_tile::detail::ComputeFmhaPageTilePackedNumBlocks;

    // 1. ComputeFmhaPageTilePackedNumBlocks: packed GQA=8 (pack_g=8, pk_m=16) vs unpacked GQA=1.
    EXPECT_EQ(ComputeFmhaPageTilePackedNumBlocks(
                  true, true, -1, 1, 64, 32, 4, 64, 64, 8, 32 * 64, 64, 32 * 64, 64, 128),
              16u);
    EXPECT_EQ(ComputeFmhaPageTilePackedNumBlocks(
                  false, true, -1, 1, 64, 32, 4, 64, 64, 8, 32 * 64, 64, 32 * 64, 64, 128),
              32u);
    // Non-contiguous head stride disables packing on k_n0 == 64; unaligned head stride disables
    // packing even on k_n0 == 128.
    EXPECT_EQ(ComputeFmhaPageTilePackedNumBlocks(
                  true, true, -1, 1, 64, 32, 4, 64, 64, 8, 32 * 64, 128, 32 * 64, 64, 128, 64),
              32u);
    EXPECT_EQ(ComputeFmhaPageTilePackedNumBlocks(
                  true, true, -1, 1, 64, 32, 4, 64, 64, 8, 32 * 64, 66, 32 * 64, 64, 128),
              32u);

    // 2. CanUseFmhaPageTileM256W8: WGP boundaries on 96-CU (48 WGPs) and 256-CU (128 WGPs),
    //    prefix thresholds 12288 / 49152, SWA refusal, and GQA<8 refusal.
    EXPECT_TRUE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 96u, 1, 256, 12544, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 96u, 1, 256, 12543, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    // WGP < m256_wgs < 2*WGP requires prefix >= 49152 (96-CU: 64 WGs in (48, 96)).
    EXPECT_TRUE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 96u, 1, 512, 49664, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 96u, 1, 512, 49663, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    // 256-CU (128 WGPs): 128 WGs <= 128 requires prefix >= 12288; 192 WGs in (128, 256) requires
    // prefix >= 49152.
    EXPECT_TRUE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 256u, 1, 1024, 13312, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 256u, 1, 1024, 13311, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_TRUE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 256u, 1, 1536, 50688, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 256u, 1, 1536, 50687, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    // Rejects finite left window, non-zero right window, or GQA=4 (< 8).
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, 2048, 0, 96u, 1, 256, 16384, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 1, 96u, 1, 256, 16384, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileM256W8(
        true, true, -1, 0, 96u, 1, 256, 16384, 16, 4, 64, 64, 16 * 64, 64, 16 * 64, 64));

    // 3. CanUseFmhaPageTileD128M256W8: unmasked KV>=16384, causal Q>=32768, prefix>=24576.
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, true, false, -1, -1, 96u, 1, 1024, 16384, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, true, false, -1, -1, 96u, 1, 1024, 4096, 32));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 256u, 1, 32768, 32768, 32));
    EXPECT_TRUE(CanUseFmhaPageTileD128M256W8(true, false, true, -1, 0, 96u, 1, 2048, 26624, 32));
    EXPECT_FALSE(CanUseFmhaPageTileD128M256W8(true, false, true, 2048, 0, 96u, 1, 2048, 26624, 32));

    // 4. CanUseFmhaPageTileD64M128N64: rejects plain MHA (Hq == Hkv), accepts packed GQA=8 above
    //    the min_wgs threshold, and rejects packed GQA=8 below the min_wgs threshold.
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 1, 128, 128, 8, 8, 64, 64, 8 * 64, 64, 8 * 64, 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 32, 128, 128, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_TRUE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 256u, 32, 128, 128, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
    EXPECT_FALSE(CanUseFmhaPageTileD64M128N64(
        true, true, -1, 0, 96u, 1, 128, 128, 32, 4, 64, 64, 32 * 64, 64, 32 * 64, 64));
}

} // namespace

TEST(BatchPrefillCodegenApi, WorkspaceQueryAndLaunchAgreeOnOAccPtrAlignment)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    // Exact F1 reproducer shape: unmasked BF16 D64 P64 vLLM, B=1, Q=128, K=32768, Hq=8, Hkv=1.
    // Query with nullptr and launch with 4- or 8-byte aligned o_acc_ptr must never diverge onto
    // a different split plan; misaligned o_acc_ptr must be refused (< 0) even with o_acc_bytes==0.
    const int Q = 128, K = 32768, Hq = 8, Hkv = 1, D = 64, P = 64;
    const int pages = K / P;
    std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D,
                                     ck_tile::type_convert<ck_tile::bf16_t>(0.125f));
    std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D,
                                         ck_tile::type_convert<ck_tile::bf16_t>(0.125f));
    std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D,
                                         ck_tile::type_convert<ck_tile::bf16_t>(0.25f));
    const auto h_k_vec = VectorizePool(h_k_lin, pages, P, Hkv, D, true);
    const auto h_v_vec = VectorizePool(h_v_lin, pages, P, Hkv, D, false);
    const std::vector<int32_t> h_seqstart_q{0, Q};
    const std::vector<int32_t> h_seqlen_k{K};
    std::vector<int32_t> h_block_table(pages);
    for(int i = 0; i < pages; ++i)
        h_block_table[i] = i;

    ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_k(h_k_vec.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_v(h_v_vec.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem d_ssq(h_seqstart_q.size() * sizeof(int32_t));
    ck_tile::DeviceMem d_sk(h_seqlen_k.size() * sizeof(int32_t));
    ck_tile::DeviceMem d_bt(h_block_table.size() * sizeof(int32_t));
    d_q.ToDevice(h_q.data());
    d_k.ToDevice(h_k_vec.data());
    d_v.ToDevice(h_v_vec.data());
    d_o.SetZero();
    d_ssq.ToDevice(h_seqstart_q.data());
    d_sk.ToDevice(h_seqlen_k.data());
    d_bt.ToDevice(h_block_table.data());

    fmha_batch_prefill_traits traits{};
    traits.hdim_q              = D;
    traits.hdim_v              = D;
    traits.data_type           = "bf16";
    traits.is_group_mode       = true;
    traits.is_v_rowmajor       = true;
    traits.has_logits_soft_cap = false;
    traits.mask_type           = mask_enum::no_mask;
    traits.bias_type           = bias_enum::no_bias;
    traits.has_lse             = false;
    traits.has_dropout         = false;
    traits.qscale_type         = quant_scale_enum::no_scale;
    traits.has_sink            = false;
    traits.kv_memory_layout    = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
    traits.kv_lookup_table     = ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
    traits.page_size           = P;

    fmha_batch_prefill_args args{};
    args.q_ptr                    = d_q.GetDeviceBuffer();
    args.k_ptr                    = d_k.GetDeviceBuffer();
    args.v_ptr                    = d_v.GetDeviceBuffer();
    args.o_ptr                    = d_o.GetDeviceBuffer();
    args.seqstart_q_ptr           = d_ssq.GetDeviceBuffer();
    args.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
    args.kv_page_indices          = d_bt.GetDeviceBuffer();
    args.kv_memory_layout         = traits.kv_memory_layout;
    args.kv_lookup_table          = traits.kv_lookup_table;
    args.num_splits               = 1;
    args.batch_stride_block_table = pages;
    args.num_total_pages          = pages;
    args.page_block_size          = P;
    args.seqlen_q                 = Q;
    args.seqlen_k                 = K;
    args.batch                    = 1;
    args.max_seqlen_q             = Q;
    args.hdim_q                   = D;
    args.hdim_v                   = D;
    args.nhead_q                  = Hq;
    args.nhead_k                  = Hkv;
    args.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
    args.stride_q                 = Hq * D;
    args.nhead_stride_q           = D;
    args.stride_k                 = Hkv * D;
    args.nhead_stride_k           = P * D;
    args.batch_stride_k           = P * Hkv * D;
    args.stride_v                 = Hkv * D;
    args.nhead_stride_v           = P * D;
    args.batch_stride_v           = P * Hkv * D;
    args.stride_o                 = Hq * D;
    args.nhead_stride_o           = D;
    args.window_size_left         = -1;
    args.window_size_right        = -1;
    args.mask_type                = static_cast<int>(mask_enum::no_mask);

    const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
    const std::size_t ws_null = fmha_batch_prefill_get_workspace_size(traits, args, sc);
    ASSERT_GT(ws_null, std::size_t{0});

    ck_tile::DeviceMem d_ws(ws_null + 16u);
    for(std::size_t off : {std::size_t{0}, std::size_t{4}, std::size_t{8}})
    {
        auto q_args      = args;
        q_args.o_acc_ptr = static_cast<char*>(d_ws.GetDeviceBuffer()) + off;
        EXPECT_EQ(fmha_batch_prefill_get_workspace_size(traits, q_args, sc), ws_null)
            << "workspace size must not depend on o_acc_ptr alignment (off=" << off << ")";
    }

    // Aligned launch succeeds with exact queried size.
    auto ok_args        = args;
    ok_args.o_acc_ptr   = d_ws.GetDeviceBuffer();
    ok_args.o_acc_bytes = ws_null;
    EXPECT_GE(fmha_batch_prefill(traits, ok_args, sc), 0.0f);

    // 4-byte and 8-byte aligned o_acc_ptr must be refused even when o_acc_bytes == 0.
    for(std::size_t bad_off : {std::size_t{4}, std::size_t{8}})
    {
        auto bad_args        = args;
        bad_args.o_acc_ptr   = static_cast<char*>(d_ws.GetDeviceBuffer()) + bad_off;
        bad_args.o_acc_bytes = 0u;
        EXPECT_LT(fmha_batch_prefill(traits, bad_args, sc), 0.0f) << "bad_off=" << bad_off;
    }
}

TEST(BatchPrefillCodegenApi, RuntimeSplitPropagatesNaNInQAndK)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";

    // Compare unsplit (K=256) and runtime-split (K=32768) launches for both NaN-in-Q (all splits
    // NaN) and NaN-in-K-page (single split NaN, remaining splits finite). Tested on both ASM (D64
    // BF16 P64) and C++ (D128 BF16 P64) paths so both SplitMergeNKernel and C++ partial O-write
    // propagate NaN rather than turning NaN rows into zeros or finite values.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for(int D : {64, 128})
    {
        for(int K : {256, 32768})
        {
            const int Q = 128, Hq = 8, Hkv = 1, P = 64;
            const int pages = K / P;
            std::vector<ck_tile::bf16_t> h_q(static_cast<std::size_t>(Q) * Hq * D,
                                             ck_tile::type_convert<ck_tile::bf16_t>(0.125f));
            std::vector<ck_tile::bf16_t> h_k_lin(static_cast<std::size_t>(pages) * P * Hkv * D,
                                                 ck_tile::type_convert<ck_tile::bf16_t>(0.125f));
            std::vector<ck_tile::bf16_t> h_v_lin(static_cast<std::size_t>(pages) * P * Hkv * D,
                                                 ck_tile::type_convert<ck_tile::bf16_t>(0.5f));
            // Row 0 head 0 gets NaN in Q -> every KV split has NaN scores for (q=0, h=0).
            for(int d = 0; d < D; ++d)
                h_q[d] = ck_tile::type_convert<ck_tile::bf16_t>(qnan);
            // Put NaN in a single late K page (page = pages - 1, token 0) -> only the last split
            // sees NaN for all other rows (e.g., row 1 head 0); unsplit and split must both emit NaN.
            const std::size_t last_k_off =
                static_cast<std::size_t>(pages - 1) * P * Hkv * D;
            for(int d = 0; d < D; ++d)
                h_k_lin[last_k_off + d] = ck_tile::type_convert<ck_tile::bf16_t>(qnan);

            const auto h_k_vec = VectorizePool(h_k_lin, pages, P, Hkv, D, true);
            const auto h_v_vec = VectorizePool(h_v_lin, pages, P, Hkv, D, false);
            const std::vector<int32_t> h_seqstart_q{0, Q};
            const std::vector<int32_t> h_seqlen_k{K};
            std::vector<int32_t> h_block_table(pages);
            for(int i = 0; i < pages; ++i)
                h_block_table[i] = i;

            ck_tile::DeviceMem d_q(h_q.size() * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_k(h_k_vec.size() * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_v(h_v_vec.size() * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_o(h_q.size() * sizeof(ck_tile::bf16_t));
            ck_tile::DeviceMem d_ssq(h_seqstart_q.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_sk(h_seqlen_k.size() * sizeof(int32_t));
            ck_tile::DeviceMem d_bt(h_block_table.size() * sizeof(int32_t));
            d_q.ToDevice(h_q.data());
            d_k.ToDevice(h_k_vec.data());
            d_v.ToDevice(h_v_vec.data());
            d_o.SetZero();
            d_ssq.ToDevice(h_seqstart_q.data());
            d_sk.ToDevice(h_seqlen_k.data());
            d_bt.ToDevice(h_block_table.data());

            fmha_batch_prefill_traits traits{};
            traits.hdim_q              = D;
            traits.hdim_v              = D;
            traits.data_type           = "bf16";
            traits.is_group_mode       = true;
            traits.is_v_rowmajor       = true;
            traits.has_logits_soft_cap = false;
            traits.mask_type           = mask_enum::no_mask;
            traits.bias_type           = bias_enum::no_bias;
            traits.has_lse             = false;
            traits.has_dropout         = false;
            traits.qscale_type         = quant_scale_enum::no_scale;
            traits.has_sink            = false;
            traits.kv_memory_layout =
                ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
            traits.kv_lookup_table =
                ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
            traits.page_size = P;

            fmha_batch_prefill_args args{};
            args.q_ptr                    = d_q.GetDeviceBuffer();
            args.k_ptr                    = d_k.GetDeviceBuffer();
            args.v_ptr                    = d_v.GetDeviceBuffer();
            args.o_ptr                    = d_o.GetDeviceBuffer();
            args.seqstart_q_ptr           = d_ssq.GetDeviceBuffer();
            args.seqlen_k_ptr             = d_sk.GetDeviceBuffer();
            args.kv_page_indices          = d_bt.GetDeviceBuffer();
            args.kv_memory_layout         = traits.kv_memory_layout;
            args.kv_lookup_table          = traits.kv_lookup_table;
            args.num_splits               = 1;
            args.batch_stride_block_table = pages;
            args.num_total_pages          = pages;
            args.page_block_size          = P;
            args.seqlen_q                 = Q;
            args.seqlen_k                 = K;
            args.batch                    = 1;
            args.max_seqlen_q             = Q;
            args.hdim_q                   = D;
            args.hdim_v                   = D;
            args.nhead_q                  = Hq;
            args.nhead_k                  = Hkv;
            args.scale_s                  = 1.0f / std::sqrt(static_cast<float>(D));
            args.stride_q                 = Hq * D;
            args.nhead_stride_q           = D;
            args.stride_k                 = P;
            args.nhead_stride_k           = P * D;
            args.batch_stride_k           = P * Hkv * D;
            args.stride_v                 = D;
            args.nhead_stride_v           = P * D;
            args.batch_stride_v           = P * Hkv * D;
            args.stride_o                 = Hq * D;
            args.nhead_stride_o           = D;
            args.window_size_left         = -1;
            args.window_size_right        = -1;
            args.mask_type                = static_cast<int>(mask_enum::no_mask);

            const ck_tile::stream_config sc{nullptr, false, 0, 0, 1};
            const std::size_t ws = fmha_batch_prefill_get_workspace_size(traits, args, sc);
            if(K == 32768)
                ASSERT_GT(ws, std::size_t{0}) << "expected runtime split for D=" << D;
            else
                EXPECT_EQ(ws, std::size_t{0}) << "expected unsplit for D=" << D;

            ck_tile::DeviceMem d_ws(std::max<std::size_t>(ws, 16u));
            if(ws > 0u)
            {
                args.o_acc_ptr   = d_ws.GetDeviceBuffer();
                args.o_acc_bytes = ws;
            }
            ASSERT_GE(fmha_batch_prefill(traits, args, sc), 0.0f) << "D=" << D << " K=" << K;
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<ck_tile::bf16_t> h_o(h_q.size());
            d_o.FromDevice(h_o.data());

            // Row 0 head 0 (NaN in Q) and Row 1 head 0 (NaN in single K split) must both be NaN.
            for(int q_row : {0, 1})
            {
                const std::size_t base = static_cast<std::size_t>(q_row) * Hq * D;
                for(int d = 0; d < D; ++d)
                {
                    const float val = ck_tile::type_convert<float>(h_o[base + d]);
                    EXPECT_TRUE(std::isnan(val))
                        << "D=" << D << " K=" << K << " q_row=" << q_row << " d=" << d
                        << " got=" << val;
                }
            }
        }
    }
}

// Reproducible gfx1250 WAVE_SCHED_MODE=2 hardware hazard-floor probe kernel backing the
// per-hazard overrides in gen_bp_d64_m256n64_occ2_asm.py, gen_bp_d64_m256n64_occ2_nolm_asm.py,
// and gen_bp_d64_m128n64_occ4_asm.py.
// Probes 0..2 are positive controls proving WSM=2 disables hardware interlocks:
//   - Probe 0: RAW:WMMA->VALU @ 0c (must fail)
//   - Probe 1: WAR:WMMA->VALU @ 0c reverse-order v47..v40 overwrite (must fail)
//   - Probe 2: WAR:WMMA->VALU @ 1c reverse-order v47..v40 overwrite (must fail)
// Probes 3..9 verify the sharp silicon pass boundary (WAR:WMMA->VALU @ 2c reverse) and every
// relaxed WSM=2 floor audited across the hand-scheduled BP inline-ASM mainloops observe 0 errors
// across all 8 WMMA output VGPRs v[32:39].
__global__ __launch_bounds__(128, 4) void Gfx1250Wsm2HazardFloorProbeKernel(
    uint32_t* __restrict__ err_counts, int iters)
{
    alignas(64) __shared__ uint32_t smem[64];
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if(tid < 32u)
        smem[tid] = 0u;
    else if(tid < 64u)
        smem[tid] = 0x22222222u;
    __syncthreads();

    const uint32_t lds_zero = static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(&smem[0]));
    const uint32_t lds_pat  = static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(&smem[32]));
    uint32_t local_err[10]  = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && !defined(__gfx1250_strict__)
    auto check_all8 = [&](int probe_idx, const uint32_t o[8], uint32_t expect_u32) {
        if(o[0] != expect_u32 || o[1] != expect_u32 || o[2] != expect_u32 || o[3] != expect_u32 ||
           o[4] != expect_u32 || o[5] != expect_u32 || o[6] != expect_u32 || o[7] != expect_u32)
            ++local_err[probe_idx];
    };
#define WSM2_INIT_AB_ONES                                                                        \
    "v_mov_b32 v32, 0\n\t v_mov_b32 v33, 0\n\t v_mov_b32 v34, 0\n\t v_mov_b32 v35, 0\n\t"        \
    "v_mov_b32 v36, 0\n\t v_mov_b32 v37, 0\n\t v_mov_b32 v38, 0\n\t v_mov_b32 v39, 0\n\t"        \
    "v_mov_b32 v40, 0x3f803f80\n\t v_mov_b32 v41, 0x3f803f80\n\t"                                \
    "v_mov_b32 v42, 0x3f803f80\n\t v_mov_b32 v43, 0x3f803f80\n\t"                                \
    "v_mov_b32 v44, 0x3f803f80\n\t v_mov_b32 v45, 0x3f803f80\n\t"                                \
    "v_mov_b32 v46, 0x3f803f80\n\t v_mov_b32 v47, 0x3f803f80\n\t"                                \
    "v_mov_b32 v48, 0x3f803f80\n\t v_mov_b32 v49, 0x3f803f80\n\t"                                \
    "v_mov_b32 v50, 0x3f803f80\n\t v_mov_b32 v51, 0x3f803f80\n\t"                                \
    "v_mov_b32 v52, 0x3f803f80\n\t v_mov_b32 v53, 0x3f803f80\n\t"                                \
    "v_mov_b32 v54, 0x3f803f80\n\t v_mov_b32 v55, 0x3f803f80\n\t"
#define WSM2_OUT8_SAVE                                                                           \
    "v_mov_b32 %0, v32\n\t v_mov_b32 %1, v33\n\t v_mov_b32 %2, v34\n\t v_mov_b32 %3, v35\n\t"    \
    "v_mov_b32 %4, v36\n\t v_mov_b32 %5, v37\n\t v_mov_b32 %6, v38\n\t v_mov_b32 %7, v39\n\t"
#define WSM2_PROBE_CLOBBERS                                                                       \
    "s30", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43",    \
        "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55",       \
        "v60", "v61", "v62", "v63", "memory"

    for(int it = 0; it < iters; ++it)
    {
        uint32_t o[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t r0 = 0u, r7a = 0u, r8 = 0u, r9 = 0u;

        // Probe 0 (positive control): RAW:WMMA->VALU at 0c must fail under WSM=2.
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "v_mov_b32 v60, v32\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            "v_mov_b32 %0, v60\n\t"
            : "=v"(r0)
            :
            : WSM2_PROBE_CLOBBERS);
        if(r0 != 0x42000000u)
            ++local_err[0];

        // Probe 1 (positive control): WAR:WMMA->VALU at 0c intervening (reverse v47..v40 hits
        // WMMA's late operand-read passes) must fail under WSM=2.
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "v_mov_b32 v47, 0\n\t v_mov_b32 v46, 0\n\t v_mov_b32 v45, 0\n\t v_mov_b32 v44, 0\n\t"
            "v_mov_b32 v43, 0\n\t v_mov_b32 v42, 0\n\t v_mov_b32 v41, 0\n\t v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            :
            : WSM2_PROBE_CLOBBERS);
        check_all8(1, o, 0x42000000u);

        // Probe 2 (positive control): WAR:WMMA->VALU at 1c intervening (1x v_nop, reverse
        // v47..v40) must still fail under WSM=2, pinpointing the silicon boundary at 1c -> 2c.
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "v_nop\n\t"
            "v_mov_b32 v47, 0\n\t v_mov_b32 v46, 0\n\t v_mov_b32 v45, 0\n\t v_mov_b32 v44, 0\n\t"
            "v_mov_b32 v43, 0\n\t v_mov_b32 v42, 0\n\t v_mov_b32 v41, 0\n\t v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            :
            : WSM2_PROBE_CLOBBERS);
        check_all8(2, o, 0x42000000u);

        // Probe 3: RAW:VALU->WMMA at 1c (earliest-read operand v40 written immediately before
        // v_wmma; check all 8 output VGPRs v[32:39]) must pass with 0 errors.
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_mov_b32 v40, 0x3f803f80\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            :
            : WSM2_PROBE_CLOBBERS);
        check_all8(3, o, 0x42000000u);

        // Probe 4: WAR:WMMA->VALU at 2c intervening (2x v_nop, worst-case reverse v47..v40) must
        // pass with 0 errors across all 8 outputs (sharp silicon pass boundary right above Probe 2).
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "v_nop\n\t v_nop\n\t"
            "v_mov_b32 v47, 0\n\t v_mov_b32 v46, 0\n\t v_mov_b32 v45, 0\n\t v_mov_b32 v44, 0\n\t"
            "v_mov_b32 v43, 0\n\t v_mov_b32 v42, 0\n\t v_mov_b32 v41, 0\n\t v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            :
            : WSM2_PROBE_CLOBBERS);
        check_all8(4, o, 0x42000000u);

        // Probe 5: WAR:WMMA->VALU at 4c intervening TRANS (tightest BP q_prescaled floor >= 4c;
        // guarded_max/nolm enforce >= 5c, m128 enforces >= 9c) with worst-case reverse v47..v40.
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "v_mov_b32 v61, 0x3f800000\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "v_exp_f32 v63, v61\n\t"
            "v_mov_b32 v47, 0\n\t v_mov_b32 v46, 0\n\t v_mov_b32 v45, 0\n\t v_mov_b32 v44, 0\n\t"
            "v_mov_b32 v43, 0\n\t v_mov_b32 v42, 0\n\t v_mov_b32 v41, 0\n\t v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            :
            : WSM2_PROBE_CLOBBERS);
        check_all8(5, o, 0x42000000u);

        // Probe 6: WAR:WMMA->DS at 8c (0 intervening insns before reverse ds_load_b128 v[44:47]
        // then v[40:43]; ~20c+ LDS round-trip delays writeback well past WMMA read passes).
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "v_mov_b32 v60, %8\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "ds_load_b128 v[44:47], v60\n\t"
            "ds_load_b128 v[40:43], v60\n\t"
            "s_wait_dscnt 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7])
            : "v"(lds_zero)
            : WSM2_PROBE_CLOBBERS);
        check_all8(6, o, 0x42000000u);

        // Probe 7: WAR:TRANS->WMMA at 4c (q_prescaled floor: v_exp reads src at issue, WMMA
        // writes destination >=24c later; verify both v_exp output and all 8 WMMA outputs).
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            WSM2_INIT_AB_ONES
            "v_mov_b32 v32, 0x40000000\n\t v_mov_b32 v60, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_exp_f32 v60, v32\n\t"
            "v_wmma_f32_16x16x32_bf16 v[32:39], v[40:47], v[48:55], 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            WSM2_OUT8_SAVE
            "v_mov_b32 %8, v60\n\t"
            : "=v"(o[0]), "=v"(o[1]), "=v"(o[2]), "=v"(o[3]),
              "=v"(o[4]), "=v"(o[5]), "=v"(o[6]), "=v"(o[7]),
              "=v"(r7a)
            :
            : WSM2_PROBE_CLOBBERS);
        if(r7a != 0x40800000u || o[0] != 0x42000000u || o[1] != 0x42000000u ||
           o[2] != 0x42000000u || o[3] != 0x42000000u || o[4] != 0x42000000u ||
           o[5] != 0x42000000u || o[6] != 0x42000000u || o[7] != 0x42000000u)
            ++local_err[7];

        // Probe 8: WAW:VALU->DS at 3c (nolm/m128 floor: 4c VALU retires well before ~20c+ DS).
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            "v_mov_b32 v60, %1\n\t v_mov_b32 v40, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_mov_b32 v40, 0x11111111\n\t"
            "v_nop\n\t v_nop\n\t"
            "ds_load_b128 v[40:43], v60\n\t"
            "s_wait_dscnt 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            "v_mov_b32 %0, v40\n\t"
            : "=v"(r8)
            : "v"(lds_pat)
            : WSM2_PROBE_CLOBBERS);
        if(r8 != 0x22222222u)
            ++local_err[8];

        // Probe 9: RAW:TRANS->VALU at 7c (m128 floor: v_exp 4c + 3x v_nop = 7c before VALU read).
        asm volatile(
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_getreg_b32 s30, hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2)\n\t"
            "v_mov_b32 v61, 0x40000000\n\t v_mov_b32 v60, 0\n\t v_mov_b32 v62, 0\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n\t"
            "v_exp_f32 v60, v61\n\t"
            "v_nop\n\t v_nop\n\t v_nop\n\t"
            "v_add_f32 v62, v60, v60\n\t"
            "s_wait_alu depctr_va_vdst(0)\n\t"
            "s_setreg_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), s30\n\t"
            "v_mov_b32 %0, v62\n\t"
            : "=v"(r9)
            :
            : WSM2_PROBE_CLOBBERS);
        if(r9 != 0x41000000u)
            ++local_err[9];
    }
#undef WSM2_INIT_AB_ONES
#undef WSM2_OUT8_SAVE
#undef WSM2_PROBE_CLOBBERS

    for(int p = 0; p < 10; ++p)
    {
        if(local_err[p] != 0u)
            atomicAdd(&err_counts[p], local_err[p]);
    }
#else
    (void)err_counts;
    (void)iters;
    (void)lds_zero;
    (void)lds_pat;
    (void)local_err;
#endif
}

TEST(BatchPrefillCodegenApi, Gfx1250Wsm2HazardFloorsContract)
{
    if(ck_tile::get_device_name() != "gfx1250")
        GTEST_SKIP() << "gfx1250 device required";
#if defined(__gfx1250__) || !defined(__HIP_DEVICE_COMPILE__)
    constexpr int kNumProbes = 10;
    constexpr int kGridWgs   = 256;
    constexpr int kIters     = 64;
    ck_tile::DeviceMem d_errs(kNumProbes * sizeof(uint32_t));
    d_errs.SetZero();
#if defined(__HIP_PLATFORM_AMD__)
    // Launch only when device object includes gfx1250 code (this test binary targets gfx1250).
    hipLaunchKernelGGL(
        Gfx1250Wsm2HazardFloorProbeKernel, dim3(kGridWgs), dim3(128), 0, nullptr,
        static_cast<uint32_t*>(d_errs.GetDeviceBuffer()), kIters);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    std::vector<uint32_t> h_errs(kNumProbes, 0u);
    d_errs.FromDevice(h_errs.data());
    // Positive controls: WSM=2 truly disables VA_VDST interlocks at 0c (RAW/WAR) and 1c (WAR).
    EXPECT_GT(h_errs[0], 0u) << "positive control RAW:WMMA->VALU @ 0c must fail under WSM=2";
    EXPECT_GT(h_errs[1], 0u) << "positive control WAR:WMMA->VALU @ 0c (rev) must fail under WSM=2";
    EXPECT_GT(h_errs[2], 0u) << "positive control WAR:WMMA->VALU @ 1c (rev) must fail under WSM=2";
    // Sharp silicon pass boundary and every relaxed BP floor must observe 0 errors across v[32:39].
    EXPECT_EQ(h_errs[3], 0u) << "RAW:VALU->WMMA @ 1c (v40 last) failed";
    EXPECT_EQ(h_errs[4], 0u) << "WAR:WMMA->VALU @ 2c (rev) silicon pass boundary failed";
    EXPECT_EQ(h_errs[5], 0u) << "WAR:WMMA->VALU @ 4c (rev, q_prescaled floor) failed";
    EXPECT_EQ(h_errs[6], 0u) << "WAR:WMMA->DS @ 8c (rev v[44:47] first) failed";
    EXPECT_EQ(h_errs[7], 0u) << "WAR:TRANS->WMMA @ 4c failed";
    EXPECT_EQ(h_errs[8], 0u) << "WAW:VALU->DS @ 3c failed";
    EXPECT_EQ(h_errs[9], 0u) << "RAW:TRANS->VALU @ 7c failed";
#endif
#endif
}
