// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ck_tile/host/device_memory.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd_runner.hpp"

#include "gtest/gtest.h"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;

#if !defined(CK_TILE_TEST_FMHA_GFX115_SCHED_HDIMS)
#define CK_TILE_TEST_FMHA_GFX115_SCHED_HDIMS
#endif

namespace {

const ck_tile::stream_config kStreamConfig{
    nullptr, // stream_id_
    false,   // time_kernel_
    1,       // log_level_
    0,       // cold_niters_
    1,       // nrepeat_
    true,    // is_gpu_timer_
    false,   // flush_cache_
    1,       // rotating_count_
};

template <typename DataTypeConfig>
fwd_result run_case(mode_enum mode,
                    int batch,
                    int nhead,
                    int nhead_k,
                    const std::vector<int>& seqlen_qs,
                    const std::vector<int>& seqlen_ks,
                    int hdim,
                    bool lse,
                    const std::string& mask_str,
                    std::string* kernel_name)
{
    return fmha_fwd_run<DataTypeConfig>(mode,
                                        batch,
                                        nhead,
                                        nhead_k,
                                        seqlen_qs,
                                        seqlen_ks,
                                        hdim,
                                        hdim,
                                        0,        // seqlen_knew
                                        {-1},     // seqlen_qpads
                                        {-1},     // seqlen_kpads
                                        {},       // q_eff_lens_per_batch
                                        {},       // kv_eff_lens_per_batch
                                        0,        // rotary_dim
                                        true,     // i_perm
                                        true,     // o_perm
                                        0.0f,     // scale_s
                                        0.0f,     // logits_soft_cap
                                        true,     // is_v_rowmajor
                                        lse,      // lse
                                        0,        // page_block_size
                                        false,    // use_cache_batch_idx
                                        "n",      // bias_str
                                        0.0f,     // p_drop
                                        0,        // drop_seed
                                        0,        // drop_offset
                                        false,    // drop_prefs
                                        mask_str, // mask_str
                                        "n",      // qscale_str
                                        true,     // is_rotary_interleaved
                                        1,        // num_splits
                                        "uf",     // init_method
                                        11939,    // seed
                                        1,        // do_validation
                                        0,        // init_sink_value
                                        0,        // pack_gqa
                                        kStreamConfig,
                                        std::nullopt, // json
                                        kernel_name);
}

// Set by CMake to the head dims that have qr_gfx115_sched instances in this build.
bool has_sched_instance(int hdim)
{
    for(const int built_hdim : {0, CK_TILE_TEST_FMHA_GFX115_SCHED_HDIMS})
    {
        if(built_hdim == hdim)
            return true;
    }
    return false;
}

using CaseParam = std::tuple<std::string, // dtype
                             int,         // hdim
                             mode_enum,   // mode
                             bool,        // lse
                             std::string  // mask_str
                             >;

class FmhaFwdGfx115Sched : public TestWithParam<CaseParam>
{
};

TEST_P(FmhaFwdGfx115Sched, CpuValidated)
{
    if(ck_tile::get_device_name().compare(0, 6, "gfx115") != 0)
        GTEST_SKIP() << "gfx115-only qr_gfx115_sched regression";

    const auto [dtype, hdim, mode, lse, mask_str] = GetParam();
    if(!has_sched_instance(hdim))
        GTEST_SKIP() << "No qr_gfx115_sched instance for hdim=" << hdim << " in this build";

    const int batch = 2;
    const std::vector<int> seqlen_qs =
        (mode == mode_enum::group) ? std::vector<int>{137, 259} : std::vector<int>{259};
    const std::vector<int> seqlen_ks =
        (mode == mode_enum::group) ? std::vector<int>{193, 129} : std::vector<int>{193};

    std::string kernel_name;
    const auto run = (dtype == "bf16") ? run_case<FmhaFwdBf16> : run_case<FmhaFwdFp16>;
    const auto result =
        run(mode, batch, 8, 2, seqlen_qs, seqlen_ks, hdim, lse, mask_str, &kernel_name);

    ASSERT_EQ(result, fwd_result::success);
    // The generic qr entries follow in the dispatcher and would also pass the numerics.
    EXPECT_NE(kernel_name.find("qr_gfx115_sched"), std::string::npos) << kernel_name;
}

INSTANTIATE_TEST_SUITE_P(D256AndD512Matrix,
                         FmhaFwdGfx115Sched,
                         Combine(Values("bf16", "fp16"),
                                 Values(256, 512),
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values(false, true),
                                 Values("0", "t", "b", "b:128,0")));

template <int kD>
struct NonZeroOriginPipelineFixture
{
    static constexpr int kM0      = (kD == 512) ? 128 : 64;
    static constexpr int kMWarps  = kM0 / 16;
    static constexpr int kOccHint = (kD == 512) ? 1 : 4;
    using Data                    = ck_tile::bf16_t;
    using Shape    = ck_tile::TileFmhaShape<ck_tile::sequence<kM0, 64, 64, kD, 32, kD>,
                                            ck_tile::sequence<kMWarps, 1, 2>,
                                            ck_tile::sequence<16, 16, 16>,
                                            ck_tile::sequence<kMWarps, 2, 1>,
                                            ck_tile::sequence<16, 16, 16>,
                                            true>;
    using Traits   = ck_tile::TileFmhaTraits<true,
                                             true,
                                             false,
                                             false,
                                             false,
                                             ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                             false,
                                             true,
                                             false,
                                             ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                             kOccHint,
                                             false,
                                             false>;
    using Mask     = ck_tile::SimplifiedGenericAttentionMask<true>;
    using Variant  = ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>;
    using Problem  = ck_tile::BlockFmhaPipelineProblem<Data,
                                                       Data,
                                                       Data,
                                                       float,
                                                       float,
                                                       Data,
                                                       std::uint8_t,
                                                       float,
                                                       Data,
                                                       float,
                                                       Data,
                                                       Shape,
                                                       false,
                                                       Variant,
                                                       Mask,
                                                       false,
                                                       Traits>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSGfx115Sched<Problem>;
    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, false>>;
};

template <int kD>
__global__ __launch_bounds__(
    NonZeroOriginPipelineFixture<kD>::Pipeline::kBlockSize,
    NonZeroOriginPipelineFixture<kD>::Pipeline::
        kBlockPerCu) void run_pipeline_with_origins_kernel(const ck_tile::bf16_t* q_ptr,
                                                           ck_tile::index_t q_rows_alloc,
                                                           ck_tile::index_t q_cols_alloc,
                                                           ck_tile::index_t stride_q,
                                                           ck_tile::index_t q_orig_m,
                                                           ck_tile::index_t q_orig_d,
                                                           const ck_tile::bf16_t* k_ptr,
                                                           ck_tile::index_t k_rows_alloc,
                                                           ck_tile::index_t k_cols_alloc,
                                                           ck_tile::index_t stride_k,
                                                           ck_tile::index_t k_orig_n,
                                                           ck_tile::index_t k_orig_d,
                                                           const ck_tile::bf16_t* v_ptr,
                                                           ck_tile::index_t v_rows_alloc,
                                                           ck_tile::index_t v_cols_alloc,
                                                           ck_tile::index_t stride_v,
                                                           ck_tile::index_t v_orig_d,
                                                           ck_tile::index_t v_orig_n,
                                                           float* lse_ptr,
                                                           ck_tile::index_t lse_len_alloc,
                                                           ck_tile::index_t lse_stride,
                                                           ck_tile::index_t lse_orig_m,
                                                           ck_tile::bf16_t* o_ptr,
                                                           ck_tile::index_t o_rows_alloc,
                                                           ck_tile::index_t o_cols_alloc,
                                                           ck_tile::index_t stride_o,
                                                           ck_tile::index_t o_orig_m,
                                                           ck_tile::index_t o_orig_d,
                                                           ck_tile::index_t seqlen_q,
                                                           ck_tile::index_t seqlen_k,
                                                           float scale_s)
{
    using Fix      = NonZeroOriginPipelineFixture<kD>;
    using Pipeline = typename Fix::Pipeline;
    using Epilogue = typename Fix::Epilogue;

    __shared__ char smem[Pipeline::GetSmemSize()];

    const auto q_naive = ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        q_ptr,
        ck_tile::make_tuple(q_rows_alloc, q_cols_alloc),
        ck_tile::make_tuple(stride_q, 1),
        ck_tile::number<Pipeline::kAlignmentQ>{},
        ck_tile::number<1>{});
    const auto q_dram = ck_tile::pad_tensor_view(
        q_naive,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kK0>{}),
        ck_tile::sequence<true, false>{});

    const auto k_naive = ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        k_ptr,
        ck_tile::make_tuple(k_rows_alloc, k_cols_alloc),
        ck_tile::make_tuple(stride_k, 1),
        ck_tile::number<Pipeline::kAlignmentK>{},
        ck_tile::number<1>{});
    const auto k_dram = ck_tile::pad_tensor_view(
        k_naive,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kN0>{}, ck_tile::number<Pipeline::kK0>{}),
        ck_tile::sequence<false, false>{});

    const auto v_naive = ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        v_ptr,
        ck_tile::make_tuple(v_rows_alloc, v_cols_alloc),
        ck_tile::make_tuple(stride_v, 1),
        ck_tile::number<Pipeline::kAlignmentV>{},
        ck_tile::number<1>{});
    const auto v_transposed = ck_tile::transform_tensor_view(
        v_naive,
        ck_tile::make_tuple(ck_tile::make_pass_through_transform(v_cols_alloc),
                            ck_tile::make_pass_through_transform(v_rows_alloc)),
        ck_tile::make_tuple(ck_tile::sequence<1>{}, ck_tile::sequence<0>{}),
        ck_tile::make_tuple(ck_tile::sequence<0>{}, ck_tile::sequence<1>{}));
    const auto v_dram = ck_tile::pad_tensor_view(
        v_transposed,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kN1>{}, ck_tile::number<Pipeline::kK1>{}),
        ck_tile::sequence<false, false>{});

    const auto lse_naive = ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        lse_ptr,
        ck_tile::make_tuple(lse_len_alloc),
        ck_tile::make_tuple(lse_stride),
        ck_tile::number<1>{},
        ck_tile::number<1>{});
    const auto lse_dram =
        ck_tile::pad_tensor_view(lse_naive,
                                 ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}),
                                 ck_tile::sequence<true>{});

    const auto o_naive = ck_tile::make_naive_tensor_view<ck_tile::address_space_enum::global>(
        o_ptr,
        ck_tile::make_tuple(o_rows_alloc, o_cols_alloc),
        ck_tile::make_tuple(stride_o, 1),
        ck_tile::number<Pipeline::kAlignmentO>{},
        ck_tile::number<1>{});
    const auto o_dram = ck_tile::pad_tensor_view(
        o_naive,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kN1>{}),
        ck_tile::sequence<true, false>{});

    auto q_win = ck_tile::make_tile_window(
        q_dram,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kK0>{}),
        {q_orig_m, q_orig_d});
    auto k_win = ck_tile::make_tile_window(
        k_dram,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kN0>{}, ck_tile::number<Pipeline::kK0>{}),
        {k_orig_n, k_orig_d});
    auto v_win = ck_tile::make_tile_window(
        v_dram,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kN1>{}, ck_tile::number<Pipeline::kK1>{}),
        {v_orig_d, v_orig_n});
    auto bias_win = ck_tile::make_null_tile_window(
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kN0>{}));
    auto randval_win = ck_tile::make_null_tile_window(
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kN0>{}));
    auto lse_win = ck_tile::make_tile_window(
        lse_dram, ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}), {lse_orig_m});
    auto o_win = ck_tile::make_tile_window(
        o_dram,
        ck_tile::make_tuple(ck_tile::number<Pipeline::kM0>{}, ck_tile::number<Pipeline::kN1>{}),
        {o_orig_m, o_orig_d});

    typename Fix::Mask mask(ck_tile::make_generic_attention_mask_coordinates_from_lr_window(
        -1, 0, 0, seqlen_q, seqlen_k, true));
    typename Fix::Variant variant{};
    ck_tile::StandardAttentionParams<typename Fix::Mask> variant_params{mask, scale_s};
    ck_tile::NullBlockDropout dropout{};
    struct DummyIndices
    {
    } indices{};

    auto o_acc = Pipeline{}(q_win,
                            k_win,
                            v_win,
                            bias_win,
                            randval_win,
                            lse_win,
                            mask,
                            ck_tile::identity{},
                            scale_s,
                            variant,
                            variant_params,
                            indices,
                            smem,
                            dropout);
    Epilogue{}(o_win, o_acc, nullptr);
}

template <int kD>
void check_nonzero_window_origins()
{
    using Fix      = NonZeroOriginPipelineFixture<kD>;
    using Pipeline = typename Fix::Pipeline;
    using Data     = typename Fix::Data;

    constexpr ck_tile::index_t kM0        = Pipeline::kM0;
    constexpr ck_tile::index_t kValidRows = kM0 - 11; // partial edge Q tile
    constexpr ck_tile::index_t kSeqK      = 133;      // multi-tile K/V with edge tail

    // Non-zero origins (all row bases 16-byte / 8-element aligned) surrounded by NaN sentinels.
    constexpr ck_tile::index_t kQOrigM   = kM0; // second Q tile (i_m0 = kM0)
    constexpr ck_tile::index_t kQOrigD   = 16;
    constexpr ck_tile::index_t kKOrigN   = 19;
    constexpr ck_tile::index_t kKOrigD   = 24;
    constexpr ck_tile::index_t kVOrigN   = 13;
    constexpr ck_tile::index_t kVOrigD   = 32;
    constexpr ck_tile::index_t kLseOrigM = 7;
    constexpr ck_tile::index_t kLseStr   = 2;
    constexpr ck_tile::index_t kOOrigM   = kQOrigM;
    constexpr ck_tile::index_t kOOrigD   = 8;

    const ck_tile::index_t seqlen_q_sub = kQOrigM + kValidRows;
    const ck_tile::index_t q_rows_alloc = seqlen_q_sub + 17;
    const ck_tile::index_t q_cols_alloc = kQOrigD + kD + 16;
    const ck_tile::index_t stride_q     = q_cols_alloc + 8;

    const ck_tile::index_t k_rows_alloc = kKOrigN + kSeqK + 11;
    const ck_tile::index_t k_cols_alloc = kKOrigD + kD + 16;
    const ck_tile::index_t stride_k     = k_cols_alloc + 8;

    const ck_tile::index_t v_rows_alloc = kVOrigN + kSeqK + 9;
    const ck_tile::index_t v_cols_alloc = kVOrigD + kD + 16;
    const ck_tile::index_t stride_v     = v_cols_alloc + 8;

    const ck_tile::index_t o_rows_alloc = seqlen_q_sub;
    const ck_tile::index_t o_cols_alloc = kOOrigD + kD + 16;
    const ck_tile::index_t stride_o     = o_cols_alloc + 8;

    const ck_tile::index_t lse_len_alloc = kLseOrigM + kValidRows;

    const float nan_f  = std::numeric_limits<float>::quiet_NaN();
    const Data nan_bf  = ck_tile::type_convert<Data>(nan_f);
    const float raw_sc = 1.0f / std::sqrt(static_cast<float>(kD));
#if CK_TILE_FMHA_FWD_FAST_EXP2
    const float scale_s = raw_sc * static_cast<float>(ck_tile::log2e_v<>);
#else
    const float scale_s = raw_sc;
#endif

    // Zero-origin reference buffers (still starting at tile row i_m0 = kQOrigM so causal mask
    // coordinates match row-for-row).
    std::vector<Data> q_zero(static_cast<std::size_t>(seqlen_q_sub) * kD, nan_bf);
    std::vector<Data> k_zero(static_cast<std::size_t>(kSeqK) * kD, nan_bf);
    std::vector<Data> v_zero(static_cast<std::size_t>(kSeqK) * kD, nan_bf);
    std::vector<Data> o_zero(static_cast<std::size_t>(seqlen_q_sub) * kD, nan_bf);
    std::vector<float> lse_zero(static_cast<std::size_t>(seqlen_q_sub), nan_f);

    std::vector<Data> q_off(static_cast<std::size_t>(q_rows_alloc) * stride_q, nan_bf);
    std::vector<Data> k_off(static_cast<std::size_t>(k_rows_alloc) * stride_k, nan_bf);
    std::vector<Data> v_off(static_cast<std::size_t>(v_rows_alloc) * stride_v, nan_bf);
    std::vector<Data> o_off(static_cast<std::size_t>(o_rows_alloc) * stride_o, nan_bf);
    std::vector<float> lse_off(static_cast<std::size_t>(lse_len_alloc + 8) * kLseStr, nan_f);

    for(ck_tile::index_t r = 0; r < seqlen_q_sub; ++r)
    {
        for(ck_tile::index_t d = 0; d < kD; ++d)
        {
            const Data val =
                ck_tile::type_convert<Data>(0.25f * std::sin(static_cast<float>((r + 1) * 7 + d)));
            q_zero[static_cast<std::size_t>(r) * kD + d]                  = val;
            q_off[static_cast<std::size_t>(r) * stride_q + (kQOrigD + d)] = val;
        }
    }
    for(ck_tile::index_t n = 0; n < kSeqK; ++n)
    {
        for(ck_tile::index_t d = 0; d < kD; ++d)
        {
            const Data kv =
                ck_tile::type_convert<Data>(0.25f * std::cos(static_cast<float>((n + 1) * 5 + d)));
            const Data vv = ck_tile::type_convert<Data>(
                0.25f * std::sin(static_cast<float>((n + 3) * 3 + d * 2)));
            k_zero[static_cast<std::size_t>(n) * kD + d]                            = kv;
            v_zero[static_cast<std::size_t>(n) * kD + d]                            = vv;
            k_off[static_cast<std::size_t>(kKOrigN + n) * stride_k + (kKOrigD + d)] = kv;
            v_off[static_cast<std::size_t>(kVOrigN + n) * stride_v + (kVOrigD + d)] = vv;
        }
    }

    ck_tile::DeviceMem d_qz(q_zero.size() * sizeof(Data));
    ck_tile::DeviceMem d_kz(k_zero.size() * sizeof(Data));
    ck_tile::DeviceMem d_vz(v_zero.size() * sizeof(Data));
    ck_tile::DeviceMem d_oz(o_zero.size() * sizeof(Data));
    ck_tile::DeviceMem d_lz(lse_zero.size() * sizeof(float));

    ck_tile::DeviceMem d_qo(q_off.size() * sizeof(Data));
    ck_tile::DeviceMem d_ko(k_off.size() * sizeof(Data));
    ck_tile::DeviceMem d_vo(v_off.size() * sizeof(Data));
    ck_tile::DeviceMem d_oo(o_off.size() * sizeof(Data));
    ck_tile::DeviceMem d_lo(lse_off.size() * sizeof(float));

    d_qz.ToDevice(q_zero.data());
    d_kz.ToDevice(k_zero.data());
    d_vz.ToDevice(v_zero.data());
    d_oz.ToDevice(o_zero.data());
    d_lz.ToDevice(lse_zero.data());

    d_qo.ToDevice(q_off.data());
    d_ko.ToDevice(k_off.data());
    d_vo.ToDevice(v_off.data());
    d_oo.ToDevice(o_off.data());
    d_lo.ToDevice(lse_off.data());

    constexpr dim3 kBlockDim(static_cast<unsigned int>(Pipeline::kNumWarps * 32));
    run_pipeline_with_origins_kernel<kD>
        <<<1, kBlockDim>>>(static_cast<const Data*>(d_qz.GetDeviceBuffer()),
                           seqlen_q_sub,
                           kD,
                           kD,
                           kQOrigM,
                           0,
                           static_cast<const Data*>(d_kz.GetDeviceBuffer()),
                           kSeqK,
                           kD,
                           kD,
                           0,
                           0,
                           static_cast<const Data*>(d_vz.GetDeviceBuffer()),
                           kSeqK,
                           kD,
                           kD,
                           0,
                           0,
                           static_cast<float*>(d_lz.GetDeviceBuffer()),
                           seqlen_q_sub,
                           1,
                           kQOrigM,
                           static_cast<Data*>(d_oz.GetDeviceBuffer()),
                           seqlen_q_sub,
                           kD,
                           kD,
                           kQOrigM,
                           0,
                           seqlen_q_sub,
                           kSeqK,
                           scale_s);
    ASSERT_EQ(hipGetLastError(), hipSuccess);

    run_pipeline_with_origins_kernel<kD>
        <<<1, kBlockDim>>>(static_cast<const Data*>(d_qo.GetDeviceBuffer()),
                           q_rows_alloc,
                           q_cols_alloc,
                           stride_q,
                           kQOrigM,
                           kQOrigD,
                           static_cast<const Data*>(d_ko.GetDeviceBuffer()),
                           k_rows_alloc,
                           k_cols_alloc,
                           stride_k,
                           kKOrigN,
                           kKOrigD,
                           static_cast<const Data*>(d_vo.GetDeviceBuffer()),
                           v_rows_alloc,
                           v_cols_alloc,
                           stride_v,
                           kVOrigD,
                           kVOrigN,
                           static_cast<float*>(d_lo.GetDeviceBuffer()),
                           lse_len_alloc,
                           kLseStr,
                           kLseOrigM,
                           static_cast<Data*>(d_oo.GetDeviceBuffer()),
                           o_rows_alloc,
                           o_cols_alloc,
                           stride_o,
                           kOOrigM,
                           kOOrigD,
                           seqlen_q_sub,
                           kSeqK,
                           scale_s);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    d_oz.FromDevice(o_zero.data());
    d_lz.FromDevice(lse_zero.data());
    d_oo.FromDevice(o_off.data());
    d_lo.FromDevice(lse_off.data());

    for(ck_tile::index_t m = 0; m < kValidRows; ++m)
    {
        const float lz = lse_zero[static_cast<std::size_t>(kQOrigM + m)];
        const float lo = lse_off[static_cast<std::size_t>(kLseOrigM + m) * kLseStr];
        ASSERT_FALSE(std::isnan(lz)) << "D=" << kD << " m=" << m;
        ASSERT_EQ(ck_tile::bit_cast<std::uint32_t>(lz), ck_tile::bit_cast<std::uint32_t>(lo))
            << "LSE mismatch at D=" << kD << " m=" << m;
        // Interleaved sentinel slot must remain untouched NaN.
        ASSERT_TRUE(std::isnan(lse_off[static_cast<std::size_t>(kLseOrigM + m) * kLseStr + 1]));

        for(ck_tile::index_t d = 0; d < kD; ++d)
        {
            const Data vz = o_zero[static_cast<std::size_t>(kQOrigM + m) * kD + d];
            const Data vo = o_off[static_cast<std::size_t>(kOOrigM + m) * stride_o + (kOOrigD + d)];
            ASSERT_FALSE(ck_tile::isnan(vz)) << "D=" << kD << " m=" << m << " d=" << d;
            ASSERT_EQ(ck_tile::bit_cast<std::uint16_t>(vz), ck_tile::bit_cast<std::uint16_t>(vo))
                << "O mismatch at D=" << kD << " m=" << m << " d=" << d;
        }
    }
}

TEST(FmhaFwdGfx115SchedWindowOrigin, NonZeroOriginsMatchZeroOrigin)
{
    if(ck_tile::get_device_name().compare(0, 6, "gfx115") != 0)
        GTEST_SKIP() << "gfx115-only qr_gfx115_sched window-origin regression";

    check_nonzero_window_origins<256>();
    check_nonzero_window_origins<512>();
}

TEST(FmhaFwdGfx115SchedDispatchGate, UnalignedOutputSkipsScheduledKernel)
{
    if(ck_tile::get_device_name().compare(0, 6, "gfx115") != 0)
        GTEST_SKIP() << "gfx115-only qr_gfx115_sched dispatch gate regression";
    if(!has_sched_instance(256))
        GTEST_SKIP() << "No qr_gfx115_sched D=256 instance in this build";

    using Data = ck_tile::bf16_t;
    constexpr int kBatch   = 1;
    constexpr int kHeads   = 1;
    constexpr int kHeadsK  = 1;
    constexpr int kSeqLenQ = 128;
    constexpr int kSeqLenK = 128;
    constexpr int kHeadDim = 256;

    for(const bool unaligned_stride : {false, true})
    {
        SCOPED_TRACE(unaligned_stride ? "unaligned stride_o" : "unaligned o_ptr");
        const ck_tile::index_t stride_o = unaligned_stride ? kHeadDim + 1 : kHeadDim;
        const std::size_t q_elems =
            static_cast<std::size_t>(kBatch) * kHeads * kSeqLenQ * kHeadDim;
        const std::size_t k_elems =
            static_cast<std::size_t>(kBatch) * kHeadsK * kSeqLenK * kHeadDim;
        const std::size_t o_elems =
            static_cast<std::size_t>(kBatch) * kHeads * kSeqLenQ * stride_o;

        std::vector<Data> q_host(q_elems, ck_tile::type_convert<Data>(0.25f));
        std::vector<Data> k_host(k_elems, ck_tile::type_convert<Data>(0.125f));
        std::vector<Data> v_host(k_elems, ck_tile::type_convert<Data>(0.5f));
        std::vector<Data> o_host(o_elems + 16, ck_tile::type_convert<Data>(0.0f));

        ck_tile::DeviceMem q_buf(q_host.size() * sizeof(Data));
        ck_tile::DeviceMem k_buf(k_host.size() * sizeof(Data));
        ck_tile::DeviceMem v_buf(v_host.size() * sizeof(Data));
        ck_tile::DeviceMem o_buf(o_host.size() * sizeof(Data));
        q_buf.ToDevice(q_host.data());
        k_buf.ToDevice(k_host.data());
        v_buf.ToDevice(v_host.data());
        o_buf.ToDevice(o_host.data());

        std::string kernel_name;
        fmha_fwd_args a{};
        a.selected_kernel_name = &kernel_name;
        a.q_ptr                = q_buf.GetDeviceBuffer();
        a.k_ptr                = k_buf.GetDeviceBuffer();
        a.v_ptr                = v_buf.GetDeviceBuffer();
        a.o_ptr = unaligned_stride
                      ? o_buf.GetDeviceBuffer()
                      : static_cast<void*>(static_cast<char*>(o_buf.GetDeviceBuffer()) +
                                           sizeof(Data));
        a.seqlen_q         = kSeqLenQ;
        a.seqlen_k         = kSeqLenK;
        a.batch            = kBatch;
        a.max_seqlen_q     = kSeqLenQ;
        a.hdim_q           = kHeadDim;
        a.hdim_v           = kHeadDim;
        a.nhead_q          = kHeads;
        a.nhead_k          = kHeadsK;
        a.num_head_q_total = kHeads;
        a.scale_s          = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        a.stride_q         = kHeadDim;
        a.stride_k         = kHeadDim;
        a.stride_v         = kHeadDim;
        a.stride_o         = stride_o;
        a.nhead_stride_q   = kSeqLenQ * kHeadDim;
        a.nhead_stride_k   = kSeqLenK * kHeadDim;
        a.nhead_stride_v   = kSeqLenK * kHeadDim;
        a.nhead_stride_o   = kSeqLenQ * stride_o;
        a.batch_stride_q   = static_cast<ck_tile::index_t>(q_elems);
        a.batch_stride_k   = static_cast<ck_tile::index_t>(k_elems);
        a.batch_stride_v   = static_cast<ck_tile::index_t>(k_elems);
        a.batch_stride_o   = static_cast<ck_tile::index_t>(o_elems);
        a.window_size_left  = -1;
        a.window_size_right = -1;
        a.sink_size         = 0;
        a.mask_type         = static_cast<ck_tile::index_t>(mask_enum::no_mask);

        const fmha_fwd_traits traits{kHeadDim,
                                     kHeadDim,
                                     "bf16",
                                     false,
                                     true,
                                     false,
                                     mask_enum::no_mask,
                                     bias_enum::no_bias,
                                     false,
                                     false,
                                     quant_scale_enum::no_scale,
                                     false,
                                     false};
        const float rc = fmha_fwd(traits, a, ck_tile::stream_config{nullptr, false});
        ASSERT_GE(rc, 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_FALSE(kernel_name.empty());
        EXPECT_EQ(kernel_name.find("qr_gfx115_sched"), std::string::npos)
            << "The D=256 unaligned-output case should fall back to a generic qr instance: "
            << kernel_name;
        EXPECT_NE(kernel_name.find("qr"), std::string::npos) << kernel_name;

        o_buf.FromDevice(o_host.data());
        const std::size_t base_offset = unaligned_stride ? 0 : 1;
        if(!unaligned_stride)
        {
            EXPECT_EQ(ck_tile::type_convert<float>(o_host[0]), 0.0f);
        }
        for(int m = 0; m < kSeqLenQ; ++m)
        {
            for(int d = 0; d < kHeadDim; ++d)
            {
                const float val = ck_tile::type_convert<float>(
                    o_host[base_offset + static_cast<std::size_t>(m) * stride_o + d]);
                ASSERT_NEAR(val, 0.5f, 1e-2f) << "m=" << m << " d=" << d;
            }
            if(unaligned_stride)
            {
                // Padding element at column kHeadDim must stay untouched.
                EXPECT_EQ(ck_tile::type_convert<float>(
                              o_host[static_cast<std::size_t>(m) * stride_o + kHeadDim]),
                          0.0f)
                    << "m=" << m;
            }
        }
    }
}

} // namespace
