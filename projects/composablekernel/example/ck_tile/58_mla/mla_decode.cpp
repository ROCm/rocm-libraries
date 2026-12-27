// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode.hpp"

#include "ck_tile/host.hpp"
#include "ck_tile/ops/mla.hpp"

namespace {

// GathersTokens: for page sizes that are no multiple of a wave's 16 tokens, down to 1
template <ck_tile::index_t RowsPerTile, bool GathersTokens>
using Problem = ck_tile::MlaDecodePipelineProblem<
    ck_tile::bf16_t, // Q
    ck_tile::bf16_t, // KV
    ck_tile::bf16_t, // P
    ck_tile::bf16_t, // O
    float,           // LSE
    ck_tile::TileMlaDecodeShape<128, RowsPerTile, 64, kMlaHdimV, kMlaHdimQK>,
    GathersTokens>;

template <ck_tile::index_t RowsPerTile, bool GathersTokens>
using Pipeline =
    std::conditional_t<RowsPerTile == 128,
                       ck_tile::MlaDecodePipelineTdmTall<Problem<RowsPerTile, GathersTokens>>,
                       ck_tile::MlaDecodePipelineTdm<Problem<RowsPerTile, GathersTokens>>>;

static_assert(ck_tile::MlaDecodeBalancedKernel<Pipeline<16, false>>::kMaxLevels ==
              kMlaCountersPerShare);

// A workgroup takes a CU's LDS, so a wave has all VGPRs of its SIMD.
using Attr = ck_tile::kernel_attr_for<ck_tile::gfx125_t, ck_tile::kernel_attr_max_waves_per_eu<1>>;

// Calls f with the kernel of a plan.
template <typename F>
auto visit_kernel(const mla_decode_args& a, const mla_decode_plan& plan, F f)
{
    const auto visit_pipeline = [&](auto pipeline) {
        using P = decltype(pipeline);
        return plan.balanced ? f(ck_tile::MlaDecodeBalancedKernel<P>{})
                             : f(ck_tile::MlaDecodeKernel<P>{});
    };
    const auto visit_rows = [&](auto gathers_tokens) {
        constexpr bool kGathers = decltype(gathers_tokens)::value;
        switch(plan.rows_per_tile)
        {
        case 16: return visit_pipeline(Pipeline<16, kGathers>{});
        case 32: return visit_pipeline(Pipeline<32, kGathers>{});
        case 64: return visit_pipeline(Pipeline<64, kGathers>{});
        default: return visit_pipeline(Pipeline<128, kGathers>{});
        }
    };
    if(a.page_size % Pipeline<16, false>::kBlockTokens == 0)
        return visit_rows(std::false_type{});
    return visit_rows(std::true_type{});
}

template <typename K>
float launch(K kernel,
             const mla_decode_args& a,
             ck_tile::index_t num_splits,
             const mla_decode_limits& limits,
             const ck_tile::stream_config& config)
{
    static_assert(K::Combine::kMaxShares == kMlaClusterSplits &&
                  K::kNumCounters == kMlaWorkspaceCounters);
    const typename K::Kargs kargs{static_cast<const ck_tile::bf16_t*>(a.q_ptr),
                                  static_cast<const ck_tile::bf16_t*>(a.kv_ptr),
                                  static_cast<ck_tile::bf16_t*>(a.o_ptr),
                                  static_cast<float*>(a.lse_ptr),
                                  a.qo_indptr,
                                  a.kv_indptr,
                                  a.kv_indices,
                                  a.kv_last_page_lens,
                                  static_cast<float*>(a.workspace_ptr),
                                  a.batch,
                                  a.nhead,
                                  a.nhead * a.max_seqlen_q,
                                  a.page_size,
                                  num_splits,
                                  static_cast<float>(a.sm_scale * C_LOG2E),
                                  a.causal};
    return ck_tile::launch_kernel(config,
                                  ck_tile::make_cluster_kernel<0, Attr>(
                                      kernel,
                                      K::ClusterSize(kargs, limits.max_cluster_size, limits.num_cu),
                                      K::GridSize(kargs),
                                      K::BlockSize(),
                                      0,
                                      kargs));
}

} // namespace

mla_decode_limits mla_decode_get_limits()
{
    int device = 0;
    HIP_CHECK_ERROR(hipGetDevice(&device));
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    return {props.multiProcessorCount, ck_tile::get_max_cluster_size()};
}

std::size_t mla_decode_get_workspace_size(const mla_decode_args& a, const mla_decode_limits& limits)
{
    const auto plan = mla_decode_get_plan(a, limits);
    return visit_kernel(a, plan, [&](auto kernel) {
        return decltype(kernel)::GetWorkspaceSize(
            a.batch, a.nhead * a.max_seqlen_q, plan.num_splits);
    });
}

std::string mla_decode_unsupported_reason(const mla_decode_args& a)
{
    if(!ck_tile::is_gfx125_supported())
        return "the device is not gfx125x";
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1)
        return "empty batch";
    if(a.nhead > 128)
        return "more than 128 heads";
    if(a.max_seqlen_q > Pipeline<16, false>::kMaxHidden)
        return "more than " + std::to_string(Pipeline<16, false>::kMaxHidden) +
               " query tokens per sequence";
    if(a.page_size < 1)
        return "empty pages";
    if(!(a.sm_scale > 0.f))
        return "sm_scale is not positive";
    const auto plan = mla_decode_get_plan(a, mla_decode_get_limits());
    if(plan.rows_per_tile != 16 && plan.rows_per_tile != 32 && plan.rows_per_tile != 64 &&
       plan.rows_per_tile != 128)
        return "rows_per_tile is not 16, 32, 64 or 128";
    if(a.workspace_ptr == nullptr && mla_decode_get_workspace_size(a, mla_decode_get_limits()) > 0)
        return "no workspace";
    return {};
}

float mla_decode(const mla_decode_args& a, const ck_tile::stream_config& config)
{
    if(!mla_decode_unsupported_reason(a).empty())
        return -1.f;
    const auto limits = mla_decode_get_limits();
    const auto plan   = mla_decode_get_plan(a, limits);
    return visit_kernel(
        a, plan, [&](auto kernel) { return launch(kernel, a, plan.num_splits, limits, config); });
}
