// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/ops/fmha/block/variants.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "fmha_reference.hpp"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx11__) || defined(__gfx120__)
namespace {

namespace reference = ck_tile::test::reference;
using Data          = ck_tile::half_t;
using Warps         = ck_tile::sequence<4, 1, 1>;
using WarpTile      = ck_tile::sequence<16, 16, 16>;
using Shape         = ck_tile::TileFmhaShape<ck_tile::sequence<64, 128, 16, 128, 16, 128>,
                                             Warps,
                                             WarpTile,
                                             Warps,
                                             WarpTile,
                                             true>;
using Traits        = ck_tile::TileFmhaTraits<true,
                                              true,
                                              true,
                                              true,
                                              false,
                                              ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                              false,
                                              false,
                                              false,
                                              ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                              1>;
using Problem =
    ck_tile::BlockFmhaPipelineProblem<Data,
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
                                      ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                      ck_tile::SimplifiedGenericAttentionMask<false>,
                                      false,
                                      Traits>;
using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSWholeKPrefetch<Problem>;
using Epilogue =
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
using Kernel = ck_tile::FmhaFwdKernel<Pipeline, Epilogue>;

#ifdef __HIP_DEVICE_COMPILE__
// The device pass knows the WMMA layout. On gfx11, K3 [6144, 8192) and V2 [4608, 6912)
// overlap despite their different indices. The last V slot (1) is disjoint from the next K0.
using Policy = Pipeline::Policy;
static_assert(Policy::GetNumKVLdsBuffers<Problem>() == 4);
static_assert(Policy::IsKVLdsSlotOverlapped<Problem>(3, 2));
static_assert(!Policy::IsKVLdsSlotOverlapped<Problem>(0, 1));
static_assert(Policy::IsKVLdsSlotOverlapped<Problem>(0, 0));
#endif

class WholeKPrefetch : public ::testing::TestWithParam<int>
{
};

TEST_P(WholeKPrefetch, SharedLdsHandoffs)
{
    if(!ck_tile::is_gfx11_supported() && !ck_tile::is_gfx120_supported())
        GTEST_SKIP() << "This whole-K tile uses gfx11/gfx120 WMMA";

    constexpr int heads = 300;
    constexpr int dim   = 128;
    const int length    = GetParam();
    const int stride    = length * dim;
    const auto bytes    = heads * stride * sizeof(Data);
    ck_tile::DeviceMem q(bytes), k(bytes), v(bytes), o(bytes);

    // Keep the reproducer's 300 heads but compute the CPU reference only once.
    std::mt19937 rng(11939);
    std::uniform_int_distribution<int> dist(-16, 16);
    const auto fill = [&](ck_tile::DeviceMem& device) {
        // Multiples of 1/16 in [-1, 1] are exact in both FP16 and the FP32 reference.
        std::vector<float> values(stride);
        std::generate(values.begin(), values.end(), [&] { return dist(rng) / 16.0f; });
        std::vector<Data> data(heads * stride);
        for(int h = 0; h < heads; ++h)
            std::copy(values.begin(), values.end(), data.begin() + h * stride);
        device.ToDevice(data.data());
        return values;
    };
    const auto qf = fill(q), kf = fill(k), vf = fill(v);

    fmha_fwd_args args{};
    args.q_ptr   = q.GetDeviceBuffer();
    args.k_ptr   = k.GetDeviceBuffer();
    args.v_ptr   = v.GetDeviceBuffer();
    args.o_ptr   = o.GetDeviceBuffer();
    args.batch   = 1;
    args.nhead_q = args.nhead_k = heads;
    args.hdim_q = args.hdim_v = dim;
    args.seqlen_q = args.seqlen_k = args.max_seqlen_q = length;
    args.stride_q = args.stride_k = args.stride_v = args.stride_o = dim;
    args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o = stride;
    args.batch_stride_q = args.batch_stride_k = args.batch_stride_v = args.batch_stride_o =
        heads * stride;
    args.scale_s             = 1.0f / std::sqrt(float(dim));
    const auto [kargs, grid] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
    ASSERT_TRUE(Kernel::IsSupportedArgument(kargs, grid));

    reference::Sequence seq;
    seq.q            = {qf.data(), qf.size(), 0, qf.size(), dim};
    seq.k            = {kf.data(), kf.size(), 0, kf.size(), dim};
    seq.v            = {vf.data(), vf.size(), 0, vf.size(), dim};
    seq.query_length = seq.key_length = length;
    seq.query_dimension = seq.value_dimension = dim;
    seq.score_scale                           = args.scale_s;
    const auto expected                       = reference::Compute({seq});
    std::vector<Data> output(heads * stride);
    std::vector<float> actual(stride);
    // A racing wave can corrupt different rows on each launch. Check every head every time.
    for(int run = 0; run < 12; ++run)
    {
        o.SetZero();
        ck_tile::launch_kernel({nullptr, false},
                               ck_tile::make_kernel<Kernel::kBlockPerCu>(
                                   Kernel{}, grid, Kernel::BlockSize(), 0, kargs));
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        o.FromDevice(output.data());
        for(int h = 0; h < heads; ++h)
        {
            std::copy_n(output.begin() + h * stride, stride, actual.begin());
            const reference::Output result{{actual.data(), actual.size(), 0, actual.size(), dim},
                                           std::nullopt};
            const auto metrics = reference::Compare({seq}, expected, {result});
            ASSERT_TRUE(metrics.passed)
                << "run=" << run << " head=" << h << " maxabs=" << metrics.max_abs_error
                << " min cosine=" << metrics.min_row_cosine;
        }
    }
}

// One K/V tile reproduces the K-to-V race. Two also exercise V-to-K reuse.
INSTANTIATE_TEST_SUITE_P(SequenceLength, WholeKPrefetch, ::testing::Values(128, 256));

} // namespace
#endif
