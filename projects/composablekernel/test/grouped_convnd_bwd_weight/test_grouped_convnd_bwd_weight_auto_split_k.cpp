// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Auto split-k (split_k = -1) must never pick a k_batch that the instance itself rejects.
//
// The deduction derives k_batch from occupancy, so it depends on the device's CU count and on the
// compiler's register allocation. Each case below is a problem the instance supports at
// k_batch 1; the test requires that it is also supported at split_k = -1. The small problem has a
// tiny output grid and a short GEMM K, so the occupancy-based pick is as large as the K extent
// allows on any device, which leaves each split too few K loops for a prefetching pipeline (and
// k_batch > 1 is rejected outright on some targets).

#include <array>
#include <algorithm>
#include <tuple>
#include <vector>

#include "ck/ck.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/tensor_operation/gpu/device/convolution_backward_weight_specialization.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"
#include "ck/tensor_operation/gpu/device/impl/split_k_utils.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_xdl_cshuffle_v3.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_two_stage_xdl_cshuffle.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_wmma_cshuffle_v3.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_two_stage_wmma_cshuffle_v3.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_bwd_weight_xdl_waveletmodel_cshuffle_v3.hpp"

#include "ck/library/utility/convolution_parameter.hpp"
#include "ck/library/utility/convolution_host_tensor_descriptor_helper.hpp"

#include <gtest/gtest.h>

namespace {

using BF16        = ck::bhalf_t;
using F16         = ck::half_t;
using F32         = float;
using PassThrough = ck::tensor_operation::element_wise::PassThrough;

template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

using NHWGC = ck::tensor_layout::convolution::NHWGC;
using GKYXC = ck::tensor_layout::convolution::GKYXC;
using NHWGK = ck::tensor_layout::convolution::NHWGK;

constexpr ck::index_t NDim = 2;
constexpr auto Default =
    ck::tensor_operation::device::ConvolutionBackwardWeightSpecialization::Default;
constexpr auto Intrawave = ck::BlockGemmPipelineScheduler::Intrawave;
constexpr auto PipeV2    = ck::BlockGemmPipelineVersion::v2;
constexpr auto PipeV3    = ck::BlockGemmPipelineVersion::v3;
constexpr auto PipeV5    = ck::BlockGemmPipelineVersion::v5;

// clang-format off
// Instance from the gfx1201 perf-db entry in ROCm/TheRock#10967:
// DeviceGroupedConvBwdWeight_Xdl_CShuffleV3<64, 32, 64, 32, Default, 8, 1, 2, 4, 4, 4, 4, 1, 1, 2>.
// The library builds it with both the v2 and the v5 pipeline.
template <typename DataType, ck::BlockGemmPipelineVersion PipeVer>
using XdlV3 = ck::tensor_operation::device::DeviceGroupedConvBwdWeight_Xdl_CShuffleV3<
    NDim, NHWGC, GKYXC, NHWGK, DataType, DataType, DataType, F32, PassThrough, PassThrough, PassThrough, Default,
    64, 32, 64, 32, 8, 32, 32, 1, 2,
    S<4, 8, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 4, 4, false,
    S<4, 16, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 4, 4, false,
    1, 1, S<1, 8, 1, 8>, 2, Intrawave, PipeVer>;

using TwoStageXdl = ck::tensor_operation::device::DeviceGroupedConvBwdWeightTwoStage_Xdl_CShuffle<
    NDim, NHWGC, GKYXC, NHWGK, F16, F16, F16, F32, PassThrough, PassThrough, PassThrough, Default,
    64, 32, 64, 32, 8, 32, 32, 1, 2,
    S<4, 8, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 2, 2, false,
    S<4, 16, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 2, 2, false,
    1, 1, S<1, 8, 1, 8>, 1, Intrawave, PipeV2>;

using WmmaV3 = ck::tensor_operation::device::DeviceGroupedConvBwdWeight_Wmma_CShuffleV3<
    NDim, NHWGC, GKYXC, NHWGK, F16, F16, F16, F32, PassThrough, PassThrough, PassThrough, Default,
    64, 32, 32, 32, 8, 16, 16, 2, 1,
    S<4, 8, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 2, 2, 0,
    S<4, 16, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 2, 2, 0,
    1, 1, S<1, 8, 1, 8>, 2, Intrawave, PipeV3>;

using TwoStageWmmaV3 = ck::tensor_operation::device::DeviceGroupedConvBwdWeightTwoStage_Wmma_CShuffleV3<
    NDim, NHWGC, GKYXC, NHWGK, F16, F16, F16, F32, PassThrough, PassThrough, PassThrough, Default,
    32, 16, 16, 32, 8, 16, 16, 1, 1,
    S<4, 8, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 1, 4, 0,
    S<4, 8, 1>, S<2, 0, 1>, S<1, 0, 2>, 1, 1, 4, 0,
    1, 1, S<1, 4, 1, 8>, 1, Intrawave, PipeV3, 1>;

using WaveletXdl = ck::tensor_operation::device::DeviceGroupedConvBwdWeight_Xdl_WaveletModel_CShuffleV3<
    NDim, NHWGC, GKYXC, NHWGK, BF16, BF16, BF16, F32, PassThrough, PassThrough, PassThrough, Default,
    1, 256, 256, 128, 128, 32, 8, 32, 32, 2, 2,
    S<4, 32, 2>, S<2, 0, 1>, S<1, 0, 2>, 1, 4, 4, false,
    S<4, 32, 2>, S<2, 0, 1>, S<1, 0, 2>, 1, 4, 4, false,
    1, 1, S<1, 32, 1, 8>, 2>;
// clang-format on

// G=1, N=1, K=C=16, 3x3 filter, 15x15 input: GEMM M=16, N=144, K=169 on a grid of a few blocks.
const ck::utils::conv::ConvParam kSmallGrid{
    2, 1, 1, 16, 16, {3, 3}, {15, 15}, {1, 1}, {1, 1}, {0, 0}, {0, 0}};

// The problem of the failing perf-db entry: G=64, N=1, K=C=1024 (16 per group; ConvParam takes
// per-group K and C), 3x3, stride 2, 28x28 input. GEMM M=16, N=144, K=169 per group.
const ck::utils::conv::ConvParam kIssue10967{
    2, 64, 1, 16, 16, {3, 3}, {28, 28}, {2, 2}, {1, 1}, {0, 0}, {0, 0}};

struct SplitKResult
{
    bool supported_at_k_batch_1;
    bool supported_at_auto;
    ck::index_t auto_k_batch;
};

template <typename DeviceOp>
SplitKResult QuerySplitK(const ck::utils::conv::ConvParam& param)
{
    const auto in_desc =
        ck::utils::conv::make_input_host_tensor_descriptor_g_n_c_wis_packed<NHWGC>(param);
    const auto wei_desc =
        ck::utils::conv::make_weight_host_tensor_descriptor_g_k_c_xs_packed<GKYXC>(param);
    const auto out_desc =
        ck::utils::conv::make_output_host_tensor_descriptor_g_n_k_wos_packed<NHWGK>(param);

    std::array<ck::index_t, NDim + 3> in_lengths{}, in_strides{}, wei_lengths{}, wei_strides{},
        out_lengths{}, out_strides{};
    std::array<ck::index_t, NDim> filter_strides{}, filter_dilations{}, left_pads{}, right_pads{};

    auto copy = [](const auto& from, auto& to) { std::copy(begin(from), end(from), begin(to)); };
    copy(in_desc.GetLengths(), in_lengths);
    copy(in_desc.GetStrides(), in_strides);
    copy(wei_desc.GetLengths(), wei_lengths);
    copy(wei_desc.GetStrides(), wei_strides);
    copy(out_desc.GetLengths(), out_lengths);
    copy(out_desc.GetStrides(), out_strides);
    copy(param.conv_filter_strides_, filter_strides);
    copy(param.conv_filter_dilations_, filter_dilations);
    copy(param.input_left_pads_, left_pads);
    copy(param.input_right_pads_, right_pads);

    auto make = [&](ck::index_t split_k) {
        return DeviceOp::MakeArgument(nullptr,
                                      nullptr,
                                      nullptr,
                                      in_lengths,
                                      in_strides,
                                      wei_lengths,
                                      wei_strides,
                                      out_lengths,
                                      out_strides,
                                      filter_strides,
                                      filter_dilations,
                                      left_pads,
                                      right_pads,
                                      PassThrough{},
                                      PassThrough{},
                                      PassThrough{},
                                      split_k);
    };

    // Callers attach the workspace before asking (two-stage instances reject a null workspace).
    const auto at_auto = make(-1);
    return {ck::tensor_operation::device::is_supported_once_workspace_attached<DeviceOp>(make(1)),
            ck::tensor_operation::device::is_supported_once_workspace_attached<DeviceOp>(at_auto),
            at_auto.k_batch_};
}

template <typename DeviceOp>
void ExpectAutoSplitKSupported(const ck::utils::conv::ConvParam& param)
{
    const auto r = QuerySplitK<DeviceOp>(param);
    // Precondition: the instance supports the problem at k_batch 1 on this device. A failure here
    // means the case no longer tests anything and must be updated, not that auto split-k is wrong.
    ASSERT_TRUE(r.supported_at_k_batch_1) << DeviceOp{}.GetTypeString() << " no longer supports "
                                          << param << " at k_batch 1 on " << ck::get_device_name();
    EXPECT_TRUE(r.supported_at_auto)
        << DeviceOp{}.GetTypeString() << " supports " << param << " at k_batch 1, but split_k = -1"
        << " picked k_batch " << r.auto_k_batch << ", which it rejects on "
        << ck::get_device_name();
}

bool IsWmmaTarget()
{
    return ck::is_gfx11_supported() || ck::is_gfx117_supported() || ck::is_gfx12_supported();
}

} // namespace

TEST(LargestSupportedKBatch, KeepsSupportedDeducedValue)
{
    EXPECT_EQ(ck::tensor_operation::device::largest_supported_k_batch(
                  6, [](ck::index_t) { return true; }),
              6);
}

TEST(LargestSupportedKBatch, StepsDownToLargestSupported)
{
    std::vector<ck::index_t> queried;
    const auto k_batch =
        ck::tensor_operation::device::largest_supported_k_batch(6, [&](ck::index_t k) {
            queried.push_back(k);
            return k <= 3;
        });
    EXPECT_EQ(k_batch, 3);
    EXPECT_EQ(queried, (std::vector<ck::index_t>{6, 1, 5, 4, 3}));
}

TEST(LargestSupportedKBatch, FallsBackToOne)
{
    EXPECT_EQ(ck::tensor_operation::device::largest_supported_k_batch(
                  6, [](ck::index_t k) { return k == 1; }),
              1);
}

TEST(LargestSupportedKBatch, KeepsDeducedValueWhenNothingIsSupported)
{
    // The instance rejects the problem for a reason unrelated to k_batch: report its own verdict
    // for the deduced value rather than probing every k_batch.
    int calls = 0;
    EXPECT_EQ(ck::tensor_operation::device::largest_supported_k_batch(6,
                                                                      [&](ck::index_t) {
                                                                          ++calls;
                                                                          return false;
                                                                      }),
              6);
    EXPECT_EQ(calls, 2);
}

TEST(LargestSupportedKBatch, LeavesKBatchOneAlone)
{
    int calls = 0;
    EXPECT_EQ(ck::tensor_operation::device::largest_supported_k_batch(1,
                                                                      [&](ck::index_t) {
                                                                          ++calls;
                                                                          return false;
                                                                      }),
              1);
    EXPECT_EQ(calls, 0);
}

TEST(GroupedConvBwdWeightAutoSplitK, XdlV3PipeV2Issue10967Problem)
{
    if(!ck::is_xdl_supported())
        GTEST_SKIP() << "No XDL/WMMA-ported conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<XdlV3<BF16, PipeV2>>(kIssue10967);
}

TEST(GroupedConvBwdWeightAutoSplitK, XdlV3PipeV2SmallGrid)
{
    if(!ck::is_xdl_supported())
        GTEST_SKIP() << "No XDL/WMMA-ported conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<XdlV3<BF16, PipeV2>>(kSmallGrid);
}

TEST(GroupedConvBwdWeightAutoSplitK, XdlV3PipeV5SmallGrid)
{
    if(!ck::is_xdl_supported())
        GTEST_SKIP() << "No XDL/WMMA-ported conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<XdlV3<BF16, PipeV5>>(kSmallGrid);
}

TEST(GroupedConvBwdWeightAutoSplitK, TwoStageXdlSmallGrid)
{
    if(!ck::is_xdl_supported())
        GTEST_SKIP() << "No XDL/WMMA-ported conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<TwoStageXdl>(kSmallGrid);
}

TEST(GroupedConvBwdWeightAutoSplitK, WaveletXdlSmallGrid)
{
    // 32x32 XDL tiles: wave64 XDL targets only.
    if(!ck::is_xdl_supported() || ck::get_warp_size() != 64)
        GTEST_SKIP() << "No wave64 XDL on " << ck::get_device_name();
    ExpectAutoSplitKSupported<WaveletXdl>(kSmallGrid);
}

TEST(GroupedConvBwdWeightAutoSplitK, WmmaV3SmallGrid)
{
    if(!IsWmmaTarget())
        GTEST_SKIP() << "No WMMA conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<WmmaV3>(kSmallGrid);
}

TEST(GroupedConvBwdWeightAutoSplitK, TwoStageWmmaV3SmallGrid)
{
    if(!IsWmmaTarget())
        GTEST_SKIP() << "No WMMA conv on " << ck::get_device_name();
    ExpectAutoSplitKSupported<TwoStageWmmaV3>(kSmallGrid);
}
