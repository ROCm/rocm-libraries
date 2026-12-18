// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvDepthwiseValu.cpp
 * @brief jitkc:conv_depthwise_valu_{fwd,bwd} on the device: every UKD of the shipped catalog,
 *        through the engine's own graph match, kernel match, prepare (a JIT compile of the
 *        descriptor in the jitkc source tree) and launch, on every case below it admits, against
 *        hipDNN's CPU reference (fprop, dgrad), in f32, f16 and bf16. Each launch is repeated and
 *        must reproduce its bits; every UKD the device's constraints keep must serve some case.
 *
 * The CPU reference computes cross-correlation only, so convolution-mode cases are checked with
 * the filter reflected on the host. The JIT compile runs in jitkc-worker: without
 * JITKC_WORKER_PATH the cases skip when the worker cannot be found; with it, a failed compile
 * fails the case.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvDirection;

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_depthwise_valu_fwd"
                                               : "conv_depthwise_valu_bwd";
}

/// The depthwise cases: each baked filter at stride 1 and 2 in both layouts, a 3-D case,
/// dilation, asymmetric padding, convolution mode and channel tails.
std::vector<ConvShape> deviceCases()
{
    std::vector<ConvShape> cases;
    const auto add = [&cases](ConvShape s, bool convolution = false) {
        if(convolution)
        {
            s.mode = ConvMode::CONVOLUTION;
        }
        cases.push_back(std::move(s));
    };
    for(const bool nhwc : {true, false})
    {
        for(const int64_t k : {3, 5, 7})
        {
            const int64_t p = k / 2;
            add(depthwiseShape(
                    2, nhwc ? 24 : 6, {13, 17}, {k, k}, {p, p}, {p, p}, {1, 1}, {1, 1}, nhwc),
                k == 5);
            add(depthwiseShape(
                    2, nhwc ? 16 : 5, {14, 13}, {k, k}, {p, p}, {p, p}, {2, 2}, {1, 1}, nhwc),
                k == 3);
        }
    }
    add(depthwiseShape(2, 24, {10, 11}, {9, 9}, {4, 4}, {4, 4}, {1, 1}, {1, 1}, true));
    add(depthwiseShape(2, 17, {14, 14}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false), true);
    add(depthwiseShape(2, 5, {18, 70}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    add(depthwiseShape(1, 64, {7, 7}, {7, 7}, {3, 3}, {3, 3}, {1, 1}, {1, 1}, true), true);
    add(depthwiseShape(2, 8, {12, 11}, {3, 3}, {2, 2}, {2, 2}, {1, 1}, {2, 2}, true));
    add(depthwiseShape(2, 6, {17, 16}, {3, 3}, {1, 0}, {0, 2}, {3, 2}, {1, 1}, true));
    add(depthwiseShape(2, 4, {33}, {3}, {2}, {2}, {1}, {2}, false));
    add(depthwiseShape(
        2, 12, {6, 9, 10}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, true));
    add(depthwiseShape(
            2, 4, {5, 7, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 1, 1}, false),
        true);
    // Channels-first 3-D at unit stride: backward data's channels-first 3-D floor takes only it.
    add(depthwiseShape(
        2, 4, {5, 7, 6}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, false));
    return cases;
}

class TestGpuJitkcConvDepthwiseValu : public ::testing::TestWithParam<ConvDirection>
{
};

TEST_P(TestGpuJitkcConvDepthwiseValu, Float)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<float>(nameOf(GetParam()), GetParam(), deviceCases());
}

TEST_P(TestGpuJitkcConvDepthwiseValu, Half)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<Half>(nameOf(GetParam()), GetParam(), deviceCases());
}

TEST_P(TestGpuJitkcConvDepthwiseValu, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<BFloat16>(nameOf(GetParam()), GetParam(), deviceCases());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvDepthwiseValu,
                         ::testing::Values(ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA),
                         [](const auto& info) {
                             return std::string(info.param == ConvDirection::FORWARD ? "FWD"
                                                                                     : "BWD");
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
