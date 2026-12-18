// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvDepthwiseRows.cpp
 * @brief jitkc:conv_depthwise_rows_{fwd,bwd} on the device (JitkcConvDepthwiseGpuSupport.hpp):
 *        every shipped UKD on every case below it admits, against hipDNN's CPU reference, in f32,
 *        f16 and bf16, relaunched bit-identical; every UKD the device keeps serves some case.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvDirection;

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_depthwise_rows_fwd"
                                               : "conv_depthwise_rows_bwd";
}

/// Channels-first planes and rows with each baked filter and runtime ones, dilation, stride,
/// convolution mode; strided row-separable backward data (ConvTranspose1d) in both layouts with each
/// baked (taps, stride) and runtime ones.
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
    add(depthwiseShape(2, 5, {30, 33}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    add(depthwiseShape(2, 3, {34, 40}, {3, 3}, {2, 2}, {2, 2}, {1, 1}, {2, 2}, false), true);
    add(depthwiseShape(2, 4, {29, 31}, {3, 3}, {1, 1}, {1, 1}, {2, 2}, {1, 1}, false));
    add(depthwiseShape(2, 4, {28, 30}, {5, 5}, {2, 2}, {2, 2}, {1, 1}, {1, 1}, false), true);
    add(depthwiseShape(2, 3, {20, 21}, {9, 9}, {4, 4}, {4, 4}, {1, 1}, {1, 1}, false));
    add(depthwiseShape(2, 3, {15, 16}, {7, 7}, {3, 3}, {3, 3}, {1, 1}, {1, 1}, false));
    add(depthwiseShape(2, 6, {1000}, {3}, {1}, {1}, {1}, {1}, false));
    add(depthwiseShape(2, 5, {777}, {7}, {3}, {3}, {1}, {1}, false), true);
    add(depthwiseShape(2, 4, {600}, {9}, {4}, {4}, {1}, {1}, false));
    add(depthwiseShape(2, 3, {600}, {31}, {15}, {15}, {1}, {1}, false));
    add(depthwiseShape(2, 3, {401}, {5}, {2}, {2}, {2}, {1}, false));
    struct Phase
    {
        int64_t k, s, pad, w;
    };
    for(const auto& p : std::vector<Phase>{{12, 2, 5, 100},
                                           {29, 2, 14, 160},
                                           {43, 3, 21, 240},
                                           {8, 2, 3, 90},
                                           {6, 3, 2, 70},
                                           {16, 4, 6, 130},
                                           {10, 5, 4, 120},
                                           {16, 8, 4, 160}})
    {
        for(const bool nhwc : {false, true})
        {
            add(depthwiseShape(2,
                               nhwc ? 9 : 4,
                               {2, p.w},
                               {1, p.k},
                               {0, p.pad},
                               {0, p.pad},
                               {1, p.s},
                               {1, 1},
                               nhwc),
                (p.k % 2) == 0);
        }
    }
    return cases;
}

class TestGpuJitkcConvDepthwiseRows : public ::testing::TestWithParam<ConvDirection>
{
};

TEST_P(TestGpuJitkcConvDepthwiseRows, Float)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<float>(nameOf(GetParam()), GetParam(), deviceCases());
}

TEST_P(TestGpuJitkcConvDepthwiseRows, Half)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<Half>(nameOf(GetParam()), GetParam(), deviceCases());
}

TEST_P(TestGpuJitkcConvDepthwiseRows, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<BFloat16>(nameOf(GetParam()), GetParam(), deviceCases());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvDepthwiseRows,
                         ::testing::Values(ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA),
                         [](const auto& info) {
                             return std::string(info.param == ConvDirection::FORWARD ? "FWD"
                                                                                     : "BWD");
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
