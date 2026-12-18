// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvDepthwiseValuWrw.cpp
 * @brief jitkc:conv_depthwise_valu_wrw on the device (JitkcConvDepthwiseGpuSupport.hpp): every
 *        shipped UKD on every case below it admits, through the engine's plan (the partial kernel
 *        and, past one partition, the fold over a poisoned workspace), against hipDNN's CPU
 *        reference, in f32, f16 and bf16, relaunched bit-identical; every UKD the device keeps
 *        serves some case.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvDirection;

const char* const NAME = "conv_depthwise_valu_wrw";

/// Each baked filter in both layouts and both multipliers (unit stride, width off every strip),
/// strided and dilated runtime-filter cases, 1-D and 3-D, convolution mode, channels past one
/// block and past 64 channel vectors, and a problem small enough for one partition.
std::vector<ConvShape> deviceCases()
{
    std::vector<ConvShape> cases;
    const auto add = [&cases](ConvShape s, int64_t mult, bool convolution) {
        s.k = mult * s.c;
        if(convolution)
        {
            s.mode = ConvMode::CONVOLUTION;
        }
        cases.push_back(std::move(s));
    };
    for(const bool nhwc : {false, true})
    {
        for(const int64_t mult : {1, 2})
        {
            add(depthwiseShape(2, 8, {13, 33}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, nhwc),
                mult,
                false);
            add(depthwiseShape(2, 8, {11, 21}, {5, 5}, {2, 2}, {2, 2}, {1, 1}, {1, 1}, nhwc),
                mult,
                true);
            add(depthwiseShape(1, 8, {12, 26}, {7, 7}, {3, 3}, {3, 3}, {1, 1}, {1, 1}, nhwc),
                mult,
                false);
            add(depthwiseShape(2, 8, {15, 17}, {3, 3}, {1, 1}, {1, 1}, {2, 2}, {1, 1}, nhwc),
                mult,
                true);
            add(depthwiseShape(2, 6, {3, 40}, {1, 4}, {0, 2}, {0, 1}, {1, 1}, {1, 1}, nhwc),
                mult,
                false);
            add(depthwiseShape(2, 5, {300}, {31}, {15}, {15}, {1}, {1}, nhwc), mult, false);
            add(depthwiseShape(
                    2, 4, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, nhwc),
                mult,
                mult == 2);
            add(depthwiseShape(2, 5, {16, 18}, {3, 3}, {2, 2}, {2, 2}, {1, 1}, {2, 2}, nhwc),
                mult,
                true);
        }
    }
    add(depthwiseShape(1, 520, {4, 9}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, true), 1, false);
    add(depthwiseShape(1, 520, {4, 10}, {7, 7}, {3, 3}, {3, 3}, {1, 1}, {1, 1}, true), 1, true);
    add(depthwiseShape(1, 2, {1, 3}, {1, 3}, {0, 1}, {0, 1}, {1, 1}, {1, 1}, false), 1, false);
    // The hankel configs at stride 2 for 5x5 and 7x7 (channels-last, C a multiple of 8).
    add(depthwiseShape(2, 24, {17, 19}, {5, 5}, {2, 2}, {2, 2}, {2, 2}, {1, 1}, true), 1, true);
    add(depthwiseShape(1, 136, {11, 23}, {7, 7}, {3, 3}, {3, 3}, {2, 2}, {1, 1}, true), 1, false);
    return cases;
}

class TestGpuJitkcConvDepthwiseValuWrw : public ::testing::Test
{
};

TEST_F(TestGpuJitkcConvDepthwiseValuWrw, Float)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<float>(NAME, ConvDirection::BACKWARD_WEIGHTS, deviceCases());
}

TEST_F(TestGpuJitkcConvDepthwiseValuWrw, Half)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<Half>(NAME, ConvDirection::BACKWARD_WEIGHTS, deviceCases());
}

TEST_F(TestGpuJitkcConvDepthwiseValuWrw, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<BFloat16>(NAME, ConvDirection::BACKWARD_WEIGHTS, deviceCases());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
