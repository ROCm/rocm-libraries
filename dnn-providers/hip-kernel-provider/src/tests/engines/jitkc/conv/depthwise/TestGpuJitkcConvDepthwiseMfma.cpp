// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/depthwise/JitkcConvDepthwiseGpuSupport.hpp"

/**
 * @file TestGpuJitkcConvDepthwiseMfma.cpp
 * @brief jitkc:conv_depthwise_mfma_{fwd,bwd} on the device (JitkcConvDepthwiseGpuSupport.hpp):
 *        every shipped UKD the device runs on every case below it admits, against hipDNN's CPU
 *        reference, in f16 and bf16, relaunched bit-identical; every UKD the device keeps serves
 *        some case. On a device without the matrix cores no UKD is kept and nothing runs.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_dw_test;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvDirection;

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_depthwise_mfma_fwd"
                                               : "conv_depthwise_mfma_bwd";
}

/// Channels-last with 128 channels (every block width) and narrow images (fold), channels-first
/// with odd channel counts, each filter at unit stride, the forward stride-2 filters, convolution
/// mode, asymmetric padding, a 1 x 1 output.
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
        const int64_t c = nhwc ? 128 : 5;
        const int64_t narrowC = nhwc ? 32 : 3;
        add(depthwiseShape(2, c, {19, 45}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, nhwc));
        add(depthwiseShape(5, narrowC, {9, 7}, {3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, nhwc), true);
        add(depthwiseShape(2, c, {17, 21}, {3, 3}, {0, 2}, {2, 0}, {1, 1}, {1, 1}, nhwc));
        add(depthwiseShape(3, c, {3, 3}, {3, 3}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, nhwc));
        add(depthwiseShape(2, c, {70, 33}, {5, 5}, {2, 2}, {2, 2}, {1, 1}, {1, 1}, nhwc), true);
        add(depthwiseShape(3, c, {23, 12}, {7, 7}, {3, 3}, {3, 3}, {1, 1}, {1, 1}, nhwc));
        add(depthwiseShape(2, c, {18, 40}, {9, 9}, {4, 4}, {4, 4}, {1, 1}, {1, 1}, nhwc), true);
        add(depthwiseShape(3, c, {29, 70}, {3, 3}, {1, 1}, {1, 1}, {2, 2}, {1, 1}, nhwc));
        add(depthwiseShape(2, c, {33, 31}, {5, 5}, {2, 2}, {2, 2}, {2, 2}, {1, 1}, nhwc), true);
    }
    return cases;
}

/// The f16 MFMA of gfx90a flushes denormal inputs to zero (a hardware property; the HIP original's
/// test carries the same term): each tap may lose up to the smallest normal f16 times |w| <= 1. gfx908
/// (CDNA1) is taken to do the same. The integration tolerances' minNormal term, once per product.
template <typename T>
float perTapFlush()
{
    if constexpr(std::is_same_v<T, Half>)
    {
        const std::string arch
            = hip_kernel_provider::kernel_ingestor_engine::testing::currentDeviceProperties()
                  .gcnArchName;
        if(arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx908", 0) == 0)
        {
            return 6.11e-5f;
        }
    }
    return 0.0f;
}

class TestGpuJitkcConvDepthwiseMfma : public ::testing::TestWithParam<ConvDirection>
{
};

TEST_P(TestGpuJitkcConvDepthwiseMfma, Half)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<Half>(nameOf(GetParam()), GetParam(), deviceCases(), perTapFlush<Half>());
}

TEST_P(TestGpuJitkcConvDepthwiseMfma, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCatalog<BFloat16>(nameOf(GetParam()), GetParam(), deviceCases(), perTapFlush<BFloat16>());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvDepthwiseMfma,
                         ::testing::Values(ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA),
                         [](const auto& info) {
                             return std::string(info.param == ConvDirection::FORWARD ? "FWD"
                                                                                     : "BWD");
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
